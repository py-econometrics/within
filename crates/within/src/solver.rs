//! The solve API: the persistent [`Solver`] (caches the preconditioner across
//! multiple solves on the same design) and the one-shot [`solve`] / [`solve_batch`]
//! convenience wrappers built on top of it.

use inflight::{try_run, Control, Level, Scope, Work};
use ndarray::ArrayView2;
use rayon::prelude::*;
use schwarz_precond::{LsmrStopReason, RightHandSide};

use crate::config::{LsmrOptions, PreconditionerConfig};
use crate::design::{CoefficientAddress, CoefficientLayout};
use crate::design::{Design, Effect};
use crate::precond::Preconditioner;
use crate::report::{Finished, Numbered, Run};
use crate::system::{Check, Fit, ReducedDesign, SystemMatrix};
use crate::{BuildError, BuildWarning, Note, Step, WithinError};

#[cfg(test)]
mod tests;

use crate::precond::{Current, Ladder};

/// Fallible conversion into a [`Design`] for [`Solver::new`]: a categories
/// matrix (`ArrayView2<u32>`), a list of [`Effect`] terms, a pass-through
/// [`Design`], or a `&Design` whose storage the solver then shares.
pub trait IntoDesign<'a> {
    /// Build the [`Design`], validating inputs along the way; a long build asks `check` as it goes,
    /// and its error is the build's.
    fn into_design(self, check: Check<'_>) -> Result<Design<'a>, BuildError>;
}

impl<'a> IntoDesign<'a> for ArrayView2<'a, u32> {
    fn into_design(self, check: Check<'_>) -> Result<Design<'a>, BuildError> {
        Design::of_categories(self, check)
    }
}

impl<'a> IntoDesign<'a> for Design<'a> {
    fn into_design(self, _: Check<'_>) -> Result<Design<'a>, BuildError> {
        Ok(self)
    }
}

impl<'a> IntoDesign<'a> for &Design<'a> {
    fn into_design(self, _: Check<'_>) -> Result<Design<'a>, BuildError> {
        Ok(self.clone())
    }
}

impl<'a> IntoDesign<'a> for Vec<Effect<'a>> {
    fn into_design(self, check: Check<'_>) -> Result<Design<'a>, BuildError> {
        Design::build(self, check)
    }
}

/// Preconditioner input for [`Solver::new`].
///
/// Constructed implicitly via `From`/`Into` from any of:
/// - bare `None` — build the library default preconditioner
/// - `&PreconditionerConfig` or `Some(&PreconditionerConfig)` — build from a tuned config
/// - `PreconditionerConfig` (owned) — same as above
/// - [`Preconditioner`] (owned or `&`) — reuse a previously built (or deserialized) preconditioner
///
/// `None` resolves unambiguously because there is exactly one `From<Option<X>>`
/// impl (with `X = &PreconditionerConfig`).
pub enum PreconditionerInput {
    /// Library default: diagonal, escalating to additive Schwarz on a stalled solve.
    Default,
    /// Build from this config (`PreconditionerConfig::Off` ⇒ unpreconditioned).
    Config(PreconditionerConfig),
    /// Reuse this pre-built preconditioner (e.g. deserialized or pulled off a previous solver).
    Prebuilt(Preconditioner),
}

impl From<PreconditionerConfig> for PreconditionerInput {
    fn from(c: PreconditionerConfig) -> Self {
        Self::Config(c)
    }
}

impl From<&PreconditionerConfig> for PreconditionerInput {
    fn from(c: &PreconditionerConfig) -> Self {
        Self::Config(c.clone())
    }
}

impl From<Option<&PreconditionerConfig>> for PreconditionerInput {
    fn from(opt: Option<&PreconditionerConfig>) -> Self {
        opt.map_or(Self::Default, |c| Self::Config(c.clone()))
    }
}

impl From<Preconditioner> for PreconditionerInput {
    fn from(p: Preconditioner) -> Self {
        Self::Prebuilt(p)
    }
}

impl From<&Preconditioner> for PreconditionerInput {
    /// Reuse by reference; clone is O(1).
    fn from(p: &Preconditioner) -> Self {
        Self::Prebuilt(p.clone())
    }
}

/// Common solve output for all orchestration entry points.
#[derive(Debug, Clone)]
#[must_use]
pub struct SolveResult {
    /// Fixed-effect coefficients (length = total DOFs across all factors).
    ///
    /// Term-major by compact level position `p`: coefficient column `c` sits at
    /// `term_offset + c * n_levels + p`, with columns ordered
    /// `[intercept?, slopes…]`. Use [`SolveResult::layout`] to translate caller
    /// labels to these slots. Slots for unidentified directions hold the
    /// minimal-norm value `0`, never NaN; see [`SolveResult::unidentified`].
    pub x: Vec<f64>,
    /// Per-level directions the data cannot identify.
    pub unidentified: Vec<CoefficientAddress>,
    /// Non-fatal build warnings (see [`Solver::warnings`]).
    pub warnings: Vec<BuildWarning>,
    /// Address ↔ flat-`x`-index translation for this design's coefficients.
    pub layout: CoefficientLayout,
    /// Demeaned response: `y - D x` (length = n_obs), in caller order.
    ///
    /// Invariant: any per-observation field added here must be translated
    /// back from internal order via `RowOrder::permute_out` before being
    /// stored, or it leaks the locality-sorted row order to the caller.
    pub demeaned: Vec<f64>,
    /// Whether the solve stopped certified: a measured `‖r‖ ≤ tol·‖b‖`, or a measured backward
    /// error `‖A_rᵀr‖ / (ν‖r‖) ≤ tol` with `ν ≤ ‖A_r‖₂` (how-it-works 5.3); or it had nothing to
    /// do (a zero right-hand side, or a start its audit certifies). `false` at `maxiter` and on a
    /// stop its audits refuted, however small [`residual`](Self::residual) reads.
    pub converged: bool,
    /// Number of LSMR iterations used (summed across both rungs when escalated).
    pub iterations: usize,
    /// Relative normal-equation residual `‖Âᵀr‖ / ‖Âᵀb‖` of the system LSMR iterates on, the
    /// largest term partialled out (see the glossary's system matrix), with `Â = A_r (M⁻¹)^{1/2}`
    /// under a preconditioner: usually the LSMR recurrence's estimate (Fong & Saunders), free at
    /// every iteration; after a final refuted audit, that quantity measured; at a start with no
    /// gradient in the metric, the unpreconditioned `‖A_rᵀr‖ / ‖A_rᵀb‖`, measured. NaN where no
    /// relative value exists (a measured `‖r‖` not finite, or a zero `A_rᵀb` there). It is not the certified quantity and bounds it in neither
    /// direction; in the `M⁻¹` metric it can differ from the unpreconditioned value by large
    /// factors (how-it-works 5.1, 5.6). [`converged`](Self::converged) says
    /// whether the tolerance was met.
    pub residual: f64,
}

/// Result of a batch solve across multiple RHS vectors.
#[derive(Debug, Clone)]
pub struct BatchSolveResult {
    /// All coefficient vectors concatenated (length = n_dofs * n_rhs), each
    /// block laid out as in [`SolveResult::x`].
    ///
    /// Slots for unidentified directions hold the minimal-norm value `0`,
    /// never NaN; see [`BatchSolveResult::unidentified`].
    pub x: Vec<f64>,
    /// Per-level directions the data cannot identify, shared across all RHS:
    /// identification depends only on the design and weights, never on `y`.
    pub unidentified: Vec<CoefficientAddress>,
    /// Non-fatal build warnings, shared across all RHS; see [`SolveResult::warnings`].
    pub warnings: Vec<BuildWarning>,
    /// Address ↔ flat-`x`-index translation for this design's coefficients.
    pub layout: CoefficientLayout,
    /// All demeaned responses concatenated (length = n_obs * n_rhs).
    pub demeaned: Vec<f64>,
    /// Per-RHS certified stops; see [`SolveResult::converged`].
    pub converged: Vec<bool>,
    /// Per-RHS iteration counts.
    pub iterations: Vec<usize>,
    /// Per-RHS relative normal-equation residual, usually the recurrence's estimate; see
    /// [`SolveResult::residual`] for the exits that report a measured value.
    pub residual: Vec<f64>,
    /// Number of coefficients per RHS (columns of the underlying design).
    pub n_dofs: usize,
    /// Number of observations (rows of the underlying design).
    pub n_obs: usize,
}

impl BatchSolveResult {
    /// Coefficient vector for the `i`-th RHS.
    pub fn x(&self, i: usize) -> &[f64] {
        &self.x[i * self.n_dofs..(i + 1) * self.n_dofs]
    }
    /// Demeaned response for the `i`-th RHS.
    pub fn demeaned(&self, i: usize) -> &[f64] {
        &self.demeaned[i * self.n_obs..(i + 1) * self.n_obs]
    }
}

/// Persistent solver that owns its preconditioner for reuse across multiple solves.
///
/// Build once with [`Solver::new`], then call [`Solver::solve`] or
/// [`Solver::solve_batch`] repeatedly with different RHS vectors. The expensive
/// preconditioner factorization happens at construction time, except under
/// [`PreconditionerConfig::Adaptive`], which defers it to the first stalled solve;
/// LSMR tuning ([`LsmrOptions`]) is supplied per call.
///
/// Ownership: each observation column is borrowed or owned independently
/// (`Cow`); a solver that outlives its inputs — e.g. one returned across the
/// Python boundary — uses owned columns.
pub struct Solver<'a> {
    /// `D̃ = D·R` for this solver's weights, `e` eliminated.
    design: ReducedDesign<'a>,
    ladder: Ladder,
}

impl std::fmt::Debug for Solver<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Solver")
            .field("n_obs", &self.design.n_obs())
            .field("n_dofs", &self.design.layout().n_dofs())
            .field("has_weights", &self.design.is_weighted())
            .field("has_preconditioner", &self.preconditioner().is_some())
            .field("has_escalated", &self.has_escalated())
            .finish()
    }
}

/// Per-RHS output shared by [`Solver::solve`] and [`Solver::solve_batch`].
///
/// The shared fields (`layout`, `warnings`, `unidentified`) are identical
/// across RHS, so the batch path attaches them once instead of cloning them per
/// RHS as it would if each worker returned a full [`SolveResult`].
struct RhsSolution {
    fit: Fit,
    converged: bool,
    iterations: usize,
    residual: f64,
    reason: LsmrStopReason,
    climbed: usize,
}

/// The design's opening lines: its shape, each term, and its unidentified directions.
fn report_design(
    scope: &Scope<'_, Step>,
    design: &ReducedDesign<'_>,
    names: &[Option<std::sync::Arc<str>>],
) {
    let layout = design.layout();
    scope.info(|| {
        Note::Line(format!(
            "design: {} observations, {} terms, {} coefficients, {}",
            design.n_obs(),
            layout.n_terms(),
            layout.n_dofs(),
            if design.is_weighted() {
                "weighted"
            } else {
                "unweighted"
            }
        ))
    });
    for (term, t) in layout.terms().iter().enumerate() {
        scope.info(|| {
            let name = names[term]
                .as_ref()
                .map_or(String::new(), |name| format!(" ({name})"));
            let intercept = if t.intercept() { ", intercept" } else { "" };
            let slopes = match t.n_slopes() {
                0 => String::new(),
                1 => ", 1 slope".to_string(),
                n => format!(", {n} slopes"),
            };
            let eliminated = if term == design.eliminated() {
                ", eliminated"
            } else {
                ""
            };
            let levels = t.n_levels();
            Note::Line(format!(
                "term {term}{name}: {levels} levels{intercept}{slopes}{eliminated}"
            ))
        });
    }
    scope.info(|| {
        Note::Line(format!(
            "{} unidentified directions",
            design.unidentified().count()
        ))
    });
    if scope.hears(Level::Debug) {
        for position in design.unidentified() {
            let address = layout.caller_address(position);
            scope.debug(|| Note::Line(format!("unidentified: {address}")));
        }
    }
}

/// A solve's closing lines: per column or per stop reason, how many columns did not
/// converge, and the summary.
fn report_solved(scope: &Scope<'_, Step>, solutions: &[RhsSolution]) {
    let columns = solutions.len();
    let column = if columns == 1 {
        Level::Debug
    } else {
        Level::Trace
    };
    let mut stops: Vec<(LsmrStopReason, usize)> = Vec::new();
    for (index, s) in solutions.iter().enumerate() {
        let RhsSolution {
            reason,
            iterations,
            residual,
            climbed,
            ..
        } = s;
        scope.event(column, || {
            Note::Line(format!(
                "column {index}: {reason} after {iterations} iterations, normal-eq residual {residual:.2e}, {climbed} rungs climbed"
            ))
        });
        match stops.iter_mut().find(|(r, _)| r == reason) {
            Some((_, count)) => *count += 1,
            None => stops.push((*reason, 1)),
        }
    }
    for (reason, count) in stops.iter().filter(|_| columns > 1) {
        scope.debug(|| Note::Line(format!("{count} columns stopped: {reason}")));
    }
    // One line however many: Python prints a warning where no logging is configured.
    let mut open = solutions.iter().enumerate().filter(|(_, s)| !s.converged);
    if let Some((first, RhsSolution { reason, .. })) = open.next() {
        let count = 1 + open.count();
        scope.warn(|| {
            Note::Line(match columns {
                1 => format!("did not converge: {reason}"),
                _ => format!(
                    "{count} of {columns} columns did not converge, first column {first}: {reason}"
                ),
            })
        });
    }
    scope.info(|| {
        let mut iterations: Vec<usize> = solutions.iter().map(|s| s.iterations).collect();
        iterations.sort_unstable();
        let iterations = match iterations[..] {
            [] => "no iterations".to_string(),
            [only] => format!("{only} iterations"),
            [least, .., most] => {
                format!("iterations {least} / {} / {most}", iterations[columns / 2])
            }
        };
        let converged = solutions.iter().filter(|s| s.converged).count();
        let known = solutions.iter().map(|s| s.residual).filter(|r| !r.is_nan());
        let without = columns - known.clone().count();
        let residual = match known.reduce(f64::max) {
            None => "no normal-eq residual available".to_string(),
            Some(r) => format!("largest normal-eq residual {r:.2e}"),
        };
        let without = match without {
            0 => String::new(),
            n if n == columns => String::new(),
            n => format!(", {n} columns without one"),
        };
        Note::Line(format!(
            "converged {converged} of {columns}, {iterations}, {residual}{without}"
        ))
    });
}

/// One RHS on its way up the ladder.
#[derive(Default)]
struct Column<'y> {
    /// Its position in the call.
    index: usize,
    y: &'y [f64],
    /// What to go on with from the rung below, and its iterations so far.
    stalled: Option<RightHandSide<'static>>,
    iterations: usize,
    climbed: usize,
    /// `None` while it is open.
    solution: Option<RhsSolution>,
}

impl<'a> Solver<'a> {
    /// Every RHS up the ladder from the rung the call starts on, a rung at a time. A batch counts
    /// its columns in `scope`, each done where LSMR ends on it.
    fn solve_all(
        &self,
        ys: &[&[f64]],
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
    ) -> Result<Vec<RhsSolution>, WithinError> {
        let mut rung = self.ladder.current()?;
        let work = (ys.len() > 1).then(|| scope.count(ys.len(), "columns"));
        let column = |(index, &y)| Column {
            index,
            y,
            ..Column::default()
        };
        let mut columns: Vec<_> = ys.iter().enumerate().map(column).collect();
        let mut open: Vec<_> = columns.iter_mut().collect();
        while !open.is_empty() {
            match (&work, &open[..]) {
                (None, _) => self.run(&rung, &mut open, lsmr, scope, None),
                (work, [column]) => {
                    let index = column.index;
                    scope.within(Step::Column { index }, |part| {
                        self.run(&rung, &mut open, lsmr, part, work.as_ref())
                    })
                }
                (work, columns) => {
                    let columns = columns.len();
                    scope.within(Step::Block { columns }, |part| {
                        self.run(&rung, &mut open, lsmr, part, work.as_ref())
                    })
                }
            }?;
            open.retain(|column| column.solution.is_none());
            if let Some(stalled) = open.iter().map(|column| column.iterations).max() {
                let below = rung.kind();
                rung = self.ladder.above(&self.design, &rung, stalled, scope)?;
                // A rung with nothing to act on leaves the columns where they stalled.
                let climbed = usize::from(rung.kind() != below);
                open.iter_mut().for_each(|column| column.climbed += climbed);
            }
        }
        let solution = |column: Column<'_>| column.solution.expect("no column is open");
        let solutions: Vec<_> = columns.into_iter().map(solution).collect();
        report_solved(scope, &solutions);
        Ok(solutions)
    }

    /// `columns` on `rung`, from their iterates on the one below: each ends here or stays open. The
    /// LSMR run is `scope`'s own work: it converges and reports as this scope. `work` counts the
    /// columns it ends.
    fn run(
        &self,
        rung: &Current<'_>,
        columns: &mut [&mut Column<'_>],
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
        work: Option<&Work<'_, Step>>,
    ) -> Result<(), WithinError> {
        let check = &|| scope.check();
        let n = columns.len();
        let run = &Run {
            scope,
            preconditioner: rung.kind(),
            places: columns.iter().map(|c| c.index).collect(),
        };
        let rhs = columns
            .par_iter_mut()
            .map(|column| match column.stalled.take() {
                Some(stalled) => Ok(stalled),
                None => (self.design.reduce(column.y, check)).map(RightHandSide::new),
            });
        let rhs = scope.within(Step::Rhs { columns: n }, |_| {
            rhs.collect::<Result<_, WithinError>>()
        })?;
        let a = SystemMatrix::new(&self.design, check);
        // Inline, so the bar of the scope around it converges; the inner scope only times it.
        let results = scope.within(Step::Iterations { columns: n }, |_| {
            scope.nest_inline(|control| {
                let numbered = Numbered {
                    run,
                    inner: control.listen(),
                };
                let heard = (numbered, Finished(work));
                rung.run(&a, rhs, lsmr, Control::new(control.interrupt(), &heard))
            })
        })?;
        let ran = columns.par_iter_mut().zip(results);
        scope.within(Step::Fit { columns: n }, |_| {
            ran.try_for_each(|(column, mut result)| {
                if result.stop_reason == LsmrStopReason::Escalated {
                    column.iterations = result.iterations;
                    column.stalled = result.resume();
                    return Ok(());
                }
                scope.check()?;
                let (x, measured) = (std::mem::take(&mut result.x), result.true_residual.take());
                let (converged, iterations) = (result.converged(), result.iterations);
                // Usually the recurrence's estimate, at no extra cost; a measured value on the
                // `α₁ = 0` and final refuted-audit exits, NaN without one. See
                // `SolveResult::residual`.
                let (residual, reason) = (result.normal_eq_residual, result.stop_reason);
                // Unconverged, it holds its `b` still, which would add to the peak in `fit`.
                drop(result);
                column.solution = Some(RhsSolution {
                    fit: self.design.fit(column.y, &x, measured, check)?,
                    converged,
                    iterations,
                    residual,
                    reason,
                    climbed: column.climbed,
                });
                Ok(())
            })
        })
    }

    /// Construct a solver.
    ///
    /// `design` accepts raw categories (`ArrayView2<u32>`), a pre-built
    /// [`Design`], or `&Design` to share one design across solvers (its levels
    /// are shared; owned slope columns are copied). `preconditioner` accepts:
    /// - `None` — build the library default preconditioner
    /// - `&PreconditionerConfig` / `Some(&PreconditionerConfig)` — build from a
    ///   [`PreconditionerConfig`] variant
    /// - [`Preconditioner`] or `&Preconditioner` — reuse a previously built one; rebuild one that
    ///   was built while whole levels had zero weight if they have weight now, as the solve can end
    ///   with `converged = false`
    ///
    /// `weights` is `None` for an unweighted solve. Supplied weights are validated
    /// in caller observation order, then retained internally only as `√w` in the
    /// design's internal observation order.
    ///
    /// LSMR tuning ([`LsmrOptions`]) is supplied per call to [`Solver::solve`] /
    /// [`Solver::solve_batch`], not at construction; preconditioner factorization
    /// state is the only expensive thing built here.
    pub fn new(
        design: impl IntoDesign<'a>,
        weights: Option<&[f64]>,
        preconditioner: impl Into<PreconditionerInput>,
    ) -> Result<Self, BuildError> {
        plain(|control| Self::new_with(design, weights, preconditioner, control))
    }

    /// As [`new`](Self::new), under `control`: what may interrupt the setup at its safe points
    /// ([`BuildError::Interrupted`]) and what hears it, a [`Step::Setup`].
    ///
    /// # Errors
    /// As [`new`](Self::new)'s, or [`BuildError::Interrupted`].
    pub fn new_with(
        design: impl IntoDesign<'a>,
        weights: Option<&[f64]>,
        preconditioner: impl Into<PreconditionerInput>,
        control: Control<'_, Step>,
    ) -> Result<Self, BuildError> {
        try_run(control, Step::Setup, |setup| {
            let design =
                setup.within(Step::Design, |scope| design.into_design(&|| scope.check()))?;
            // Orthogonalize the slope columns (if any) and eliminate `e` before the preconditioner
            // reads them.
            let names = std::sync::Arc::clone(&design.names);
            let design = design.reduce_checked(weights, &|| setup.check())?;
            report_design(setup, &design, &names);
            let ladder = match preconditioner.into() {
                PreconditionerInput::Default => {
                    Ladder::new(&design, PreconditionerConfig::default(), setup)?
                }
                PreconditionerInput::Config(c) => Ladder::new(&design, c, setup)?,
                PreconditionerInput::Prebuilt(p) => Ladder::resume(&design, p)?,
            };
            setup.info(|| Note::Line(format!("preconditioner: {}", ladder.describe())));
            Ok(Self { design, ladder })
        })
    }

    /// Non-fatal events from the preconditioner build; a reused pre-built preconditioner
    /// contributes none (its own were reported when built). An Adaptive solver reports its
    /// deferred build's once a solve escalates.
    pub fn warnings(&self) -> &[BuildWarning] {
        self.ladder.warnings()
    }

    /// Whether an [`Adaptive`](crate::PreconditionerConfig::Adaptive) solve has built Schwarz.
    pub fn has_escalated(&self) -> bool {
        self.ladder.has_escalated()
    }

    /// Per-level directions the data cannot identify, shared across all RHS:
    /// identification depends only on the design and weights, never on `y`.
    fn unidentified(&self) -> Vec<CoefficientAddress> {
        self.design
            .unidentified()
            .map(|position| self.design.layout().caller_address(position))
            .collect()
    }

    /// Solve for a single RHS vector with the given LSMR tuning.
    pub fn solve<'o>(
        &self,
        y: &[f64],
        lsmr: impl Into<Option<&'o LsmrOptions>>,
    ) -> Result<SolveResult, WithinError> {
        plain(|control| self.solve_with(y, lsmr, control))
    }

    /// As [`solve`](Self::solve), under `control`, a [`Step::Solve`].
    ///
    /// # Errors
    /// As [`solve`](Self::solve)'s, or an interruption.
    pub fn solve_with<'o>(
        &self,
        y: &[f64],
        lsmr: impl Into<Option<&'o LsmrOptions>>,
        control: Control<'_, Step>,
    ) -> Result<SolveResult, WithinError> {
        let default = LsmrOptions::default();
        let lsmr = lsmr.into().unwrap_or(&default);
        try_run(control, solve_step(1, lsmr), |solve| {
            let solutions = self.solve_all(&[y], lsmr, solve)?;
            let solution = solutions
                .into_iter()
                .next()
                .expect("one RHS yields one solution");

            Ok(SolveResult {
                x: solution.fit.x,
                unidentified: self.unidentified(),
                // Read after solving so a deferred Adaptive build's warnings are included.
                warnings: self.warnings().to_vec(),
                layout: self.design.layout().clone(),
                demeaned: solution.fit.demeaned,
                converged: solution.converged,
                iterations: solution.iterations,
                residual: solution.residual,
            })
        })
    }

    /// Solve for multiple RHS vectors, each to the tolerance [`Solver::solve`] meets.
    ///
    /// Columns solved together share Krylov spaces, which takes hard problems fewer iterations. So a
    /// column's result depends on the others, within the tolerance, but not on the thread count. A
    /// shared iteration counts against `maxiter` of each column in it.
    pub fn solve_batch<'o>(
        &self,
        ys: &[&[f64]],
        lsmr: impl Into<Option<&'o LsmrOptions>>,
    ) -> Result<BatchSolveResult, WithinError> {
        plain(|control| self.solve_batch_with(ys, lsmr, control))
    }

    /// As [`solve_batch`](Self::solve_batch), under `control`, a [`Step::Solve`].
    ///
    /// # Errors
    /// As [`solve_batch`](Self::solve_batch)'s, or an interruption.
    pub fn solve_batch_with<'o>(
        &self,
        ys: &[&[f64]],
        lsmr: impl Into<Option<&'o LsmrOptions>>,
        control: Control<'_, Step>,
    ) -> Result<BatchSolveResult, WithinError> {
        let default = LsmrOptions::default();
        let lsmr = lsmr.into().unwrap_or(&default);
        let n_rhs = ys.len();

        try_run(control, solve_step(n_rhs, lsmr), |solve| {
            let solutions = self.solve_all(ys, lsmr, solve)?;

            let mut x = Vec::with_capacity(self.design.layout().n_dofs() * n_rhs);
            let mut demeaned = Vec::with_capacity(self.design.n_obs() * n_rhs);
            let mut converged = Vec::with_capacity(n_rhs);
            let mut iterations = Vec::with_capacity(n_rhs);
            let mut residual = Vec::with_capacity(n_rhs);

            for solution in solutions {
                x.extend_from_slice(&solution.fit.x);
                demeaned.extend_from_slice(&solution.fit.demeaned);
                converged.push(solution.converged);
                iterations.push(solution.iterations);
                residual.push(solution.residual);
            }

            Ok(BatchSolveResult {
                x,
                unidentified: self.unidentified(),
                // Read after solving so a deferred Adaptive build's warnings are included.
                warnings: self.warnings().to_vec(),
                layout: self.design.layout().clone(),
                demeaned,
                converged,
                iterations,
                residual,
                n_dofs: self.design.layout().n_dofs(),
                n_obs: self.design.n_obs(),
            })
        })
    }

    /// Access the preconditioner (for serialization or reuse across solvers).
    /// Under Adaptive: the Schwarz map once built, otherwise the diagonal, which escalates when reused.
    pub fn preconditioner(&self) -> Option<&Preconditioner> {
        self.ladder.preconditioner()
    }

    /// Number of DOFs (coefficients).
    pub fn n_dofs(&self) -> usize {
        self.design.layout().n_dofs()
    }

    /// Number of observations.
    pub fn n_obs(&self) -> usize {
        self.design.n_obs()
    }
}

/// Solve fixed-effects least squares for a design input.
///
/// `design` is anything implementing [`IntoDesign`]: an observation-major
/// `(n_obs, n_factors)` categories array (arbitrary `u32` labels per factor,
/// compacted internally), a list of [`Effect`] terms, or an owned or borrowed
/// [`Design`].
/// `y` is the response vector (length = n_obs).
///
/// Zero-copy for F-order category arrays with labels `0..n_levels` whose dominant
/// factor is already sorted. Label compaction copies a factor's column at ingest;
/// the locality sort copies every column once more.
///
/// `preconditioner` accepts the same input shapes as [`Solver::new`]:
/// `None`, a [`crate::PreconditionerConfig`] by reference or value, an owned
/// [`crate::Preconditioner`], or a `&Preconditioner` for amortized reuse.
///
/// This is a convenience wrapper around [`Solver::new`] + [`Solver::solve`].
pub fn solve<'a, 'o>(
    design: impl IntoDesign<'a>,
    y: &[f64],
    weights: Option<&[f64]>,
    lsmr: impl Into<Option<&'o LsmrOptions>>,
    preconditioner: impl Into<PreconditionerInput>,
) -> Result<SolveResult, WithinError> {
    plain(|control| solve_with(design, y, weights, lsmr, preconditioner, control))
}

/// As [`solve`], under `control`: a [`Step::Call`] holding the setup and the solve.
///
/// # Errors
/// As [`solve`]'s, or an interruption.
pub fn solve_with<'a, 'o>(
    design: impl IntoDesign<'a>,
    y: &[f64],
    weights: Option<&[f64]>,
    lsmr: impl Into<Option<&'o LsmrOptions>>,
    preconditioner: impl Into<PreconditionerInput>,
    control: Control<'_, Step>,
) -> Result<SolveResult, WithinError> {
    try_run(control, Step::Call, |call| {
        let solver =
            call.nest(|control| Solver::new_with(design, weights, preconditioner, control))?;
        call.nest(|control| solver.solve_with(y, lsmr, control))
    })
}

/// Runs a plain entry point's `call`: its log goes to `tracing` under the target `within` where the
/// `tracing` feature is on and a subscriber keeps anything of it, else nothing hears it.
fn plain<R>(call: impl FnOnce(Control<'_, Step>) -> R) -> R {
    #[cfg(feature = "tracing")]
    return call(Control::listening(&crate::report::Quiet(
        inflight::log::Spans::new("within"),
    )));
    #[cfg(not(feature = "tracing"))]
    call(Control::default())
}

/// A solve's scope, for `columns` under `lsmr`.
fn solve_step(columns: usize, lsmr: &LsmrOptions) -> Step {
    Step::Solve {
        columns,
        tol: lsmr.tol,
        maxiter: lsmr.maxiter,
    }
}

/// Solve fixed-effects least squares for multiple response vectors.
///
/// Same as [`solve`] with one preconditioner for all; see [`Solver::solve_batch`].
pub fn solve_batch<'a, 'o>(
    design: impl IntoDesign<'a>,
    ys: &[&[f64]],
    weights: Option<&[f64]>,
    lsmr: impl Into<Option<&'o LsmrOptions>>,
    preconditioner: impl Into<PreconditionerInput>,
) -> Result<BatchSolveResult, WithinError> {
    plain(|control| solve_batch_with(design, ys, weights, lsmr, preconditioner, control))
}

/// As [`solve_batch`], under `control`: a [`Step::Call`] holding the setup and the solve.
///
/// # Errors
/// As [`solve_batch`]'s, or an interruption.
pub fn solve_batch_with<'a, 'o>(
    design: impl IntoDesign<'a>,
    ys: &[&[f64]],
    weights: Option<&[f64]>,
    lsmr: impl Into<Option<&'o LsmrOptions>>,
    preconditioner: impl Into<PreconditionerInput>,
    control: Control<'_, Step>,
) -> Result<BatchSolveResult, WithinError> {
    try_run(control, Step::Call, |call| {
        let solver =
            call.nest(|control| Solver::new_with(design, weights, preconditioner, control))?;
        call.nest(|control| solver.solve_batch_with(ys, lsmr, control))
    })
}
