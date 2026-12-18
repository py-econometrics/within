//! The solve API: the persistent [`Solver`] (caches the preconditioner across
//! multiple solves on the same design) and the one-shot [`solve`] / [`solve_batch`]
//! convenience wrappers built on top of it.

use std::time::Instant;

use inflight::{try_run, Control, Level, Outcome, Scope};
use ndarray::ArrayView2;
use schwarz_precond::{LsmrResult, LsmrStopReason};

use crate::config::{LsmrOptions, PreconditionerConfig};
use crate::design::{CoefficientAddress, CoefficientLayout};
use crate::design::{Design, Effect};
use crate::precond::Preconditioner;
use crate::system::{Fit, ReducedDesign, SystemMatrix};
use crate::{BuildError, BuildWarning, Note, Step, WithinError};

#[cfg(test)]
mod tests;

use crate::precond::{Current, Ladder};

/// Fallible conversion into a [`Design`] for [`Solver::new`]: a categories
/// matrix (`ArrayView2<u32>`), a list of [`Effect`] terms, a pass-through
/// [`Design`], or a `&Design` whose storage the solver then shares.
pub trait IntoDesign<'a> {
    /// Build the [`Design`], validating inputs along the way.
    fn into_design(self) -> Result<Design<'a>, BuildError>;
}

impl<'a> IntoDesign<'a> for ArrayView2<'a, u32> {
    fn into_design(self) -> Result<Design<'a>, BuildError> {
        Design::from_categories(self)
    }
}

impl<'a> IntoDesign<'a> for Design<'a> {
    fn into_design(self) -> Result<Design<'a>, BuildError> {
        Ok(self)
    }
}

impl<'a> IntoDesign<'a> for &Design<'a> {
    fn into_design(self) -> Result<Design<'a>, BuildError> {
        Ok(self.clone())
    }
}

impl<'a> IntoDesign<'a> for Vec<Effect<'a>> {
    fn into_design(self) -> Result<Design<'a>, BuildError> {
        Design::new(self)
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
    /// Wall-clock time for the entire solve (setup + LSMR), in seconds.
    pub time_total: f64,
    /// Setup seconds in this call: RHS gather, deferred Adaptive build, `Solver::new` via [`solve`].
    pub time_setup: f64,
    /// Wall-clock time for the LSMR solve phase, in seconds.
    pub time_solve: f64,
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
    /// Per-RHS solve times in seconds.
    pub time_solve: Vec<f64>,
    /// Setup seconds in this call: deferred Adaptive build, `Solver::new` via [`solve_batch`]; else 0.
    pub time_setup: f64,
    /// Total wall-clock time for the entire batch (setup + all solves), in seconds.
    pub time_total: f64,
    /// Number of coefficients per RHS (rows of the underlying design).
    pub n_dofs: usize,
    /// Number of observations (columns of the underlying design).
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

/// Seconds one RHS spent being prepared, building rungs it was first to stall on, and in LSMR.
#[derive(Clone, Copy, Default)]
struct Seconds {
    /// Validation, gather and weighting recur per solve, so they count as setup.
    prepare: f64,
    build: f64,
    lsmr: f64,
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
    seconds: Seconds,
    reason: LsmrStopReason,
    climbed: usize,
}

/// A call's result, its interruption carried as its error's.
fn ended<R, E: From<inflight::Interruption>>(run: Result<Outcome<R>, E>) -> Result<R, E> {
    match run? {
        Outcome::Completed(result) => Ok(result),
        Outcome::Interrupted { reason, .. } => Err(E::from(reason)),
    }
}

/// The design's opening lines: its shape, each term, and its unidentified directions.
fn report_design(
    scope: &Scope<'_, Step>,
    design: &ReducedDesign<'_>,
    names: &[Option<std::sync::Arc<str>>],
) {
    let layout = design.layout();
    scope.event(Level::Info, || Note::Design {
        observations: design.n_obs(),
        terms: layout.n_terms(),
        coefficients: layout.n_dofs(),
        weighted: design.is_weighted(),
    });
    for (term, t) in layout.terms().iter().enumerate() {
        scope.event(Level::Info, || Note::Term {
            term,
            name: names.get(term).cloned().flatten(),
            levels: t.n_levels(),
            intercept: t.intercept(),
            slopes: t.n_slopes(),
            eliminated: term == design.eliminated(),
        });
    }
    // One walk over the levels: listed at debug, else counted.
    match scope.hears(Level::Debug) {
        true => {
            let mut directions = Vec::new();
            design.unidentified().for_each(|p| directions.push(p));
            let count = directions.len();
            scope.event(Level::Info, || Note::Unidentified { count });
            for position in directions {
                scope.event(Level::Debug, || {
                    Note::Direction(layout.caller_address(position))
                });
            }
        }
        false => scope.event(Level::Info, || Note::Unidentified {
            count: design.unidentified().count(),
        }),
    }
}

/// A solve's closing lines: per column or per stop reason, the columns that did not converge,
/// and the summary.
fn report_solved(scope: &Scope<'_, Step>, solutions: &[RhsSolution]) {
    let column = match solutions.len() {
        1 => Level::Debug,
        _ => Level::Trace,
    };
    for (index, s) in solutions.iter().enumerate() {
        scope.event(column, || Note::Column {
            index,
            reason: s.reason,
            iterations: s.iterations,
            residual: s.residual,
            climbed: s.climbed,
        });
    }
    if solutions.len() > 1 && scope.hears(Level::Debug) {
        let mut reasons: Vec<(LsmrStopReason, usize)> = Vec::new();
        for s in solutions {
            match reasons.iter_mut().find(|(r, _)| *r == s.reason) {
                Some((_, count)) => *count += 1,
                None => reasons.push((s.reason, 1)),
            }
        }
        for (reason, count) in reasons {
            scope.event(Level::Debug, || Note::Stops { reason, count });
        }
    }
    if scope.hears(Level::Warn) {
        for (index, s) in solutions.iter().enumerate().filter(|(_, s)| !s.converged) {
            let reason = s.reason;
            scope.event(Level::Warn, || Note::NotConverged { index, reason });
        }
    }
    scope.event(Level::Info, || {
        let mut iterations: Vec<usize> = solutions.iter().map(|s| s.iterations).collect();
        iterations.sort_unstable();
        let pick = |at: usize| iterations.get(at).copied().unwrap_or(0);
        Note::Solved {
            converged: solutions.iter().filter(|s| s.converged).count(),
            columns: solutions.len(),
            iterations: [
                pick(0),
                pick(iterations.len() / 2),
                pick(iterations.len().saturating_sub(1)),
            ],
            residual: solutions
                .iter()
                .map(|s| s.residual)
                .filter(|r| !r.is_nan())
                .reduce(f64::max)
                .unwrap_or(f64::NAN),
            unavailable: solutions.iter().filter(|s| s.residual.is_nan()).count(),
        }
    });
}

impl<'a> Solver<'a> {
    /// One RHS up the ladder from `rung`: each stall resumes it from its iterate on the rung above.
    fn climb<'s>(
        &'s self,
        mut rung: Current<'s>,
        y: &[f64],
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
    ) -> Result<RhsSolution, WithinError> {
        let started = Instant::now();
        let rhs = self.design.response(y)?;
        scope.check()?;
        let mut seconds = Seconds {
            prepare: started.elapsed().as_secs_f64(),
            ..Seconds::default()
        };
        // The whole ladder shares the caller's budget; each rung resumes from the last one's x.
        let mut x: Option<Vec<f64>> = None;
        let mut spent = 0;
        let mut climbed = 0;
        let a = SystemMatrix::new(&self.design);
        loop {
            let started = Instant::now();
            let result = scope
                .nest(|control| rung.run(&a, rhs.rhs(), lsmr, spent, x.as_deref(), control))?;
            seconds.lsmr += started.elapsed().as_secs_f64();
            spent += result.iterations;
            if result.stop_reason == LsmrStopReason::Escalated {
                let escalation = Step::Escalation { iteration: spent };
                let (above, built) = scope.within(escalation, |escalation| {
                    self.ladder.above(&self.design, &rung, escalation)
                })?;
                seconds.build += built.as_secs_f64();
                rung = above;
                climbed += 1;
                x = Some(result.x);
                continue;
            }
            let converged = result.converged();
            let LsmrResult {
                x,
                true_residual,
                normal_eq_residual,
                stop_reason,
                ..
            } = result;
            scope.check()?;
            return Ok(RhsSolution {
                fit: rhs.fit_checked(x, true_residual, &|| scope.check())?,
                reason: stop_reason,
                climbed,
                converged,
                iterations: spent,
                // Usually the recurrence's estimate, at no extra cost; a measured value on the
                // `α₁ = 0` and final refuted-audit exits, NaN without one. See
                // `SolveResult::residual`.
                residual: normal_eq_residual,
                seconds,
            });
        }
    }

    /// Every RHS climbs on its own from the rung the call starts on; each rung is built once.
    ///
    /// A single column climbs on the calling thread; a batch's columns each in a scope of their
    /// own, the call's error the first failing column's, in column order.
    fn solve_all(
        &self,
        ys: &[&[f64]],
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
    ) -> Result<Vec<RhsSolution>, WithinError> {
        // Read once: a column must not start on a rung a sibling built during this call.
        let start = self.ladder.current()?;
        let solutions = match ys {
            [y] => vec![self.climb(start, y, lsmr, scope)?],
            _ => {
                let total = Some(ys.len() as u64);
                scope.progress(0, total);
                let mut slots: Vec<Option<RhsSolution>> = ys.iter().map(|_| None).collect();
                schwarz_precond::Threads::All.try_for_each_item(
                    &mut slots[..],
                    |index, slot: &mut Option<RhsSolution>| {
                        let column = Step::Column { index };
                        let solved = scope
                            .within(column, |column| self.climb(start, ys[index], lsmr, column))?;
                        *slot = Some(solved);
                        scope.advance(1, total);
                        Ok::<(), WithinError>(())
                    },
                )?;
                slots
                    .into_iter()
                    .map(|s| s.expect("every column solved"))
                    .collect()
            }
        };
        report_solved(scope, &solutions);
        Ok(solutions)
    }

    /// Construct a solver.
    ///
    /// `design` accepts raw categories (`ArrayView2<u32>`), a pre-built
    /// [`Design`], or `&Design` to share one design across solvers (an O(1)
    /// clone of its storage). `preconditioner` accepts:
    /// - `None` — build the library default preconditioner
    /// - `&PreconditionerConfig` / `Some(&PreconditionerConfig)` — build from a
    ///   [`PreconditionerConfig`] variant
    /// - [`Preconditioner`] or `&Preconditioner` — reuse a previously built one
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
        let (design, preconditioner) = (design.into_design()?, preconditioner.into());
        ended(try_run(control, Step::Setup, |setup| {
            Self::set_up(design, weights, preconditioner, setup)
        }))
    }

    fn set_up(
        design: Design<'a>,
        weights: Option<&[f64]>,
        preconditioner: PreconditionerInput,
        setup: &Scope<'_, Step>,
    ) -> Result<Self, BuildError> {
        // Orthogonalize the slope columns (if any) and eliminate `e` before the preconditioner
        // reads them.
        let names = std::sync::Arc::clone(&design.names);
        let design = design.reduce_checked(weights, &|| setup.check())?;
        report_design(setup, &design, &names);
        let ladder = match preconditioner {
            PreconditionerInput::Default => {
                Ladder::new(&design, PreconditionerConfig::default(), setup)?
            }
            PreconditionerInput::Config(c) => Ladder::new(&design, c, setup)?,
            PreconditionerInput::Prebuilt(p) => Ladder::resume(&design, p)?,
        };
        setup.event(Level::Info, || Note::Ladder(ladder.describe()));
        Ok(Self { design, ladder })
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
        ended(try_run(control, solve_step(1, lsmr), |solve| {
            self.solve_in(y, lsmr, solve)
        }))
    }

    fn solve_in(
        &self,
        y: &[f64],
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
    ) -> Result<SolveResult, WithinError> {
        let t_start = Instant::now();
        let solutions = self.solve_all(&[y], lsmr, scope)?;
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
            time_total: t_start.elapsed().as_secs_f64(),
            // A deferred Schwarz build happens between two runs: it is setup, not solve.
            time_setup: solution.seconds.prepare + solution.seconds.build,
            time_solve: solution.seconds.lsmr,
        })
    }

    /// Solve for multiple RHS vectors in parallel.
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
        ended(try_run(control, solve_step(ys.len(), lsmr), |solve| {
            self.solve_batch_in(ys, lsmr, solve)
        }))
    }

    fn solve_batch_in(
        &self,
        ys: &[&[f64]],
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
    ) -> Result<BatchSolveResult, WithinError> {
        let t_start = Instant::now();
        let n_rhs = ys.len();

        let solutions = self.solve_all(ys, lsmr, scope)?;
        let build_secs = solutions.iter().map(|s| s.seconds.build).sum();

        let mut x = Vec::with_capacity(self.design.layout().n_dofs() * n_rhs);
        let mut demeaned = Vec::with_capacity(self.design.n_obs() * n_rhs);
        let mut converged = Vec::with_capacity(n_rhs);
        let mut iterations = Vec::with_capacity(n_rhs);
        let mut residual = Vec::with_capacity(n_rhs);
        let mut time_solve = Vec::with_capacity(n_rhs);

        for solution in solutions {
            x.extend_from_slice(&solution.fit.x);
            demeaned.extend_from_slice(&solution.fit.demeaned);
            converged.push(solution.converged);
            iterations.push(solution.iterations);
            residual.push(solution.residual);
            time_solve.push(solution.seconds.lsmr);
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
            time_solve,
            // The deferred build is the batch's only setup, so this is zero when it built nothing.
            time_setup: build_secs,
            time_total: t_start.elapsed().as_secs_f64(),
            n_dofs: self.design.layout().n_dofs(),
            n_obs: self.design.n_obs(),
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
    let t_start = Instant::now();
    let default = LsmrOptions::default();
    let lsmr = lsmr.into().unwrap_or(&default);
    let (design, preconditioner) = (design.into_design()?, preconditioner.into());
    ended(try_run(control, Step::Call, |call| {
        let solver = call.within(Step::Setup, |setup| {
            Solver::set_up(design, weights, preconditioner, setup)
        })?;
        let time_setup = t_start.elapsed().as_secs_f64();
        let mut result =
            call.within(solve_step(1, lsmr), |solve| solver.solve_in(y, lsmr, solve))?;
        // Include solver construction (preconditioner build) in setup time
        result.time_setup += time_setup;
        result.time_total = t_start.elapsed().as_secs_f64();
        Ok::<_, WithinError>(result)
    }))
}

/// Runs a plain entry point's `call`: its log goes to `tracing` under the target `within` where the
/// `tracing` feature is on and a subscriber keeps anything of it, else nothing hears it.
fn plain<R>(call: impl FnOnce(Control<'_, Step>) -> R) -> R {
    #[cfg(feature = "tracing")]
    {
        let spans = inflight::log::Spans::new("within");
        if spans.enabled() {
            return call(Control::listening(&spans));
        }
    }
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
/// Same as [`solve`] but solves all RHS vectors in parallel (via rayon),
/// reusing the preconditioner across all solves.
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
    let t_start = Instant::now();
    let default = LsmrOptions::default();
    let lsmr = lsmr.into().unwrap_or(&default);
    let (design, preconditioner) = (design.into_design()?, preconditioner.into());
    ended(try_run(control, Step::Call, |call| {
        let solver = call.within(Step::Setup, |setup| {
            Solver::set_up(design, weights, preconditioner, setup)
        })?;
        let time_setup = t_start.elapsed().as_secs_f64();
        let mut result = call.within(solve_step(ys.len(), lsmr), |solve| {
            solver.solve_batch_in(ys, lsmr, solve)
        })?;
        result.time_setup += time_setup;
        result.time_total = t_start.elapsed().as_secs_f64();
        Ok::<_, WithinError>(result)
    }))
}
