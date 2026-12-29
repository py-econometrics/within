//! The solve API: the persistent [`Solver`] (caches the preconditioner across
//! multiple solves on the same design) and the one-shot [`solve`] built on top of it.

use std::time::{Duration, Instant};

use inflight::{try_run, Control, Level, Scope};
use ndarray::ArrayView2;
use rayon::prelude::*;
use schwarz_precond::{LsmrStopReason, RightHandSide};

use crate::config::{LsmrOptions, PreconditionerConfig};
use crate::design::{CoefficientAddress, CoefficientLayout};
use crate::design::{Design, Effect};
use crate::precond::Preconditioner;
use crate::system::{Fit, ReducedDesign, SystemMatrix};
use crate::{BuildError, BuildWarning, Step, StepEvent, WithinError};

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

/// What a solve returns: one [`Solution`] for each response, and what they share.
#[derive(Debug, Clone)]
#[must_use]
pub struct SolveResult {
    /// One for each response, in their order.
    pub solutions: Vec<Solution>,
    /// Per-level directions the data cannot identify: they depend only on the design and weights.
    pub unidentified: Vec<CoefficientAddress>,
    /// Non-fatal build warnings (see [`Solver::warnings`]).
    pub warnings: Vec<BuildWarning>,
    /// Address ↔ flat-`x`-index translation for this design's coefficients.
    pub layout: CoefficientLayout,
    /// Wall-clock time for the entire solve (setup + LSMR), in seconds.
    pub time_total: f64,
    /// Setup seconds in this call: deferred Adaptive build, `Solver::new` via [`solve`]; else 0.
    pub time_setup: f64,
}

/// The solution for one response.
#[derive(Debug, Clone)]
pub struct Solution {
    /// Fixed-effect coefficients (length = total DOFs across all factors).
    ///
    /// Term-major by compact level position `p`: coefficient column `c` sits at
    /// `term_offset + c * n_levels + p`, with columns ordered
    /// `[intercept?, slopes…]`. Use [`SolveResult::layout`] to translate caller
    /// labels to these slots. Slots for unidentified directions hold the
    /// minimal-norm value `0`, never NaN; see [`SolveResult::unidentified`].
    ///
    /// Determined only up to shifts between terms that change no fitted value: which `x` is
    /// returned can depend on the preconditioner and change between versions.
    pub x: Vec<f64>,
    /// Demeaned response: `y - D x` (length = n_obs), in caller order.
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
    /// Wall-clock seconds in LSMR; responses solved together share them.
    pub time_solve: f64,
}

/// Persistent solver that owns its preconditioner for reuse across multiple solves.
///
/// Build once with [`Solver::new`], then call [`Solver::solve`] repeatedly with different
/// responses. The expensive preconditioner factorization happens at construction time, except
/// under [`PreconditionerConfig::Adaptive`], which defers it to the first stalled solve; LSMR
/// tuning ([`LsmrOptions`]) is supplied per call.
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

/// One response on its way up the ladder.
#[derive(Default)]
struct Column<'y> {
    y: &'y [f64],
    /// What to go on with from the rung below.
    stalled: Option<RightHandSide<'static>>,
    /// Seconds in LSMR so far.
    time_solve: f64,
    /// `None` while it is open.
    solution: Option<Solution>,
}

impl<'a> Solver<'a> {
    /// Every RHS up the ladder from the rung the call starts on, a rung at a time; and what building
    /// rungs took.
    fn solve_all(
        &self,
        ys: &[&[f64]],
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
    ) -> Result<(Vec<Solution>, Duration), WithinError> {
        let mut rung = self.ladder.current()?;
        let mut build = Duration::ZERO;
        let column = |&y| Column {
            y,
            ..Column::default()
        };
        let mut columns: Vec<_> = ys.iter().map(column).collect();
        let mut open: Vec<_> = columns.iter_mut().collect();
        while !open.is_empty() {
            self.run(&rung, &mut open, lsmr, scope)?;
            open.retain(|column| column.solution.is_none());
            if !open.is_empty() {
                let (above, built) = self.ladder.above(&self.design, &rung, scope)?;
                build += built;
                rung = above;
            }
        }
        let solution = |column: Column<'_>| column.solution.expect("no column is open");
        let solutions: Vec<_> = columns.into_iter().map(solution).collect();
        let converged = solutions.iter().filter(|s| s.converged).count();
        let responses = ys.len();
        let all = converged == responses;
        let level = if all { Level::Info } else { Level::Warn };
        scope.event(level, || StepEvent::Solved {
            converged,
            responses,
        });
        Ok((solutions, build))
    }

    /// `columns` on `rung`, from their iterates on the one below: each ends here or stays open.
    fn run(
        &self,
        rung: &Current<'_>,
        columns: &mut [&mut Column<'_>],
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
    ) -> Result<(), WithinError> {
        let rhs = columns
            .par_iter_mut()
            .map(|column| match column.stalled.take() {
                Some(stalled) => Ok(stalled),
                None => self.design.reduce(column.y).map(RightHandSide::new),
            });
        let rhs = rhs.collect::<Result<_, WithinError>>()?;
        let started = Instant::now();
        let results = rung.run(&SystemMatrix::new(&self.design), rhs, lsmr, scope)?;
        let solved = started.elapsed().as_secs_f64();
        let ran = columns.par_iter_mut().zip(results);
        ran.try_for_each(|(column, mut result)| {
            column.time_solve += solved;
            if result.stop_reason == LsmrStopReason::Escalated {
                column.stalled = result.resume();
                return Ok(());
            }
            let (x, measured) = (std::mem::take(&mut result.x), result.true_residual.take());
            let (converged, iterations) = (result.converged(), result.iterations);
            // Usually the recurrence's estimate, at no extra cost; a measured value on the `α₁ = 0` and
            // final refuted-audit exits, NaN without one. See `Solution::residual`.
            let residual = result.normal_eq_residual;
            // Unconverged, it holds its `b` still, which would add to the peak in `fit`.
            drop(result);
            let Fit { x, demeaned } = self.design.fit(column.y, &x, measured)?;
            column.solution = Some(Solution {
                x,
                demeaned,
                converged,
                iterations,
                residual,
                time_solve: column.time_solve,
            });
            Ok(())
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
    /// LSMR tuning ([`LsmrOptions`]) is supplied per call to [`Solver::solve`].
    ///
    /// `control` can stop the call and hears its [`Step`]s; `Control::default()` does neither. The
    /// error of a stopped call gives its reason through [`Interrupting`](crate::Interrupting).
    ///
    /// ```
    /// use std::time::Duration;
    /// use within::{Control, Deadline, Solver, Timings};
    ///
    /// let categories = ndarray::Array2::<u32>::zeros((100, 2));
    /// let (deadline, timings) = (Deadline::after(Duration::from_secs(60)), Timings::new());
    /// let control = Control::new(&deadline, &timings);
    /// let solver = Solver::new(categories.view(), None, None, control)?;
    /// let result = solver.solve([[0.0; 100]], None, control)?;
    /// assert!(timings.totals()["lsmr"] <= timings.totals()["solve"]);
    /// # Ok::<(), within::WithinError>(())
    /// ```
    pub fn new(
        design: impl IntoDesign<'a>,
        weights: Option<&[f64]>,
        preconditioner: impl Into<PreconditionerInput>,
        control: Control<'_, Step>,
    ) -> Result<Self, BuildError> {
        try_run(control, Step::Setup, |scope| {
            let design = design.into_design()?;
            scope.check()?;
            // Orthogonalize the slope columns (if any) and eliminate `e` before the preconditioner
            // reads them.
            let design = design.reduce(weights)?;
            scope.check()?;
            let ladder = match preconditioner.into() {
                PreconditionerInput::Default => Ladder::new(&design, Default::default(), scope)?,
                PreconditionerInput::Config(c) => Ladder::new(&design, c, scope)?,
                PreconditionerInput::Prebuilt(p) => Ladder::resume(&design, p)?,
            };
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

    /// Solve for one response, `[&y]`, or for several, each to the tolerance it meets alone.
    ///
    /// Responses solved together share Krylov spaces, which takes hard problems fewer iterations. So
    /// a solution depends on the other responses, within the tolerance, but not on the thread count.
    /// A shared iteration counts against `maxiter` of each response in it.
    ///
    /// `control` is as in [`Solver::new`]. While another solve on this solver builds the
    /// preconditioner both need, a stop waits for that build.
    pub fn solve<'o>(
        &self,
        ys: impl IntoIterator<Item = impl AsRef<[f64]>>,
        lsmr: impl Into<Option<&'o LsmrOptions>>,
        control: Control<'_, Step>,
    ) -> Result<SolveResult, WithinError> {
        let t_start = Instant::now();
        let default = LsmrOptions::default();
        let lsmr = lsmr.into().unwrap_or(&default);
        try_run(control, Step::Solve, |scope| {
            let ys: Vec<_> = ys.into_iter().collect();
            let ys: Vec<_> = ys.iter().map(AsRef::as_ref).collect();
            let (solutions, build) = self.solve_all(&ys, lsmr, scope)?;
            let unidentified = self.design.unidentified();
            let address = |position| self.design.layout().caller_address(position);
            Ok(SolveResult {
                solutions,
                unidentified: unidentified.map(address).collect(),
                // Read after solving so a deferred Adaptive build's warnings are included.
                warnings: self.warnings().to_vec(),
                layout: self.design.layout().clone(),
                time_total: t_start.elapsed().as_secs_f64(),
                time_setup: build.as_secs_f64(),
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
/// `ys` is one response, `[&y]`, or several (each of length n_obs); see [`Solver::solve`].
///
/// Zero-copy for F-order category arrays with labels `0..n_levels` whose dominant
/// factor is already sorted. Label compaction copies a factor's column at ingest;
/// the locality sort copies every column once more.
///
/// `preconditioner` accepts the same input shapes as [`Solver::new`]:
/// `None`, a [`crate::PreconditionerConfig`] by reference or value, an owned
/// [`crate::Preconditioner`], or a `&Preconditioner` for amortized reuse.
///
/// This is a convenience wrapper around [`Solver::new`] + [`Solver::solve`], both under `control`.
pub fn solve<'a, 'o>(
    design: impl IntoDesign<'a>,
    ys: impl IntoIterator<Item = impl AsRef<[f64]>>,
    weights: Option<&[f64]>,
    lsmr: impl Into<Option<&'o LsmrOptions>>,
    preconditioner: impl Into<PreconditionerInput>,
    control: Control<'_, Step>,
) -> Result<SolveResult, WithinError> {
    let t_start = Instant::now();
    let solver = Solver::new(design, weights, preconditioner, control)?;
    let time_setup = t_start.elapsed().as_secs_f64();
    let mut result = solver.solve(ys, lsmr, control)?;
    // Include solver construction (preconditioner build) in setup time
    result.time_setup += time_setup;
    result.time_total = t_start.elapsed().as_secs_f64();
    Ok(result)
}
