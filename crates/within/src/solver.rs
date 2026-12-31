//! The solve API: the persistent [`Solver`] (caches the preconditioner across
//! multiple solves on the same design) and the one-shot [`solve`] built on top of it.

use std::borrow::Cow;

use inflight::{try_run, Control, Level, Scope};
use ndarray::ArrayView2;
use rayon::prelude::*;
use schwarz_precond::{LsmrStopReason, RightHandSide, SolveError};

use crate::config::{LsmrOptions, PreconditionerConfig};
use crate::design::{CoefficientAddress, CoefficientLayout};
use crate::design::{Design, Effect};
use crate::precond::Preconditioner;
use crate::system::{norm, Departure, Fit, ReducedDesign, SystemMatrix};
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

/// What a solve takes for each response: `y`, and where to start on it. `&y` converts into one that
/// starts at zero.
///
/// ```
/// use within::{Control, ResponseInput, Solver};
///
/// let categories = ndarray::array![[0u32, 0], [1, 0], [0, 1], [2, 1], [2, 2], [1, 2]];
/// let y = [1.0, 2.0, 3.0, 5.0, 4.0, 1.0];
/// let first = Solver::new(categories.view(), None, None, Control::default())?;
/// let cold = first.solve([&y], None, Control::default())?;
///
/// // The next step of a reweighted fit starts where the last one ended.
/// let weights = [1.0, 1.1, 0.9, 1.0, 1.2, 1.0];
/// let next = Solver::new(categories.view(), Some(&weights), None, Control::default())?;
/// let warm = ResponseInput::new(&y).with_start(&cold.solutions[0].x);
/// let other = ResponseInput::new(&[0.0, 1.0, 0.0, 2.0, 1.0, 1.0]);
/// let result = next.solve([warm, other], None, Control::default())?;
/// assert!(result.solutions.iter().all(|s| s.converged));
/// # Ok::<(), within::WithinError>(())
/// ```
#[derive(Clone, Debug)]
pub struct ResponseInput<'a> {
    y: Cow<'a, [f64]>,
    start: Option<Cow<'a, [f64]>>,
}

impl<'a> ResponseInput<'a> {
    /// `y`, one value per observation, started at zero.
    #[must_use]
    pub fn new(y: impl Into<Cow<'a, [f64]>>) -> Self {
        Self {
            y: y.into(),
            start: None,
        }
    }

    /// Starts at the coefficients `x` instead, laid out as [`Solution::x`]: those of any solver on
    /// the same design, whatever its weights and preconditioner.
    ///
    /// The tolerance stays relative to `y`. It bounds the backward error, not the distance to the exact
    /// fit: on an ill-conditioned design a solve that starts nearby and stops early can end further from
    /// it than one from zero, so tighten [`tol`](LsmrOptions::tol) where that matters.
    ///
    /// The solution is checked: if it fits `y` worse than zero does, or its coefficients do not give its
    /// `demeaned` within the tolerance, as after a start with huge values that cancel, the response is
    /// solved again from zero, whose iterations are then the ones returned.
    ///
    /// Ignored, but finite like the rest: the values of the largest term, which follow from the others.
    /// The fit of a row of weight 0, which no data determine, can depend on the start.
    ///
    /// The solve refuses an `x` without one value for each of [`Solver::n_dofs`] as
    /// [`WithinError::StartLengthMismatch`], and one not finite as [`WithinError::InvalidStart`].
    #[must_use]
    pub fn with_start(self, x: impl Into<Cow<'a, [f64]>>) -> Self {
        Self {
            start: Some(x.into()),
            ..self
        }
    }
}

impl<'a, T: AsRef<[f64]> + ?Sized> From<&'a T> for ResponseInput<'a> {
    fn from(y: &'a T) -> Self {
        Self::new(y.as_ref())
    }
}

/// Borrows both, so that a collection of inputs can be solved for again.
impl<'a> From<&'a ResponseInput<'_>> for ResponseInput<'a> {
    fn from(input: &'a ResponseInput<'_>) -> Self {
        Self {
            y: Cow::Borrowed(&input.y),
            start: input.start.as_deref().map(Cow::Borrowed),
        }
    }
}

impl<'a> From<Cow<'a, [f64]>> for ResponseInput<'a> {
    fn from(y: Cow<'a, [f64]>) -> Self {
        Self::new(y)
    }
}

impl From<Vec<f64>> for ResponseInput<'_> {
    fn from(y: Vec<f64>) -> Self {
        Self::new(y)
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
    /// returned can depend on the preconditioner and the start, and change between versions.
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

/// Whether a fit from a start is one LSMR could certify from zero. It sees neither a residual larger than
/// `b` where the gradient is small, nor what rounding leaves in `e`'s span, nor what the coefficients lose
/// in the caller's units: `y − D x` must be `demeaned` within what `tol` is relative to, `‖b‖` for a
/// residual that meets it and else the residual.
fn holds(fit: &Fit, norm: f64, tol: f64) -> bool {
    let Some(Departure { off, residual }) = fit.departure else {
        return true;
    };
    let scale = if residual <= tol * norm {
        norm
    } else {
        residual
    };
    off <= tol * scale && residual <= (1.0 + tol) * norm
}

/// One response on its way up the ladder.
struct Column<'y> {
    y: &'y [f64],
    /// Dropped where it cannot help, the solve from it fails, or its solution does not hold.
    start: Option<&'y [f64]>,
    /// `‖b‖`, set where it has a start.
    norm: f64,
    /// What to go on with from the rung below.
    stalled: Option<RightHandSide<'static>>,
    /// `None` while it is open.
    solution: Option<Solution>,
}

impl<'a> Solver<'a> {
    /// Every RHS up the ladder from the rung the call starts on, a rung at a time.
    fn solve_all(
        &self,
        inputs: &[ResponseInput<'_>],
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
    ) -> Result<Vec<Solution>, WithinError> {
        let first = self.ladder.current()?;
        let columns = inputs.iter().map(|input| Column {
            y: &input.y,
            start: input.start.as_deref(),
            norm: 0.0,
            stalled: None,
            solution: None,
        });
        let mut columns: Vec<_> = columns.collect();
        self.climb(&first, columns.iter_mut().collect(), lsmr, scope)?;
        // One whose start was dropped takes the way it would have taken without, from the first rung.
        let open = columns.iter_mut().filter(|c| c.solution.is_none());
        self.climb(&first, open.collect(), lsmr, scope)?;
        let solution = |column: Column<'_>| column.solution.expect("no column is open");
        let solutions: Vec<_> = columns.into_iter().map(solution).collect();
        let converged = solutions.iter().filter(|s| s.converged).count();
        let responses = inputs.len();
        let all = converged == responses;
        let level = if all { Level::Info } else { Level::Warn };
        scope.event(level, || StepEvent::Solved {
            converged,
            responses,
        });
        Ok(solutions)
    }

    /// `open` from the rung `first` up, until each has its solution or has dropped its start.
    fn climb(
        &self,
        first: &Current<'_>,
        mut open: Vec<&mut Column<'_>>,
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
    ) -> Result<(), WithinError> {
        let mut above = None;
        while !open.is_empty() {
            let rung = above.as_ref().unwrap_or(first);
            self.run(rung, &mut open, lsmr, scope)?;
            open.retain(|column| column.stalled.is_some());
            if !open.is_empty() {
                above = Some(self.ladder.above(&self.design, rung, scope)?);
            }
        }
        Ok(())
    }

    /// `columns` on `rung`, from their iterates on the one below: each ends here or is left for the next.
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
                None => self.right_hand_side(column),
            });
        let rhs = rhs.collect::<Result<_, WithinError>>()?;
        let results = match rung.run(&SystemMatrix::new(&self.design), rhs, lsmr, scope) {
            // As from a start too large to compute with.
            Err(SolveError::NonFinite { .. } | SolveError::InvalidInput { .. })
                if columns.iter().any(|column| column.start.is_some()) =>
            {
                columns.iter_mut().for_each(|column| column.start = None);
                return Ok(());
            }
            results => results?,
        };
        let ran = columns.par_iter_mut().zip(results);
        ran.try_for_each(|(column, mut result)| {
            if result.stop_reason == LsmrStopReason::Escalated {
                column.stalled = result.resume();
                return Ok(());
            }
            let (x, measured) = (std::mem::take(&mut result.x), result.true_residual.take());
            let (converged, iterations) = (result.converged(), result.iterations);
            let refuted = result.stop_reason == LsmrStopReason::FalseConvergence;
            // Usually the recurrence's estimate, at no extra cost; a measured value on the `α₁ = 0` and
            // final refuted-audit exits, NaN without one. See `Solution::residual`.
            let residual = result.normal_eq_residual;
            // Unconverged, it holds its `b` still, which would add to the peak in `fit`.
            drop(result);
            let started = column.start.is_some();
            let fit = self.design.fit(column.y, &x, measured, started);
            if started
                && (refuted
                    || !fit
                        .as_ref()
                        .is_ok_and(|fit| holds(fit, column.norm, lsmr.tol)))
            {
                column.start = None;
                return Ok(());
            }
            let Fit { x, demeaned, .. } = fit?;
            column.solution = Some(Solution {
                x,
                demeaned,
                converged,
                iterations,
                residual,
            });
            Ok(())
        })
    }

    /// The reduced system's right-hand side for `column`, with its start.
    fn right_hand_side(
        &self,
        column: &mut Column<'_>,
    ) -> Result<RightHandSide<'static>, WithinError> {
        let b = self.design.reduce(column.y)?;
        let Some(start) = column.start else {
            return Ok(RightHandSide::new(b));
        };
        let (expected, got) = (self.n_dofs(), start.len());
        if got != expected {
            return Err(WithinError::StartLengthMismatch { expected, got });
        }
        if let Some((index, &value)) = start.iter().enumerate().find(|(_, x)| !x.is_finite()) {
            return Err(WithinError::InvalidStart { index, value });
        }
        column.norm = norm(&b);
        // Zero is exact for a `b` of 0, and no check resolves one whose square under- or overflows.
        if !column.norm.powi(2).is_normal() {
            column.start = None;
            return Ok(RightHandSide::new(b));
        }
        Ok(RightHandSide::new(b).with_start(self.design.start(start)))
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
    /// let result = solver.solve([&[0.0; 100]], None, control)?;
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
    /// Several responses share Krylov spaces, on few rows several spaces down to one each; sharing
    /// takes hard problems fewer iterations. So a solution depends on the other responses, within the
    /// tolerance, but not on the thread count.
    /// A shared iteration counts against `maxiter` of each response in it.
    ///
    /// Each starts at zero, or where [`ResponseInput::with_start`] says.
    ///
    /// `control` is as in [`Solver::new`]. While another solve on this solver builds the
    /// preconditioner both need, a stop waits for that build.
    pub fn solve<'y, 'o>(
        &self,
        ys: impl IntoIterator<Item = impl Into<ResponseInput<'y>>>,
        lsmr: impl Into<Option<&'o LsmrOptions>>,
        control: Control<'_, Step>,
    ) -> Result<SolveResult, WithinError> {
        let default = LsmrOptions::default();
        let lsmr = lsmr.into().unwrap_or(&default);
        try_run(control, Step::Solve, |scope| {
            let inputs: Vec<ResponseInput<'_>> = ys.into_iter().map(Into::into).collect();
            let solutions = self.solve_all(&inputs, lsmr, scope)?;
            let unidentified = self.design.unidentified();
            let address = |position| self.design.layout().caller_address(position);
            Ok(SolveResult {
                solutions,
                unidentified: unidentified.map(address).collect(),
                // Read after solving so a deferred Adaptive build's warnings are included.
                warnings: self.warnings().to_vec(),
                layout: self.design.layout().clone(),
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
pub fn solve<'a, 'y, 'o>(
    design: impl IntoDesign<'a>,
    ys: impl IntoIterator<Item = impl Into<ResponseInput<'y>>>,
    weights: Option<&[f64]>,
    lsmr: impl Into<Option<&'o LsmrOptions>>,
    preconditioner: impl Into<PreconditionerInput>,
    control: Control<'_, Step>,
) -> Result<SolveResult, WithinError> {
    Solver::new(design, weights, preconditioner, control)?.solve(ys, lsmr, control)
}
