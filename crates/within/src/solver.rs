//! The solve API: the persistent [`Solver`] (caches the preconditioner across
//! multiple solves on the same design) and the one-shot [`solve`] built on top of it.

use std::borrow::Cow;

use inflight::parallel::Threads;
use inflight::{try_run, Control, Interruption, Level, Scope};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use schwarz_precond::{LsmrStopReason, RightHandSide, SolveError};

use crate::config::{LsmrOptions, PreconditionerConfig};
use crate::design::{CoefficientAddress, CoefficientLayout};
use crate::design::{Design, Effect};
use crate::precond::Preconditioner;
use crate::system::{norm, ReducedDesign, SystemMatrix};
use crate::{BuildError, BuildWarning, Step, StepEvent, WithinError};

#[cfg(test)]
mod tests;

use crate::precond::{Current, Ladder};

/// Fallible conversion into a [`Design`] for [`Solver::new`]: a categories
/// matrix (`&Array2<u32>` or its view), a list of [`Effect`] terms, a pass-through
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

impl<'a> IntoDesign<'a> for &'a Array2<u32> {
    fn into_design(self) -> Result<Design<'a>, BuildError> {
        Design::from_categories(self.view())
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

impl<'a, const N: usize> IntoDesign<'a> for [Effect<'a>; N] {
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
/// let solver = Solver::new(&categories, None, None, Control::default())?;
/// let first = solver.solve([&[1.0, 2.0, 3.0, 5.0, 4.0, 1.0]], None, Control::default())?;
///
/// let next = ResponseInput::new(&[1.1, 2.0, 3.0, 5.0, 4.0, 1.0]).with_start(&first.solutions[0].x);
/// let other = ResponseInput::new(&[0.0, 1.0, 0.0, 2.0, 1.0, 1.0]);
/// let result = solver.solve([next, other], None, Control::default())?;
/// assert!(result.converged());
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
    /// The tolerance stays relative to `y`, but an early stop can end further from the exact fit than a
    /// solve from zero; tighten [`tol`](LsmrOptions::tol) where that matters.
    ///
    /// [`converged`](Solution::converged) then also needs a solution that fits `y` no worse than zero does
    /// and whose `x` gives its `demeaned`, up to rounding; one that fails this ends in
    /// [`Stop::StartRefuted`]. Where a solve from a poor start does not converge,
    /// solve again without the start. One of the wrong length, not finite or too large to compute
    /// with is an error.
    ///
    /// The values of the largest term are not used, as they follow from the others.
    #[must_use]
    pub fn with_start(self, x: impl Into<Cow<'a, [f64]>>) -> Self {
        Self {
            start: Some(x.into()),
            ..self
        }
    }

    /// Refuses lengths other than `design`'s and values that are not finite. `response` is the index
    /// in the call, for the error.
    fn check(&self, response: usize, design: &ReducedDesign<'_>) -> Result<(), WithinError> {
        let (expected, got) = (design.n_obs(), self.y.len());
        if got != expected {
            return Err(WithinError::ResponseLengthMismatch {
                response,
                expected,
                got,
            });
        }
        if let Some((index, value)) = not_finite(&self.y) {
            return Err(WithinError::InvalidResponse {
                response,
                index,
                value,
            });
        }
        if let Some(start) = &self.start {
            let (expected, got) = (design.layout().n_dofs(), start.len());
            if got != expected {
                return Err(WithinError::StartLengthMismatch {
                    response,
                    expected,
                    got,
                });
            }
            if let Some((index, value)) = not_finite(start) {
                return Err(WithinError::InvalidStart {
                    response,
                    index,
                    value,
                });
            }
        }
        Ok(())
    }
}

/// The first value of `v` that is not finite, with its index.
fn not_finite(v: &[f64]) -> Option<(usize, f64)> {
    v.iter().copied().enumerate().find(|(_, v)| !v.is_finite())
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

impl SolveResult {
    /// Whether every response's solve [`converged`](Solution::converged); true without responses.
    pub fn converged(&self) -> bool {
        self.solutions.iter().all(Solution::converged)
    }
}

/// The solution for one response.
#[derive(Debug, Clone)]
pub struct Solution {
    /// Fixed-effect coefficients (length = total DOFs across all factors).
    ///
    /// Term by term, each one's columns in turn, `[intercept?, slopes…]`, and a column's levels
    /// ascending by label; [`SolveResult::layout`] says where each sits. Slots for unidentified
    /// directions hold the minimal-norm value `0`, never NaN; see [`SolveResult::unidentified`].
    ///
    /// Determined only up to shifts between terms that change no fitted value: which `x` is
    /// returned can depend on the preconditioner and the start, and change between versions.
    pub x: Vec<f64>,
    /// Demeaned response: `y - D x` (length = n_obs), in caller order.
    pub demeaned: Vec<f64>,
    /// Why the solve ended.
    pub stop: Stop,
    /// The measured backward error `‖A_rᵀr‖ / (ν‖r‖)` at [`x`](Self::x), with `ν ≤ ‖A_r‖₂`: how far an
    /// unconverged solve is from [`tol`](LsmrOptions::tol), at the cost of about an iteration. One cut
    /// off before LSMR asked for an audit can lie within it. `None` where it did not decide, at
    /// [`Certificate::Residual`], [`Stop::Exact`] and [`Stop::StartRefuted`], or overflowed.
    pub backward_error: Option<f64>,
    /// Number of LSMR iterations used (summed across both rungs when escalated).
    pub iterations: usize,
    /// Relative normal-equation residual `‖Âᵀr‖ / ‖Âᵀb‖` of the system LSMR iterates on, the
    /// largest term partialled out (see the glossary's system matrix), with `Â = A_r (M⁻¹)^{1/2}`
    /// under a preconditioner: usually the LSMR recurrence's estimate (Fong & Saunders), free at
    /// every iteration; after a final refuted audit, that quantity measured; at a start with no
    /// gradient in the metric, the unpreconditioned `‖A_rᵀr‖ / ‖A_rᵀb‖`, measured. NaN where no
    /// relative value exists (a measured `‖r‖` not finite, or a zero `A_rᵀb` there), or where a stop
    /// came before the rung had an estimate. It bounds [`backward_error`](Self::backward_error) in
    /// neither direction, and can differ from it by large factors (how-it-works 5.1, 5.6).
    pub residual: f64,
}

impl Solution {
    /// Whether the solve ended [certified](Stop::Converged) or had [nothing to do](Stop::Exact).
    pub fn converged(&self) -> bool {
        matches!(self.stop, Stop::Converged(_) | Stop::Exact)
    }
}

/// Why the solve for one response ended, in terms of the reduced system `A_r x ≈ b` it iterates on
/// and the residual `r = b − A_r x` measured there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Stop {
    /// `x` was measured to meet [`tol`](LsmrOptions::tol).
    Converged(Certificate),
    /// Nothing to solve for: `b`, or the residual of the start, is exactly zero.
    Exact,
    /// [`maxiter`](LsmrOptions::maxiter) came first.
    IterationLimit,
    /// LSMR's estimate met `tol` and the measurement did not: after the last restart too, or where the
    /// preconditioner hides all that is left. Or `‖r‖` was not finite.
    Floor,
    /// The solution met `tol` but failed the check of a solve [from a start](ResponseInput::with_start):
    /// solve again without the start.
    StartRefuted,
    /// The call's [`Control`] stopped it here, at the last `x`: go on by a solve
    /// [from it](ResponseInput::with_start), under any preconditioner. Each solve builds its search
    /// space anew, so many short ones can take far more iterations than a long one.
    Interrupted(Interruption),
}

impl Stop {
    /// The variant in snake case, as Python has it.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Converged(_) => "converged",
            Self::Exact => "exact",
            Self::IterationLimit => "iteration_limit",
            Self::Floor => "floor",
            Self::StartRefuted => "start_refuted",
            Self::Interrupted(_) => "interrupted",
        }
    }
}

/// The measurement that met [`tol`](LsmrOptions::tol) (how-it-works 5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Certificate {
    /// `‖r‖ ≤ tol·‖b‖`.
    Residual,
    /// [`Solution::backward_error`]` ≤ tol`; above `tol` only by rounding, at most `ε‖b‖ / ‖r‖`.
    BackwardError,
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
struct Column<'y> {
    input: &'y ResponseInput<'y>,
    /// `‖b‖`, where the solve is from the start: its solution must then [`hold`](Fit::holds).
    norm: Option<f64>,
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
        let mut rung = self.ladder.current()?;
        let columns = inputs.iter().map(|input| Column {
            input,
            norm: None,
            stalled: None,
            solution: None,
        });
        let mut columns: Vec<_> = columns.collect();
        let mut open: Vec<_> = columns.iter_mut().collect();
        while !open.is_empty() {
            self.run(&rung, &mut open, lsmr, scope)?;
            open.retain(|column| column.solution.is_none());
            if !open.is_empty() {
                rung = match self.ladder.above(&self.design, &rung, scope) {
                    // The run to come stops before its first iteration.
                    Err(BuildError::Interrupted(_)) => rung,
                    above => above?,
                };
            }
        }
        let solution = |column: Column<'_>| column.solution.expect("no column is open");
        let solutions: Vec<_> = columns.into_iter().map(solution).collect();
        // Not in `run`, where a column's position is no longer the response's.
        Threads::All.try_for_each_item(&solutions[..], |response, solution| {
            match not_finite(&solution.x) {
                Some((index, value)) => Err(SolveError::NonFinite {
                    context: "back-transform",
                    message: format!(
                        "right-hand side {response}: coefficient {index} in the caller's units ({value})"
                    ),
                }),
                None => Ok(()),
            }
        })?;
        let converged = solutions.iter().filter(|s| s.converged()).count();
        let responses = inputs.len();
        let all = converged == responses;
        let level = if all { Level::Info } else { Level::Warn };
        scope.event(level, || StepEvent::Solved {
            converged,
            responses,
        });
        Ok(solutions)
    }

    /// `columns` on `rung`, from their iterates on the one below: each ends here or stays open.
    fn run(
        &self,
        rung: &Current<'_>,
        columns: &mut [&mut Column<'_>],
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
    ) -> Result<(), WithinError> {
        let rhs = columns.par_iter_mut().map(|column| {
            let stalled = column.stalled.take();
            stalled.unwrap_or_else(|| self.right_hand_side(column))
        });
        let results = rung.run(&SystemMatrix::new(&self.design), rhs.collect(), lsmr, scope)?;
        let ran = columns.par_iter_mut().zip(results);
        ran.for_each(|(column, mut result)| {
            let (stop, audited) = match result.stop_reason {
                LsmrStopReason::Escalated => {
                    column.stalled = result.resume();
                    return;
                }
                LsmrStopReason::ZeroRhs | LsmrStopReason::WarmStartExact => (Stop::Exact, None),
                LsmrStopReason::ResidualTolerance => (Stop::Converged(Certificate::Residual), None),
                LsmrStopReason::NormalEquationTolerance { backward_error } => {
                    let stop = Stop::Converged(Certificate::BackwardError);
                    (stop, Some(backward_error))
                }
                LsmrStopReason::MaxIterations => (Stop::IterationLimit, None),
                LsmrStopReason::FalseConvergence { backward_error } => {
                    (Stop::Floor, backward_error)
                }
                LsmrStopReason::Interrupted(reason) => (Stop::Interrupted(reason), None),
            };
            let audit = matches!(stop, Stop::IterationLimit | Stop::Interrupted(_));
            let (x, measured) = (std::mem::take(&mut result.x), result.true_residual.take());
            let (converged, iterations) = (result.converged(), result.iterations);
            // Usually the recurrence's estimate, at no extra cost; a measured value on the `α₁ = 0` and
            // final refuted-audit exits, NaN without one. See `Solution::residual`.
            let residual = result.normal_eq_residual;
            // Unconverged, it holds its `b` still, which would add to the peak in `fit`.
            drop(result);
            let check = column.norm.filter(|_| converged).map(|b| (b, lsmr.tol));
            let fit = (self.design).fit(&column.input.y, &x, measured, check, audit);
            let (stop, backward_error) = match fit.holds {
                true => (stop, audited.or(fit.backward_error)),
                false => (Stop::StartRefuted, None),
            };
            column.solution = Some(Solution {
                x: fit.x,
                demeaned: fit.demeaned,
                stop,
                backward_error,
                iterations,
                residual,
            });
        });
        Ok(())
    }

    /// The reduced system's right-hand side for `column`, with its start.
    fn right_hand_side(&self, column: &mut Column<'_>) -> RightHandSide<'static> {
        let b = self.design.reduce(&column.input.y);
        let Some(start) = &column.input.start else {
            return RightHandSide::new(b);
        };
        let (start, norm) = (self.design.start(start), norm(&b));
        // Zero is exact for a `b` of 0, and no check resolves one whose square under- or overflows.
        if !norm.powi(2).is_normal() {
            return RightHandSide::new(b);
        }
        column.norm = Some(norm);
        RightHandSide::new(b).with_start(start)
    }

    /// Construct a solver.
    ///
    /// `design` is anything implementing [`IntoDesign`]; `&Design` shares one design across solvers
    /// (its levels are shared; owned slope columns are copied). `preconditioner` accepts:
    /// - `None` — build the library default preconditioner
    /// - `&PreconditionerConfig` / `Some(&PreconditionerConfig)` — build from a
    ///   [`PreconditionerConfig`] variant
    /// - [`Preconditioner`] or `&Preconditioner` — reuse a previously built one; rebuild one that
    ///   was built while whole levels had zero weight if they have weight now, as the solve can end
    ///   in [`Stop::Floor`]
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
    /// let solver = Solver::new(&categories, None, None, control)?;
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
    /// `control` is as in [`Solver::new`], but a stop is no error: each response still running ends in
    /// [`Stop::Interrupted`] at its last iterate. While another solve on this solver builds the
    /// preconditioner both need, a stop waits for that build.
    ///
    /// So a caller's own rule can hand a solve to another preconditioner:
    ///
    /// ```
    /// use within::{inflight::Rule, Control, PreconditionerConfig, ResponseInput, Solver, StepEvent};
    ///
    /// // A chain, on which the diagonal is slow.
    /// let design = ndarray::Array2::from_shape_fn((400, 2), |(i, j)| ((i + j) / 2) as u32);
    /// let y: Vec<f64> = (0..400).map(|i| f64::from(i * i % 31)).collect();
    /// let solver = |config| Solver::new(design.view(), None, &config, Control::default());
    /// let slow = Rule::new("slow", |event: &StepEvent| {
    ///     matches!(event, StepEvent::Iterated(at) if at.iteration == 20)
    /// });
    /// let first = solver(PreconditionerConfig::Diagonal)?.solve([&y], None, Control::new(&slow, &slow))?;
    /// let y = ResponseInput::new(&y).with_start(&first.solutions[0].x);
    /// let schwarz = solver(PreconditionerConfig::Schwarz(Default::default()))?;
    /// assert!(schwarz.solve([y], None, Control::default())?.solutions[0].converged());
    /// # Ok::<(), within::WithinError>(())
    /// ```
    pub fn solve<'y, 'o>(
        &self,
        ys: impl IntoIterator<Item = impl Into<ResponseInput<'y>>>,
        lsmr: impl Into<Option<&'o LsmrOptions>>,
        control: Control<'_, Step>,
    ) -> Result<SolveResult, WithinError> {
        let default = LsmrOptions::default();
        let lsmr = lsmr.into().unwrap_or(&default);
        let mut solved = None;
        let ran = try_run(control, Step::Solve, |scope| {
            let inputs: Vec<ResponseInput<'_>> = ys.into_iter().map(Into::into).collect();
            Threads::All.try_for_each_item(&inputs[..], |j, y| y.check(j, &self.design))?;
            let solutions = solved.insert(self.solve_all(&inputs, lsmr, scope)?);
            // For the scope, which ends interrupted.
            let interrupted = solutions.iter().find_map(|solution| match solution.stop {
                Stop::Interrupted(reason) => Some(reason),
                _ => None,
            });
            interrupted.map_or(Ok(()), |reason| Err(WithinError::from(reason)))
        });
        let solutions = solved.ok_or_else(|| ran.expect_err("no solutions"))?;
        let unidentified = self.design.unidentified();
        let address = |position| self.design.layout().caller_address(position);
        Ok(SolveResult {
            solutions,
            unidentified: unidentified.map(address).collect(),
            // Read after solving so a deferred Adaptive build's warnings are included.
            warnings: self.warnings().to_vec(),
            layout: self.design.layout().clone(),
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
