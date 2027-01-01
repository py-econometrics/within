//! LSMR for `min ‖b − A x‖₂`; [`mlsmr`] with [`IdentityOp`] is unpreconditioned.
//!
//! Several right-hand sides share Krylov spaces, a block of columns each. A block only gets its columns
//! further for less: each is certified by its own audits, and one that the block does not finish goes
//! on alone from where the block left it, as a single one does from its start. One [`pass`] serves both.

mod basis;
mod bidiag;
#[cfg(test)]
mod fixtures;
mod kernels;
mod magnitude;
mod mat;
mod plan;
mod recurrence;
#[cfg(test)]
mod tests;
mod trigger;

use std::borrow::Cow;

use inflight::pack::with_width;
use inflight::{Control, Interruption, Reports, Scope};

use crate::{MemBuffer, MemStack, Operator, Pack, PackMut, SolveError, Threads};
use basis::tolerance;
use bidiag::{BidiagStep, Bidiagonalization, ModifiedGolubKahan, Restart, Staged};
pub(crate) use kernels::map_add;
use kernels::{norm, normalize, zip_rows};
use magnitude::Magnitude;
use plan::Plan;
use recurrence::{backward_error, Recurrence, SolutionState, Tolerances};
use trigger::Trigger;

/// Euclidean norm of a vector.
///
/// Max-scaled so the squared sum can't overflow for large-magnitude vectors.
#[inline]
pub(crate) fn vec_norm(v: &[f64]) -> f64 {
    let scale = v.iter().fold(0.0f64, |m, &x| m.max(x.abs()));
    if scale == 0.0 {
        // f64::max ignores NaN, so all-{zero,NaN} vectors land here: propagate
        // NaN instead of laundering it into a finite-looking zero norm.
        return if v.iter().any(|x| x.is_nan()) {
            f64::NAN
        } else {
            0.0
        };
    }
    scale * v.iter().map(|&x| (x / scale).powi(2)).sum::<f64>().sqrt()
}

/// What [`mlsmr`] makes of one right-hand side.
#[must_use]
#[derive(Clone, Debug)]
pub struct LsmrResult<'a> {
    /// Solution vector.
    pub x: Vec<f64>,
    /// Iterations performed, those before a [`resume`](Self::resume) included.
    pub iterations: usize,
    /// `‖b − A x‖`: measured at an audited stop and at an `α₁ = 0` start, the recurrence's
    /// estimate at any other. Infinite where it overflowed, NaN where an interruption came before
    /// the first pass or between two.
    pub residual_norm: f64,
    /// The relative normal-equation residual. Usually the recurrence's estimate of
    /// `‖Âᵀ(b − A x)‖ / ‖Âᵀb‖`, in the `M⁻¹` metric when preconditioned; after a final refuted
    /// audit, that metric quantity measured at `x`; at an `α₁ = 0` start, the measured,
    /// unpreconditioned `‖Aᵀ(b − A x)‖ / ‖Aᵀb‖`. NaN where no relative value exists: a
    /// [`residual_norm`](Self::residual_norm) that is not finite, or an `α₁ = 0` start with `Aᵀb` not
    /// normal. It bounds the certified quantity in neither direction.
    pub normal_eq_residual: f64,
    /// Reason the solver stopped.
    pub stop_reason: LsmrStopReason,
    /// `b − A x` itself, present only where a tolerance stop recomputed it.
    pub true_residual: Option<Vec<f64>>,
    /// The right-hand side, set where [`mlsmr`] returns the result unconverged.
    b: Option<Cow<'a, [f64]>>,
    /// As in [`Iteration::response`].
    response: usize,
}

impl<'a> LsmrResult<'a> {
    /// Whether the run stopped certified: a tolerance stop that survived its audits, a zero
    /// right-hand side, an exact start, or one whose gradient vanishes and that is certified itself.
    pub fn converged(&self) -> bool {
        self.stop_reason.converged()
    }

    /// The right-hand side to go on with from this `x`, under another preconditioner or a larger
    /// [`maxiter`](MlsmrOptions::maxiter), which counts the iterations so far; `None` if converged.
    /// If `b = 0`, the tolerance is then relative to this `x`'s residual. An `x` whose residual
    /// overflowed is no start: that one goes on from zero.
    pub fn resume(self) -> Option<RightHandSide<'a>> {
        Some(RightHandSide {
            b: self.b?,
            start: (self.residual_norm != f64::INFINITY).then(|| self.x.into()),
            before: self.iterations,
            response: Some(self.response),
        })
    }
}

/// Reason an LSMR solve stopped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LsmrStopReason {
    /// The right-hand side was exactly zero.
    ZeroRhs,
    /// A measured `‖rₖ‖ ≤ tol·‖b‖`; for a zero `b`, `tol·‖b − A x₀‖`, as no backward error below
    /// `1/κ(A)` exists there.
    ResidualTolerance,
    /// `‖Aᵀrₖ‖ / (ν ‖rₖ‖)` met the relative tolerance, certified by measured `rₖ` and `Aᵀrₖ`, with
    /// `ν ≤ ‖A‖₂` the [`norm_floor`](crate::Operator::norm_floor); or missed it after every restart,
    /// by no more than the rounding `ε‖b‖ / ‖rₖ‖`.
    NormalEquationTolerance {
        /// As measured; 0 for a zero `Aᵀrₖ`, whatever `ν`.
        backward_error: f64,
    },
    /// The iteration budget was exhausted before convergence, or before a restart from a refuted
    /// stop.
    MaxIterations,
    /// The warm start already solved the system: `b − A x0` was exactly zero.
    WarmStartExact,
    /// A tolerance stop, and each restart from it, refuted by its audit: the measured `‖b − A x‖`
    /// and `‖Aᵀ(b − A x)‖ / (ν ‖b − A x‖)`, with `ν` the [`norm_floor`](crate::Operator::norm_floor),
    /// both missed the tolerance, or `‖b − A x‖` was not finite; or an `α₁ = 0` start whose hidden
    /// gradient misses it.
    FalseConvergence {
        /// As the last audit measured it, infinite for a `ν` of 0; `None` where `‖b − A x‖` was not
        /// finite.
        backward_error: Option<f64>,
    },
    /// The [`EscalationHandler`] requested a handoff to a stronger preconditioner.
    Escalated,
    /// The call's [`Control`], or a product of its own accord, stopped it here.
    Interrupted(Interruption),
}

impl LsmrStopReason {
    fn converged(self) -> bool {
        !matches!(
            self,
            Self::MaxIterations
                | Self::FalseConvergence { .. }
                | Self::Escalated
                | Self::Interrupted(_)
        )
    }
}

/// One completed iteration's progress.
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    /// 1-based index of the iteration just completed, those before a [`resume`](LsmrResult::resume)
    /// included.
    pub iteration: usize,
    /// The recurrence's estimate of `‖Âᵀrₖ‖` relative to this pass's first `‖Âᵀr‖`, `α₁β₁`: a
    /// restarted pass reports its drop from its own start, unlike
    /// [`LsmrResult::normal_eq_residual`].
    pub normal_eq_residual: f64,
}

/// Immutable factory for escalation state.
pub trait EscalationPolicy: Send + Sync {
    /// A handler for one pass on one right-hand side: each start and each restart asks for a new one.
    fn handler(&self) -> Box<dyn EscalationHandler>;
}

/// Mutable escalation state for one pass on one right-hand side.
pub trait EscalationHandler {
    /// Whether to hand off now; asked after each iteration, until it says so.
    fn should_escalate(&mut self, progress: Progress) -> bool;
}

/// Escalates after `window` consecutive contraction ratios exceed `threshold`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Staleness {
    window: usize,
    threshold: f64,
}

/// Invalid configuration for [`Staleness`].
#[derive(Clone, Copy, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StalenessError {
    /// The contraction window was empty.
    #[error("staleness window must be positive")]
    ZeroWindow,
    /// The contraction threshold fell outside `[0, 1)`.
    #[error("staleness threshold must be in [0, 1), got {threshold}")]
    InvalidThreshold {
        /// Rejected threshold value.
        threshold: f64,
    },
}

impl Staleness {
    /// `window` consecutive contractions must all exceed `threshold`, which lies in `[0, 1)`.
    pub fn try_new(window: usize, threshold: f64) -> Result<Self, StalenessError> {
        if window == 0 {
            return Err(StalenessError::ZeroWindow);
        }
        // Ratios are `|s̄ₖ| ≤ 1` by construction, so a threshold of 1 or more never escalates.
        if !(0.0..1.0).contains(&threshold) {
            return Err(StalenessError::InvalidThreshold { threshold });
        }
        Ok(Self { window, threshold })
    }

    /// Consecutive stalled iterations required before escalating.
    pub fn window(&self) -> usize {
        self.window
    }

    /// Contraction ratio above which an iteration counts as stalled.
    pub fn threshold(&self) -> f64 {
        self.threshold
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Staleness {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct Helper {
            window: usize,
            threshold: f64,
        }

        let helper = Helper::deserialize(deserializer)?;
        Self::try_new(helper.window, helper.threshold).map_err(serde::de::Error::custom)
    }
}

impl Default for Staleness {
    /// Escalates after four consecutive residual reductions below 30% (ratio above 0.7).
    fn default() -> Self {
        Self {
            window: 4,
            threshold: 0.7,
        }
    }
}

impl EscalationPolicy for Staleness {
    fn handler(&self) -> Box<dyn EscalationHandler> {
        Box::new(StalenessRun {
            policy: *self,
            previous: f64::NAN,
            stalled: 0,
        })
    }
}

struct StalenessRun {
    policy: Staleness,
    previous: f64,
    stalled: usize,
}

impl EscalationHandler for StalenessRun {
    fn should_escalate(&mut self, progress: Progress) -> bool {
        let current = progress.normal_eq_residual;
        if self.previous.is_finite() && self.previous > 0.0 {
            if current / self.previous > self.policy.threshold {
                self.stalled += 1;
            } else {
                self.stalled = 0;
            }
        }
        self.previous = current;
        self.stalled >= self.policy.window
    }
}

/// How [`mlsmr`] runs.
#[derive(Clone, Copy)]
pub struct MlsmrOptions<'a> {
    /// Relative tolerance, finite and nonnegative: of `‖b‖` (`‖b − A x₀‖` if `b = 0`) for the
    /// residual, and of the backward error for the normal equations.
    pub tol: f64,
    /// Iterations to spend at most on each right-hand side, those of a space it shares and those before
    /// a [`resume`](LsmrResult::resume) included, but not those of a run an error ends, after which it goes
    /// on from an earlier `x`. One that waits for others to escalate spends its own.
    pub maxiter: usize,
    /// Hands off to a stronger preconditioner mid-run; see [`EscalationPolicy`]. Right-hand sides that
    /// share a space stop together, once each one left has asked at some iteration.
    pub escalation: Option<&'a dyn EscalationPolicy>,
    /// Local reorthogonalization window, in blocks of vectors where right-hand sides share a space;
    /// `None` disables it.
    pub local_size: Option<usize>,
}

impl MlsmrOptions<'_> {
    /// Neither escalation nor reorthogonalization.
    #[must_use]
    pub const fn new(tol: f64, maxiter: usize) -> Self {
        Self {
            tol,
            maxiter,
            escalation: None,
            local_size: None,
        }
    }
}

/// `M = I`: [`mlsmr`] with it is unpreconditioned LSMR.
#[derive(Clone, Copy, Debug)]
pub struct IdentityOp {
    /// Dimension of the solution.
    pub n: usize,
}

impl Operator for IdentityOp {
    fn nrows(&self) -> usize {
        self.n
    }
    fn ncols(&self) -> usize {
        self.n
    }
    fn apply_with(&self, x: Pack, y: PackMut, _: &mut MemStack) -> Result<(), SolveError> {
        assert_eq!(x.width(), y.width(), "one width on both sides");
        y.into_flat().copy_from_slice(x.as_flat());
        Ok(())
    }
    fn apply_adjoint_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_with(x, y, stack)
    }
}

/// A right-hand side for [`mlsmr`], and where to start on it.
#[derive(Clone, Debug)]
pub struct RightHandSide<'a> {
    b: Cow<'a, [f64]>,
    start: Option<Cow<'a, [f64]>>,
    /// Iterations of earlier calls.
    before: usize,
    /// Its place in the first of them.
    response: Option<usize>,
}

impl<'a> RightHandSide<'a> {
    /// `b`, started at zero. An owned one is freed as soon as its measured residual replaces it.
    #[must_use]
    pub fn new(b: impl Into<Cow<'a, [f64]>>) -> Self {
        Self {
            b: b.into(),
            start: None,
            before: 0,
            response: None,
        }
    }

    /// Starts at `x0` instead.
    #[must_use]
    pub fn with_start(self, x0: impl Into<Cow<'a, [f64]>>) -> Self {
        Self {
            start: Some(x0.into()),
            ..self
        }
    }
}

/// One iteration on one right-hand side, by LSMR's own estimates. They tell when to measure `x`,
/// and only what is measured must meet [`tol`](MlsmrOptions::tol): the last ones may lie above it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Iteration {
    /// The place of the right-hand side in its call. One that goes on after a
    /// [`resume`](LsmrResult::resume) keeps its first, which a new one beside it may share.
    pub response: usize,
    /// Its iterations so far, this one included. Numbers repeat where it goes back to an earlier `x`
    /// after an overflow or where the preconditioner shows indefinite, and one is left out where a step
    /// breaks down on it alone, which leaves no estimate.
    pub iteration: usize,
    /// `‖r‖ / ‖b‖`, with `r = b − A x`, or over the `‖r‖` its call starts from if `b = 0`. It stays
    /// large where `A` cannot explain `b`.
    pub relative_residual: f64,
    /// `‖Aᵀr‖ / (‖A‖ ‖r‖)`, in the `M⁻¹` metric when preconditioned, so it jumps where the
    /// preconditioner changes. Infinite where it means nothing, as at `r = 0`.
    pub backward_error: f64,
}

/// The scope of an [`mlsmr`] call. Its [`Control`] can stop it, and hears how many of several columns
/// ended, each [`Iteration`] at [`Level::Trace`](inflight::Level::Trace) and, from each block or lone
/// column that runs, the error of its column furthest from `tol`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct LsmrScope;

impl Reports for LsmrScope {
    type Event = Iteration;
    fn name(&self) -> &'static str {
        "lsmr"
    }
}

/// Preconditioned LSMR with `M ≈ AᵀA`, one `M⁻¹` apply per iteration: solves `min ‖b − A x‖₂` for each
/// `b` of `rhs`, one result each, in their order.
///
/// Several share Krylov spaces, at most eight in one; how many depends on the size of the problem and
/// on [`local_size`](MlsmrOptions::local_size). On a hard one that takes fewer iterations than one space
/// each. So an `x` depends on the other right-hand sides, within `tol`, but not on the number of threads.
///
/// `M⁻¹` must be symmetric positive semidefinite; it may be singular. The correction to the start
/// stays in `range M⁻¹`, so the run can reach a least-squares solution for every `b` iff
/// `ker M⁻¹ ∩ range Aᵀ = {0}`: a kernel inside `ker A` is harmless. Where that fails, some `b` lead
/// to a point where `M⁻¹Aᵀr` vanishes but `Aᵀr` does not. If the measured `r` and `Aᵀr` there (in
/// the audits, or the `α₁ = 0` start's hidden-gradient check) miss the tolerance, the run does not
/// report converged.
///
/// `control` is asked once an iteration and may stop the call. Each right-hand side still running then
/// ends in [`LsmrStopReason::Interrupted`] at its last `x`, and may [`resume`](LsmrResult::resume). For a
/// stop within a long product, an operator asks the same source and returns
/// [`SolveError::Interrupted`]; in an audit's, that costs the iterations since the last start.
///
/// # Errors
/// An error on one right-hand side is the call's, which then returns no results; it names the
/// [`response`](Iteration::response). Input is checked before the first iteration.
pub fn mlsmr<'a>(
    operator: &dyn Operator,
    rhs: Vec<RightHandSide<'a>>,
    preconditioner: &dyn Operator,
    options: MlsmrOptions<'_>,
    control: Control<'_, LsmrScope>,
) -> Result<Vec<LsmrResult<'a>>, SolveError> {
    validate(operator, preconditioner, options.tol)?;
    let plan = Plan::new(operator, rhs.len(), options.local_size);
    let mut solved = None;
    let ran = inflight::try_run(control, LsmrScope, |scope| {
        let results = solve(operator, rhs, preconditioner, options, plan, scope)?;
        let results = solved.insert(results);
        // For the scope, which ends interrupted.
        let interrupted = results.iter().find_map(|result| match result.stop_reason {
            LsmrStopReason::Interrupted(reason) => Some(reason),
            _ => None,
        });
        interrupted.map_or(Ok(()), |reason| Err(SolveError::Interrupted(reason)))
    });
    solved.ok_or_else(|| ran.expect_err("no results"))
}

fn solve<'a>(
    operator: &dyn Operator,
    rhs: Vec<RightHandSide<'a>>,
    preconditioner: &dyn Operator,
    options: MlsmrOptions<'_>,
    Plan { packing, at_once }: Plan,
    scope: &Scope<'_, LsmrScope>,
) -> Result<Vec<LsmrResult<'a>>, SolveError> {
    let new = |j, rhs: RightHandSide<'a>, _| {
        let j = rhs.response.unwrap_or(j);
        let named = |what| invalid_input(format!("right-hand side {j}: {what}"));
        Column::new(operator, j, rhs, options.tol).map_err(named)
    };
    let ended = (rhs.len() > 1).then(|| scope.count(rhs.len(), "columns"));
    let tell_ended = |columns| ended.iter().for_each(|ended| ended.advance(columns));
    let columns = Threads::All.schedule(1).map(rhs, new);
    let mut columns = columns.into_iter().collect::<Result<Vec<_>, _>>()?;
    let mut rest = &mut columns[..];
    let packs = packing.packs(rest.len());
    let split = packs.filter_map(|(width, _)| rest.split_off_mut(..width));
    let mut blocks = split.collect::<Vec<_>>();
    at_once.try_for_each_item(&mut blocks[..], |_, block| {
        let solved = with_width!(block.len(), K => match block.as_chunks_mut::<K>().0 {
            [block] if K > 1 => together(operator, preconditioner, block, options, scope),
            _ => Ok(()),
        });
        match solved {
            Err(SolveError::Interrupted(reason)) => {
                for column in block.iter_mut().filter(|column| column.done.is_none()) {
                    column.done = Some(column.interrupted(operator, reason));
                }
            }
            // Its columns go on alone.
            Err(error) if !of_the_run(&error) => return Err(error),
            _ => {}
        }
        tell_ended(block.iter().filter(|column| column.done.is_some()).count());
        // Side by side under any plan: these are the columns of one block.
        Threads::All.try_for_each_item(&mut block[..], |_, column| {
            if column.done.is_none() {
                let result = column.rest(operator, preconditioner, options, scope);
                column.done = Some(result.map_err(|error| of_response(column.response, error))?);
                tell_ended(1);
            }
            Ok(())
        })
    })?;
    Ok(columns.into_iter().map(Column::finish).collect())
}

/// Whether `error` is of the numbers of a run, which another start or space may avoid: an overflow, or a
/// singular metric that rounding shows as indefinite.
fn of_the_run(error: &SolveError) -> bool {
    use SolveError::{IndefinitePreconditioner, NonFinite};
    matches!(error, NonFinite { .. } | IndefinitePreconditioner { .. })
}

/// `error` with the right-hand side `j`, where it is [`of_the_run`].
fn of_response(j: usize, mut error: SolveError) -> SolveError {
    if let SolveError::NonFinite { message, .. }
    | SolveError::IndefinitePreconditioner { message } = &mut error
    {
        *message = format!("right-hand side {j}: {message}");
    }
    error
}

/// One pass of the block, on the columns whose gradient it reads.
fn together<const K: usize>(
    operator: &dyn Operator,
    preconditioner: &dyn Operator,
    columns: &mut [Column<'_>; K],
    options: MlsmrOptions<'_>,
    scope: &Scope<'_, LsmrScope>,
) -> Result<(), SolveError> {
    // First, as a stop must find a column to end.
    if columns.iter().all(|column| column.done.is_some()) {
        return Ok(());
    }
    scope.check()?;
    let local_size = options.local_size.unwrap_or(0);
    let mut stream = ModifiedGolubKahan::<_, _, K>::new(operator, preconditioner, local_size);
    for column in columns.iter_mut().filter(|column| column.x().is_some()) {
        column.reference = Some(stream.metric_reference(&column.b, column.b_norm)?);
    }
    let columns_of = columns.each_ref();
    let step1 = stream.start_columns(
        columns_of.map(|column| &*column.b),
        columns_of.map(|column| column.x()),
    )?;
    pass(columns, stream, &step1, None, options, scope)?;
    Ok(())
}

/// Power-iteration steps behind [`Operator::norm_floor`]'s default.
const POWER_STEPS: usize = 8;

/// `max ‖A x̂‖, ‖Aᵀŷ‖` over the unit iterates of power iteration on `AᵀA`: each is `≤ ‖A‖₂`.
pub(crate) fn power_floor<O: Operator + ?Sized>(op: &O) -> Result<f64, SolveError> {
    // Not all ones: a projected operator such as `(I − P_e) A` annihilates exactly that structure.
    let mut x: Vec<f64> = (0..op.ncols() as u64).map(splitmix64_unit).collect();
    let mut y = vec![0.0; op.nrows()];
    let mut buffer = MemBuffer::new(op.scratch(1));
    let mut floor = 0.0f64;
    let mut x_norm = norm(&x);
    for _ in 0..POWER_STEPS {
        // Unit vectors on both sides keep `AᵀA x` from overflowing where `‖A‖₂ > 1e154`.
        if !x_norm.is_normal() {
            break;
        }
        normalize(&mut x, x_norm);
        op.apply_with((&x).into(), (&mut y).into(), MemStack::new(&mut buffer))?;
        let y_norm = norm(&y);
        if !y_norm.is_normal() {
            break;
        }
        normalize(&mut y, y_norm);
        op.apply_adjoint_with((&y).into(), (&mut x).into(), MemStack::new(&mut buffer))?;
        x_norm = norm(&x);
        floor = floor.max(y_norm);
        if x_norm.is_finite() {
            floor = floor.max(x_norm);
        }
    }
    Ok(floor)
}

/// Entry `i` of a fixed pseudo-random vector in `[-1, 1)`: the SplitMix64 output for seed `i + 1`
/// (Steele, Lea & Flood 2014), so the start needs no RNG dependency and is the same on every run.
fn splitmix64_unit(i: u64) -> f64 {
    let mut z = (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    // The top 53 bits as a fraction of 2⁵³, mapped from [0, 1) to [-1, 1).
    let unit = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
    2.0 * unit - 1.0
}

/// Restarts from a refuted tolerance stop before it ends in [`LsmrStopReason::FalseConvergence`];
/// a run pays for at most one more exit audit than this.
const MAX_RESTARTS: usize = 2;

/// A column on its way through the passes: its fixed references, and what a pass leaves the next.
struct Column<'a> {
    b: Cow<'a, [f64]>,
    /// `‖b‖`, measured once with [`vec_norm`]: the cold start's `β₁` and the reference of an `α₁ = 0`
    /// start's hidden gradient.
    b_norm: f64,
    /// `‖Âᵀb‖`, for reporting; the first start's `‖Âᵀr‖` where that is unusable.
    reference: Option<Magnitude>,
    tolerances: Tolerances,
    start: Option<Cow<'a, [f64]>>,
    /// The `x` a pass left measured, from which the next one starts, not from `start`.
    measured: Option<Vec<f64>>,
    /// Iterations so far, those of earlier calls included.
    iterations: usize,
    /// As in [`Iteration::response`].
    response: usize,
    done: Option<LsmrResult<'a>>,
}

/// A column in a pass.
struct Running {
    trigger: Trigger,
    /// A pass reports its drops from its own start, so each has a new one.
    rule: Option<Box<dyn EscalationHandler>>,
    /// Whether `rule` has asked, after which it is not asked again.
    stalled: bool,
}

/// One pass from `step1`, on the correction to the columns' starts. A column it certifies, or whose
/// budget or escalation rule ends it, is done, as is each one left at an interruption. One whose stop
/// is refuted goes on from the `x` measured: a lone one is returned with its stream and the `‖Â‖`
/// estimate. Any other, as after an error, is left as it came.
fn pass<B: Bidiagonalization<K>, const K: usize>(
    columns: &mut [Column<'_>; K],
    mut bidiag: B,
    step1: &BidiagStep<K>,
    ratio: Option<f64>,
    options: MlsmrOptions<'_>,
    scope: &Scope<'_, LsmrScope>,
) -> Result<Option<(Audited<B, K>, f64)>, SolveError> {
    let mut recurrence = Recurrence::start(step1);
    let mut solution = SolutionState::init(bidiag.v());
    // The recurrence's `‖r‖` and `‖Âᵀr‖` are for `b / β₁`.
    let (rhs_norm, first) = (step1.beta.norms(), recurrence.normar);
    // A block drops directions this small beside its largest, which leaves only a projection of a
    // gradient below: such a column stays out.
    let mut running: [_; K] = std::array::from_fn(|j| {
        (first[j] > tolerance(K) * step1.norm).then(|| {
            columns[j].refer(rhs_norm[j], Magnitude::product(first[j], rhs_norm[j]));
            Running {
                trigger: Trigger::new(columns[j].tolerances, ratio, K),
                rule: options.escalation.map(EscalationPolicy::handler),
                stalled: false,
            }
        })
    });
    let (mut spent, mut interrupted) = (0, None);
    loop {
        // One that has not stalled yet still gains, in a space all share, so the block goes on for it.
        let escalated = running.iter().flatten().all(|running| running.stalled);
        for j in 0..K {
            if running[j].is_none() {
                continue;
            }
            let column = &mut columns[j];
            let stop_reason = if column.iterations + spent >= options.maxiter {
                LsmrStopReason::MaxIterations
            } else if escalated {
                LsmrStopReason::Escalated
            } else if let Some(reason) = interrupted {
                LsmrStopReason::Interrupted(reason)
            } else {
                continue;
            };
            let x = column.iterate(solution.last_correction(j));
            finite_entries(&x)?;
            running[j] = None;
            column.iterations += spent;
            let residual_norm = rhs_norm[j] * recurrence.residual[j];
            let gradient = column.relative(Magnitude::product(rhs_norm[j], recurrence.normar[j]));
            column.done = Some(column.result(x, residual_norm, gradient, stop_reason));
        }
        if running.iter().all(Option::is_none) {
            return Ok(None);
        }
        let step = scope.check().map_err(SolveError::from);
        let step = match step.and_then(|()| bidiag.step()) {
            Err(SolveError::Interrupted(reason)) => {
                interrupted = Some(reason);
                continue;
            }
            step => step?,
        };
        let ended = match recurrence.step(&step) {
            Ok(taken) => {
                solution.update(bidiag.v(), &taken);
                false
            }
            // An underflowed pivot leaves the `x` so far to measure.
            Err(pivot) => finite(pivot, "a pivot of the recurrence").map(|_| true)?,
        };
        // A step refused in a block is the block's limit, which costs its columns nothing.
        spent += usize::from(K == 1 || !ended);
        let mut furthest = 0.0f64;
        for j in 0..K {
            let Some(Running { trigger, .. }) = &mut running[j] else {
                continue;
            };
            let column = &mut columns[j];
            let (residual, normar) = (recurrence.residual[j], recurrence.normar[j]);
            let (x, asked) = if ended {
                (solution.last_correction(j), None)
            } else {
                // The tolerance test catches breakdown when the estimates collapse.
                // `‖b‖` cancels from the backward error in the metric.
                let estimate = backward_error(normar.into(), step.norm, residual);
                let relative = column.tolerances.relative(rhs_norm[j] * residual);
                // Either leg may end the column.
                furthest = furthest.max(estimate.min(relative));
                scope.trace(|| Iteration {
                    response: column.response,
                    iteration: column.iterations + spent,
                    relative_residual: relative,
                    backward_error: estimate,
                });
                let Some(asked) = trigger.ask(rhs_norm[j] * residual, estimate) else {
                    continue;
                };
                (solution.correction(j), Some(asked))
            };
            let audited = column.audit(bidiag, column.iterate(x))?;
            if asked.is_some_and(|asked| !trigger.ends_pass(asked, audited.stop)) {
                bidiag = audited.staged.resume();
                continue;
            }
            finite_entries(&audited.x)?;
            running[j] = None;
            let residual_norm = audited.staged.norm();
            if K == 1 || residual_norm.is_finite() {
                column.iterations += spent;
            }
            if audited.stop.converged() {
                let r;
                (r, bidiag) = audited.staged.into_residual();
                column.b = Cow::default();
                let gradient = column.relative(Magnitude::product(rhs_norm[j], normar));
                column.done = Some(LsmrResult {
                    true_residual: Some(r),
                    ..column.result(audited.x, residual_norm, gradient, audited.stop)
                });
            } else if K == 1 {
                return Ok(Some((audited, step.norm)));
            } else {
                bidiag = audited.staged.resume();
                if residual_norm.is_finite() {
                    column.measured = Some(audited.x);
                }
            }
        }
        if !ended {
            scope.converge(options.tol).estimate(furthest);
        }
        for (j, running) in running.iter_mut().enumerate() {
            let Some(Running {
                rule: Some(rule),
                stalled: stalled @ false,
                ..
            }) = running
            else {
                continue;
            };
            *stalled = rule.should_escalate(Progress {
                iteration: columns[j].iterations + spent,
                normal_eq_residual: recurrence.normar[j] / first[j],
            });
        }
    }
}

impl<'a> Column<'a> {
    /// A column not started yet, done if zero, or what is wrong with its right-hand side.
    fn new(
        operator: &dyn Operator,
        response: usize,
        RightHandSide {
            b, start, before, ..
        }: RightHandSide<'a>,
        tol: f64,
    ) -> Result<Self, String> {
        let finite_entry = |what: &str, v: &[f64]| {
            let entry = v.iter().copied().enumerate().find(|(_, v)| !v.is_finite());
            entry.map_or(Ok(()), |(index, value)| {
                Err(format!("{what} {index} must be finite, got {value}"))
            })
        };
        let (m, n) = (operator.nrows(), operator.ncols());
        if b.len() != m {
            return Err(format!(
                "length {} does not match operator row count {m}",
                b.len()
            ));
        }
        finite_entry("entry", &b)?;
        if let Some(x0) = &start {
            if x0.len() != n {
                return Err(format!(
                    "warm-start length {} does not match operator column count {n}",
                    x0.len()
                ));
            }
            finite_entry("warm-start entry", x0)?;
        }
        // `b` is finite entrywise, but its norm sets the tolerance and an ∞ there certifies anything.
        let b_norm = vec_norm(&b);
        if !b_norm.is_finite() {
            return Err(format!("norm must be finite, got {b_norm}"));
        }
        let mut column = Self {
            b,
            b_norm,
            reference: None,
            tolerances: Tolerances::new(b_norm, tol),
            start,
            measured: None,
            iterations: before,
            response,
            done: None,
        };
        if b_norm == 0.0 && column.start.is_none() {
            column.done = Some(column.result(vec![0.0; n], 0.0, 0.0, LsmrStopReason::ZeroRhs));
        }
        Ok(column)
    }

    /// What a pass starts from; a warm stream measures `b − A x`, not `b`.
    fn x(&self) -> Option<&[f64]> {
        self.measured.as_deref().or(self.start.as_deref())
    }

    /// [`x`](Self::x), for a result.
    fn take_x(&mut self) -> Option<Vec<f64>> {
        let start = || self.start.take().map(Cow::into_owned);
        self.measured.take().or_else(start)
    }

    /// Sets at the first start, from its `‖r‖` and `‖Âᵀr‖`, what is still open: the reference, and for
    /// `b = 0` the tolerances.
    fn refer(&mut self, norm: f64, gradient: Magnitude) {
        if self.reference.is_none_or(|metric| !metric.is_normal()) {
            self.reference = Some(gradient);
            if self.b_norm == 0.0 {
                self.tolerances = Tolerances::new(norm, self.tolerances.rel_tol());
            }
        }
    }

    /// `estimate / ‖Âᵀb‖`.
    fn relative(&self, estimate: Magnitude) -> f64 {
        let reference = self.reference.expect("set at the first start");
        debug_assert!(reference.is_normal(), "a zero α₁ returns before any report");
        (estimate / reference).to_f64()
    }

    /// A result after the iterations so far.
    fn result(
        &self,
        x: Vec<f64>,
        residual_norm: f64,
        normal_eq_residual: f64,
        stop_reason: LsmrStopReason,
    ) -> LsmrResult<'a> {
        LsmrResult {
            x,
            iterations: self.iterations,
            residual_norm,
            normal_eq_residual,
            stop_reason,
            true_residual: None,
            b: None,
            response: self.response,
        }
    }

    /// The column's result, with what its caller needs to go on.
    fn finish(mut self) -> LsmrResult<'a> {
        let mut result = self.done.take().expect("every column ran");
        result.stop_reason = (self.tolerances).verdict(result.stop_reason, result.residual_norm);
        LsmrResult {
            b: (!result.converged()).then_some(self.b),
            ..result
        }
    }

    /// Solves alone what a block leaves of the column. The metric may hardly show the error left: where
    /// that ends in a false convergence or an error [`of_the_run`], the column goes back to its `start`,
    /// with the rest of its budget.
    fn rest(
        &mut self,
        operator: &dyn Operator,
        preconditioner: &dyn Operator,
        options: MlsmrOptions<'_>,
        scope: &Scope<'_, LsmrScope>,
    ) -> Result<LsmrResult<'a>, SolveError> {
        let from_block = self.measured.is_some();
        let result = self.alone(operator, preconditioner, options, scope);
        let misled = match &result {
            Ok(result) => matches!(result.stop_reason, LsmrStopReason::FalseConvergence { .. }),
            Err(error) => of_the_run(error),
        };
        if !(from_block && misled) {
            return result;
        }
        self.measured = None;
        let again = self.alone(operator, preconditioner, options, scope)?;
        // Out of budget or misled again, it is no better than the first, but more budget could make it so.
        let settled = again.converged() || again.stop_reason == LsmrStopReason::Escalated;
        Ok(match result {
            Ok(result) if !settled => LsmrResult {
                iterations: again.iterations,
                stop_reason: match again.stop_reason {
                    LsmrStopReason::FalseConvergence { .. } => result.stop_reason,
                    ended => ended,
                },
                ..result
            },
            _ => again,
        })
    }

    /// The column's result where an interruption finds it outside a pass.
    fn interrupted(&mut self, operator: &dyn Operator, reason: Interruption) -> LsmrResult<'a> {
        let x = (self.take_x()).unwrap_or_else(|| vec![0.0; operator.ncols()]);
        self.result(x, f64::NAN, f64::NAN, LsmrStopReason::Interrupted(reason))
    }

    /// Solves the column by itself, from its `x`.
    fn alone(
        &mut self,
        operator: &dyn Operator,
        preconditioner: &dyn Operator,
        options: MlsmrOptions<'_>,
        scope: &Scope<'_, LsmrScope>,
    ) -> Result<LsmrResult<'a>, SolveError> {
        match self.run(operator, preconditioner, options, scope) {
            Err(SolveError::Interrupted(reason)) => Ok(self.interrupted(operator, reason)),
            result => result,
        }
    }

    /// [`alone`](Self::alone), with an interruption outside a pass as an error.
    fn run(
        &mut self,
        operator: &dyn Operator,
        preconditioner: &dyn Operator,
        options: MlsmrOptions<'_>,
        scope: &Scope<'_, LsmrScope>,
    ) -> Result<LsmrResult<'a>, SolveError> {
        // Before the stream's vectors: every column left comes here after a stop.
        scope.check()?;
        let local_size = options.local_size.unwrap_or(0);
        // A warm start vector must be formed in the stream to be measured.
        let mut staged = match self.x() {
            None => Staged::cold(operator, preconditioner, &self.b, self.b_norm, local_size),
            Some(x0) => {
                let staged = Staged::warm(operator, preconditioner, x0, &self.b, local_size)?;
                // Unlike `b`, the residual is computed: an ∞ entry norms to NaN, read as β₁ = 0 downstream.
                let norm = finite(staged.norm(), "warm-start residual norm")?;
                if norm == 0.0 {
                    let x = self.take_x().expect("measured above");
                    return Ok(self.result(x, 0.0, 0.0, LsmrStopReason::WarmStartExact));
                }
                staged
            }
        };
        if self.x().is_some() && self.b_norm > 0.0 && self.reference.is_none() {
            self.reference = Some(staged.metric_reference(&self.b, self.b_norm)?);
        }
        let (bidiag, step1) = staged.start()?;
        self.passes(bidiag, step1, options, scope)
    }

    /// Passes from `step1` until the column is done, restarting from any tolerance stop `b − A x`
    /// refutes.
    fn passes<B: Restart>(
        &mut self,
        mut bidiag: B,
        mut step1: BidiagStep<1>,
        options: MlsmrOptions<'_>,
        scope: &Scope<'_, LsmrScope>,
    ) -> Result<LsmrResult<'a>, SolveError> {
        // What the last refuted audit makes of the next pass's trigger.
        let (mut restarts, mut ratio) = (0, None);
        while step1.alpha.a != [[0.0]] {
            let refuted = pass(
                std::array::from_mut(self),
                bidiag,
                &step1,
                ratio,
                options,
                scope,
            )?;
            let Some((audited, metric_norm)) = refuted else {
                return Ok(self
                    .done
                    .take()
                    .expect("a pass returns the lone column it leaves"));
            };
            let Audited {
                x,
                staged,
                mut stop,
            } = audited;
            let LsmrStopReason::FalseConvergence {
                backward_error: Some(backward_error),
            } = stop
            else {
                // `‖b − A x‖` overflowed, which leaves no relative value to report.
                return Ok(self.result(x, f64::INFINITY, f64::NAN, stop));
            };
            let residual_norm = staged.norm();
            // Before a product that may be interrupted.
            self.measured = Some(x);
            (bidiag, step1) = staged.start()?;
            if restarts < MAX_RESTARTS {
                if self.iterations < options.maxiter {
                    restarts += 1;
                    // The first step measures the metric backward error `α₁ / ‖Â‖` of the same `r`
                    // (against the refuted pass's `‖Â‖` estimate):
                    // its ratio to the unpreconditioned one is a preconditioner's steady bias, which
                    // recurrence drift cannot fake.
                    ratio = Some(step1.alpha.a[0][0] / metric_norm / backward_error);
                    continue;
                }
                stop = LsmrStopReason::MaxIterations;
            }
            // The estimate is the refuted claim; the first step from the staged residual measures `x`.
            let normal_eq_residual = self.relative(step1.gradient());
            let x = self.take_x().expect("measured above");
            return Ok(self.result(x, residual_norm, normal_eq_residual, stop));
        }
        self.without_gradient(bidiag, step1.beta.a[0][0])
    }

    /// Ends at a start where `α₁ = 0`: a metric reporting no gradient at all may be hiding one
    /// outside itself.
    fn without_gradient<B: Restart>(
        &mut self,
        mut bidiag: B,
        residual_norm: f64,
    ) -> Result<LsmrResult<'a>, SolveError> {
        // No residual is staged here: `β₁` is the start's measured `‖r‖` and the hidden
        // gradient its `‖Aᵀr‖`, which are certified as an audit's are. An `‖Aᵀr‖` measured exactly
        // zero certifies without asking for `‖A‖₂`'s floor, which a zero `A` would fail.
        let hidden = bidiag.hidden_gradient(&self.b, self.b_norm)?;
        let (stop_reason, normal_eq_residual) = match hidden {
            None => {
                let backward_error = 0.0;
                let stop_reason = LsmrStopReason::NormalEquationTolerance { backward_error };
                (stop_reason, 0.0)
            }
            Some((gradient_per_unit_residual, unpreconditioned_reference)) => {
                let normar = Magnitude::product(residual_norm, gradient_per_unit_residual);
                let stop_reason = (self.tolerances)
                    .certify(residual_norm, || Ok((normar, bidiag.norm_floor()?)))?;
                // A zero `Aᵀb` (a warm start on `b = 0`) leaves no relative value.
                let relative = if unpreconditioned_reference.is_normal() {
                    (normar / unpreconditioned_reference).to_f64()
                } else {
                    f64::NAN
                };
                (stop_reason, relative)
            }
        };
        let x = (self.take_x()).unwrap_or_else(|| vec![0.0; bidiag.v().len()]);
        Ok(self.result(x, residual_norm, normal_eq_residual, stop_reason))
    }

    /// One `A` apply measures `r`; `Aᵀr` and the norm floor are measured if `r` alone falls short.
    fn audit<B: Bidiagonalization<K>, const K: usize>(
        &self,
        stream: B,
        x: Vec<f64>,
    ) -> Result<Audited<B, K>, SolveError> {
        let mut staged = stream.stage(&x, &self.b)?;
        let stop =
            (self.tolerances).certify(staged.norm(), || staged.unpreconditioned_gradient())?;
        Ok(Audited { x, staged, stop })
    }

    /// The pass's `x`: its `correction` to the `x` it started from.
    fn iterate(&self, mut correction: Vec<f64>) -> Vec<f64> {
        if let Some(base) = self.x() {
            let (x, base) = (correction.as_chunks_mut::<1>().0, base.as_chunks().0);
            zip_rows(x, base, |[x], [base]| [base + x]);
        }
        correction
    }
}

/// An audit's measurement of one `x`: `x`, the staged `b − A x`, and the stop if the run ended here.
struct Audited<B, const K: usize> {
    x: Vec<f64>,
    staged: Staged<B, K>,
    stop: LsmrStopReason,
}

/// Only an audit measures `x`, and a non-finite entry never recovers.
fn finite_entries(x: &[f64]) -> Result<(), SolveError> {
    match x.iter().copied().enumerate().find(|(_, v)| !v.is_finite()) {
        Some((index, value)) => Err(non_finite(format!("solution entry {index} ({value})"))),
        None => Ok(()),
    }
}

/// What every right-hand side of a call shares.
fn validate(
    operator: &dyn Operator,
    preconditioner: &dyn Operator,
    tol: f64,
) -> Result<(), SolveError> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(invalid_input(format!(
            "tolerance must be finite and nonnegative, got {tol}"
        )));
    }
    let n = operator.ncols();
    if preconditioner.nrows() != n || preconditioner.ncols() != n {
        return Err(invalid_input(format!(
            "preconditioner shape {}x{} must match operator column count {n}",
            preconditioner.nrows(),
            preconditioner.ncols(),
        )));
    }
    Ok(())
}

/// Every comparison against a non-finite value is false, so it reads as a breakdown downstream.
fn finite(value: f64, what: &str) -> Result<f64, SolveError> {
    if !value.is_finite() {
        return Err(non_finite(format!("{what} ({value})")));
    }
    Ok(value)
}

fn invalid_input(message: String) -> SolveError {
    SolveError::InvalidInput {
        context: "lsmr",
        message,
    }
}

fn non_finite(message: String) -> SolveError {
    SolveError::NonFinite {
        context: "lsmr",
        message,
    }
}
