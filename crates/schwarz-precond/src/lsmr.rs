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
mod recurrence;
#[cfg(test)]
mod tests;
mod trigger;
mod watch;

use std::borrow::Cow;
use std::cell::OnceCell;
use std::sync::Arc;

use inflight::pack::{with_width, Packing};

use crate::report::Iterate;
use crate::{
    Control, Iteration, Lsmr, MemBuffer, MemStack, Operator, Pack, PackMut, SolveError, Threads,
};
use basis::tolerance;
use bidiag::{BidiagStep, Bidiagonalization, ModifiedGolubKahan, Restart, Staged};
pub(crate) use kernels::map_add;
use kernels::{norm, normalize, zip_rows, Check};
use magnitude::Magnitude;
use recurrence::{backward_error, Recurrence, SolutionState, Tolerances, Verdict};
use trigger::{Next, Trigger};
use watch::Watch;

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
    /// estimate at any other.
    pub residual_norm: f64,
    /// The relative normal-equation residual. Usually the recurrence's estimate of
    /// `‖Âᵀ(b − A x)‖ / ‖Âᵀb‖`, in the `M⁻¹` metric when preconditioned; after a final refuted
    /// audit, that metric quantity measured at `x`; at an `α₁ = 0` start, the measured,
    /// unpreconditioned `‖Aᵀ(b − A x)‖ / ‖Aᵀb‖`. NaN where no relative value exists: a measured
    /// `‖b − A x‖` that is not finite, or an `α₁ = 0` start with `Aᵀb` not normal. It bounds the
    /// certified quantity in neither direction.
    pub normal_eq_residual: f64,
    /// Reason the solver stopped.
    pub stop_reason: LsmrStopReason,
    /// `b − A x` itself, present only where a tolerance stop recomputed it.
    pub true_residual: Option<Vec<f64>>,
    /// The right-hand side, set where [`mlsmr`] returns the result unconverged.
    b: Option<Cow<'a, [f64]>>,
}

impl<'a> LsmrResult<'a> {
    /// Whether the run stopped certified: a tolerance stop that survived its audits, a zero
    /// right-hand side, an exact start, or a pass that began at a zero normal-equation residual.
    pub fn converged(&self) -> bool {
        matches!(
            self.stop_reason,
            LsmrStopReason::ZeroRhs
                | LsmrStopReason::InitialNormalEquationResidualZero
                | LsmrStopReason::ResidualTolerance
                | LsmrStopReason::NormalEquationTolerance
                | LsmrStopReason::WarmStartExact
        )
    }

    /// The right-hand side to go on with from this `x`, under another preconditioner or a larger
    /// [`maxiter`](MlsmrOptions::maxiter), which counts the iterations so far; `None` if converged.
    /// If `b = 0`, the tolerance is then relative to this `x`'s residual. An `x` whose residual
    /// overflowed is no start: that one goes on from zero.
    pub fn resume(self) -> Option<RightHandSide<'a>> {
        Some(RightHandSide {
            b: self.b?,
            start: self.residual_norm.is_finite().then(|| self.x.into()),
            before: self.iterations,
        })
    }
}

/// Reason an LSMR solve stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LsmrStopReason {
    /// The right-hand side was exactly zero.
    ZeroRhs,
    /// The start's gradient vanished in the `M⁻¹` metric (`α₁ = 0`), and the measured
    /// `‖r‖` or `‖Aᵀr‖ / (ν‖r‖)` certifies the start itself.
    InitialNormalEquationResidualZero,
    /// A measured `‖rₖ‖ ≤ tol·‖b‖`; for a zero `b`, `tol·‖b − A x₀‖`, as no backward error below
    /// `1/κ(A)` exists there.
    ResidualTolerance,
    /// `‖Aᵀrₖ‖ / (ν ‖rₖ‖)` met the relative tolerance, certified by measured `rₖ` and `Aᵀrₖ`, with
    /// `ν ≤ ‖A‖₂` the [`norm_floor`](crate::Operator::norm_floor).
    NormalEquationTolerance,
    /// The iteration budget was exhausted before convergence.
    MaxIterations,
    /// The warm start already solved the system: `b − A x0` was exactly zero.
    WarmStartExact,
    /// A tolerance stop, and each restart from it, refuted by its audit: the measured `‖b − A x‖`
    /// and `‖Aᵀ(b − A x)‖ / (ν ‖b − A x‖)`, with `ν` the [`norm_floor`](crate::Operator::norm_floor),
    /// both missed the tolerance, or `‖b − A x‖` was not finite; or an `α₁ = 0` start whose hidden
    /// gradient misses it.
    FalseConvergence,
    /// The [`EscalationHandler`] requested a handoff to a stronger preconditioner.
    Escalated,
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

/// In words, as a log line names the rule: "residual ratio above 0.7 for 4 iterations".
impl std::fmt::Display for Staleness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { window, threshold } = self;
        let plural = if *window == 1 { "" } else { "s" };
        write!(
            f,
            "residual ratio above {threshold} for {window} iteration{plural}"
        )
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
    /// a [`resume`](LsmrResult::resume) included. One that waits for others to escalate spends its own.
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
}

impl<'a> RightHandSide<'a> {
    /// `b`, started at zero. An owned one is freed as soon as its measured residual replaces it.
    #[must_use]
    pub fn new(b: impl Into<Cow<'a, [f64]>>) -> Self {
        Self {
            b: b.into(),
            start: None,
            before: 0,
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

/// Preconditioned LSMR with `M ≈ AᵀA`, one `M⁻¹` apply per iteration: solves `min ‖b − A x‖₂` for each
/// `b` of `rhs`, one result each, in their order.
///
/// Several share Krylov spaces, which on a hard problem takes fewer iterations than one space each. So
/// an `x` depends on the other right-hand sides, within `tol`, but not on the number of threads.
///
/// `M⁻¹` must be symmetric positive semidefinite; it may be singular. The correction to the start
/// stays in `range M⁻¹`, so the run can reach a least-squares solution for every `b` iff
/// `ker M⁻¹ ∩ range Aᵀ = {0}`: a kernel inside `ker A` is harmless. Where that fails, some `b` lead
/// to a point where `M⁻¹Aᵀr` vanishes but `Aᵀr` does not. If the measured `r` and `Aᵀr` there (in
/// the audits, or the `α₁ = 0` start's hidden-gradient check) miss the tolerance, the run does not
/// report converged.
///
/// `control` may interrupt the call, and hears it as [`Lsmr`] says; [`Control::default`] does
/// neither.
///
/// # Errors
/// An error on one right-hand side is the call's, which then returns no results. Input is checked
/// before the first iteration. An interrupted call ends in [`SolveError::Interrupted`].
pub fn mlsmr<'a>(
    operator: &dyn Operator,
    rhs: Vec<RightHandSide<'a>>,
    preconditioner: &dyn Operator,
    options: MlsmrOptions<'_>,
    control: Control<'_, Lsmr>,
) -> Result<Vec<LsmrResult<'a>>, SolveError> {
    validate(operator, preconditioner, options.tol)?;
    let root = Lsmr {
        n: operator.ncols(),
        columns: rhs.len(),
        tol: options.tol,
        maxiter: options.maxiter,
        warm: rhs.iter().any(|rhs| rhs.start.is_some()),
    };
    inflight::try_run(control, root, |scope| {
        let watch = &Watch::new(scope, options, rhs.len());
        let new = |j, rhs, _| {
            watch.check()?;
            let named = |what| invalid_input(format!("right-hand side {j}: {what}"));
            Column::new(operator, j, rhs, options.tol).map_err(named)
        };
        let columns = Threads::All.schedule(1).map(rhs, new);
        let mut columns = columns.into_iter().collect::<Result<Vec<_>, _>>()?;
        let mut rest = &mut columns[..];
        let packs = Packing::even().packs(rest.len());
        let split = packs.filter_map(|(width, _)| rest.split_off_mut(..width));
        let mut blocks = split.collect::<Vec<_>>();
        Threads::All.try_for_each_item(&mut blocks[..], |_, block| {
            let solved = with_width!(block.len(), K => match block.as_chunks_mut::<K>().0 {
                [block] if K > 1 => together(operator, preconditioner, block, watch),
                _ => Ok(()),
            });
            match solved {
                // An overflow of the block need not be one of its columns, which go on alone.
                Err(SolveError::NonFinite { .. }) => Ok(()),
                solved => solved,
            }
        })?;
        let finish = |_, column: Column<'a>, _| column.finish(operator, preconditioner, watch);
        let results = Threads::All.schedule(1).map(columns, finish);
        let results = results.into_iter().collect::<Result<_, _>>()?;
        watch.tell();
        Ok(results)
    })
}

/// One pass of the block, on the columns whose gradient it reads.
fn together<const K: usize>(
    operator: &dyn Operator,
    preconditioner: &dyn Operator,
    columns: &mut [Column<'_>; K],
    watch: &Watch<'_>,
) -> Result<(), SolveError> {
    // Zero start vectors need no stream.
    let zero = |column: &Column<'_>| column.x().is_none() && column.b_norm == 0.0;
    if columns.iter().all(zero) {
        return Ok(());
    }
    let check: Check = &|| watch.check();
    let local_size = watch.options.local_size.unwrap_or(0);
    let mut stream =
        ModifiedGolubKahan::<_, _, K>::new(operator, preconditioner, local_size, check);
    for column in columns.iter_mut().filter(|column| column.x().is_some()) {
        column.reference = Some(stream.metric_reference(&column.b, column.b_norm)?);
    }
    let columns_of = columns.each_ref();
    let step1 = stream.start_columns(
        columns_of.map(|column| &*column.b),
        columns_of.map(|column| column.x()),
    )?;
    pass(columns, stream, &step1, None, watch)?;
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
    /// Its place in the call.
    at: usize,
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
/// budget or escalation rule ends it, is done. One whose stop is refuted goes on from the `x` measured:
/// a lone one is returned with its stream and the `‖Â‖` estimate. Any other, as after an error, is left
/// as it came.
fn pass<B: Bidiagonalization<K>, const K: usize>(
    columns: &mut [Column<'_>; K],
    mut bidiag: B,
    step1: &BidiagStep<K>,
    ratio: Option<f64>,
    watch: &Watch<'_>,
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
                rule: watch.options.escalation.map(EscalationPolicy::handler),
                stalled: false,
            }
        })
    });
    // Each column's `x` at the pass's start, for a listener to add the correction to.
    let starts: [OnceCell<Option<Arc<[f64]>>>; K] = std::array::from_fn(|_| OnceCell::new());
    let mut spent = 0;
    loop {
        // One that has not stalled yet still gains, in a space all share, so the block goes on for it.
        let escalated = running.iter().flatten().all(|running| running.stalled);
        for j in 0..K {
            if running[j].is_none() {
                continue;
            }
            let column = &mut columns[j];
            let stop_reason = if column.iterations + spent >= watch.options.maxiter {
                LsmrStopReason::MaxIterations
            } else if escalated {
                LsmrStopReason::Escalated
            } else {
                continue;
            };
            let x = column.iterate(solution.last_correction(j));
            finite_entries(&x)?;
            running[j] = None;
            column.iterations += spent;
            let residual_norm = rhs_norm[j] * recurrence.residual[j];
            let gradient = column.relative(Magnitude::product(rhs_norm[j], recurrence.normar[j]));
            let result = column.result(x, residual_norm, gradient, stop_reason);
            column.end::<K>(result, watch);
        }
        if running.iter().all(Option::is_none) {
            return Ok(None);
        }
        let step = bidiag.step()?;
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
        // The tolerance test catches breakdown when the estimates collapse.
        // `‖b‖` cancels from the backward error in the metric.
        let estimates: [f64; K] = std::array::from_fn(|j| {
            let (residual, normar) = (recurrence.residual[j], recurrence.normar[j]);
            backward_error(normar.into(), step.norm, residual)
        });
        if !ended {
            let read = running.iter().enumerate().filter_map(|(j, running)| {
                let trigger = &running.as_ref()?.trigger;
                Some((columns[j].at, trigger.calibrated(estimates[j])))
            });
            watch.read(spent, read);
            for (j, running) in running.iter().enumerate() {
                let Some(Running { trigger, .. }) = running else {
                    continue;
                };
                let column = &columns[j];
                watch.iterated(|| {
                    let start = starts[j].get_or_init(|| column.x().map(Arc::from));
                    let (start, correction) = (start.clone(), solution.corrections().clone());
                    let x = move || {
                        let mut x: Vec<f64> = correction.iter().map(|x| x[j]).collect();
                        if let Some(start) = &start {
                            x.iter_mut().zip(&start[..]).for_each(|(x, x0)| *x += x0);
                        }
                        x
                    };
                    let normar = Magnitude::product(rhs_norm[j], recurrence.normar[j]);
                    Iteration {
                        column: column.at,
                        iteration: column.iterations + spent,
                        residual_norm: rhs_norm[j] * recurrence.residual[j],
                        normal_eq: column.relative(normar),
                        backward_error: trigger.calibrated(estimates[j]),
                        x: Iterate(Arc::new(x)),
                    }
                });
            }
        }
        for j in 0..K {
            let Some(Running { trigger, .. }) = &mut running[j] else {
                continue;
            };
            let column = &mut columns[j];
            let next = if ended {
                Next::ExitAudit
            } else {
                trigger.ask(rhs_norm[j] * recurrence.residual[j], estimates[j])
            };
            let (x, asked) = match next {
                Next::Continue => continue,
                Next::Audit(asked) => (solution.correction(j), Some(asked)),
                Next::ExitAudit => (solution.last_correction(j), None),
            };
            let audited = column.audit(bidiag, column.iterate(x))?;
            let verdict = audited.verdict.as_ref();
            let (iteration, norm) = (column.iterations + spent, audited.staged.norm());
            watch.audited(column.at, iteration, norm, verdict);
            if asked.is_some_and(|asked| !trigger.ends_pass(asked, verdict)) {
                bidiag = audited.staged.resume();
                continue;
            }
            finite_entries(&audited.x)?;
            running[j] = None;
            if K == 1 || audited.verdict.is_some() {
                column.iterations += spent;
            }
            if let Some(Verdict::Certified(stop_reason)) = audited.verdict {
                let residual_norm = audited.staged.norm();
                let r;
                (r, bidiag) = audited.staged.into_residual();
                column.b = Cow::default();
                let gradient =
                    column.relative(Magnitude::product(rhs_norm[j], recurrence.normar[j]));
                let result = LsmrResult {
                    true_residual: Some(r),
                    ..column.result(audited.x, residual_norm, gradient, stop_reason)
                };
                column.end::<K>(result, watch);
            } else if K == 1 {
                return Ok(Some((audited, step.norm)));
            } else {
                bidiag = audited.staged.resume();
                if audited.verdict.is_some() {
                    column.measured = Some(audited.x);
                }
            }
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
    /// A column not started yet, or what is wrong with its right-hand side.
    fn new(
        operator: &dyn Operator,
        at: usize,
        RightHandSide { b, start, before }: RightHandSide<'a>,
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
        Ok(Self {
            at,
            b,
            b_norm,
            reference: None,
            tolerances: Tolerances::new(b_norm, tol),
            start,
            measured: None,
            iterations: before,
            done: None,
        })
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
        }
    }

    /// Ends the column in a pass of `K`. A lone one's result is final only once [`rest`](Self::rest)
    /// has taken it.
    fn end<const K: usize>(&mut self, result: LsmrResult<'a>, watch: &Watch<'_>) {
        if K > 1 {
            watch.stopped(self.at, &result);
        }
        self.done = Some(result);
    }

    /// The column's result, with what its caller needs to go on.
    fn finish(
        mut self,
        operator: &dyn Operator,
        preconditioner: &dyn Operator,
        watch: &Watch<'_>,
    ) -> Result<LsmrResult<'a>, SolveError> {
        let result = match self.done.take() {
            Some(done) => done,
            None => {
                let result = self.rest(operator, preconditioner, watch)?;
                watch.stopped(self.at, &result);
                result
            }
        };
        Ok(LsmrResult {
            b: (!result.converged()).then_some(self.b),
            ..result
        })
    }

    /// Solves alone what a block leaves of the column. The metric may hardly show the error left: where
    /// that ends in a false convergence or an overflow, the column goes back to its `start`, with the
    /// rest of its budget.
    fn rest(
        &mut self,
        operator: &dyn Operator,
        preconditioner: &dyn Operator,
        watch: &Watch<'_>,
    ) -> Result<LsmrResult<'a>, SolveError> {
        let from_block = self.measured.is_some();
        let result = self.alone(operator, preconditioner, watch);
        let misled = match &result {
            Ok(result) => result.stop_reason == LsmrStopReason::FalseConvergence,
            Err(error) => matches!(error, SolveError::NonFinite { .. }),
        };
        if !(from_block && misled) {
            return result;
        }
        self.measured = None;
        let again = self.alone(operator, preconditioner, watch)?;
        // Out of budget or misled again, it is no better than the first.
        let settled = again.converged() || again.stop_reason == LsmrStopReason::Escalated;
        Ok(match result {
            Ok(result) if !settled => LsmrResult {
                iterations: again.iterations,
                ..result
            },
            _ => again,
        })
    }

    /// Solves the column by itself, from its `x`.
    fn alone(
        &mut self,
        operator: &dyn Operator,
        preconditioner: &dyn Operator,
        watch: &Watch<'_>,
    ) -> Result<LsmrResult<'a>, SolveError> {
        // Before the stream's vectors: a stop reaches every column left.
        watch.check()?;
        let check: Check = &|| watch.check();
        let local_size = watch.options.local_size.unwrap_or(0);
        let stream =
            || ModifiedGolubKahan::<_, _, 1>::new(operator, preconditioner, local_size, check);
        // A zero start vector needs no stream; a warm one must be formed in the stream to be measured.
        let staged = match self.x() {
            None => (self.b_norm > 0.0).then(|| Staged::cold(stream(), &self.b, self.b_norm)),
            Some(x0) => {
                let staged = stream().stage(x0, &self.b)?;
                // Unlike `b`, the residual is computed: an ∞ entry norms to NaN, read as β₁ = 0 downstream.
                let norm = finite(staged.norm(), "warm-start residual norm")?;
                (norm > 0.0).then_some(staged)
            }
        };
        let Some(mut staged) = staged else {
            let (x, stop_reason) = match self.take_x() {
                Some(x0) => (x0, LsmrStopReason::WarmStartExact),
                None => (vec![0.0; operator.ncols()], LsmrStopReason::ZeroRhs),
            };
            return Ok(self.result(x, 0.0, 0.0, stop_reason));
        };
        if self.x().is_some() && self.b_norm > 0.0 && self.reference.is_none() {
            self.reference = Some(staged.metric_reference(&self.b, self.b_norm)?);
        }
        let (bidiag, step1) = staged.start()?;
        self.passes(bidiag, step1, watch)
    }

    /// Passes from `step1` until the column is done, restarting from any tolerance stop `b − A x`
    /// refutes.
    fn passes<B: Restart>(
        &mut self,
        mut bidiag: B,
        mut step1: BidiagStep<1>,
        watch: &Watch<'_>,
    ) -> Result<LsmrResult<'a>, SolveError> {
        // What the last refuted audit makes of the next pass's trigger.
        let (mut restarts, mut ratio) = (0, None);
        while step1.alpha.a != [[0.0]] {
            let refuted = pass(std::array::from_mut(self), bidiag, &step1, ratio, watch)?;
            let Some((Audited { x, staged, verdict }, metric_norm)) = refuted else {
                return Ok(self
                    .done
                    .take()
                    .expect("a pass returns the lone column it leaves"));
            };
            let residual_norm = staged.norm();
            // A non-finite `‖b − A x‖` leaves no relative value to report.
            let mut normal_eq_residual = f64::NAN;
            if let Some(Verdict::Refuted { backward_error }) = verdict {
                (bidiag, step1) = staged.start()?;
                if restarts < MAX_RESTARTS && self.iterations < watch.options.maxiter {
                    restarts += 1;
                    self.measured = Some(x);
                    // The first step measures the metric backward error `α₁ / ‖Â‖` of the same `r`
                    // (against the refuted pass's `‖Â‖` estimate):
                    // its ratio to the unpreconditioned one is a preconditioner's steady bias, which
                    // recurrence drift cannot fake.
                    ratio = Some(step1.alpha.a[0][0] / metric_norm / backward_error);
                    continue;
                }
                // The estimate is the refuted claim; the first step from the staged residual
                // measures `x`.
                normal_eq_residual = self.relative(step1.gradient());
            }
            let stop_reason = LsmrStopReason::FalseConvergence;
            return Ok(self.result(x, residual_norm, normal_eq_residual, stop_reason));
        }
        self.without_gradient(bidiag, step1.beta.a[0][0], watch)
    }

    /// Ends at a start where `α₁ = 0`: a metric reporting no gradient at all may be hiding one
    /// outside itself.
    fn without_gradient<B: Restart>(
        &mut self,
        mut bidiag: B,
        residual_norm: f64,
        watch: &Watch<'_>,
    ) -> Result<LsmrResult<'a>, SolveError> {
        // No residual is staged here: `β₁` is the start's measured `‖r‖` and the hidden
        // gradient its `‖Aᵀr‖`, which go to the audits' verdict. An `‖Aᵀr‖` measured exactly
        // zero certifies without asking for `‖A‖₂`'s floor, which a zero `A` would fail.
        let (converged, normal_eq_residual) = match bidiag.hidden_gradient(&self.b, self.b_norm)? {
            None => (true, 0.0),
            Some((gradient_per_unit_residual, unpreconditioned_reference)) => {
                let normar = Magnitude::product(residual_norm, gradient_per_unit_residual);
                let verdict = (self.tolerances)
                    .certify(residual_norm, || Ok((normar, bidiag.norm_floor()?)))?;
                watch.audited(self.at, self.iterations, residual_norm, verdict.as_ref());
                // A zero `Aᵀb` (a warm start on `b = 0`) leaves no relative value.
                let relative = if unpreconditioned_reference.is_normal() {
                    (normar / unpreconditioned_reference).to_f64()
                } else {
                    f64::NAN
                };
                (matches!(verdict, Some(Verdict::Certified(_))), relative)
            }
        };
        let stop_reason = if converged {
            LsmrStopReason::InitialNormalEquationResidualZero
        } else {
            LsmrStopReason::FalseConvergence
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
        let verdict =
            (self.tolerances).certify(staged.norm(), || staged.unpreconditioned_gradient())?;
        Ok(Audited { x, staged, verdict })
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

/// An audit's measurement of one `x`: `x`, the staged `b − A x`, and its verdict where `‖b − A x‖`
/// is finite.
struct Audited<B, const K: usize> {
    x: Vec<f64>,
    staged: Staged<B, K>,
    verdict: Option<Verdict>,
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
