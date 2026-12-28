//! LSMR for `min ‖b − A x‖₂`; [`mlsmr`] with [`IdentityOp`] is unpreconditioned.
//!
//! [`block_mlsmr`] shares a Krylov space among several columns. A block only gets its columns further
//! for less: each is certified by its own audits, and one that the block does not finish goes on alone
//! as [`mlsmr`] would from where the block left it. One [`pass`] serves both.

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

use crate::report::{Interleaved, Iterate};
use crate::{Iteration, MemBuffer, MemStack, Operator, Pack, PackMut, SolveError, Threads};
use basis::tolerance;
use bidiag::{Asked, BidiagStep, Bidiagonalization, ModifiedGolubKahan, Restart, Staged};
use kernels::{norm, normalize, zip_rows};
use magnitude::Magnitude;
use recurrence::{backward_error, Recurrence, SolutionState, Tolerances, Verdict};
use trigger::{Next, Trigger};
use watch::{Checked, Hears, Watch};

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

/// Result of an LSMR solve.
#[must_use]
pub struct LsmrResult {
    /// Solution vector.
    pub x: Vec<f64>,
    /// Total number of iterations performed.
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
}

impl LsmrResult {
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
    /// 1-based index of the iteration just completed.
    pub iteration: usize,
    /// The recurrence's estimate of `‖Âᵀrₖ‖` relative to this pass's first `‖Âᵀr‖`, `α₁β₁`: a
    /// restarted pass reports its drop from its own start, unlike
    /// [`LsmrResult::normal_eq_residual`].
    pub normal_eq_residual: f64,
}

/// Immutable factory for per-run escalation state.
pub trait EscalationPolicy: Send + Sync {
    /// A handler holding this policy's per-run state.
    fn handler(&self) -> Box<dyn EscalationHandler>;
}

/// Mutable escalation state for one solve run.
pub trait EscalationHandler {
    /// Whether to hand off now.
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

/// Optional behaviors for [`mlsmr`].
#[derive(Clone, Copy, Default)]
pub struct MlsmrOptions<'a> {
    /// Hands off to a stronger preconditioner mid-run; see [`EscalationPolicy`].
    pub escalation: Option<&'a dyn EscalationPolicy>,
    /// Local reorthogonalization window; `None` disables it.
    pub local_size: Option<usize>,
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

/// Preconditioned LSMR with `M ≈ AᵀA`, one `M⁻¹` apply per iteration.
///
/// `M⁻¹` must be symmetric positive semidefinite; it may be singular. The correction to the start
/// stays in `range M⁻¹`, so the run can reach a least-squares solution for every `b` iff
/// `ker M⁻¹ ∩ range Aᵀ = {0}`: a kernel inside `ker A` is harmless. Where that fails, some `b` lead
/// to a point where `M⁻¹Aᵀr` vanishes but `Aᵀr` does not. If the measured `r` and `Aᵀr` there (in
/// the audits, or the `α₁ = 0` start's hidden-gradient check) miss the tolerance, the run does not
/// report converged.
///
/// The run spends at most `maxiter` iterations. With a `start` x₀ it solves for the correction
/// to x₀; tolerances stay relative to `‖b‖` (`‖b − A x₀‖` if `b = 0`).
pub fn mlsmr<A: Operator + ?Sized, M: Operator + ?Sized>(
    operator: &A,
    b: &[f64],
    preconditioner: &M,
    tol: f64,
    maxiter: usize,
    start: Option<&[f64]>,
    options: MlsmrOptions<'_>,
) -> Result<LsmrResult, SolveError> {
    let b = Cow::Borrowed(b);
    let rhs = RightHandSide { b, start, maxiter };
    plain(|control| mlsmr_with(operator, rhs, preconditioner, tol, options, control))
}

/// Runs a plain entry point's `call`: its log goes to `tracing` under the target `schwarz_precond`
/// where the `tracing` feature is on and a subscriber keeps anything of it, else nothing hears it.
fn plain<R>(call: impl FnOnce(inflight::Control<'_, crate::Lsmr>) -> R) -> R {
    #[cfg(feature = "tracing")]
    return call(inflight::Control::listening(&inflight::log::Spans::new(
        "schwarz_precond",
    )));
    #[cfg(not(feature = "tracing"))]
    call(inflight::Control::default())
}

/// As [`mlsmr`], under `control`: what may interrupt the run, asked before each product with an
/// operator, and what hears it, an [`Lsmr`](crate::Lsmr) scope with its convergence, audits,
/// hand-off and stop.
///
/// # Errors
/// [`mlsmr`]'s, or [`SolveError::Interrupted`].
pub fn mlsmr_with<A: Operator + ?Sized, M: Operator + ?Sized>(
    operator: &A,
    rhs: RightHandSide<'_>,
    preconditioner: &M,
    tol: f64,
    options: MlsmrOptions<'_>,
    control: inflight::Control<'_, crate::Lsmr>,
) -> Result<LsmrResult, SolveError> {
    let root = crate::Lsmr::of(operator, std::slice::from_ref(&rhs), tol);
    inflight::try_run(control, root, |scope| {
        let (operator, preconditioner) = (
            &Checked::new(operator, scope),
            &Checked::new(preconditioner, scope),
        );
        let watch = Watch::new(scope, tol, 1);
        let mut column = Column::new(operator, preconditioner, rhs, tol)?.heard(&watch, 0);
        let result = column.alone(operator, preconditioner, options)?;
        watch.stopped(0, &result);
        Ok(result)
    })
}

/// One column of [`block_mlsmr`].
#[derive(Clone, Debug)]
pub struct RightHandSide<'a> {
    /// The right-hand side; an owned one can give its storage to [`LsmrResult::true_residual`].
    pub b: Cow<'a, [f64]>,
    /// Where to start; `None` is zero.
    pub start: Option<&'a [f64]>,
    /// Iterations to spend at most, those of a block it shares included.
    pub maxiter: usize,
}

/// [`mlsmr`] on any number of columns, each result audited as `mlsmr`'s is.
///
/// Columns share Krylov spaces, which on a hard problem takes fewer iterations than one space each.
/// So a column's `x` depends on the others, within `tol`, but not on the number of threads.
/// `local_size` is [`MlsmrOptions::local_size`], in blocks of columns. An error of one column is the
/// call's.
pub fn block_mlsmr(
    operator: &dyn Operator,
    columns: Vec<RightHandSide<'_>>,
    preconditioner: &dyn Operator,
    tol: f64,
    local_size: Option<usize>,
) -> Result<Vec<LsmrResult>, SolveError> {
    plain(|control| block_mlsmr_with(operator, columns, preconditioner, tol, local_size, control))
}

/// As [`block_mlsmr`], under `control`, as [`mlsmr_with`] is: one [`Lsmr`](crate::Lsmr) scope, whose
/// convergence is that of the column furthest from `tol`.
///
/// # Errors
/// [`block_mlsmr`]'s, or [`SolveError::Interrupted`].
pub fn block_mlsmr_with(
    operator: &dyn Operator,
    columns: Vec<RightHandSide<'_>>,
    preconditioner: &dyn Operator,
    tol: f64,
    local_size: Option<usize>,
    control: inflight::Control<'_, crate::Lsmr>,
) -> Result<Vec<LsmrResult>, SolveError> {
    let root = crate::Lsmr::of(operator, &columns, tol);
    inflight::try_run(control, root, |scope| {
        let (operator, preconditioner) = (
            &Checked::new(operator, scope),
            &Checked::new(preconditioner, scope),
        );
        let watch = Watch::new(scope, tol, columns.len());
        let results = blocks(operator, columns, preconditioner, tol, local_size, &watch)?;
        for (column, result) in results.iter().enumerate() {
            watch.stopped(column, result);
        }
        Ok(results)
    })
}

/// [`block_mlsmr`]'s run, heard by `watch`.
fn blocks(
    operator: &dyn Operator,
    columns: Vec<RightHandSide<'_>>,
    preconditioner: &dyn Operator,
    tol: f64,
    local_size: Option<usize>,
    watch: &dyn Hears,
) -> Result<Vec<LsmrResult>, SolveError> {
    let new = |at, rhs, _| {
        watch.check()?;
        Ok::<_, SolveError>(Column::new(operator, preconditioner, rhs, tol)?.heard(watch, at))
    };
    let columns = Threads::All.schedule(1).map(columns, new);
    let mut columns = columns.into_iter().collect::<Result<Vec<_>, _>>()?;
    let mut rest = &mut columns[..];
    let packs = Packing::even().packs(rest.len());
    let split = packs.filter_map(|(width, _)| rest.split_off_mut(..width));
    let mut blocks = split.collect::<Vec<_>>();
    Threads::All.try_for_each_item(&mut blocks[..], |_, block| {
        let solved = with_width!(block.len(), K => match block.as_chunks_mut::<K>().0 {
            [block] if K > 1 => {
                together(operator, preconditioner, block, local_size, Asked(Some(watch)))
            }
            _ => Ok(()),
        });
        match solved {
            // An overflow of the block need not be one of its columns, which go on alone.
            Err(SolveError::NonFinite { .. }) => Ok(()),
            solved => solved,
        }
    })?;
    let options = MlsmrOptions {
        escalation: None,
        local_size,
    };
    let finish = |_, column: Column<'_>, _| column.finish(operator, preconditioner, options);
    let results = Threads::All.schedule(1).map(columns, finish);
    results.into_iter().collect()
}

/// One pass of the block, on the columns whose gradient it reads.
fn together<const K: usize>(
    operator: &dyn Operator,
    preconditioner: &dyn Operator,
    columns: &mut [Column<'_>; K],
    local_size: Option<usize>,
    asked: Asked<'_>,
) -> Result<(), SolveError> {
    // Zero start vectors need no stream.
    let zero = |column: &Column<'_>| column.x.is_none() && column.b_norm == 0.0;
    if columns.iter().all(zero) {
        return Ok(());
    }
    let local_size = local_size.unwrap_or(0);
    let mut stream =
        ModifiedGolubKahan::<_, _, K>::new(operator, preconditioner, local_size, asked);
    for column in columns.iter_mut().filter(|column| column.x.is_some()) {
        column.reference = Some(stream.metric_reference(&column.b, column.b_norm)?);
    }
    let columns_of = columns.each_ref();
    let step1 = stream.start_columns(
        columns_of.map(|column| &*column.b),
        columns_of.map(|column| column.x.as_deref()),
    )?;
    pass(columns, stream, &step1, None, None)?;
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
    start: Option<&'a [f64]>,
    /// What a pass starts from, `start` or a measured `x`; a warm stream measures `b − A x`, not `b`.
    x: Option<Cow<'a, [f64]>>,
    maxiter: usize,
    iterations: usize,
    done: Option<LsmrResult>,
    /// What hears it, and as which column; nothing in a run without a scope.
    heard: Option<(&'a dyn Hears, usize)>,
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
    escalation: Option<&dyn EscalationPolicy>,
) -> Result<Option<(Audited<B, K>, f64)>, SolveError> {
    // A pass reports its drop from its own ζ̄₀, so a restarted one needs a handler that agrees.
    let mut rule = escalation.map(EscalationPolicy::handler);
    let mut recurrence = Recurrence::start(step1);
    let mut solution = SolutionState::init(bidiag.v());
    // The recurrence's `‖r‖` and `‖Âᵀr‖` are for `b / β₁`.
    let (rhs_norm, first) = (step1.beta.norms(), recurrence.normar);
    // A column is in the pass while it has a trigger. A block drops directions this small beside its
    // largest, which leaves only a projection of a gradient below: such a column stays out.
    let mut triggers: [_; K] = std::array::from_fn(|j| {
        (first[j] > tolerance(K) * step1.norm).then(|| {
            columns[j].refer(rhs_norm[j], Magnitude::product(first[j], rhs_norm[j]));
            Trigger::new(columns[j].tolerances, ratio, K)
        })
    });
    // Each column's `x` at the pass's start, for a listener to add the correction to.
    let starts: [OnceCell<Option<Arc<[f64]>>>; K] = std::array::from_fn(|_| OnceCell::new());
    let mut spent = 0;
    loop {
        for j in 0..K {
            if triggers[j].is_none() {
                continue;
            }
            let column = &mut columns[j];
            let iterations = column.iterations + spent;
            let progress = Progress {
                iteration: iterations,
                normal_eq_residual: recurrence.normar[j] / first[j],
            };
            let rule = rule.as_mut().filter(|_| spent > 0);
            let escalated = rule.is_some_and(|rule| rule.should_escalate(progress));
            let stop_reason = if iterations >= column.maxiter {
                LsmrStopReason::MaxIterations
            } else if escalated {
                column.hears(|watch, _| watch.hand_off(iterations));
                LsmrStopReason::Escalated
            } else {
                continue;
            };
            let x = column.iterate(solution.last_correction(j));
            finite_entries(&x)?;
            triggers[j] = None;
            let gradient = Magnitude::product(rhs_norm[j], recurrence.normar[j]);
            column.done = Some(LsmrResult {
                x,
                iterations,
                residual_norm: rhs_norm[j] * recurrence.residual[j],
                normal_eq_residual: column.relative(gradient),
                stop_reason,
                true_residual: None,
            });
        }
        if triggers.iter().all(Option::is_none) {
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
        for j in 0..K {
            let Some(trigger) = &mut triggers[j] else {
                continue;
            };
            let column = &mut columns[j];
            let (residual, normar) = (recurrence.residual[j], recurrence.normar[j]);
            let next = if ended {
                Next::ExitAudit
            } else {
                // The tolerance test catches breakdown when the estimates collapse.
                // `‖b‖` cancels from the backward error in the metric.
                let estimate = backward_error(normar.into(), step.norm, residual);
                column.hears(|watch, at| {
                    let backward_error = trigger.calibrated(estimate);
                    watch.read(at, backward_error);
                    watch.iterated(&|| {
                        let start = starts[j].get_or_init(|| column.x.as_deref().map(Arc::from));
                        let correction: Arc<dyn Interleaved> = solution.corrections().clone();
                        Iteration {
                            column: at,
                            iteration: column.iterations + spent,
                            residual: rhs_norm[j] * residual,
                            normal_eq: column.relative(Magnitude::product(rhs_norm[j], normar)),
                            backward_error,
                            x: Iterate {
                                start: start.clone(),
                                correction,
                                at: j,
                            },
                        }
                    });
                });
                trigger.ask(rhs_norm[j] * residual, estimate)
            };
            let (x, asked) = match next {
                Next::Continue => continue,
                Next::Audit(asked) => (solution.correction(j), Some(asked)),
                Next::ExitAudit => (solution.last_correction(j), None),
            };
            let audited = column.audit(bidiag, column.iterate(x))?;
            column.hears(|watch, at| {
                let iteration = column.iterations + spent;
                watch.audited(
                    at,
                    iteration,
                    audited.staged.norm(),
                    audited.verdict.as_ref(),
                );
            });
            let verdict = audited.verdict.as_ref();
            if asked.is_some_and(|asked| !trigger.ends_pass(asked, verdict)) {
                bidiag = audited.staged.resume();
                continue;
            }
            finite_entries(&audited.x)?;
            triggers[j] = None;
            let iterations = column.iterations + spent;
            if let Some(Verdict::Certified(stop_reason)) = audited.verdict {
                let residual_norm = audited.staged.norm();
                let r;
                (r, bidiag) = audited.staged.into_residual(std::mem::take(&mut column.b));
                column.done = Some(LsmrResult {
                    x: audited.x,
                    iterations,
                    residual_norm,
                    normal_eq_residual: column.relative(Magnitude::product(rhs_norm[j], normar)),
                    stop_reason,
                    true_residual: Some(r),
                });
            } else if K == 1 {
                column.iterations = iterations;
                return Ok(Some((audited, step.norm)));
            } else {
                bidiag = audited.staged.resume();
                if audited.verdict.is_some() {
                    (column.iterations, column.x) = (iterations, Some(Cow::Owned(audited.x)));
                }
            }
        }
    }
}

impl<'a> Column<'a> {
    /// A column not started yet, its inputs checked.
    fn new<A: Operator + ?Sized, M: Operator + ?Sized>(
        operator: &A,
        preconditioner: &M,
        RightHandSide { b, start, maxiter }: RightHandSide<'a>,
        tol: f64,
    ) -> Result<Self, SolveError> {
        validate_lsmr_inputs(operator, &b, tol)?;
        let n = operator.ncols();
        if preconditioner.nrows() != n || preconditioner.ncols() != n {
            return Err(invalid_input(format!(
                "preconditioner shape {}x{} must match operator column count {n}",
                preconditioner.nrows(),
                preconditioner.ncols(),
            )));
        }
        if let Some(x0) = start {
            if x0.len() != n {
                return Err(invalid_input(format!(
                    "warm-start length {} does not match operator column count {n}",
                    x0.len()
                )));
            }
            if let Some((index, value)) =
                x0.iter().copied().enumerate().find(|(_, v)| !v.is_finite())
            {
                return Err(invalid_input(format!(
                    "warm-start entry {index} must be finite, got {value}"
                )));
            }
        }
        // `b` is finite entrywise, but its norm sets the tolerance and an ∞ there certifies anything.
        let b_norm = vec_norm(&b);
        if !b_norm.is_finite() {
            return Err(invalid_input(format!(
                "rhs norm must be finite, got {b_norm}"
            )));
        }
        Ok(Self {
            b,
            b_norm,
            reference: None,
            tolerances: Tolerances::new(b_norm, tol),
            start,
            x: start.map(Cow::Borrowed),
            maxiter,
            iterations: 0,
            done: None,
            heard: None,
        })
    }

    /// The column, heard by `watch` as its column `at`.
    fn heard(self, watch: &'a dyn Hears, at: usize) -> Self {
        Self {
            heard: Some((watch, at)),
            ..self
        }
    }

    fn hears(&self, report: impl FnOnce(&dyn Hears, usize)) {
        if let Some((watch, at)) = self.heard {
            report(watch, at);
        }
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

    /// Solves alone what a block leaves of the column. The metric may hardly show the error left: where
    /// that ends in a false convergence or an overflow, the column goes back to its `start`, with the
    /// rest of its budget.
    fn finish(
        mut self,
        operator: &dyn Operator,
        preconditioner: &dyn Operator,
        options: MlsmrOptions<'_>,
    ) -> Result<LsmrResult, SolveError> {
        if let Some(done) = self.done {
            return Ok(done);
        }
        let from_block = self.iterations > 0;
        let result = self.alone(operator, preconditioner, options);
        let misled = match &result {
            Ok(result) => result.stop_reason == LsmrStopReason::FalseConvergence,
            Err(error) => matches!(error, SolveError::NonFinite { .. }),
        };
        if !(from_block && misled) {
            return result;
        }
        self.x = self.start.map(Cow::Borrowed);
        let again = self.alone(operator, preconditioner, options)?;
        Ok(match result {
            Ok(result) if !again.converged() => LsmrResult {
                iterations: again.iterations,
                ..result
            },
            _ => again,
        })
    }

    /// Solves the column by itself, from its `x`.
    fn alone<A: Operator + ?Sized, M: Operator + ?Sized>(
        &mut self,
        operator: &A,
        preconditioner: &M,
        MlsmrOptions {
            escalation,
            local_size,
        }: MlsmrOptions<'_>,
    ) -> Result<LsmrResult, SolveError> {
        let local_size = local_size.unwrap_or(0);
        let asked = Asked(self.heard.map(|(watch, _)| watch));
        // A zero start vector needs no stream; a warm one must be formed in the stream to be measured.
        let staged = match &self.x {
            None => (self.b_norm > 0.0).then(|| {
                Staged::cold(
                    operator,
                    preconditioner,
                    &self.b,
                    self.b_norm,
                    local_size,
                    asked,
                )
            }),
            Some(x0) => {
                let staged =
                    Staged::warm(operator, preconditioner, x0, &self.b, local_size, asked)?;
                // Unlike `b`, the residual is computed: an ∞ entry norms to NaN, read as β₁ = 0 downstream.
                let norm = finite(staged.norm(), "warm-start residual norm")?;
                (norm > 0.0).then_some(staged)
            }
        };
        let Some(mut staged) = staged else {
            let (x, stop_reason) = match self.x.take() {
                Some(x0) => (x0.into_owned(), LsmrStopReason::WarmStartExact),
                None => (vec![0.0; operator.ncols()], LsmrStopReason::ZeroRhs),
            };
            return Ok(LsmrResult {
                x,
                iterations: self.iterations,
                residual_norm: 0.0,
                normal_eq_residual: 0.0,
                stop_reason,
                true_residual: None,
            });
        };
        if self.x.is_some() && self.b_norm > 0.0 && self.reference.is_none() {
            self.reference = Some(staged.metric_reference(&self.b, self.b_norm)?);
        }
        let (bidiag, step1) = staged.start()?;
        self.passes(bidiag, step1, escalation)
    }

    /// Passes from `step1` until the column is done, restarting from any tolerance stop `b − A x`
    /// refutes.
    fn passes<B: Restart>(
        &mut self,
        mut bidiag: B,
        mut step1: BidiagStep<1>,
        escalation: Option<&dyn EscalationPolicy>,
    ) -> Result<LsmrResult, SolveError> {
        // What the last refuted audit makes of the next pass's trigger.
        let (mut restarts, mut ratio) = (0, None);
        while step1.alpha.a != [[0.0]] {
            let refuted = pass(
                std::array::from_mut(self),
                bidiag,
                &step1,
                ratio,
                escalation,
            )?;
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
                if restarts < MAX_RESTARTS && self.iterations < self.maxiter {
                    restarts += 1;
                    self.x = Some(Cow::Owned(x));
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
            return Ok(LsmrResult {
                x,
                iterations: self.iterations,
                residual_norm,
                normal_eq_residual,
                stop_reason: LsmrStopReason::FalseConvergence,
                true_residual: None,
            });
        }
        self.without_gradient(bidiag, step1.beta.a[0][0])
    }

    /// Ends at a start where `α₁ = 0`: a metric reporting no gradient at all may be hiding one
    /// outside itself.
    fn without_gradient<B: Restart>(
        &mut self,
        mut bidiag: B,
        residual_norm: f64,
    ) -> Result<LsmrResult, SolveError> {
        // No residual is staged here: `β₁` is the start's measured `‖r‖` and the hidden
        // gradient its `‖Aᵀr‖`, which go to the audits' verdict. An `‖Aᵀr‖` measured exactly
        // zero certifies without asking for `‖A‖₂`'s floor, which a zero `A` would fail.
        let (converged, normal_eq_residual) = match bidiag.hidden_gradient(&self.b, self.b_norm)? {
            None => (true, 0.0),
            Some((gradient_per_unit_residual, unpreconditioned_reference)) => {
                let normar = Magnitude::product(residual_norm, gradient_per_unit_residual);
                let verdict = (self.tolerances)
                    .certify(residual_norm, || Ok((normar, bidiag.norm_floor()?)))?;
                // A zero `Aᵀb` (a warm start on `b = 0`) leaves no relative value.
                let relative = if unpreconditioned_reference.is_normal() {
                    (normar / unpreconditioned_reference).to_f64()
                } else {
                    f64::NAN
                };
                (matches!(verdict, Some(Verdict::Certified(_))), relative)
            }
        };
        Ok(LsmrResult {
            x: (self.x.take()).map_or_else(|| vec![0.0; bidiag.v().len()], Cow::into_owned),
            iterations: self.iterations,
            residual_norm,
            normal_eq_residual,
            stop_reason: if converged {
                LsmrStopReason::InitialNormalEquationResidualZero
            } else {
                LsmrStopReason::FalseConvergence
            },
            true_residual: None,
        })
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
        if let Some(base) = &self.x {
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

fn validate_lsmr_inputs<A: Operator + ?Sized>(
    operator: &A,
    b: &[f64],
    tol: f64,
) -> Result<(), SolveError> {
    if b.len() != operator.nrows() {
        return Err(invalid_input(format!(
            "rhs length {} does not match operator row count {}",
            b.len(),
            operator.nrows()
        )));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(invalid_input(format!(
            "tolerance must be finite and nonnegative, got {tol}"
        )));
    }
    if let Some((index, value)) = b.iter().copied().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(invalid_input(format!(
            "rhs entry {index} must be finite, got {value}"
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
