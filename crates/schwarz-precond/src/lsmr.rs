//! LSMR for `min ‖b − A x‖₂`; [`mlsmr`] with [`IdentityOp`] is unpreconditioned.
//!
//! One implementation runs every solve: [`block`]'s block LSMR, of which [`mlsmr`] is the block
//! of one column.

pub(crate) mod block;
#[cfg(test)]
mod fixtures;
mod kernels;
mod magnitude;
#[cfg(test)]
mod tests;
mod tolerances;
mod trigger;

use crate::{MemBuffer, MemStack, Operator, SolveError};
#[cfg(doc)]
use block::block_mlsmr;
use kernels::{normalize, par_norm};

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
    fn apply_with(&self, x: &[f64], y: &mut [f64], _: &mut MemStack) -> Result<(), SolveError> {
        y.copy_from_slice(x);
        Ok(())
    }
    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_with(x, y, stack)
    }
    fn block_scratch(&self, _: usize) -> crate::StackReq {
        crate::StackReq::EMPTY
    }
    fn apply_block_with(
        &self,
        _: usize,
        x: &[f64],
        y: &mut [f64],
        _: &mut MemStack,
    ) -> Result<(), SolveError> {
        y.copy_from_slice(x);
        Ok(())
    }
    fn apply_adjoint_block_with(
        &self,
        _: usize,
        x: &[f64],
        y: &mut [f64],
        _: &mut MemStack,
    ) -> Result<(), SolveError> {
        y.copy_from_slice(x);
        Ok(())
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
///
/// It is [`block_mlsmr`] on one column, which it borrows: `b` stays as it is.
pub fn mlsmr<A: Operator + ?Sized, M: Operator + ?Sized>(
    operator: &A,
    b: &[f64],
    preconditioner: &M,
    tol: f64,
    maxiter: usize,
    start: Option<&[f64]>,
    options: MlsmrOptions<'_>,
) -> Result<LsmrResult, SolveError> {
    recycle::run_start();
    let starts = start.map(|x0| [x0]);
    let options = block::BlockOptions {
        escalation: options.escalation,
        start: starts.as_ref().map(|starts| &starts[..]),
        local_size: options.local_size,
    };
    let (a, m) = (AsDyn(operator), AsDyn(preconditioner));
    let mut column = [block::Rhs::Lent(b)];
    let (mut results, _) = block::solve_columns(&a, &mut column, &m, tol, maxiter, options)?;
    Ok(results.pop().expect("one column, one result"))
}

/// An operator that may be unsized, as the `dyn Operator` the block takes.
struct AsDyn<'a, T: ?Sized>(&'a T);

impl<T: Operator + ?Sized> Operator for AsDyn<'_, T> {
    fn nrows(&self) -> usize {
        self.0.nrows()
    }
    fn ncols(&self) -> usize {
        self.0.ncols()
    }
    fn scratch(&self) -> crate::StackReq {
        self.0.scratch()
    }
    fn apply_with(&self, x: &[f64], y: &mut [f64], s: &mut MemStack) -> Result<(), SolveError> {
        self.0.apply_with(x, y, s)
    }
    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        s: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.0.apply_adjoint_with(x, y, s)
    }
    fn apply(&self, x: &[f64], y: &mut [f64]) -> Result<(), SolveError> {
        self.0.apply(x, y)
    }
    fn apply_adjoint(&self, x: &[f64], y: &mut [f64]) -> Result<(), SolveError> {
        self.0.apply_adjoint(x, y)
    }
    fn block_scratch(&self, k: usize) -> crate::StackReq {
        self.0.block_scratch(k)
    }
    fn apply_block_with(
        &self,
        k: usize,
        x: &[f64],
        y: &mut [f64],
        s: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.0.apply_block_with(k, x, y, s)
    }
    fn apply_adjoint_block_with(
        &self,
        k: usize,
        x: &[f64],
        y: &mut [f64],
        s: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.0.apply_adjoint_block_with(k, x, y, s)
    }
    fn norm_floor(&self) -> Result<f64, SolveError> {
        self.0.norm_floor()
    }
}

/// Power-iteration steps behind [`Operator::norm_floor`]'s default.
const POWER_STEPS: usize = 8;

/// `max ‖A x̂‖, ‖Aᵀŷ‖` over the unit iterates of power iteration on `AᵀA`: each is `≤ ‖A‖₂`.
pub(crate) fn power_floor<O: Operator + ?Sized>(op: &O) -> Result<f64, SolveError> {
    // Not all ones: a projected operator such as `(I − P_e) A` annihilates exactly that structure.
    let mut x: Vec<f64> = (0..op.ncols() as u64).map(splitmix64_unit).collect();
    let mut y = vec![0.0; op.nrows()];
    let mut buffer = MemBuffer::new(op.scratch());
    let mut floor = 0.0f64;
    let mut x_norm = par_norm(&x);
    for _ in 0..POWER_STEPS {
        // Unit vectors on both sides keep `AᵀA x` from overflowing where `‖A‖₂ > 1e154`.
        if !x_norm.is_normal() {
            break;
        }
        normalize(&mut x, x_norm);
        op.apply_with(&x, &mut y, MemStack::new(&mut buffer))?;
        let y_norm = par_norm(&y);
        if !y_norm.is_normal() {
            break;
        }
        normalize(&mut y, y_norm);
        op.apply_adjoint_with(&y, &mut x, MemStack::new(&mut buffer))?;
        x_norm = par_norm(&x);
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

/// Only an audit measures `x`, and a non-finite entry never recovers.
fn finite_entries(x: &[f64]) -> Result<(), SolveError> {
    match x.iter().copied().enumerate().find(|(_, v)| !v.is_finite()) {
        Some((index, value)) => Err(invalid_input(format!(
            "non-finite solution entry {index} ({value})"
        ))),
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
        return Err(invalid_input(format!("non-finite {what} ({value})")));
    }
    Ok(value)
}

fn invalid_input(message: String) -> SolveError {
    SolveError::InvalidInput {
        context: "lsmr",
        message,
    }
}

/// PROTOTYPE(#660, ported from #612 d99a7328): records each pass's `(α, β)` and its `v` basis
/// while armed, for Ritz vectors of the preconditioned operator.
pub mod recycle {
    use std::sync::Mutex;

    /// One pass: `α₁…`, `β₁…` and `v₁…`, step for step.
    #[derive(Default)]
    pub struct Pass {
        /// `α₁, α₂, …`.
        pub alphas: Vec<f64>,
        /// `β₁, β₂, …`.
        pub betas: Vec<f64>,
        /// `v₁, v₂, …`.
        pub vs: Vec<Vec<f64>>,
    }

    static ARMED: Mutex<Option<Vec<Pass>>> = Mutex::new(None);

    /// Starts recording, dropping whatever was recorded.
    pub fn arm() {
        *ARMED.lock().expect("recorder") = Some(Vec::new());
    }

    /// Stops recording; the passes recorded since [`arm`] or the last run start.
    pub fn take() -> Vec<Pass> {
        ARMED.lock().expect("recorder").take().unwrap_or_default()
    }

    /// A run starts: only its passes count.
    pub(super) fn run_start() {
        if let Some(passes) = ARMED.lock().expect("recorder").as_mut() {
            passes.clear();
        }
    }

    pub(super) fn pass_start(alpha: f64, beta: f64, v: &[f64]) {
        if let Some(passes) = ARMED.lock().expect("recorder").as_mut() {
            passes.push(Pass {
                alphas: vec![alpha],
                betas: vec![beta],
                vs: vec![v.to_vec()],
            });
        }
    }

    pub(super) fn step(alpha: f64, beta: f64, v: &[f64]) {
        if let Some(pass) = ARMED
            .lock()
            .expect("recorder")
            .as_mut()
            .and_then(|p| p.last_mut())
        {
            pass.alphas.push(alpha);
            pass.betas.push(beta);
            pass.vs.push(v.to_vec());
        }
    }
}
