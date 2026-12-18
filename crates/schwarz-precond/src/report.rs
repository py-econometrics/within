//! What an LSMR run reports to inflight: its scope, its iterations, audits, hand-off and stop.

use std::fmt;

use inflight::{Level, Reports};

use crate::LsmrStopReason;

/// One [`mlsmr`](crate::mlsmr) run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lsmr {
    /// Unknowns.
    pub n: usize,
    /// Its tolerance.
    pub tol: f64,
    /// Its iteration budget.
    pub maxiter: usize,
    /// Whether it starts from a caller's `x0`.
    pub warm: bool,
}

/// What an LSMR run reports inside its scope.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LsmrEvent {
    /// An iteration's estimates, free from the recurrence: at [`Level::Trace`].
    Iteration {
        /// 1-based.
        iteration: usize,
        /// `‖r‖`, the recurrence's estimate.
        residual: f64,
        /// The relative normal-equation residual in the metric, the recurrence's estimate.
        normal_eq: f64,
        /// The metric backward error, estimated.
        backward_error: f64,
    },
    /// An audit measured `‖r‖`: certified, or refuted (and the run restarts): at [`Level::Debug`].
    Audit {
        /// The iteration it audited.
        iteration: usize,
        /// `‖r‖`, measured.
        residual: f64,
        /// Whether it certified the stop.
        certified: bool,
    },
    /// The escalation rule asked to hand off to a stronger preconditioner: at [`Level::Debug`].
    HandOff {
        /// The iteration it fired at.
        iteration: usize,
    },
    /// How the run stopped: at [`Level::Info`].
    Stopped {
        /// Why.
        reason: LsmrStopReason,
        /// Iterations in all.
        iterations: usize,
        /// `‖r‖`: measured at an audited stop, else estimated.
        residual: f64,
        /// Whether `residual` was measured.
        measured: bool,
        /// The relative normal-equation residual in the metric, usually estimated.
        normal_eq: f64,
    },
}

impl Reports for Lsmr {
    type Event = LsmrEvent;
    fn name(&self) -> &'static str {
        "lsmr"
    }
    fn level(&self) -> Level {
        Level::Info
    }
}

impl fmt::Display for Lsmr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LSMR: n = {}, tol = {:.0e}, maxiter = {}",
            self.n, self.tol, self.maxiter
        )?;
        if self.warm {
            f.write_str(", warm start")?;
        }
        Ok(())
    }
}

impl fmt::Display for LsmrEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Iteration {
                iteration,
                residual,
                normal_eq,
                backward_error,
            } => write!(
                f,
                "iteration {iteration}: ‖r‖ ≈ {residual:.3e}, normal-eq residual (metric, estimate) {normal_eq:.3e}, backward error (estimate) {backward_error:.3e}"
            ),
            Self::Audit {
                iteration,
                residual,
                certified,
            } => write!(
                f,
                "audit at iteration {iteration}: ‖r‖ = {residual:.3e} measured, {}",
                if certified { "certified" } else { "refuted, restarting" }
            ),
            Self::HandOff { iteration } => write!(f, "hand-off requested at iteration {iteration}"),
            Self::Stopped {
                reason,
                iterations,
                residual,
                measured,
                normal_eq,
            } => write!(
                f,
                "stopped: {reason} after {iterations} iterations, ‖r‖ {} {residual:.3e}, normal-eq residual (metric, estimate) {normal_eq:.3e}",
                if measured { "=" } else { "≈" }
            ),
        }
    }
}

impl fmt::Display for LsmrStopReason {
    /// The reason in words, as a log line reads it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ZeroRhs => "zero right-hand side",
            Self::InitialNormalEquationResidualZero => "the start already certified",
            Self::ResidualTolerance => "residual tolerance met",
            Self::NormalEquationTolerance => "normal-equation tolerance met",
            Self::MaxIterations => "iteration budget spent",
            Self::WarmStartExact => "the warm start already exact",
            Self::FalseConvergence => "false convergence, each tolerance stop refuted",
            Self::Escalated => "escalated",
        })
    }
}
