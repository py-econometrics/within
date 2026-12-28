//! What an LSMR run reports to inflight: its scope, audits and stops.

use std::fmt;
use std::sync::Arc;

use inflight::{Level, Reports};

use crate::LsmrStopReason;

/// One [`mlsmr`](crate::mlsmr) call, as its [`Control`](crate::Control) hears it: one scope for all
/// its right-hand sides, each a column named by its place in the call. Its convergence is that of the
/// column furthest from `tol`, of those started whose error can be told: a pool too small for all
/// blocks at once may see it rise as one starts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lsmr {
    /// Unknowns.
    pub n: usize,
    /// Its right-hand sides.
    pub columns: usize,
    /// Its tolerance.
    pub tol: f64,
    /// Its iteration budget, for each column.
    pub maxiter: usize,
    /// Whether a column starts from an `x0`, its caller's or that of a resumed run.
    pub warm: bool,
}

/// What an LSMR run reports inside its scope.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum LsmrEvent {
    /// A column finished an iteration: at [`Level::Trace`].
    Iteration(Iteration),
    /// An audit measured `‖r‖`, and whether it certified the stop: at [`Level::Debug`]. One that does
    /// not may restart the run or only move the next audit's trigger.
    #[non_exhaustive]
    Audit {
        /// The column it measured.
        column: usize,
        /// The iteration it audited.
        iteration: usize,
        /// `‖r‖`, measured.
        residual_norm: f64,
        /// Whether it certified the stop.
        certified: bool,
    },
    /// How a column stopped, as soon as it is final: at [`Level::Info`].
    #[non_exhaustive]
    Stopped {
        /// The column.
        column: usize,
        /// Why.
        reason: LsmrStopReason,
        /// Iterations in all.
        iterations: usize,
        /// `‖r‖`: estimated where the budget or an escalation ended it, else measured.
        residual_norm: f64,
        /// The relative normal-equation residual in the metric, usually estimated.
        normal_eq: f64,
    },
}

/// A column's state at the end of an iteration, before an audit measures any of it: the numbers are
/// the recurrence's estimates.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Iteration {
    /// The column.
    pub column: usize,
    /// Its iterations so far, this one included. Two rare exits break the count: an iteration that
    /// breaks down counts but finishes no iterate, so it is not heard; and columns whose block
    /// overflows go on alone from the iterations they had before it.
    pub iteration: usize,
    /// `‖r‖`.
    pub residual_norm: f64,
    /// The relative normal-equation residual in the metric.
    pub normal_eq: f64,
    /// The backward error in the metric, scaled to be read against `tol`: what the run stops on.
    pub backward_error: f64,
    pub(crate) x: Iterate,
}

impl Iteration {
    /// The iterate, computed here. The event shares the run's vectors, so a listener that keeps
    /// many events makes the run copy them at each step; it keeps the `x` it wants instead.
    pub fn x(&self) -> Vec<f64> {
        (self.x.0)()
    }
}

/// The iterate, computed when asked for from the vectors it shares with the run.
#[derive(Clone)]
pub(crate) struct Iterate(pub(crate) Arc<dyn Fn() -> Vec<f64> + Send + Sync>);

impl fmt::Debug for Iterate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries((self.0)()).finish()
    }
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
            "LSMR: n = {}, tol = {:e}, maxiter = {}",
            self.n, self.tol, self.maxiter
        )?;
        if self.columns > 1 {
            write!(f, ", {} columns", self.columns)?;
        }
        if self.warm {
            f.write_str(", warm start")?;
        }
        Ok(())
    }
}

impl fmt::Display for LsmrEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Iteration(ref state) => write!(
                f,
                "column {}: iteration {}, backward error ≈ {:.3e}, normal-eq residual (metric) ≈ {:.3e}, ‖r‖ ≈ {:.3e}",
                state.column, state.iteration, state.backward_error, state.normal_eq, state.residual_norm
            ),
            Self::Audit {
                column,
                iteration,
                residual_norm,
                certified,
            } => write!(
                f,
                "column {column}: audit at iteration {iteration}, ‖r‖ = {residual_norm:.3e} measured, {}",
                if certified { "certified" } else { "not certified" }
            ),
            Self::Stopped {
                column,
                reason,
                iterations,
                residual_norm,
                normal_eq,
            } => write!(
                f,
                "column {column}: {reason} after {iterations} iterations, ‖r‖ {} {residual_norm:.3e}, normal-eq residual {normal_eq:.3e}",
                match reason {
                    LsmrStopReason::MaxIterations | LsmrStopReason::Escalated => "≈",
                    _ => "=",
                }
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

#[cfg(test)]
mod tests {
    use super::LsmrEvent;

    // An audit that does not certify may only move the next audit's trigger: it says no more.
    #[test]
    fn an_audit_says_only_whether_it_certified() {
        let audit = |certified| {
            LsmrEvent::Audit {
                column: 0,
                iteration: 7,
                residual_norm: 1e-3,
                certified,
            }
            .to_string()
        };
        assert_eq!(
            audit(true),
            "column 0: audit at iteration 7, ‖r‖ = 1.000e-3 measured, certified"
        );
        assert_eq!(
            audit(false),
            "column 0: audit at iteration 7, ‖r‖ = 1.000e-3 measured, not certified"
        );
    }
}
