//! What an LSMR run reports to inflight: its scope, its iterations, audits, hand-off and stop.

use std::fmt;
use std::sync::Arc;

use inflight::{Level, Reports};

use crate::{LsmrStopReason, Operator, RightHandSide};

/// One [`mlsmr`](crate::mlsmr) or [`block_mlsmr`](crate::block_mlsmr) run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lsmr {
    /// Unknowns.
    pub n: usize,
    /// Its right-hand sides.
    pub columns: usize,
    /// Its tolerance.
    pub tol: f64,
    /// Its iteration budget, the largest of its columns'.
    pub maxiter: usize,
    /// Whether a column starts from a caller's `x0`.
    pub warm: bool,
}

impl Lsmr {
    pub(crate) fn of<A: Operator + ?Sized>(
        operator: &A,
        columns: &[RightHandSide<'_>],
        tol: f64,
    ) -> Self {
        Self {
            n: operator.ncols(),
            columns: columns.len(),
            tol,
            maxiter: columns.iter().map(|c| c.maxiter).max().unwrap_or(0),
            warm: columns.iter().any(|c| c.start.is_some()),
        }
    }
}

/// What an LSMR run reports inside its scope.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum LsmrEvent {
    /// A column finished an iteration: at [`Level::Trace`].
    Iteration(Iteration),
    /// An audit measured `‖r‖`, and whether it certified the stop: at [`Level::Debug`]. One that does
    /// not may restart the run or only move the next audit's trigger.
    Audit {
        /// The column it measured.
        column: usize,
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
    /// How a column stopped: at [`Level::Info`].
    Stopped {
        /// The column.
        column: usize,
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

/// A column's state at the end of an iteration, before an audit measures any of it: the numbers are
/// the recurrence's estimates.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Iteration {
    /// The column.
    pub column: usize,
    /// Its iterations so far, this one included.
    pub iteration: usize,
    /// `‖r‖`.
    pub residual: f64,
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
        self.x.column()
    }
}

/// Column `at` of the correction a pass has reached, and what it corrects.
#[derive(Clone)]
pub(crate) struct Iterate {
    pub(crate) start: Option<Arc<[f64]>>,
    pub(crate) correction: Arc<dyn Interleaved>,
    pub(crate) at: usize,
}

/// Interleaved columns, their number erased.
pub(crate) trait Interleaved: Send + Sync {
    fn column(&self, at: usize) -> Vec<f64>;
}

impl<const K: usize> Interleaved for Vec<[f64; K]> {
    fn column(&self, at: usize) -> Vec<f64> {
        self.iter().map(|row| row[at]).collect()
    }
}

impl Iterate {
    fn column(&self) -> Vec<f64> {
        let mut x = self.correction.column(self.at);
        if let Some(start) = &self.start {
            x.iter_mut().zip(&start[..]).for_each(|(x, x0)| *x += x0);
        }
        x
    }
}

impl PartialEq for Iterate {
    fn eq(&self, other: &Self) -> bool {
        self.column() == other.column()
    }
}

impl fmt::Debug for Iterate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.column()).finish()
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
            "LSMR: n = {}, tol = {:.0e}, maxiter = {}",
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
                state.column, state.iteration, state.backward_error, state.normal_eq, state.residual
            ),
            Self::Audit {
                column,
                iteration,
                residual,
                certified,
            } => write!(
                f,
                "column {column}: audit at iteration {iteration}, ‖r‖ = {residual:.3e} measured, {}",
                if certified { "certified" } else { "not certified" }
            ),
            Self::HandOff { iteration } => write!(f, "hand-off requested at iteration {iteration}"),
            Self::Stopped {
                column,
                reason,
                iterations,
                residual,
                measured,
                normal_eq,
            } => write!(
                f,
                "column {column}: {reason} after {iterations} iterations, ‖r‖ {} {residual:.3e}, normal-eq residual (metric, estimate) {normal_eq:.3e}",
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
                residual: 1e-3,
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
