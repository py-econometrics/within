//! What a run's scope is asked and told: a safe point before each product with an operator, and the
//! convergence of the column furthest from the tolerance.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use inflight::{Level, Scope, Target};

use super::recurrence::Verdict;
use super::LsmrResult;
use crate::{Iteration, Lsmr, LsmrEvent, MemStack, Operator, Pack, PackMut, SolveError, StackReq};

/// `inner`, a safe point before each product. So a run may stop between any two, in its start and
/// its audits as in its iterations.
pub(super) struct Checked<'a, O: ?Sized> {
    inner: &'a O,
    scope: &'a Scope<'a, Lsmr>,
}

impl<'a, O: ?Sized> Checked<'a, O> {
    pub(super) fn new(inner: &'a O, scope: &'a Scope<'a, Lsmr>) -> Self {
        Self { inner, scope }
    }
}

impl<O: Operator + ?Sized> Operator for Checked<'_, O> {
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }
    fn ncols(&self) -> usize {
        self.inner.ncols()
    }
    fn scratch(&self, width: usize) -> StackReq {
        self.inner.scratch(width)
    }
    fn apply_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        self.scope.check()?;
        self.inner.apply_with(x, y, stack)
    }
    fn apply_adjoint_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.scope.check()?;
        self.inner.apply_adjoint_with(x, y, stack)
    }
    fn norm_floor(&self) -> Result<f64, SolveError> {
        self.scope.check()?;
        self.inner.norm_floor()
    }
}

/// What hears a run's columns.
pub(super) trait Hears: Sync {
    /// A safe point inside a pass over a stream's rows.
    fn check(&self) -> Result<(), SolveError>;
    /// Column `at`'s backward error as the tolerance reads it, estimated.
    fn read(&self, at: usize, estimate: f64);
    /// A column finished an iteration in `state`, built only if something hears it.
    fn iterated(&self, state: &dyn Fn() -> Iteration);
    /// An audit of column `at` measured `‖r‖ = residual`.
    fn audited(&self, at: usize, iteration: usize, residual: f64, verdict: Option<&Verdict>);
    /// The escalation rule fired.
    fn hand_off(&self, iteration: usize);
}

/// A run's scope, and the latest reading of each column.
pub(super) struct Watch<'s> {
    scope: &'s Scope<'s, Lsmr>,
    target: Target<'s, Lsmr>,
    tol: f64,
    /// Bits of an `f64`, infinite until the column's first.
    readings: Vec<AtomicU64>,
}

impl<'s> Watch<'s> {
    pub(super) fn new(scope: &'s Scope<'s, Lsmr>, tol: f64, columns: usize) -> Self {
        let unread = || AtomicU64::new(f64::INFINITY.to_bits());
        Self {
            scope,
            target: scope.converge(tol),
            tol,
            readings: std::iter::repeat_with(unread).take(columns).collect(),
        }
    }

    /// How column `at` stopped.
    pub(super) fn stopped(&self, column: usize, result: &LsmrResult) {
        self.scope.info(|| LsmrEvent::Stopped {
            column,
            reason: result.stop_reason,
            iterations: result.iterations,
            residual: result.residual_norm,
            measured: result.true_residual.is_some(),
            normal_eq: result.normal_eq_residual,
        });
    }
}

impl Hears for Watch<'_> {
    fn check(&self) -> Result<(), SolveError> {
        Ok(self.scope.check()?)
    }

    fn read(&self, at: usize, estimate: f64) {
        self.readings[at].store(estimate.to_bits(), Relaxed);
        let readings = self
            .readings
            .iter()
            .map(|r| f64::from_bits(r.load(Relaxed)));
        let furthest = readings.filter(|r| r.is_finite()).fold(0.0, f64::max);
        self.target.estimate(furthest);
    }

    fn iterated(&self, state: &dyn Fn() -> Iteration) {
        self.scope
            .event(Level::Trace, || LsmrEvent::Iteration(state()));
    }

    fn audited(&self, at: usize, iteration: usize, residual: f64, verdict: Option<&Verdict>) {
        // An audit measures what the estimate only reads.
        match verdict {
            Some(&Verdict::Refuted { backward_error }) => self.read(at, backward_error),
            Some(Verdict::Certified(_)) => {
                let read = f64::from_bits(self.readings[at].load(Relaxed));
                self.read(at, read.min(self.tol));
            }
            None => {}
        }
        self.scope.debug(|| LsmrEvent::Audit {
            column: at,
            iteration,
            residual,
            certified: matches!(verdict, Some(Verdict::Certified(_))),
        });
    }

    fn hand_off(&self, iteration: usize) {
        self.scope.debug(|| LsmrEvent::HandOff { iteration });
    }
}
