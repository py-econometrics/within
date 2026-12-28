//! A run under its options: what its scope is asked and told, which is its safe points and the
//! convergence of the column furthest from the tolerance.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use inflight::{pack::Packing, Interruption, Scope};

use super::recurrence::Verdict;
use super::{LsmrResult, MlsmrOptions};
use crate::{Iteration, Lsmr, LsmrEvent};

/// A run's options and scope, and the latest reading of each column.
pub(super) struct Watch<'s> {
    pub(super) options: MlsmrOptions<'s>,
    scope: &'s Scope<'s, Lsmr>,
    /// Bits of an `f64`, infinite until the column's first.
    readings: Vec<AtomicU64>,
    blocks: usize,
}

impl<'s> Watch<'s> {
    pub(super) fn new(
        scope: &'s Scope<'s, Lsmr>,
        options: MlsmrOptions<'s>,
        columns: usize,
    ) -> Self {
        let unread = || AtomicU64::new(f64::INFINITY.to_bits());
        Self {
            options,
            scope,
            readings: std::iter::repeat_with(unread).take(columns).collect(),
            blocks: Packing::even().packs(columns).count().max(1),
        }
    }

    /// How `column` stopped.
    pub(super) fn stopped(&self, column: usize, result: &LsmrResult) {
        self.scope.info(|| LsmrEvent::Stopped {
            column,
            reason: result.stop_reason,
            iterations: result.iterations,
            residual_norm: result.residual_norm,
            normal_eq: result.normal_eq_residual,
        });
    }

    /// A safe point.
    pub(super) fn check(&self) -> Result<(), Interruption> {
        self.scope.check()
    }

    /// Each column's backward error as the tolerance reads it, `(at, estimate)`; one that is not
    /// finite means nothing and leaves the column's last. A block tells it at one `iteration` in as
    /// many as there are blocks, each in its turn, so that going through all columns costs each the
    /// same however many there are.
    pub(super) fn read(&self, iteration: usize, estimates: impl IntoIterator<Item = (usize, f64)>) {
        let mut turn = iteration;
        for (at, estimate) in estimates {
            turn = iteration + at;
            if estimate.is_finite() {
                self.readings[at].store(estimate.to_bits(), Relaxed);
            }
        }
        if turn.is_multiple_of(self.blocks) {
            self.tell();
        }
    }

    /// The convergence of the column furthest from the tolerance, of those read.
    pub(super) fn tell(&self) {
        let readings = self
            .readings
            .iter()
            .map(|r| f64::from_bits(r.load(Relaxed)));
        if let Some(furthest) = readings.filter(|r| r.is_finite()).reduce(f64::max) {
            self.scope.converge(self.options.tol).estimate(furthest);
        }
    }

    /// A column finished an iteration in `state`, built only if something hears it.
    pub(super) fn iterated(&self, state: impl FnOnce() -> Iteration) {
        self.scope.trace(|| LsmrEvent::Iteration(state()));
    }

    /// An audit of column `at` measured `‖r‖ = residual_norm`.
    pub(super) fn audited(
        &self,
        at: usize,
        iteration: usize,
        residual_norm: f64,
        verdict: Option<&Verdict>,
    ) {
        // An audit measures what the estimate only reads.
        match verdict {
            Some(&Verdict::Refuted { backward_error }) => {
                self.read(iteration, [(at, backward_error)])
            }
            Some(Verdict::Certified(_)) => {
                let read = f64::from_bits(self.readings[at].load(Relaxed));
                self.read(iteration, [(at, read.min(self.options.tol))]);
            }
            None => {}
        }
        self.scope.debug(|| LsmrEvent::Audit {
            column: at,
            iteration,
            residual_norm,
            certified: matches!(verdict, Some(Verdict::Certified(_))),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsmr::fixtures::{watched, Readings};
    use crate::Control;

    #[test]
    fn a_reading_that_means_nothing_is_not_convergence() {
        let heard = Readings::default();
        let (options, control) = (MlsmrOptions::new(1e-8, 1), Control::listening(&heard));
        watched(options, 2, control, |watch| {
            watch.read(1, [(0, f64::INFINITY)]);
            watch.read(1, [(1, 0.5)]);
            watch.read(1, [(0, 0.75)]);
            watch.read(1, [(0, f64::NAN)]);
            Ok(())
        })
        .unwrap();
        assert_eq!(heard.0.into_inner().unwrap(), [0.5, 0.75, 0.75]);
    }
}
