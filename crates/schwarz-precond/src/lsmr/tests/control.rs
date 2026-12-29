//! What stops a call.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use inflight::parallel::testing::in_pool;
use rstest::rstest;

use super::block::{columns, dense, OPTIONS};
use crate::lsmr::fixtures::jacobi;
use crate::lsmr::{mlsmr, RightHandSide};
use crate::{Control, Interrupt, Interruption, SolveError};

/// Stops the run at the ask this many others came before.
struct StopAfter(AtomicUsize);

impl Interrupt for StopAfter {
    fn check(&self) -> ControlFlow<Interruption> {
        match self.0.fetch_sub(1, Relaxed) {
            0 => ControlFlow::Break(Interruption::Deadline),
            _ => ControlFlow::Continue(()),
        }
    }
}

/// Whichever iteration it comes at, also before the first, and where a block's error would send its
/// columns on alone.
#[rstest]
fn a_stop_ends_the_call_with_its_reason(#[values(1, 3, 9)] count: usize) {
    let (op, bs) = (dense(), columns(count));
    let m = jacobi(&op);
    for asked in 0.. {
        let (rhs, stop) = (bs.iter().map(RightHandSide::new), StopAfter(asked.into()));
        let control = Control::new(&stop, &());
        match in_pool(1, || mlsmr(&op, rhs.collect(), &m, OPTIONS, control)) {
            Ok(results) => return assert!(asked > results[0].iterations, "{asked}"),
            Err(error) => assert_eq!(error, SolveError::Interrupted(Interruption::Deadline)),
        }
    }
}
