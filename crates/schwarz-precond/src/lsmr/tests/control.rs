//! What stops a call, and what a call tells.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

use inflight::parallel::testing::in_pool;
use inflight::{Convergence, Listen, Tally};
use rstest::rstest;

use super::block::{columns, dense, OPTIONS};
use crate::lsmr::fixtures::jacobi;
use crate::lsmr::{mlsmr, RightHandSide};
use crate::{Control, Interrupt, Interruption, LsmrScope, SolveError};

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

/// The errors a call tells.
#[derive(Default)]
struct Errors(Mutex<Vec<f64>>);

impl Listen<LsmrScope> for Errors {
    fn converge(&self, convergence: Convergence) {
        self.0.lock().unwrap().push(convergence.estimate);
    }
}

/// Of columns in blocks, or of one alone, which is not counted.
#[rstest]
fn a_call_counts_its_columns_and_converges(#[values(1, 3, 9)] count: usize) {
    let (op, bs) = (dense(), columns(count));
    let rhs = bs.iter().map(RightHandSide::new).collect();
    let heard = (Tally::new(), Errors::default());
    let control = Control::listening(&heard);
    let results = in_pool(1, || mlsmr(&op, rhs, &jacobi(&op), OPTIONS, control)).unwrap();
    let (counted, errors) = (heard.0.poll(), heard.1 .0.into_inner().unwrap());
    let all = count as u64;
    assert_eq!(counted, (count > 1).then_some((all, Some(all))));
    let most = results.iter().map(|result| result.iterations).max();
    assert!(most <= Some(errors.len()), "{errors:?}");
    assert!(errors.last() < errors.first(), "{errors:?}");
}
