//! What stops a call, and what a call tells.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

use inflight::parallel::testing::in_pool;
use inflight::{Convergence, Listen, Progress};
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

#[derive(Default)]
struct Heard(Mutex<(Vec<u64>, Vec<f64>)>);

impl Listen<LsmrScope> for Heard {
    fn progress(&self, progress: Progress) {
        self.0.lock().unwrap().0.push(progress.done);
    }
    fn converge(&self, convergence: Convergence) {
        self.0.lock().unwrap().1.push(convergence.estimate);
    }
}

/// Of columns in blocks, or of one alone, which is not counted.
#[rstest]
fn a_call_counts_its_columns_and_converges(#[values(1, 3, 9)] count: usize) {
    let (op, bs, heard) = (dense(), columns(count), Heard::default());
    let (rhs, control) = (
        bs.iter().map(RightHandSide::new),
        Control::listening(&heard),
    );
    let results = in_pool(1, || {
        mlsmr(&op, rhs.collect(), &jacobi(&op), OPTIONS, control).unwrap()
    });
    let (counts, errors) = heard.0.into_inner().unwrap();
    assert_eq!(counts.last().copied(), (count > 1).then_some(count as u64));
    let most = results.iter().map(|r| r.iterations).max().unwrap();
    assert!((most / 2..=2 * most).contains(&errors.len()), "{errors:?}");
    assert!(errors[errors.len() - 1] < errors[0], "{errors:?}");
}
