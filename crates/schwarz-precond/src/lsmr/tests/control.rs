//! What a call's [`Control`] stops and hears.
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use inflight::parallel::testing::in_pool;
use inflight::{Collect, Interrupt, Interruption};
use rstest::rstest;

use super::block::{columns, dense, OPTIONS};
use super::determinism::fingerprint;
use crate::lsmr::fixtures::{jacobi, single, Readings};
use crate::lsmr::{mlsmr, MlsmrOptions, RightHandSide};
use crate::{Control, LsmrEvent, SolveError};

/// Stops the run at this ask, counted from 0; counts all of them.
struct StopAt(usize, AtomicUsize);

impl Interrupt for StopAt {
    fn check(&self) -> ControlFlow<Interruption> {
        match self.1.fetch_add(1, Relaxed) >= self.0 {
            true => ControlFlow::Break(Interruption::Deadline),
            false => ControlFlow::Continue(()),
        }
    }
}

/// One that never stops leaves the bits; one that stops, at whichever safe point, ends the call with
/// its reason, also where a block's error would send its columns on alone.
#[rstest]
fn a_stop_at_any_safe_point_ends_the_call(#[values(1, 3, 9)] count: usize) {
    let op = dense();
    let (m, bs) = (jacobi(&op), columns(count));
    let run = |interrupt: &dyn Interrupt| {
        let control = Control::new(interrupt, &());
        let rhs = bs.iter().map(RightHandSide::new).collect();
        in_pool(1, || mlsmr(&op, rhs, &m, OPTIONS, control))
    };
    let never = StopAt(usize::MAX, AtomicUsize::new(0));
    let bits = |interrupt| {
        run(interrupt)
            .unwrap()
            .iter()
            .map(fingerprint)
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&never), bits(&()));
    let asked = never.1.into_inner();
    assert!(asked > 2 * count, "{asked}");
    for at in 0..asked {
        let stopped = run(&StopAt(at, AtomicUsize::new(0)));
        let reason = SolveError::Interrupted(Interruption::Deadline);
        assert_eq!(stopped.err(), Some(reason), "at ask {at} of {asked}");
    }
}

/// The column that stopped, with its iterations.
fn stop(event: &LsmrEvent) -> Option<(usize, usize)> {
    match *event {
        LsmrEvent::Stopped {
            column, iterations, ..
        } => Some((column, iterations)),
        LsmrEvent::Audit { .. } => None,
    }
}

/// A column that ends before the others of its block is heard then, also where the call is stopped
/// later.
#[test]
fn a_block_reports_a_column_as_it_ends() {
    let (op, bs) = (dense(), columns(2));
    let m = jacobi(&op);
    // Five of its eight iterations spent, the first column ends after three more.
    let options = |maxiter| MlsmrOptions::new(1e-14, maxiter);
    let spent = single(&op, &bs[0], &m, None, options(5)).unwrap();
    let run = |at| {
        let (heard, until) = (Collect::new(stop), StopAt(at, AtomicUsize::new(0)));
        let rhs = vec![spent.clone().resume().unwrap(), RightHandSide::new(&bs[1])];
        let control = Control::new(&until, &heard);
        let ended = in_pool(1, || mlsmr(&op, rhs, &m, options(8), control)).map(drop);
        (ended, heard.into_inner(), until.1.into_inner())
    };
    let (ended, heard, asked) = run(usize::MAX);
    assert_eq!((ended, heard), (Ok(()), vec![(0, 8), (1, 8)]));
    let (ended, heard, _) = run(asked - 1);
    let reason = SolveError::Interrupted(Interruption::Deadline);
    assert_eq!((ended, heard), (Err(reason), vec![(0, 8)]));
}

/// Every column by its place in the call, whichever block it was in, and at last all of them converged.
#[test]
fn a_call_reports_each_of_its_columns() {
    let (op, bs) = (dense(), columns(9));
    let heard = (
        Collect::new(stop),
        Collect::new(|event: &LsmrEvent| matches!(event, LsmrEvent::Audit { .. }).then_some(())),
    );
    let readings = Readings::default();
    let both = (&heard, &readings);
    let control = Control::listening(&both);
    let rhs = bs.iter().map(RightHandSide::new).collect();
    let results = mlsmr(&op, rhs, &jacobi(&op), OPTIONS, control).unwrap();
    let iterations = results.iter().map(|r| r.iterations).enumerate();
    let mut stopped = heard.0.into_inner();
    stopped.sort_unstable();
    assert_eq!(stopped, iterations.collect::<Vec<_>>());
    assert!(heard.1.into_inner().len() >= results.len());
    assert!(*readings.0.into_inner().unwrap().last().unwrap() <= OPTIONS.tol);
}
