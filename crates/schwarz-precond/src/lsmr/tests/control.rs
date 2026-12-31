//! What stops a call, and what a call tells.

use std::collections::BTreeSet;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use inflight::pack::Packing;
use inflight::parallel::testing::in_pool;
use inflight::{try_run, Collect, Convergence, Listen, Scope, Tally};
use rstest::rstest;

use super::block::{columns, dense, OPTIONS};
use crate::lsmr::fixtures::{jacobi, noise};
use crate::lsmr::plan::{Plan, MANY_ROWS};
use crate::lsmr::{mlsmr, solve, vec_norm, IdentityOp, Iteration, MlsmrOptions, RightHandSide};
use crate::{
    Control, Interrupt, Interruption, LsmrScope, MemStack, Operator, Pack, PackMut, SolveError,
    Threads,
};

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

/// Two blocks meet at their first iterations, unless the plan has one wait for the other's end.
#[rstest]
#[case::one(Threads::ONE, 50)]
#[case::all(Threads::All, 10_000)]
fn blocks_run_at_once_as_planned(#[case] at_once: Threads, #[case] patience: u64) {
    let (op, bs) = (dense(), columns(16));
    let rhs = bs.iter().map(RightHandSide::new).collect();
    let (started, arrived) = (Mutex::new(BTreeSet::new()), Condvar::new());
    let heard = Collect::new(|at: &Iteration| {
        let mut started = started.lock().unwrap();
        if !started.insert(at.response / 8) {
            return None;
        }
        arrived.notify_all();
        let patience = Duration::from_millis(patience);
        let alone = |started: &mut BTreeSet<_>| started.len() < 2;
        let waited = arrived.wait_timeout_while(started, patience, alone);
        Some(!waited.unwrap().1.timed_out())
    });
    let packing = Packing::even();
    let plan = Plan { packing, at_once };
    let run = |scope: &Scope<_>| solve(&op, rhs, &jacobi(&op), OPTIONS, plan, scope);
    in_pool(2, || try_run(Control::listening(&heard), LsmrScope, run)).unwrap();
    assert_eq!(heard.into_inner()[0], at_once == Threads::All);
}

/// An unknown per four of many rows, and the widest pack it was given.
struct Tall(AtomicUsize);

impl Operator for Tall {
    fn nrows(&self) -> usize {
        MANY_ROWS
    }
    fn ncols(&self) -> usize {
        MANY_ROWS / 4
    }
    fn apply_with(&self, x: Pack, y: PackMut, _: &mut MemStack) -> Result<(), SolveError> {
        self.0.fetch_max(x.width(), Relaxed);
        let x = x.as_flat();
        let rows = y.into_flat().chunks_mut(x.len());
        rows.for_each(|y| y.copy_from_slice(x));
        Ok(())
    }
    fn apply_adjoint_with(&self, x: Pack, y: PackMut, _: &mut MemStack) -> Result<(), SolveError> {
        let y = y.into_flat();
        y.fill(0.0);
        let rows = x.as_flat().chunks(y.len());
        rows.for_each(|x| y.iter_mut().zip(x).for_each(|(y, x)| *y += x));
        Ok(())
    }
}

/// The plan is for the operator's shape and the window, not for one of them alone.
#[rstest]
#[case::no_window(None, 4)]
#[case::a_window(Some(1), 8)]
fn a_call_plans_by_its_shape_and_window(#[case] local_size: Option<usize>, #[case] widest: usize) {
    let op = Tall(AtomicUsize::new(0));
    let b: Vec<f64> = (0..MANY_ROWS).map(noise(1)).collect();
    let rhs = (0..8).map(|_| RightHandSide::new(&b)).collect();
    let options = MlsmrOptions {
        local_size,
        ..MlsmrOptions::new(OPTIONS.tol, 1)
    };
    mlsmr(
        &op,
        rhs,
        &IdentityOp { n: op.ncols() },
        options,
        Control::default(),
    )
    .unwrap();
    assert_eq!(op.0.into_inner(), widest);
}

/// Each right-hand side under its first place and with its count, also where a later call gets them
/// in another order.
#[rstest]
fn a_call_tells_each_iteration(#[values(1, 3, 9)] count: usize) {
    let (op, bs) = (dense(), columns(count));
    let m = jacobi(&op);
    let rhs = bs.iter().map(RightHandSide::new).collect();
    let few = MlsmrOptions::new(OPTIONS.tol, 3);
    let heard = Collect::new(|at: &Iteration| Some(*at));
    let control = Control::listening(&heard);
    let first = mlsmr(&op, rhs, &m, few, control).unwrap();
    let rest = first.into_iter().rev().map(|r| r.resume().unwrap());
    let results = mlsmr(&op, rest.collect(), &m, OPTIONS, control).unwrap();
    let heard = heard.into_inner();
    for (j, (b, result)) in bs.iter().zip(results.iter().rev()).enumerate() {
        let own: Vec<_> = heard.iter().filter(|at| at.response == j).collect();
        assert!(own.iter().map(|at| at.iteration).eq(1..=result.iterations));
        let last = own.last().unwrap();
        let relative = result.residual_norm / vec_norm(b);
        assert!(
            (last.relative_residual - relative).abs() <= 1e-6,
            "{last:?}, {relative}"
        );
        assert!(last.backward_error < own[0].backward_error);
    }
}

/// `b = 0` has no norm to divide by: its errors are relative to the start's residual.
#[test]
fn a_zero_right_hand_side_has_finite_errors() {
    let op = dense();
    let rhs = RightHandSide::new(vec![0.0; 60]).with_start(vec![1.0; 20]);
    let heard = Collect::new(|at: &Iteration| Some(at.relative_residual));
    let control = Control::listening(&heard);
    mlsmr(&op, vec![rhs], &jacobi(&op), OPTIONS, control).unwrap();
    let heard = heard.into_inner();
    assert!(heard.iter().all(|at| (0.0..=1.0).contains(at)), "{heard:?}");
    assert!(heard.last() < heard.first(), "{heard:?}");
}
