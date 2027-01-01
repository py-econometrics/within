//! What stops a call, and what a call tells.

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

use inflight::parallel::testing::in_pool;
use inflight::{Collect, Convergence, Listen, Tally};
use rstest::rstest;

use super::block::{columns, dense, OPTIONS};
use crate::lsmr::fixtures::{jacobi, noise, DenseOp, DiagOp};
use crate::lsmr::plan::MANY_ROWS;
use crate::lsmr::{
    mlsmr, vec_norm, IdentityOp, Iteration, LsmrResult, LsmrStopReason, MlsmrOptions, RightHandSide,
};
use crate::{
    Control, Interrupt, Interruption, LsmrScope, MemStack, Operator, Pack, PackMut, SolveError,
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

/// Asks before each product.
struct Asks<'a>(&'a DenseOp, StopAfter);

impl Asks<'_> {
    fn ask(&self) -> Result<(), SolveError> {
        match self.1.check() {
            ControlFlow::Break(reason) => Err(reason.into()),
            ControlFlow::Continue(()) => Ok(()),
        }
    }
}

impl Operator for Asks<'_> {
    fn nrows(&self) -> usize {
        self.0.nrows()
    }
    fn ncols(&self) -> usize {
        self.0.ncols()
    }
    fn apply_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        self.ask()?;
        self.0.apply_with(x, y, stack)
    }
    fn apply_adjoint_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.ask()?;
        self.0.apply_adjoint_with(x, y, stack)
    }
}

/// Whichever iteration it comes at, also before the first, or in a product, where no later ask repeats
/// it: each column left has the `x` a budget of its iterations gives, and goes on from there.
#[rstest]
#[case::each_audit_refuted(1, 1e-17)]
#[case::alone(1, OPTIONS.tol)]
#[case::block(3, OPTIONS.tol)]
#[case::blocks(9, OPTIONS.tol)]
fn a_stop_leaves_each_column_its_last_iterate(
    #[case] count: usize,
    #[case] tol: f64,
    #[values(false, true)] in_product: bool,
) {
    let (op, bs) = (dense(), columns(count));
    let m = jacobi(&op);
    let options = |maxiter| MlsmrOptions::new(tol, maxiter);
    let rhs = || bs.iter().map(RightHandSide::new).collect();
    let mut budgeted = BTreeMap::new();
    for asked in 0.. {
        let [control, product] = match in_product {
            false => [asked, usize::MAX],
            true => [usize::MAX, asked],
        };
        let (stop, op) = (
            StopAfter(control.into()),
            Asks(&op, StopAfter(product.into())),
        );
        let control = Control::new(&stop, &());
        let results = in_pool(1, || mlsmr(&op, rhs(), &m, options(200), control)).unwrap();
        let reason = LsmrStopReason::Interrupted(Interruption::Deadline);
        let stopped = results.iter().any(|result| result.stop_reason == reason);
        let asks = if in_product { &op.1 } else { &stop };
        assert_eq!(stopped, asks.0.load(Relaxed) > asked, "{asked}");
        if !stopped {
            return assert!(asked > 3);
        }
        for (j, result) in results.into_iter().enumerate() {
            if result.stop_reason != reason {
                continue;
            }
            let same = budgeted.entry(result.iterations).or_insert_with(|| {
                let options = options(result.iterations);
                mlsmr(op.0, rhs(), &m, options, Control::default()).unwrap()
            });
            assert_eq!(result.x, same[j].x, "{asked}, {j}");
            let (x, rest) = (result.x.clone(), result.resume().unwrap());
            assert_eq!(rest.start.as_deref(), Some(&x[..]), "{asked}, {j}");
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

/// On many rows and unknowns blocks run one after another, so a call holds the vectors of one.
#[test]
fn many_rows_solve_one_block_at_a_time() {
    let op = DiagOp((0..MANY_ROWS).map(|i| 1.0 + (i % 5) as f64).collect());
    let bs: Vec<Vec<f64>> = (0..16)
        .map(|j| (0..MANY_ROWS).map(noise(j)).collect())
        .collect();
    let rhs = bs.iter().map(RightHandSide::new).collect();
    let heard = Collect::new(|at: &Iteration| Some(at.response / 8));
    let (m, control) = (IdentityOp { n: MANY_ROWS }, Control::listening(&heard));
    let few = MlsmrOptions::new(OPTIONS.tol, 2);
    in_pool(2, || mlsmr(&op, rhs, &m, few, control)).unwrap();
    let blocks: Vec<usize> = heard.into_inner();
    assert_eq!((blocks.first(), blocks.last()), (Some(&0), Some(&1)));
    assert!(blocks.is_sorted(), "{blocks:?}");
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

/// Nothing is left to iterate on it, unlike beside it in its block.
#[test]
fn a_stop_leaves_a_zero_column_exact() {
    let (op, mut bs) = (dense(), columns(3));
    bs[1].fill(0.0);
    let (rhs, stop) = (bs.iter().map(RightHandSide::new), StopAfter(1.into()));
    let control = Control::new(&stop, &());
    let results = mlsmr(&op, rhs.collect(), &jacobi(&op), OPTIONS, control).unwrap();
    let converged = results.iter().map(LsmrResult::converged);
    assert!(converged.eq([false, true, false]));
}
