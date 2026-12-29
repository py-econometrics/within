//! Several columns together: each gets what `mlsmr` promises for it.
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use inflight::parallel::testing::assert_pool_independent;
use rstest::rstest;

use super::determinism::fingerprint;
use crate::lsmr::fixtures::{
    consistent_rhs, jacobi, lsmr, noise, normal_equation_residual, residual, scaled, single,
    watched, DenseOp, DiagOp, FixedIterations,
};
use crate::lsmr::{
    mlsmr, together, vec_norm, Column, EscalationHandler, EscalationPolicy, IdentityOp, LsmrResult,
    LsmrStopReason, MlsmrOptions, Progress, RightHandSide,
};
use crate::{Control, SolveError};

const TOL: f64 = 1e-10;

pub(super) fn dense() -> DenseOp {
    scaled(60, 20, 0.7, 1)
}

pub(super) fn columns(count: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|j| (0..60).map(noise(2 + j)).collect())
        .collect()
}

pub(super) const OPTIONS: MlsmrOptions<'static> = MlsmrOptions::new(TOL, 200);

fn assert_solved(op: &DenseOp, b: &[f64], result: &LsmrResult) {
    assert!(result.converged(), "{:?}", result.stop_reason);
    let r = result.true_residual.as_ref().expect("an audited stop");
    let own = residual(op, &result.x, b);
    assert_eq!(r, &own, "the residual is not the column's own");
    let gradient = normal_equation_residual(op, &result.x, b);
    assert!(gradient <= 10.0 * TOL * vec_norm(b), "{gradient:e}");
}

/// The part of `b` outside the range, plus `small` times one inside: a gradient that small.
fn nearly_solved(op: &DenseOp, b: &[f64], small: f64) -> Vec<f64> {
    let m = jacobi(op);
    let solved = single(op, b, &m, None, MlsmrOptions::new(1e-15, 200)).unwrap();
    let x: Vec<f64> = solved.x.iter().map(|x| x - small).collect();
    residual(op, &x, b)
}

/// Cold and warm columns side by side, in blocks of any width and more than one, in fewer steps
/// than alone, and with the same bits in any pool.
#[rstest]
fn every_column_is_solved(#[values(1, 2, 3, 5, 8, 11)] count: usize) {
    let op = dense();
    let m = jacobi(&op);
    let bs = columns(count);
    let start = vec![0.5; 20];
    let rhs: Vec<_> = (bs.iter().enumerate())
        .map(|(j, b)| RightHandSide {
            start: (j % 3 == 1).then(|| (&start).into()),
            ..RightHandSide::new(b)
        })
        .collect();
    let results = mlsmr(&op, rhs.clone(), &m, OPTIONS, Control::default()).unwrap();
    assert_eq!(results.len(), count);
    for ((b, rhs), result) in bs.iter().zip(&rhs).zip(&results) {
        assert_solved(&op, b, result);
        let alone = single(&op, b, &m, rhs.start.as_deref(), OPTIONS).unwrap();
        assert!(result.iterations < alone.iterations || count == 1);
    }
    assert_pool_independent(|| {
        let results = mlsmr(&op, rhs.clone(), &m, OPTIONS, Control::default()).unwrap();
        results.iter().map(fingerprint).collect::<Vec<_>>()
    });
}

/// What a block cannot tell apart or has no gradient for goes on alone: a zero and an exactly
/// solved column, a multiple, and one whose gradient hides below `√ε` beside the others'. The last
/// gets from the block nothing it could mistake for its own.
#[test]
fn a_column_the_block_leaves_ends_as_it_does_alone() {
    let op = dense();
    let m = jacobi(&op);
    let [b, other] = columns(2).try_into().unwrap();
    let ax = consistent_rhs(&op, &[1.0; 20]);
    let (zero, twice) = (vec![0.0; 60], b.iter().map(|b| 2.0 * b).collect::<Vec<_>>());
    let nearly = nearly_solved(&op, &other, 1e-9);
    let exact = RightHandSide::new(&ax).with_start(&[1.0; 20]);
    let rhs = [
        RightHandSide::new(&b),
        RightHandSide::new(&zero),
        exact,
        RightHandSide::new(&twice),
        RightHandSide::new(&nearly),
    ];
    let results = mlsmr(&op, rhs.to_vec(), &m, OPTIONS, Control::default()).unwrap();
    let stops = [1, 2].map(|j| results[j].stop_reason);
    assert_eq!(
        stops,
        [LsmrStopReason::ZeroRhs, LsmrStopReason::WarmStartExact]
    );
    for j in [0, 3, 4] {
        assert_solved(&op, &rhs[j].b, &results[j]);
    }
    let alone = single(&op, &nearly, &m, None, OPTIONS).unwrap();
    assert_eq!(fingerprint(&results[4]), fingerprint(&alone));
}

/// Together the columns overflow, though none does alone; the failed block costs them no iterations.
#[test]
fn an_error_of_the_block_is_no_columns() {
    let (op, m) = (dense(), IdentityOp { n: 20 });
    let huge = |b: Vec<f64>| b.iter().map(|b| b * 1e305).collect::<Vec<_>>();
    let rhs = columns(3).into_iter().map(huge).map(|b| {
        let alone = lsmr(&op, &b, TOL, 200, None).unwrap();
        RightHandSide {
            before: 200 - alone.iterations,
            ..RightHandSide::new(b)
        }
    });
    let results = mlsmr(&op, rhs.collect(), &m, OPTIONS, Control::default()).unwrap();
    assert!(results.iter().all(LsmrResult::converged));
}

/// The n-th handler asks once, at the n-th of these iterations.
struct InTurn(&'static [usize], AtomicUsize);

struct Once(usize);

impl EscalationPolicy for InTurn {
    fn handler(&self) -> Box<dyn EscalationHandler> {
        let at = self.0.get(self.1.fetch_add(1, Relaxed));
        Box::new(Once(at.copied().unwrap_or(usize::MAX)))
    }
}

impl EscalationHandler for Once {
    fn should_escalate(&mut self, progress: Progress) -> bool {
        progress.iteration == self.0
    }
}

/// The block goes on until the last of its columns has asked, whenever the others did, and one that
/// solves itself does not hold it.
#[test]
fn a_block_escalates_once_every_column_left_has_asked() {
    let op = dense();
    let mut bs = columns(4);
    bs[3].fill(0.0);
    let rhs = bs.iter().map(RightHandSide::new).collect();
    let policy = InTurn(&[3, 2, 4], AtomicUsize::new(0));
    let options = MlsmrOptions {
        escalation: Some(&policy),
        ..OPTIONS
    };
    let results = mlsmr(&op, rhs, &jacobi(&op), options, Control::default()).unwrap();
    let stops = [0, 1, 2, 3].map(|j| (results[j].stop_reason, results[j].iterations));
    let escalated = (LsmrStopReason::Escalated, 4);
    let zero = (LsmrStopReason::ZeroRhs, 0);
    assert_eq!(stops, [escalated, escalated, escalated, zero]);
    // The next preconditioner goes on with the columns left.
    let left: Vec<_> = (results.into_iter())
        .filter_map(LsmrResult::resume)
        .collect();
    assert_eq!(left.len(), 3);
    let results = mlsmr(&op, left, &jacobi(&op), OPTIONS, Control::default()).unwrap();
    for (b, result) in bs.iter().zip(&results) {
        assert_solved(&op, b, result);
        assert!(result.iterations > 4);
    }
}

/// Under a metric that reads low the block's audits refute stops: those columns go on from the `x`
/// measured.
#[test]
fn a_refuted_column_goes_on_alone() {
    let op = dense();
    let m = DiagOp((0..20).map(|i| 0.03f64.powi(i % 3)).collect());
    let bs = columns(3);
    let mut block =
        [0, 1, 2].map(|j| Column::new(&op, j, RightHandSide::new(&bs[j]), TOL).unwrap());
    watched(OPTIONS, 3, Control::default(), |watch| {
        together(&op, &m, &mut block, watch)
    })
    .unwrap();
    for (b, column) in bs.iter().zip(block).take(2) {
        assert!(column.done.is_none() && column.iterations > 0);
        let left = normal_equation_residual(&op, column.x().unwrap(), b);
        assert!(left < 1e-6 * vec_norm(b), "{left:e}");
        let result = watched(OPTIONS, 3, Control::default(), |watch| {
            column.finish(&op, &m, watch)
        })
        .unwrap();
        assert_solved(&op, b, &result);
    }
}

/// `M⁻¹ = diag(0, 1)` never mends an error the block left in the first entry, and a huge one overflows:
/// the column goes back to its start, and keeps the block's `x` where the budget does not reach.
#[test]
fn a_column_the_block_misleads_starts_over() {
    let (op, m) = (IdentityOp { n: 2 }, DiagOp(vec![0.0, 1.0]));
    let (b, solved) = ([0.0, 1.0], [0.0, 1.0]);
    let off = [1.0, 1.0];
    for (left, maxiter, ends) in [
        (off, 10, solved),
        (off, 1, off),
        ([f64::MAX; 2], 10, solved),
    ] {
        let options = MlsmrOptions::new(TOL, maxiter);
        let mut column = Column::new(&op, 0, RightHandSide::new(&b), TOL).unwrap();
        (column.iterations, column.measured) = (1, Some(left.to_vec()));
        let result = watched(options, 1, Control::default(), |watch| {
            column.finish(&op, &m, watch)
        })
        .unwrap();
        assert_eq!(
            (result.converged(), &result.x[..]),
            (ends == solved, &ends[..])
        );
    }
}

/// One that starts over may stall like any other, and is then the next preconditioner's.
#[test]
fn a_column_that_starts_over_may_escalate() {
    let (op, m) = (IdentityOp { n: 3 }, DiagOp(vec![0.0, 1.0, 0.5]));
    let options = MlsmrOptions {
        escalation: Some(&FixedIterations(1)),
        ..OPTIONS
    };
    let rhs = RightHandSide::new(&[0.0, 1.0, 1.0]);
    let mut column = Column::new(&op, 0, rhs, TOL).unwrap();
    (column.iterations, column.measured) = (1, Some(vec![1.0; 3]));
    let result = watched(options, 1, Control::default(), |watch| {
        column.finish(&op, &m, watch)
    })
    .unwrap();
    assert_eq!(result.stop_reason, LsmrStopReason::Escalated);
    assert_eq!(
        result.x[0], 0.0,
        "from its start, not from where it was misled"
    );
}

/// Each column keeps to what earlier calls left of its budget, and reports relative to its own `‖Âᵀb‖`.
#[test]
fn a_column_has_the_budget_it_has_left() {
    let op = dense();
    let m = jacobi(&op);
    let bs = columns(3);
    let mut rhs = bs.iter().map(RightHandSide::new).collect::<Vec<_>>();
    (rhs[0].before, rhs[1].before) = (200, 198);
    rhs[0].start = Some((&[0.5; 20]).into());
    let results = mlsmr(&op, rhs, &m, OPTIONS, Control::default()).unwrap();
    for j in [0, 1] {
        assert_eq!(results[j].stop_reason, LsmrStopReason::MaxIterations);
        assert_eq!(results[j].iterations, 200);
    }
    assert_solved(&op, &bs[2], &results[2]);
    let start = Some(&[0.5; 20][..]);
    let alone = single(&op, &bs[0], &m, start, MlsmrOptions::new(TOL, 0)).unwrap();
    let ratio = results[0].normal_eq_residual / alone.normal_eq_residual;
    assert!((ratio - 1.0).abs() < 1e-12, "{ratio}");
}

/// A step the block refuses costs its columns no iteration: beside the second's scale the first's
/// direction is too small.
#[test]
fn a_refused_step_is_not_charged() {
    let op = DiagOp(vec![1.0, 1.0, 1e10]);
    let m = IdentityOp { n: 3 };
    let mut rhs = vec![
        RightHandSide::new(&[1.0, 0.0, 0.0]),
        RightHandSide::new(&[0.0, 1.0, 1e-10]),
    ];
    rhs[0].before = 199;
    let results = mlsmr(
        &op,
        rhs,
        &m,
        MlsmrOptions::new(1e-12, 200),
        Control::default(),
    )
    .unwrap();
    assert_eq!(results[0].x, [1.0, 0.0, 0.0]);
}

/// Together the columns show the metric indefinite, which each alone would hide.
#[test]
fn an_error_that_is_no_overflow_surfaces() {
    let (op, m) = (IdentityOp { n: 3 }, DiagOp(vec![1.0, 1.0, -1.0]));
    let mut rhs = vec![
        RightHandSide::new(&[1.2, 0.0, 1.0]),
        RightHandSide::new(&[0.0, 1.2, 1.0]),
    ];
    rhs.iter_mut().for_each(|rhs| rhs.before = 200);
    let one = mlsmr(&op, rhs[..1].to_vec(), &m, OPTIONS, Control::default());
    assert!(one.is_ok());
    let both = mlsmr(&op, rhs, &m, OPTIONS, Control::default());
    assert!(matches!(both, Err(SolveError::InvalidInput { .. })));
}

/// Two steps use the space up, and what deflation dropped the estimate does not show: the columns
/// leave with most of their budget.
#[test]
fn a_block_out_of_space_leaves_its_columns_their_budget() {
    let op = scaled(8, 8, 0.03, 3);
    let bs = [20, 21, 22, 23].map(|seed| (0..8).map(noise(seed)).collect::<Vec<_>>());
    let rhs = bs.iter().map(RightHandSide::new).collect();
    let results = mlsmr(&op, rhs, &IdentityOp { n: 8 }, OPTIONS, Control::default()).unwrap();
    assert!(results.iter().all(|r| r.converged() && r.iterations < 100));
}

/// No right-hand side is no work, and an error names the one refused.
#[test]
fn any_number_of_columns_is_checked_first() {
    let op = dense();
    let solve = |rhs| mlsmr(&op, rhs, &IdentityOp { n: 20 }, OPTIONS, Control::default());
    assert!(solve(vec![]).unwrap().is_empty());
    let [good, mut bad] = columns(2).try_into().unwrap();
    bad[7] = f64::NAN;
    let error = solve(vec![RightHandSide::new(&good), RightHandSide::new(&bad)]).unwrap_err();
    assert!(
        error.to_string().contains("right-hand side 1: entry 7"),
        "{error}"
    );
}
