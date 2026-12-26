//! Several columns together: each gets what `mlsmr` promises for it.
use inflight::parallel::testing::assert_pool_independent;
use rstest::rstest;

use crate::lsmr::fixtures::{jacobi, noise, normal_equation_residual, DenseOp, DiagOp};
use crate::lsmr::{
    block_mlsmr, mlsmr, together, vec_norm, Column, EscalationHandler, EscalationPolicy,
    IdentityOp, LsmrResult, LsmrStopReason, MlsmrOptions, Progress, RightHandSide,
};
use crate::{Operator, SolveError};

const TOL: f64 = 1e-10;

/// 60 rows on 20 columns whose scales span three decades.
fn dense() -> DenseOp {
    let entry = noise(1);
    let scaled = |i: usize| entry(i) * 0.7f64.powi((i % 20) as i32);
    DenseOp {
        rows: 60,
        cols: 20,
        data: (0..60 * 20).map(scaled).collect(),
    }
}

fn columns(count: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|j| (0..60).map(noise(2 + j)).collect())
        .collect()
}

fn cold(b: &[f64]) -> RightHandSide<'_> {
    RightHandSide {
        b: b.into(),
        start: None,
        maxiter: 200,
    }
}

fn solve(
    op: &dyn Operator,
    columns: Vec<RightHandSide<'_>>,
    m: &dyn Operator,
) -> Result<Vec<LsmrResult>, SolveError> {
    block_mlsmr(op, columns, m, TOL, MlsmrOptions::default())
}

fn assert_solved(op: &DenseOp, b: &[f64], result: &LsmrResult) {
    assert!(result.converged(), "{:?}", result.stop_reason);
    let r = result.true_residual.as_ref().expect("an audited stop");
    let ax = crate::lsmr::fixtures::residual(op, &result.x, b);
    assert_eq!(r, &ax, "the residual is not the column's own");
    let gradient = normal_equation_residual(op, &result.x, b);
    assert!(gradient <= 10.0 * TOL * vec_norm(b), "{gradient:e}");
}

/// The part of `b` outside the range, plus `small` times one inside: a gradient that small.
fn nearly_solved(op: &DenseOp, b: &[f64], small: f64) -> Vec<f64> {
    let m = jacobi(op);
    let solved = mlsmr(op, b, &m, 1e-15, 200, None, MlsmrOptions::default()).unwrap();
    let x: Vec<f64> = solved.x.iter().map(|x| x - small).collect();
    crate::lsmr::fixtures::residual(op, &x, b)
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
            start: (j % 3 == 1).then_some(&start),
            ..cold(b)
        })
        .collect();
    let results = solve(&op, rhs.clone(), &m).unwrap();
    assert_eq!(results.len(), count);
    for ((b, rhs), result) in bs.iter().zip(&rhs).zip(&results) {
        assert_solved(&op, b, result);
        let alone = mlsmr(&op, b, &m, TOL, 200, rhs.start, MlsmrOptions::default()).unwrap();
        assert!(result.iterations < alone.iterations || count == 1);
    }
    assert_pool_independent(|| {
        let results = solve(&op, rhs.clone(), &m).unwrap();
        let bits = results.iter().flat_map(|r| &r.x).map(|x| x.to_bits());
        bits.collect::<Vec<_>>()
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
    let mut ax = vec![0.0; 60];
    op.apply(&[1.0; 20], &mut ax).unwrap();
    let (zero, twice) = (vec![0.0; 60], b.iter().map(|b| 2.0 * b).collect::<Vec<_>>());
    let nearly = nearly_solved(&op, &other, 1e-9);
    let exact = RightHandSide {
        start: Some(&[1.0; 20]),
        ..cold(&ax)
    };
    let rhs = [cold(&b), cold(&zero), exact, cold(&twice), cold(&nearly)];
    let results = solve(&op, rhs.to_vec(), &m).unwrap();
    let stops = [1, 2].map(|j| results[j].stop_reason);
    assert_eq!(
        stops,
        [LsmrStopReason::ZeroRhs, LsmrStopReason::WarmStartExact]
    );
    for j in [0, 3, 4] {
        assert_solved(&op, &rhs[j].b, &results[j]);
    }
    let alone = mlsmr(&op, &nearly, &m, TOL, 200, None, MlsmrOptions::default()).unwrap();
    let report = |r: &LsmrResult| (r.x.clone(), r.iterations, r.normal_eq_residual);
    assert_eq!(report(&results[4]), report(&alone));
}

/// Together the columns overflow, though none does alone; the failed block costs them no iterations.
#[test]
fn an_error_of_the_block_is_no_columns() {
    let (op, m) = (dense(), IdentityOp { n: 20 });
    let huge = |b: Vec<f64>| b.iter().map(|b| b * 1e305).collect::<Vec<_>>();
    let rhs = columns(3).into_iter().map(huge).map(|b| {
        let alone = mlsmr(&op, &b, &m, TOL, 200, None, MlsmrOptions::default()).unwrap();
        RightHandSide {
            b: b.into(),
            start: None,
            maxiter: alone.iterations,
        }
    });
    let results = solve(&op, rhs.collect(), &m).unwrap();
    assert!(results.iter().all(LsmrResult::converged));
}

/// Under a metric that reads low the block's audits refute stops: those columns go on from the `x`
/// measured.
#[test]
fn a_refuted_column_goes_on_alone() {
    let op = dense();
    let m = DiagOp((0..20).map(|i| 0.03f64.powi(i % 3)).collect());
    let bs = columns(3);
    let mut block = [0, 1, 2].map(|j| Column::new(&op, &m, cold(&bs[j]), TOL).unwrap());
    together(&op, &m, &mut block, MlsmrOptions::default()).unwrap();
    for (b, column) in bs.iter().zip(block).take(2) {
        assert!(column.done.is_none() && column.iterations > 0);
        let left = normal_equation_residual(&op, column.x.as_ref().unwrap(), b);
        assert!(left < 1e-6 * vec_norm(b), "{left:e}");
        let result = column.alone(&op, &m, MlsmrOptions::default()).unwrap();
        assert_solved(&op, b, &result);
    }
}

/// Each column keeps to its own budget, and reports relative to its own `‖Âᵀb‖`.
#[test]
fn budgets_are_the_columns_own() {
    let op = dense();
    let m = jacobi(&op);
    let bs = columns(3);
    let mut rhs = bs.iter().map(|b| cold(b)).collect::<Vec<_>>();
    (rhs[0].maxiter, rhs[1].maxiter) = (0, 2);
    rhs[0].start = Some(&[0.5; 20]);
    let results = solve(&op, rhs, &m).unwrap();
    for (j, spent) in [(0, 0), (1, 2)] {
        assert_eq!(results[j].stop_reason, LsmrStopReason::MaxIterations);
        assert_eq!(results[j].iterations, spent);
    }
    assert_solved(&op, &bs[2], &results[2]);
    let start = Some(&[0.5; 20][..]);
    let alone = mlsmr(&op, &bs[0], &m, TOL, 0, start, MlsmrOptions::default()).unwrap();
    let ratio = results[0].normal_eq_residual / alone.normal_eq_residual;
    assert!((ratio - 1.0).abs() < 1e-12, "{ratio}");
}

/// Hands off where the residual it reads is below the level.
#[derive(Clone, Copy)]
struct Below(f64);

impl EscalationPolicy for Below {
    fn handler(&self) -> Box<dyn EscalationHandler> {
        Box::new(*self)
    }
}

impl EscalationHandler for Below {
    fn should_escalate(&mut self, progress: Progress) -> bool {
        progress.normal_eq_residual < self.0
    }
}

/// The rule reads the largest residual, so no column is handed off above its level, and each goes on
/// from where it was left. One of the three falls below the level an iteration before the others.
#[test]
fn the_slowest_column_hands_the_block_off() {
    let op = dense();
    let m = jacobi(&op);
    let bs = columns(3);
    let options = MlsmrOptions {
        escalation: Some(&Below(0.024)),
        local_size: None,
    };
    let rhs = bs.iter().map(|b| cold(b)).collect();
    let handed = block_mlsmr(&op, rhs, &m, TOL, options).unwrap();
    for handed in &handed {
        assert_eq!(handed.stop_reason, LsmrStopReason::Escalated);
        assert!(handed.normal_eq_residual < 0.024);
    }
    let rhs = bs.iter().zip(&handed).map(|(b, handed)| RightHandSide {
        start: Some(&handed.x),
        ..cold(b)
    });
    let results = solve(&op, rhs.collect(), &m).unwrap();
    for (b, result) in bs.iter().zip(&results) {
        assert_solved(&op, b, result);
    }
}

/// A step the block refuses costs its columns no iteration: beside the second's scale the first's
/// direction is too small.
#[test]
fn a_refused_step_is_not_charged() {
    let op = DiagOp(vec![1.0, 1.0, 1e10]);
    let m = IdentityOp { n: 3 };
    let mut rhs = vec![cold(&[1.0, 0.0, 0.0]), cold(&[0.0, 1.0, 1e-10])];
    rhs[0].maxiter = 1;
    let results = block_mlsmr(&op, rhs, &m, 1e-12, MlsmrOptions::default()).unwrap();
    assert_eq!(results[0].x, [1.0, 0.0, 0.0]);
}

/// Together the columns show the metric indefinite, which each alone would hide.
#[test]
fn an_error_that_is_no_overflow_surfaces() {
    let (op, m) = (IdentityOp { n: 3 }, DiagOp(vec![1.0, 1.0, -1.0]));
    let mut rhs = vec![cold(&[1.2, 0.0, 1.0]), cold(&[0.0, 1.2, 1.0])];
    rhs.iter_mut().for_each(|rhs| rhs.maxiter = 0);
    let one = solve(&op, rhs[..1].to_vec(), &m);
    assert!(one.is_ok());
    let both = solve(&op, rhs, &m);
    assert!(matches!(both, Err(SolveError::InvalidInput { .. })));
}

/// The first column is above the level after its only iteration, the others below.
#[test]
fn a_column_out_of_budget_holds_up_no_hand_off() {
    let op = dense();
    let bs = columns(3);
    let mut rhs: Vec<_> = bs.iter().map(|b| cold(b)).collect();
    rhs[0].maxiter = 1;
    let options = MlsmrOptions {
        escalation: Some(&Below(0.35)),
        local_size: None,
    };
    let handed = block_mlsmr(&op, rhs, &jacobi(&op), TOL, options).unwrap();
    assert!(handed[0].normal_eq_residual > 0.35);
    assert!(handed.iter().all(|handed| handed.iterations == 1));
}
