//! Several columns together: each gets what `mlsmr` promises for it.
use inflight::parallel::testing::assert_pool_independent;
use rstest::rstest;

use crate::lsmr::fixtures::{jacobi, noise, normal_equation_residual, residual, DenseOp, DiagOp};
use crate::lsmr::{
    block_mlsmr, mlsmr, together, vec_norm, Column, IdentityOp, LsmrResult, LsmrStopReason,
    MlsmrOptions, RightHandSide,
};
use crate::{Operator, SolveError};

const TOL: f64 = 1e-10;

/// Noise in columns whose scales fall by `decay` each.
fn scaled(rows: usize, cols: usize, decay: f64, seed: usize) -> DenseOp {
    let entry = noise(seed);
    let data = (0..rows * cols).map(|i| entry(i) * decay.powi((i % cols) as i32));
    let data = data.collect();
    DenseOp { rows, cols, data }
}

fn dense() -> DenseOp {
    scaled(60, 20, 0.7, 1)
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
    let solved = mlsmr(op, b, &m, 1e-15, 200, None, MlsmrOptions::default()).unwrap();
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
            start: (j % 3 == 1).then_some(&start),
            ..cold(b)
        })
        .collect();
    let results = block_mlsmr(&op, rhs.clone(), &m, TOL, None).unwrap();
    assert_eq!(results.len(), count);
    for ((b, rhs), result) in bs.iter().zip(&rhs).zip(&results) {
        assert_solved(&op, b, result);
        let alone = mlsmr(&op, b, &m, TOL, 200, rhs.start, MlsmrOptions::default()).unwrap();
        assert!(result.iterations < alone.iterations || count == 1);
    }
    assert_pool_independent(|| {
        let results = block_mlsmr(&op, rhs.clone(), &m, TOL, None).unwrap();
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
    let results = block_mlsmr(&op, rhs.to_vec(), &m, TOL, None).unwrap();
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
    let results = block_mlsmr(&op, rhs.collect(), &m, TOL, None).unwrap();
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
    together(&op, &m, &mut block, None).unwrap();
    for (b, column) in bs.iter().zip(block).take(2) {
        assert!(column.done.is_none() && column.iterations > 0);
        let left = normal_equation_residual(&op, column.x.as_ref().unwrap(), b);
        assert!(left < 1e-6 * vec_norm(b), "{left:e}");
        let result = column.finish(&op, &m, MlsmrOptions::default()).unwrap();
        assert_solved(&op, b, &result);
    }
}

/// `M⁻¹ = diag(0, 1)` never mends an error the block left in the first entry: the column goes back to
/// its start, and keeps the block's `x` where the budget does not reach.
#[test]
fn a_column_the_block_misleads_starts_over() {
    let (op, m) = (IdentityOp { n: 2 }, DiagOp(vec![0.0, 1.0]));
    for (maxiter, converged, x) in [(10, true, [0.0, 1.0]), (1, false, [1.0, 1.0])] {
        let b = [0.0, 1.0];
        let rhs = RightHandSide {
            maxiter,
            ..cold(&b)
        };
        let mut column = Column::new(&op, &m, rhs, TOL).unwrap();
        (column.iterations, column.x) = (1, Some(vec![1.0, 1.0].into()));
        let result = column.finish(&op, &m, MlsmrOptions::default()).unwrap();
        assert_eq!((result.converged(), &result.x[..]), (converged, &x[..]));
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
    let results = block_mlsmr(&op, rhs, &m, TOL, None).unwrap();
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

/// A step the block refuses costs its columns no iteration: beside the second's scale the first's
/// direction is too small.
#[test]
fn a_refused_step_is_not_charged() {
    let op = DiagOp(vec![1.0, 1.0, 1e10]);
    let m = IdentityOp { n: 3 };
    let mut rhs = vec![cold(&[1.0, 0.0, 0.0]), cold(&[0.0, 1.0, 1e-10])];
    rhs[0].maxiter = 1;
    let results = block_mlsmr(&op, rhs, &m, 1e-12, None).unwrap();
    assert_eq!(results[0].x, [1.0, 0.0, 0.0]);
}

/// Together the columns show the metric indefinite, which each alone would hide.
#[test]
fn an_error_that_is_no_overflow_surfaces() {
    let (op, m) = (IdentityOp { n: 3 }, DiagOp(vec![1.0, 1.0, -1.0]));
    let mut rhs = vec![cold(&[1.2, 0.0, 1.0]), cold(&[0.0, 1.2, 1.0])];
    rhs.iter_mut().for_each(|rhs| rhs.maxiter = 0);
    let one = block_mlsmr(&op, rhs[..1].to_vec(), &m, TOL, None);
    assert!(one.is_ok());
    let both = block_mlsmr(&op, rhs, &m, TOL, None);
    assert!(matches!(both, Err(SolveError::InvalidInput { .. })));
}

/// Two steps use the space up, and what deflation dropped the estimate does not show: the columns
/// leave with most of their budget.
#[test]
fn a_block_out_of_space_leaves_its_columns_their_budget() {
    let op = scaled(8, 8, 0.03, 3);
    let bs = [20, 21, 22, 23].map(|seed| (0..8).map(noise(seed)).collect::<Vec<_>>());
    let rhs = bs.iter().map(|b| cold(b)).collect();
    let results = block_mlsmr(&op, rhs, &IdentityOp { n: 8 }, TOL, None).unwrap();
    assert!(results.iter().all(|r| r.converged() && r.iterations < 100));
}
