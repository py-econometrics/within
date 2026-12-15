use super::*;
use crate::lsmr::fixtures::DenseOp;
use crate::lsmr::{mlsmr, MlsmrOptions};
use crate::{IdentityOp, Staleness};

/// SplitMix64 in `[-1, 1)`.
fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// Random `rows × cols`, column `j` scaled by `sigma(j)`.
fn dense(rows: usize, cols: usize, seed: u64, sigma: impl Fn(usize) -> f64) -> DenseOp {
    let mut next = rng(seed);
    let data = (0..rows * cols).map(|k| next() * sigma(k % cols)).collect();
    DenseOp { rows, cols, data }
}

fn column(rows: usize, seed: u64) -> Vec<f64> {
    let mut next = rng(seed);
    (0..rows).map(|_| next()).collect()
}

/// A diagonal operator, square.
struct Diag(Vec<f64>);

impl Operator for Diag {
    fn nrows(&self) -> usize {
        self.0.len()
    }
    fn ncols(&self) -> usize {
        self.0.len()
    }
    fn apply_with(&self, x: &[f64], y: &mut [f64], _: &mut MemStack) -> Result<(), SolveError> {
        y.iter_mut()
            .zip(x)
            .zip(&self.0)
            .for_each(|((y, x), d)| *y = d * x);
        Ok(())
    }
    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_with(x, y, stack)
    }
}

fn frobenius(op: &dyn Operator) -> f64 {
    let mut e = vec![0.0; op.ncols()];
    let mut y = vec![0.0; op.nrows()];
    let mut sq = 0.0;
    for j in 0..op.ncols() {
        e[j] = 1.0;
        op.apply(&e, &mut y).unwrap();
        sq += y.iter().map(|v| v * v).sum::<f64>();
        e[j] = 0.0;
    }
    sq.sqrt()
}

/// Each result is certified and its `x` measures as solved: `‖r‖ ≤ tol‖b‖` or
/// `‖Aᵀr‖ ≤ tol‖A‖_F‖r‖`.
fn assert_solved(op: &dyn Operator, bs: &[Vec<f64>], results: &[LsmrResult], tol: f64) {
    let a_norm = frobenius(op);
    for (j, (b, got)) in bs.iter().zip(results).enumerate() {
        assert!(got.converged(), "column {j}: {:?}", got.stop_reason);
        let mut r = vec![0.0; op.nrows()];
        op.apply(&got.x, &mut r).unwrap();
        r.iter_mut().zip(b).for_each(|(r, b)| *r = b - *r);
        let mut g = vec![0.0; op.ncols()];
        op.apply_adjoint(&r, &mut g).unwrap();
        let (r, g, b) = (vec_norm(&r), vec_norm(&g), vec_norm(b));
        assert!(
            r <= tol * b || g <= tol * a_norm * r,
            "column {j}: ‖r‖ = {r:e}, ‖Aᵀr‖ = {g:e}, ‖b‖ = {b:e}"
        );
    }
}

/// Each `x` within `rel` of `mlsmr`'s at a tighter tolerance.
fn assert_near_columns(
    op: &dyn Operator,
    m: &dyn Operator,
    bs: &[Vec<f64>],
    results: &[LsmrResult],
    rel: f64,
) {
    for (j, (b, got)) in bs.iter().zip(results).enumerate() {
        let alone = mlsmr(op, b, m, 1e-13, 100_000, None, MlsmrOptions::default()).unwrap();
        let peak = alone.x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for (g, e) in got.x.iter().zip(&alone.x) {
            assert!((g - e).abs() <= rel * peak, "column {j}: {g} vs {e}");
        }
    }
}

fn most_iterations(op: &dyn Operator, m: &dyn Operator, bs: &[Vec<f64>], tol: f64) -> usize {
    bs.iter()
        .map(|b| {
            mlsmr(op, b, m, tol, 100_000, None, MlsmrOptions::default())
                .unwrap()
                .iterations
        })
        .max()
        .unwrap()
}

#[test]
fn every_width_certifies_in_the_block() {
    let op = dense(400, 120, 1, |j| 1.0 + j as f64 / 40.0);
    let id = IdentityOp { n: 120 };
    for k in 2..=8 {
        let bs: Vec<Vec<f64>> = (0..k).map(|j| column(400, 10 + j as u64)).collect();
        let (results, stats) = solve(
            &op,
            &mut bs.clone(),
            &id,
            1e-10,
            2000,
            BlockOptions::default(),
        )
        .unwrap();
        assert_eq!(
            (stats.restarts, stats.deflated_rhs, stats.breakdown),
            (0, 0, false),
            "k = {k}"
        );
        assert_solved(&op, &bs, &results, 1e-10);
        assert_near_columns(&op, &id, &bs, &results, 1e-6);
    }
}

/// The block's `‖r‖` per column is LSMR's own, not LSQR's floor under it.
#[test]
fn residual_estimates_are_the_measured_residuals() {
    let op = dense(300, 90, 2, |j| 1.0 + (j % 7) as f64);
    let id = IdentityOp { n: 90 };
    let mut bs: Vec<Vec<f64>> = (0..3).map(|j| column(300, 20 + j)).collect();
    // One consistent column: its residual goes to zero, where LSQR's and LSMR's differ most.
    let mut in_range = vec![0.0; 300];
    op.apply(&column(90, 99), &mut in_range).unwrap();
    bs.push(in_range);
    let (results, stats) = solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-9,
        2000,
        BlockOptions::default(),
    )
    .unwrap();
    assert_eq!(stats.restarts, 0);
    assert_solved(&op, &bs, &results, 1e-9);
    assert_eq!(results[3].stop_reason, LsmrStopReason::ResidualTolerance);
    assert!(stats.audits.len() >= 4);
    for &(it, j, estimated, measured) in &stats.audits {
        let scale = vec_norm(&bs[j]) / pow2_scale(&bs[j]);
        assert!(
            (estimated - measured).abs() <= 1e-6 * measured + 1e-12 * scale,
            "iteration {it}, column {j}: estimated {estimated:e}, measured {measured:e}"
        );
    }
}

/// Six singular values far below a cluster: a column needs a step per outlier it must resolve,
/// the block resolves them together.
#[test]
fn the_block_needs_fewer_iterations_than_its_columns() {
    let n = 400;
    let op = Diag(
        (0..n)
            .map(|i| {
                if i < 6 {
                    1e-3 * (1.0 + i as f64)
                } else {
                    1.0 + (i % 50) as f64 / 50.0
                }
            })
            .collect(),
    );
    let id = IdentityOp { n };
    let bs: Vec<Vec<f64>> = (0..8).map(|j| column(n, 30 + j)).collect();
    let (results, stats) = solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-10,
        5000,
        BlockOptions::default(),
    )
    .unwrap();
    assert_eq!(stats.restarts, 0);
    assert_solved(&op, &bs, &results, 1e-10);
    let alone = most_iterations(&op, &id, &bs, 1e-10);
    eprintln!("outliers: block {} vs alone {alone}", stats.iterations);
    assert!(
        2 * stats.iterations <= alone,
        "block {} vs alone {alone}",
        stats.iterations
    );
}

#[test]
fn dependent_right_hand_sides_deflate() {
    let op = dense(300, 80, 3, |_| 1.0);
    let id = IdentityOp { n: 80 };
    let (b1, b2) = (column(300, 41), column(300, 42));
    let mix =
        |s: f64, t: f64| -> Vec<f64> { b1.iter().zip(&b2).map(|(x, y)| s * x + t * y).collect() };
    let bs = vec![
        b1.clone(),
        b2.clone(),
        b1.clone(),
        mix(2.0, -3.0),
        mix(-0.5, 1e6),
    ];
    let (results, stats) = solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-10,
        2000,
        BlockOptions::default(),
    )
    .unwrap();
    assert_eq!((stats.deflated_rhs, stats.restarts), (3, 0));
    assert_solved(&op, &bs, &results, 1e-10);
    assert_near_columns(&op, &id, &bs, &results, 1e-6);
}

/// Columns that differ by `1e-6 … 1e-13` of their norm: each difference is a direction of its
/// own, kept and solved for.
#[test]
fn nearly_dependent_right_hand_sides_keep_their_differences() {
    let op = dense(300, 80, 4, |_| 1.0);
    let id = IdentityOp { n: 80 };
    let b1 = column(300, 51);
    let near = |eps: f64, seed: u64| -> Vec<f64> {
        b1.iter()
            .zip(column(300, seed))
            .map(|(x, d)| x + eps * d)
            .collect()
    };
    let bs = vec![b1.clone(), near(1e-6, 52), near(1e-10, 53), near(1e-13, 54)];
    let (results, stats) = solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-10,
        2000,
        BlockOptions::default(),
    )
    .unwrap();
    assert_eq!((stats.deflated_rhs, stats.restarts), (0, 0));
    assert_solved(&op, &bs, &results, 1e-10);
    assert_near_columns(&op, &id, &bs, &results, 1e-6);
}

/// Five distinct singular values: the block's space ends after a few steps, its directions
/// vanishing one by one.
#[test]
fn an_exhausted_space_ends_certified() {
    let n = 60;
    let op = Diag((0..n).map(|i| 1.0 + (i % 5) as f64).collect());
    let id = IdentityOp { n };
    let bs: Vec<Vec<f64>> = (0..4).map(|j| column(n, 60 + j)).collect();
    let (results, stats) = solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-12,
        500,
        BlockOptions::default(),
    )
    .unwrap();
    assert_eq!(stats.restarts, 0);
    assert!(stats.iterations <= 6, "{} iterations", stats.iterations);
    assert_solved(&op, &bs, &results, 1e-12);
    for (b, got) in bs.iter().zip(&results) {
        for ((x, b), d) in got.x.iter().zip(b).zip(&op.0) {
            assert!((x - b / d).abs() <= 1e-10, "{x} vs {}", b / d);
        }
    }
}

/// The right-hand sides span an invariant subspace smaller than the block: directions vanish in
/// the very first steps.
#[test]
fn right_hand_sides_in_a_small_invariant_subspace() {
    let n = 50;
    let op = Diag((0..n).map(|i| 1.0 + i as f64).collect());
    let id = IdentityOp { n };
    // Each column lives on three coordinates; together on five.
    let unit = |at: &[usize]| -> Vec<f64> {
        let mut b = vec![0.0; n];
        at.iter()
            .enumerate()
            .for_each(|(k, &i)| b[i] = 1.0 + k as f64);
        b
    };
    let bs = vec![
        unit(&[0, 1, 2]),
        unit(&[1, 2, 3]),
        unit(&[2, 3, 4]),
        unit(&[0, 2, 4]),
    ];
    let (results, stats) = solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-12,
        500,
        BlockOptions::default(),
    )
    .unwrap();
    assert_eq!(stats.restarts, 0);
    assert!(stats.deflated > 0 && stats.iterations <= 3, "{stats:?}");
    assert_solved(&op, &bs, &results, 1e-12);
}

#[test]
fn zero_and_lone_columns() {
    let op = dense(100, 30, 5, |_| 1.0);
    let id = IdentityOp { n: 30 };
    let (b, zero) = (column(100, 70), vec![0.0; 100]);
    let results = block_mlsmr(
        &op,
        &mut [zero.clone(), b.clone(), zero.clone()],
        &id,
        1e-10,
        500,
        BlockOptions::default(),
    )
    .unwrap();
    let alone = mlsmr(&op, &b, &id, 1e-10, 500, None, MlsmrOptions::default()).unwrap();
    assert_eq!(results[0].stop_reason, LsmrStopReason::ZeroRhs);
    assert_eq!(results[2].stop_reason, LsmrStopReason::ZeroRhs);
    assert!(results[1]
        .x
        .iter()
        .zip(&alone.x)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    let bs = vec![b.clone(), zero, column(100, 71)];
    let results = block_mlsmr(
        &op,
        &mut bs.clone(),
        &id,
        1e-10,
        500,
        BlockOptions::default(),
    )
    .unwrap();
    assert_eq!(results[1].stop_reason, LsmrStopReason::ZeroRhs);
    assert!(results[1].x.iter().all(|&v| v == 0.0));
    assert!(results[0].converged() && results[2].converged());
    assert!(
        block_mlsmr(&op, &mut [], &id, 1e-10, 500, BlockOptions::default())
            .unwrap()
            .is_empty()
    );
}

/// A column orthogonal to `A`'s range shows the block no gradient: it ends as `mlsmr` ends it,
/// the others in the block.
#[test]
fn a_column_orthogonal_to_the_range() {
    let n = 40;
    let mut diag: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 / 10.0).collect();
    diag[7] = 0.0;
    let op = Diag(diag);
    let id = IdentityOp { n };
    let mut orthogonal = vec![0.0; n];
    orthogonal[7] = 3.0;
    let bs = vec![column(n, 80), orthogonal, column(n, 81)];
    let (results, stats) = solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-10,
        500,
        BlockOptions::default(),
    )
    .unwrap();
    assert_eq!(stats.restarts, 1);
    assert_eq!(
        results[1].stop_reason,
        LsmrStopReason::InitialNormalEquationResidualZero
    );
    assert!(results[1].x.iter().all(|&v| v == 0.0));
    assert_solved(&op, &bs, &results, 1e-10);
}

/// Two equal columns and a zero one in `A`: `x` stays in `Aᵀ`'s range.
#[test]
fn a_rank_deficient_operator() {
    let (rows, cols) = (200, 40);
    let mut op = dense(rows, cols, 6, |_| 1.0);
    for i in 0..rows {
        op.data[i * cols + 5] = op.data[i * cols + 4];
        op.data[i * cols + 9] = 0.0;
    }
    let id = IdentityOp { n: cols };
    let bs: Vec<Vec<f64>> = (0..4).map(|j| column(rows, 90 + j)).collect();
    let (results, stats) = solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-10,
        2000,
        BlockOptions::default(),
    )
    .unwrap();
    assert_eq!(stats.restarts, 0);
    assert_solved(&op, &bs, &results, 1e-10);
    for got in &results {
        assert!(
            (got.x[4] - got.x[5]).abs() <= 1e-8 && got.x[9] == 0.0,
            "{} {} {}",
            got.x[4],
            got.x[5],
            got.x[9]
        );
    }
}

/// `M` singular with its kernel inside `A`'s: harmless, as for `mlsmr`.
#[test]
fn a_singular_preconditioner() {
    let (rows, cols) = (200, 40);
    let mut op = dense(rows, cols, 7, |j| 1.0 + j as f64);
    for i in 0..rows {
        op.data[i * cols + 3] = 0.0;
    }
    let m = Diag(
        (0..cols)
            .map(|j| {
                if j == 3 {
                    0.0
                } else {
                    1.0 / (1.0 + j as f64).powi(2)
                }
            })
            .collect(),
    );
    let bs: Vec<Vec<f64>> = (0..5).map(|j| column(rows, 100 + j)).collect();
    let (results, stats) = solve(
        &op,
        &mut bs.clone(),
        &m,
        1e-10,
        2000,
        BlockOptions::default(),
    )
    .unwrap();
    assert_eq!(stats.restarts, 0);
    assert_solved(&op, &bs, &results, 1e-10);
    assert_near_columns(&op, &m, &bs, &results, 1e-6);
}

#[test]
fn an_indefinite_preconditioner_is_an_error() {
    let op = dense(100, 20, 8, |_| 1.0);
    let m = Diag(
        (0..20)
            .map(|j| if j % 2 == 0 { 1.0 } else { -1.0 })
            .collect(),
    );
    let bs: Vec<Vec<f64>> = (0..3).map(|j| column(100, 110 + j)).collect();
    // Some column of the first block has a negative `⟨v, p̃⟩`, or the Cholesky drops it: either
    // way no column may come back certified by the block on a metric that is not one.
    match solve(
        &op,
        &mut bs.clone(),
        &m,
        1e-10,
        200,
        BlockOptions::default(),
    ) {
        Err(SolveError::InvalidInput { message, .. }) => {
            assert!(message.contains("indefinite"), "{message}")
        }
        Ok((results, stats)) => assert!(
            stats.restarts == 3 || results.iter().all(|r| !r.converged()),
            "{stats:?}"
        ),
        Err(other) => panic!("{other:?}"),
    }
}

#[test]
fn a_non_finite_right_hand_side_is_an_error() {
    let op = dense(50, 10, 9, |_| 1.0);
    let id = IdentityOp { n: 10 };
    let mut bad = column(50, 120);
    bad[3] = f64::NAN;
    let good = column(50, 121);
    assert!(block_mlsmr(
        &op,
        &mut [good, bad],
        &id,
        1e-10,
        100,
        BlockOptions::default()
    )
    .is_err());
}

#[test]
fn right_hand_sides_six_hundred_binades_apart() {
    let op = dense(200, 50, 10, |_| 1.0);
    let id = IdentityOp { n: 50 };
    let scaled = |seed: u64, e: i32| -> Vec<f64> {
        column(200, seed).iter().map(|v| v * 2f64.powi(e)).collect()
    };
    let bs = vec![
        scaled(130, -300),
        scaled(131, 0),
        scaled(132, 300),
        scaled(130, 250),
    ];
    let (results, stats) = solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-10,
        2000,
        BlockOptions::default(),
    )
    .unwrap();
    // The fourth is the first again, 550 binades up: one direction.
    assert_eq!((stats.deflated_rhs, stats.restarts), (1, 0));
    assert_solved(&op, &bs, &results, 1e-10);
    // To rounding, not to the bit: the fourth's coefficient on the shared direction is `d / √d`,
    // the first's `√d`, and every step's update rounds the two apart again.
    let largest = results[3].x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (x, y) in results[0].x.iter().zip(&results[3].x) {
        let lifted = x * 2f64.powi(550);
        assert!((lifted - y).abs() <= 1e-12 * largest, "{lifted:e} vs {y:e}");
    }
}

/// Singular values graded over six decades: thousands of iterations, the block's bases losing
/// orthogonality to the earlier ones as `mlsmr`'s do.
#[test]
fn an_ill_conditioned_long_run() {
    let cols = 150;
    let op = dense(500, cols, 11, |j| 10f64.powf(-6.0 * j as f64 / cols as f64));
    let id = IdentityOp { n: cols };
    let bs: Vec<Vec<f64>> = (0..4).map(|j| column(500, 140 + j)).collect();
    let (results, stats) = solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-8,
        100_000,
        BlockOptions::default(),
    )
    .unwrap();
    assert_solved(&op, &bs, &results, 1e-8);
    assert_eq!(stats.restarts, 0, "{stats:?}");
    let alone = most_iterations(&op, &id, &bs, 1e-8);
    eprintln!(
        "ill-conditioned: block {} vs alone {alone}, {stats:?}",
        stats.iterations
    );
    assert!(
        stats.iterations <= alone,
        "block {} vs alone {alone}",
        stats.iterations
    );
}

#[test]
fn the_budget_ends_a_block_as_max_iterations() {
    let op = dense(300, 100, 12, |j| 1.0 + j as f64);
    let id = IdentityOp { n: 100 };
    let bs: Vec<Vec<f64>> = (0..3).map(|j| column(300, 150 + j)).collect();
    let results =
        block_mlsmr(&op, &mut bs.clone(), &id, 1e-12, 3, BlockOptions::default()).unwrap();
    for got in &results {
        assert_eq!(
            (got.stop_reason, got.iterations),
            (LsmrStopReason::MaxIterations, 3)
        );
        assert!(got.x.iter().all(|v| v.is_finite()));
    }
}

/// A rule that fires at once ends the block `Escalated`, every open column unmeasured; the same
/// columns, warm from where it left them, then solve for the corrections.
#[test]
fn a_stalled_block_hands_off_and_resumes_warm() {
    let op = dense(300, 100, 14, |j| 1.0 + j as f64 / 4.0);
    let id = IdentityOp { n: 100 };
    let bs: Vec<Vec<f64>> = (0..5).map(|j| column(300, 190 + j)).collect();
    let stall = Staleness::try_new(2, 0.0).unwrap();
    let options = BlockOptions {
        escalation: Some(&stall),
        ..Default::default()
    };
    let (first, stats) = solve(&op, &mut bs.clone(), &id, 1e-10, 2000, options).unwrap();
    assert_eq!((stats.iterations, stats.restarts), (3, 0));
    for got in &first {
        assert_eq!(
            (got.stop_reason, got.iterations),
            (LsmrStopReason::Escalated, 3)
        );
        assert!(got.true_residual.is_none() && got.x.iter().any(|&v| v != 0.0));
    }
    let cold = solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-10,
        2000,
        BlockOptions::default(),
    )
    .unwrap();
    let starts: Vec<&[f64]> = first.iter().map(|r| &r.x[..]).collect();
    let options = BlockOptions {
        start: Some(&starts),
        ..Default::default()
    };
    let (warm, stats) = solve(&op, &mut bs.clone(), &id, 1e-10, 2000, options).unwrap();
    assert_eq!(stats.restarts, 0);
    assert_solved(&op, &bs, &warm, 1e-10);
    assert_near_columns(&op, &id, &bs, &warm, 1e-6);
    for (warm, cold) in warm.iter().zip(&cold.0) {
        // Reported against `‖Âᵀb‖`, as a cold pass reports: the two agree on what is left.
        let ratio = warm.normal_eq_residual / cold.normal_eq_residual;
        assert!(
            (0.01..100.0).contains(&ratio),
            "{} vs {}",
            warm.normal_eq_residual,
            cold.normal_eq_residual
        );
    }
}

/// A start that already solves one column, and zero right-hand sides with and without a start.
#[test]
fn warm_starts_at_the_edges() {
    let n = 30;
    let op = Diag((0..n).map(|i| 1.0 + i as f64).collect());
    let id = IdentityOp { n };
    let exact: Vec<f64> = (0..n).map(|i| i as f64 - 4.0).collect();
    let mut solved = vec![0.0; n];
    op.apply(&exact, &mut solved).unwrap();
    let bs = vec![column(n, 200), solved, vec![0.0; n], column(n, 201)];
    let zero = vec![0.0; n];
    let nudge = column(n, 202);
    let starts: Vec<&[f64]> = vec![&zero, &exact, &nudge, &nudge];
    let options = BlockOptions {
        start: Some(&starts),
        ..Default::default()
    };
    let (results, _) = solve(&op, &mut bs.clone(), &id, 1e-10, 500, options).unwrap();
    assert_eq!(results[1].stop_reason, LsmrStopReason::WarmStartExact);
    assert!(results[1].x.iter().zip(&exact).all(|(a, b)| a == b));
    // A zero column from a nonzero start is solved back to zero.
    assert!(results[2].converged() && results[2].x.iter().all(|v| v.abs() <= 1e-8));
    for j in [0, 3] {
        assert!(results[j].converged());
        for ((x, b), d) in results[j].x.iter().zip(&bs[j]).zip(&op.0) {
            assert!((x - b / d).abs() <= 1e-8);
        }
    }
    let wrong: Vec<&[f64]> = vec![&zero];
    assert!(solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-10,
        500,
        BlockOptions {
            start: Some(&wrong),
            ..Default::default()
        }
    )
    .is_err());
}

#[test]
fn the_same_bits_at_every_thread_count() {
    let op = dense(9000, 30, 13, |j| 1.0 + j as f64 / 3.0);
    let id = IdentityOp { n: 30 };
    let bs: Vec<Vec<f64>> = (0..4).map(|j| column(9000, 160 + j)).collect();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            block_mlsmr(
                &op,
                &mut bs.clone(),
                &id,
                1e-10,
                500,
                BlockOptions::default(),
            )
            .unwrap()
        })
    };
    let (one, four) = (run(1), run(4));
    for (a, b) in one.iter().zip(&four) {
        assert!(a.converged());
        assert_eq!(a.iterations, b.iterations);
        assert!(a
            .x
            .iter()
            .zip(&b.x)
            .all(|(x, y)| x.to_bits() == y.to_bits()));
    }
}

fn tall<const K: usize>(columns: &[Vec<f64>]) -> Vec<[f64; K]> {
    (0..columns[0].len())
        .map(|i| std::array::from_fn(|j| columns.get(j).map_or(0.0, |c| c[i])))
        .collect()
}

/// Columns whose remainders against the earlier ones span twelve decades: every direction kept
/// is orthonormal to rounding and the factorization reproduces the block.
#[test]
fn ortho_measures_remainders_the_gram_matrix_cannot() {
    let rows = 500;
    let base: Vec<Vec<f64>> = (0..5).map(|j| column(rows, 170 + j)).collect();
    let add = |a: &[f64], b: &[f64], eps: f64| -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| x + eps * y).collect()
    };
    let columns = vec![
        base[0].clone(),
        add(&base[0], &base[1], 1e-4),
        add(&base[0], &base[2], 1e-8),
        add(&base[0], &base[3], 1e-12),
        base[0].iter().map(|v| -2.0 * v).collect(),
        add(&base[0], &base[4], 1e-17),
    ];
    let original = tall::<6>(&columns);
    let mut x = original.clone();
    let mut extra = 0;
    let basis = ortho(&mut x, None, 6, None, 0.0, TAU_RHS, &mut extra)
        .unwrap()
        .unwrap();
    assert_eq!(
        basis.rank, 4,
        "the exact multiple and the 1e-17 remainder are dropped"
    );
    assert!(extra >= 1);
    transform(&mut x, None, &pad(&basis.t), false);
    let g = gram(&x, None);
    for (i, row) in g.iter().enumerate() {
        for (j, &entry) in row.iter().enumerate() {
            let want = if i == j && i < 4 { 1.0 } else { 0.0 };
            assert!((entry - want).abs() <= 1e-13, "QᵀQ[{i}][{j}] = {entry}");
        }
    }
    let back = pad::<6>(&basis.coeff);
    for (q, want) in x.iter().zip(&original) {
        let got = row_mul(q, &back);
        for j in 0..6 {
            assert!(
                (got[j] - want[j]).abs() <= 1e-13,
                "{} vs {}",
                got[j],
                want[j]
            );
        }
    }
}

#[test]
fn small_qr_and_solves() {
    let mut next = rng(180);
    let a = Mat {
        r: 7,
        c: 4,
        a: (0..28).map(|_| next()).collect(),
    };
    let g = a.qr();
    let (r, gg) = (g.mul(&a), g.mul(&g.t()));
    for i in 0..7 {
        for j in 0..7 {
            assert!((gg.at(i, j) - if i == j { 1.0 } else { 0.0 }).abs() <= 1e-14);
            if j < 4 && i > j {
                assert!(r.at(i, j).abs() <= 1e-14);
            }
        }
    }
    let square = Mat {
        r: 4,
        c: 4,
        a: (0..16).map(|_| next()).collect(),
    };
    let b = Mat {
        r: 4,
        c: 2,
        a: (0..8).map(|_| next()).collect(),
    };
    let x = square.solve(&b).unwrap();
    let back = square.mul(&x).sub(&b);
    assert!(back.a.iter().all(|v| v.abs() <= 1e-12));
    assert!(Mat::zeros(3, 3).solve(&Mat::zeros(3, 1)).is_none());
    // Empty blocks pass through.
    assert_eq!(Mat::zeros(0, 3).mul(&Mat::zeros(3, 2)).r, 0);
    assert!(Mat::zeros(0, 0).solve_upper(&Mat::zeros(0, 5)).is_some());
}

/// A column the block cannot read keeps its whole budget and its own iteration count, whatever
/// the block spends.
#[test]
fn a_column_taken_alone_keeps_its_budget() {
    let n = 40;
    let mut diag: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
    diag[7] = 0.0;
    let op = Diag(diag);
    let id = IdentityOp { n };
    let mut orthogonal = vec![0.0; n];
    orthogonal[7] = 3.0;
    let bs = vec![column(n, 210), orthogonal, column(n, 211)];
    let (results, stats) =
        solve(&op, &mut bs.clone(), &id, 1e-14, 3, BlockOptions::default()).unwrap();
    assert_eq!(stats.iterations, 3);
    assert_eq!(
        (results[1].stop_reason, results[1].iterations),
        (LsmrStopReason::InitialNormalEquationResidualZero, 0)
    );
    assert_eq!(results[0].stop_reason, LsmrStopReason::MaxIterations);
}

/// No iteration at all: the start's own estimates, as `mlsmr` reports them.
#[test]
fn a_zero_budget_reports_the_start() {
    let op = dense(100, 30, 15, |_| 1.0);
    let id = IdentityOp { n: 30 };
    let bs: Vec<Vec<f64>> = (0..3).map(|j| column(100, 220 + j)).collect();
    let results =
        block_mlsmr(&op, &mut bs.clone(), &id, 1e-10, 0, BlockOptions::default()).unwrap();
    for (b, got) in bs.iter().zip(&results) {
        let alone = mlsmr(&op, b, &id, 1e-10, 0, None, MlsmrOptions::default()).unwrap();
        assert_eq!(
            (got.stop_reason, got.iterations),
            (LsmrStopReason::MaxIterations, 0)
        );
        assert!((got.residual_norm - alone.residual_norm).abs() <= 1e-12 * alone.residual_norm);
        assert!((got.normal_eq_residual - alone.normal_eq_residual).abs() <= 1e-12);
        assert!(got.x.iter().all(|&v| v == 0.0));
    }
}

/// `tol = 0` certifies nothing short of an exact solve: no column comes back converged unless its
/// measured residual is zero, and nothing panics or loops.
#[test]
fn a_zero_tolerance_certifies_nothing_inexact() {
    let op = dense(100, 30, 16, |_| 1.0);
    let id = IdentityOp { n: 30 };
    let bs: Vec<Vec<f64>> = (0..3).map(|j| column(100, 230 + j)).collect();
    let results =
        block_mlsmr(&op, &mut bs.clone(), &id, 0.0, 200, BlockOptions::default()).unwrap();
    for got in &results {
        assert!(
            !got.converged() || got.residual_norm == 0.0,
            "{:?}",
            got.stop_reason
        );
        assert!(got.x.iter().all(|v| v.is_finite()) && got.iterations <= 200);
    }
}

/// `‖A‖` beyond where its square is a double: the block rescales and solves the columns itself,
/// to `mlsmr`'s answers.
#[test]
fn an_operator_outside_the_gram_range() {
    for exponent in [-200, 200] {
        let op = dense(100, 30, 17, |_| 10f64.powi(exponent));
        let id = IdentityOp { n: 30 };
        let bs: Vec<Vec<f64>> = (0..3).map(|j| column(100, 240 + j)).collect();
        let (results, stats) = solve(
            &op,
            &mut bs.clone(),
            &id,
            1e-10,
            500,
            BlockOptions::default(),
        )
        .unwrap();
        assert!(stats.iterations > 0, "1e{exponent}");
        assert_eq!(
            (stats.restarts, stats.breakdown),
            (0, false),
            "1e{exponent}"
        );
        for (b, got) in bs.iter().zip(&results) {
            let alone = mlsmr(&op, b, &id, 1e-10, 500, None, MlsmrOptions::default()).unwrap();
            assert!(got.converged(), "1e{exponent}: {:?}", got.stop_reason);
            let peak = alone.x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(got
                .x
                .iter()
                .zip(&alone.x)
                .all(|(a, b)| (a - b).abs() <= 1e-6 * peak));
        }
    }
}

/// An apply that starts returning NaN mid-run: an error or an unconverged column, never a
/// certified one and never a NaN in `x`.
#[test]
fn an_operator_that_turns_to_nan() {
    struct Flaky(DenseOp, std::sync::atomic::AtomicUsize);
    impl Operator for Flaky {
        fn nrows(&self) -> usize {
            self.0.rows
        }
        fn ncols(&self) -> usize {
            self.0.cols
        }
        fn apply_with(&self, x: &[f64], y: &mut [f64], s: &mut MemStack) -> Result<(), SolveError> {
            self.0.apply_with(x, y, s)?;
            if self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 40 {
                y[0] = f64::NAN;
            }
            Ok(())
        }
        fn apply_adjoint_with(
            &self,
            x: &[f64],
            y: &mut [f64],
            s: &mut MemStack,
        ) -> Result<(), SolveError> {
            self.0.apply_adjoint_with(x, y, s)
        }
        fn norm_floor(&self) -> Result<f64, SolveError> {
            Ok(1.0)
        }
    }
    let op = Flaky(
        dense(200, 80, 18, |j| 1.0 + j as f64),
        std::sync::atomic::AtomicUsize::new(0),
    );
    let id = IdentityOp { n: 80 };
    let bs: Vec<Vec<f64>> = (0..4).map(|j| column(200, 250 + j)).collect();
    match solve(
        &op,
        &mut bs.clone(),
        &id,
        1e-12,
        500,
        BlockOptions::default(),
    ) {
        Err(_) => {}
        Ok((results, _)) => {
            for got in &results {
                assert!(!got.converged(), "{:?}", got.stop_reason);
                assert!(got.x.iter().all(|v| v.is_finite()));
            }
        }
    }
}

/// Times the `n_obs`-side pass against plain streaming passes of the same shape.
#[test]
#[ignore = "a timing probe: cargo test --release -- --ignored nobs_pass --nocapture"]
fn nobs_pass_timing() {
    const K: usize = 8;
    let rows = 1_000_000;
    let mut next = rng(300);
    let u: Vec<[f64; K]> = (0..rows).map(|_| std::array::from_fn(|_| next())).collect();
    let mut q: Vec<[f64; K]> = (0..rows).map(|_| std::array::from_fn(|_| next())).collect();
    let c: Mk<K> = std::array::from_fn(|i| {
        std::array::from_fn(|j| if i <= j { 0.01 * (i + j) as f64 } else { 0.0 })
    });
    let best = |f: &mut dyn FnMut()| {
        (0..7)
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                t.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let fused = best(&mut || {
        std::hint::black_box(sub_gram(&mut q, 1.0, &u, &c));
    });
    let only_gram = best(&mut || {
        std::hint::black_box(gram(&q, None));
    });
    let copy = best(&mut || {
        q.par_chunks_mut(CHUNK)
            .zip(u.par_chunks(CHUNK))
            .for_each(|(q, u)| {
                for (q, u) in q.iter_mut().zip(u) {
                    for j in 0..K {
                        q[j] -= 0.5 * u[j];
                    }
                }
            });
    });
    let sub = best(&mut || {
        q.par_chunks_mut(CHUNK)
            .zip(u.par_chunks(CHUNK))
            .for_each(|(q, u)| {
                for (q, u) in q.iter_mut().zip(u) {
                    let d = row_mul(u, &c);
                    for j in 0..K {
                        q[j] -= d[j];
                    }
                }
            });
    });
    eprintln!("sub alone {:.2} ms", sub * 1e3);
    eprintln!(
        "threads {}: sub_gram {:.2} ms, gram alone {:.2} ms, axpy alone {:.2} ms",
        rayon::current_num_threads(),
        fused * 1e3,
        only_gram * 1e3,
        copy * 1e3
    );
}

/// A certified column's residual stands where its right-hand side stood: the right-hand side is
/// left empty and the result's residual is `b − A x`. A column the block does not certify keeps
/// its right-hand side.
#[test]
fn a_certified_residual_takes_its_right_hand_sides_place() {
    let op = dense(200, 40, 18, |_| 1.0);
    let id = IdentityOp { n: 40 };
    // Different widths ask together and alone: both audits hand the storage on.
    for k in [2, 5] {
        let bs: Vec<Vec<f64>> = (0..k).map(|j| column(200, 300 + j as u64)).collect();
        let mut owned = bs.clone();
        let results =
            block_mlsmr(&op, &mut owned, &id, 1e-10, 2000, BlockOptions::default()).unwrap();
        for ((b, left), got) in bs.iter().zip(&owned).zip(&results) {
            assert!(got.converged() && left.is_empty());
            let mut ax = vec![0.0; 200];
            op.apply(&got.x, &mut ax).unwrap();
            let r = got.true_residual.as_ref().expect("measured");
            let off = (0..200).fold(0.0f64, |m, i| m.max((b[i] - ax[i] - r[i]).abs()));
            assert!(off <= 1e-13 * vec_norm(b), "{off:e}");
        }
    }
    let bs: Vec<Vec<f64>> = (0..3).map(|j| column(200, 310 + j)).collect();
    let mut owned = bs.clone();
    let results = block_mlsmr(&op, &mut owned, &id, 1e-14, 2, BlockOptions::default()).unwrap();
    assert!(results
        .iter()
        .all(|r| r.stop_reason == LsmrStopReason::MaxIterations));
    assert_eq!(owned, bs);
}

/// On the ill-conditioned Vandermonde system the short recurrence loses the right blocks'
/// orthogonality and its `‖r‖` drifts from the measured one; a window of earlier blocks keeps
/// the two together.
#[test]
fn a_window_reorthogonalizes_the_right_blocks() {
    let op = DenseOp::vandermonde(60, 24);
    let id = IdentityOp { n: op.cols };
    let smooth: [fn(f64) -> f64; 3] = [|x| (1.0 + x).ln(), f64::exp, |x| 1.0 / (1.0 + x)];
    let bs: Vec<Vec<f64>> = smooth
        .iter()
        .map(|f| {
            (0..op.rows)
                .map(|i| f(i as f64 / (op.rows - 1) as f64))
                .collect()
        })
        .collect();
    let run = |local_size| {
        let options = BlockOptions {
            local_size,
            ..Default::default()
        };
        solve(&op, &mut bs.clone(), &id, 1e-9, 40, options).unwrap()
    };
    let ((_, plain_stats), (windowed_results, windowed_stats)) = (run(None), run(Some(10)));
    // The largest factor between an audit's measured `‖r‖` and the recurrence's.
    let drift = |stats: &Stats| {
        let factors = stats
            .audits
            .iter()
            .map(|&(_, _, estimate, measured)| (measured / estimate).max(estimate / measured));
        factors.fold(1.0, f64::max)
    };
    let (plain, windowed) = (drift(&plain_stats), drift(&windowed_stats));
    assert_solved(&op, &bs, &windowed_results, 1e-9);
    assert!(
        plain > 10.0 && windowed < 1.5,
        "plain {plain}, windowed {windowed}"
    );
}

/// A start whose residual is `2^1040` below its right-hand side, beside a cold-sized column: each
/// correction is solved at its own scale.
#[test]
fn a_warm_residual_far_below_its_right_hand_side() {
    let op = DenseOp {
        rows: 3,
        cols: 2,
        data: vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    };
    let id = IdentityOp { n: 2 };
    let (big, small) = (2f64.powi(1000), 2f64.powi(-40));
    let bs = vec![vec![big, small, small], vec![3.0, -2.0, 1.0]];
    let starts: [&[f64]; 2] = [&[big, 0.0], &[0.0, 0.0]];
    let options = BlockOptions {
        start: Some(&starts),
        ..Default::default()
    };
    let (results, stats) = solve(&op, &mut bs.clone(), &id, 1e-10, 50, options).unwrap();
    assert_eq!(stats.restarts, 0, "{stats:?}");
    assert!(results.iter().all(LsmrResult::converged));
    assert!(
        (results[0].x[0] / big - 1.0).abs() < 1e-12,
        "{:?}",
        results[0].x
    );
    assert!(
        (results[0].x[1] / small - 1.0).abs() < 1e-9,
        "{:?}",
        results[0].x
    );
    assert!((results[0].residual_norm - small).abs() <= 1e-9 * small);
    assert!((results[1].x[0] - 3.0).abs() < 1e-9 && (results[1].x[1] + 2.0).abs() < 1e-9);
}

/// Inconsistent systems `[diag(d); 0]` under a metric whose estimate runs ahead of the
/// unpreconditioned backward error: stops are refuted and their columns restart as a block, and
/// every column the block certifies meets its tolerance against the exact `‖A‖₂ = max dᵢ`.
#[test]
fn refuted_stops_restart_and_certify_within_tolerance() {
    const COLUMNS: usize = 120;
    let tol = 1e-8;
    let mut next = rng(77);
    let mut unit = move || 0.5 * (next() + 1.0);
    let (mut restarts, mut misses) = (0, 0);
    for _ in 0..25 {
        let d: Vec<f64> = (0..COLUMNS)
            .map(|_| 1e4f64.powf(0.5 * (unit() + 1.0)))
            .collect();
        let m = Diag(
            d.iter()
                .map(|d| 10f64.powf(1.5 * unit()) / (d * d))
                .collect(),
        );
        let mut data = vec![0.0; (COLUMNS + 3) * COLUMNS];
        (0..COLUMNS).for_each(|i| data[i * COLUMNS + i] = d[i]);
        let op = DenseOp {
            rows: COLUMNS + 3,
            cols: COLUMNS,
            data,
        };
        let bs: Vec<Vec<f64>> = (0..4)
            .map(|_| (0..COLUMNS + 3).map(|_| unit()).collect())
            .collect();
        let (results, stats) = solve(
            &op,
            &mut bs.clone(),
            &m,
            tol,
            1_000,
            BlockOptions::default(),
        )
        .unwrap();
        restarts += stats.restarts;
        let a_norm = d.iter().fold(0.0f64, |m, &d| m.max(d));
        for (b, got) in bs.iter().zip(&results) {
            if !got.converged() {
                assert_eq!(got.stop_reason, LsmrStopReason::FalseConvergence);
                misses += 1;
                continue;
            }
            let mut r = vec![0.0; op.rows];
            op.apply(&got.x, &mut r).unwrap();
            r.iter_mut().zip(b).for_each(|(r, b)| *r = b - *r);
            let mut g = vec![0.0; COLUMNS];
            op.apply_adjoint(&r, &mut g).unwrap();
            let ratio = vec_norm(&g) / (a_norm * vec_norm(&r));
            assert!(
                ratio <= tol * (1.0 + 1e-6),
                "backward error {:.2}× tol",
                ratio / tol
            );
        }
    }
    assert!(
        restarts > 0,
        "no stop was refuted: the sweep tests no restart"
    );
    assert_eq!(misses, 0);
}

/// An audit mid-pass leaves every later step as it was: the same ten iterations give the same
/// iterate, bit for bit, whether or not the tolerance asked for one on the way (at iteration 7,
/// or 6 under the window).
#[rstest::rstest]
#[case::unwindowed(None)]
#[case::reorthogonalized(Some(3))]
fn an_audit_leaves_the_later_steps_as_they_were(#[case] local_size: Option<usize>) {
    let op = DenseOp::vandermonde(30, 12);
    let id = IdentityOp { n: op.cols };
    let b: Vec<f64> = (0..op.rows).map(|i| (1.0 + i as f64).ln()).collect();
    let run = |tol: f64| {
        let options = BlockOptions {
            local_size,
            ..Default::default()
        };
        let (mut results, stats) =
            solve(&op, &mut [b.clone()], &id, tol, 10, options).expect("solve");
        let result = results.pop().expect("one column");
        assert_eq!(result.stop_reason, LsmrStopReason::MaxIterations);
        (result.x, stats.audits.len())
    };
    let ((audited, audits), (plain, none)) = (run(1e-5), run(0.0));
    assert!(audits > 0 && none == 0, "{audits} and {none} audits");
    assert_eq!(audited, plain);
}
