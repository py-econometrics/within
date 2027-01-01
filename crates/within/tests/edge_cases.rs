use ndarray::array;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rstest::rstest;
use within::{solve, Channel, Design, LsmrOptions, PreconditionerConfig, Solver};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::quiet;

// ---------------------------------------------------------------------------
// Test 1: single observation
// ---------------------------------------------------------------------------

/// n_obs=1 with 2 factors each at level 0.
/// The system D*x = y is underdetermined (2 DOFs, 1 equation). The solver
/// should still return a finite result without panicking.
#[test]
fn test_single_observation() {
    let cats = array![[0u32, 0]];
    let y = vec![5.0f64];
    let params = LsmrOptions::default();

    let result = common::one(solve(cats.view(), [&y], None, &params, None, quiet()));
    assert!(
        result.x.iter().all(|v| v.is_finite()),
        "non-finite x for single observation"
    );
    assert!(
        result.demeaned.iter().all(|v| v.is_finite()),
        "non-finite demeaned for single observation"
    );
}

// ---------------------------------------------------------------------------
// Test 3: all-zero weights solve the zero system to x=0
// ---------------------------------------------------------------------------

/// All-zero weights zero every Gramian cell and diagonal. Every preconditioner
/// then solves the zero system and returns x=0: unpreconditioned LSMR starts at
/// residual zero, the diagonal takes the pseudo-inverse of each zero entry, and
/// Schwarz routing skips the dead DOFs and falls back to unpreconditioned LSMR.
#[rstest]
fn test_zero_weight_returns_zero(
    #[values(
        PreconditionerConfig::Off,
        PreconditionerConfig::Diagonal,
        common::additive(),
        common::adaptive()
    )]
    precond: PreconditionerConfig,
) {
    let cats = array![[0u32, 0], [1u32, 0], [0u32, 1], [1u32, 1], [2u32, 0]];
    let y = vec![1.0f64; 5];
    let weights = vec![0.0f64; 5];

    let result = common::one(solve(
        cats.view(),
        [&y],
        Some(&weights),
        &LsmrOptions::default(),
        &precond,
        quiet(),
    ));
    assert!(
        result.converged(),
        "zero-Gramian system should trivially converge"
    );
    assert!(
        result.x.iter().all(|&v| v == 0.0),
        "zero-Gramian solution must be the zero vector"
    );
}

/// A preconditioner changes convergence, not the answer: every preconditioned
/// solve must agree with the unpreconditioned least-squares solution.
///
/// Uses a single full-rank factor so the solution is unique. A multi-factor FE
/// design is rank-deficient (the additive constant is unidentified), so the
/// minimum-norm coefficient vector LSMR returns depends on the preconditioned
/// metric — only the fitted values, not the raw coefficients, are invariant.
#[rstest]
fn test_preconditioner_matches_unpreconditioned_solution(
    #[values(PreconditionerConfig::Diagonal, common::additive(), common::adaptive())]
    precond: PreconditionerConfig,
) {
    let cats = array![[0u32], [0], [1], [1], [2], [2]];
    let y = vec![1.0, 3.0, 2.0, 4.0, 5.0, 7.0];
    let params = LsmrOptions::default();

    let preconditioned = common::one(solve(cats.view(), [&y], None, &params, &precond, quiet()));
    let unpreconditioned = common::one(solve(
        cats.view(),
        [&y],
        None,
        &params,
        &PreconditionerConfig::Off,
        quiet(),
    ));

    common::assert_solution_finite(&preconditioned);
    common::assert_solutions_close(&preconditioned.x, &unpreconditioned.x, 1e-6);
}

/// Gappy caller labels are compacted internally without changing the solve,
/// while the result layout retains the original labels.
#[test]
fn test_gappy_labels_match_manually_compacted_design() {
    let gappy_categories = array![[0u32], [2], [4]];
    let compact_categories = array![[0u32], [1], [2]];
    let y = vec![1.0, 2.0, 3.0];
    let params = LsmrOptions::default();

    let gappy_result = solve(
        gappy_categories.view(),
        [&y],
        None,
        &params,
        &PreconditionerConfig::Diagonal,
        quiet(),
    )
    .expect("gappy-label solve");
    let gappy = &gappy_result.solutions[0];

    let compact = common::one(solve(
        compact_categories.view(),
        [&y],
        None,
        &params,
        &PreconditionerConfig::Diagonal,
        quiet(),
    ));

    assert!(gappy.converged());
    assert_eq!(gappy.x.len(), 3);
    assert_eq!(gappy_result.layout.n_levels(0), Some(3));
    let design = Design::from_categories(gappy_categories.view()).expect("gappy-label design");
    assert_eq!(design.layout(), &gappy_result.layout);
    let labels = design.layout().labels(0).expect("term 0");
    assert_eq!(labels.collect::<Vec<_>>(), [0, 2, 4]);
    let slots = |column| design.layout().slots(Channel { term: 0, column });
    assert_eq!((slots(0), slots(1)), (Some(0..3), None));
    common::assert_solutions_close(&gappy.x, &compact.x, 1e-6);
    common::assert_solutions_close(&gappy.demeaned, &compact.demeaned, 1e-6);

    for (index, caller_label) in [0u32, 2, 4].into_iter().enumerate() {
        let address = gappy_result
            .layout
            .address(index)
            .expect("coefficient has an address");

        assert_eq!(address.level, caller_label);
        assert_eq!(gappy_result.layout.index(address), Some(index));
    }
}

// ---------------------------------------------------------------------------
// Test 4: maxiter=1 on a non-trivial problem
// ---------------------------------------------------------------------------

/// With maxiter=1, LSMR should stop after one iteration. The result need not be
/// converged, but x must be finite — no NaN/Inf should escape.
#[test]
fn test_maxiter_1_partial_result() {
    // Use a moderately sized seeded problem to ensure 1 iteration is insufficient.
    let mut rng = SmallRng::seed_from_u64(7);
    let n_obs = 200usize;
    let cats: Vec<Vec<u32>> = vec![
        (0..n_obs).map(|_| rng.random_range(0..20u32)).collect(),
        (0..n_obs).map(|_| rng.random_range(0..20u32)).collect(),
    ];
    let design = common::make_design(cats).expect("valid design");

    let y: Vec<f64> = (0..n_obs).map(|i| (i as f64 * 0.17).sin()).collect();

    let params = LsmrOptions {
        tol: 1e-15,
        maxiter: 1,
        ..LsmrOptions::default()
    };
    let solver = Solver::new(design, None, None, quiet()).expect("solver build");
    let result = common::solve_one(&solver, &y, &params);

    // Convergence is not expected (tolerance is unreachable in 1 iteration),
    // but all values must be finite.
    assert!(
        result.x.iter().all(|v| v.is_finite()),
        "non-finite x after maxiter=1"
    );
    assert!(
        result.demeaned.iter().all(|v| v.is_finite()),
        "non-finite demeaned after maxiter=1"
    );
    assert!(
        result.iterations <= 1,
        "expected ≤ 1 iteration, got {}",
        result.iterations
    );
}

// ---------------------------------------------------------------------------
// Test 8: zero RHS produces zero solution immediately
// ---------------------------------------------------------------------------

/// y = 0 means the residual is already zero, so LSMR should return immediately
/// with 0 iterations and x = 0.
#[test]
fn test_zero_rhs_zero_solution() {
    let design = common::make_test_design();
    let y = vec![0.0f64; design.n_obs()];

    let params = LsmrOptions::default();
    let solver = Solver::new(design, None, None, quiet()).expect("solver build");
    let result = common::solve_one(&solver, &y, &params);

    assert!(result.converged(), "zero RHS should trivially converge");
    assert_eq!(result.iterations, 0, "zero RHS should need 0 iterations");
    assert!(
        result.x.iter().all(|&v| v == 0.0),
        "zero RHS should produce zero solution"
    );
}

// ---------------------------------------------------------------------------
// Test 9: weighted and unweighted give different solutions for the same data
// ---------------------------------------------------------------------------

/// Verify that passing non-uniform weights actually changes the solution.
/// Identical weights should produce the same solution as unweighted.
#[test]
fn test_uniform_weights_matches_unweighted() {
    let cats = array![[0u32, 0], [1u32, 0], [0u32, 1], [1u32, 1], [2u32, 0]];
    let y = vec![1.0, 2.0, 3.0, 4.0, 5.0f64];
    let uniform_weights = vec![2.0f64; 5]; // constant — equivalent to unit weights

    let params = LsmrOptions::default();
    let precond = PreconditionerConfig::default();

    let r_unit = common::one(solve(cats.view(), [&y], None, &params, &precond, quiet()));
    let r_uniform = common::one(solve(
        cats.view(),
        [&y],
        Some(&uniform_weights),
        &params,
        &precond,
        quiet(),
    ));

    // Constant scaling of W leaves G and D^T W y proportional, so the solution
    // is identical.
    for (a, b) in r_unit.x.iter().zip(r_uniform.x.iter()) {
        assert!(
            (a - b).abs() < 1e-8,
            "uniform weights changed solution: {} vs {}",
            a,
            b
        );
    }
}

/// Each weight is finite but the level's sum `Σw` is not.
#[test]
fn weights_near_the_float_range_keep_the_fit() {
    let categories = array![[0u32], [0]];
    let lsmr = LsmrOptions {
        tol: 1e-12,
        ..LsmrOptions::default()
    };
    let result = common::one(solve(
        categories.view(),
        [&[1.0, 1.0]],
        Some(&[1e308, 1e308]),
        &lsmr,
        &PreconditionerConfig::Diagonal,
        quiet(),
    ));
    assert!(result.converged());
    assert!((result.x[0] - 1.0).abs() <= 1e-14, "{:?}", result.x);
    assert!(
        result.demeaned.iter().all(|d| d.abs() <= 1e-14),
        "{:?}",
        result.demeaned
    );
}
