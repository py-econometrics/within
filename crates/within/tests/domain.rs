//! Integration tests for designs: their dimensions, the effect-term API, and
//! convergence on a weakly connected slope design.

use within::Design;

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::{additive, quiet};

#[test]
fn test_single_factor_design_construction() {
    let dm = common::make_design(vec![vec![0, 1, 2, 0, 1]]).expect("valid single-factor design");

    assert_eq!(dm.n_factors(), 1, "expected 1 factor");
    assert_eq!(dm.n_dofs(), 3, "expected 3 DOFs (levels 0,1,2)");
    assert_eq!(dm.n_obs(), 5, "expected 5 rows");
}

/// Intercept-only effects and the categories matrix share one row order, so results are bitwise.
#[test]
fn test_intercept_only_effects_match_categories_bitwise() {
    use within::{Effect, LsmrOptions, Solver};

    // Non-monotonic dominant factor so the locality sort is genuinely exercised.
    let col0: Vec<u32> = vec![3, 0, 2, 1, 3, 0, 2, 1, 3, 0, 2, 1];
    let col1: Vec<u32> = vec![0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1];
    let n_obs = col0.len();
    let y: Vec<f64> = (0..n_obs)
        .map(|i| (i as f64 * 1.3 - 2.0).sin() + 0.5)
        .collect();
    let params = LsmrOptions::default();
    let precond = additive();

    let matrix = ndarray::Array2::from_shape_fn((n_obs, 2), |(i, f)| [&col0, &col1][f][i]);
    let categories = Design::from_categories(matrix.view()).expect("categories design");
    assert_eq!(categories.n_factors(), 2);
    let cat = common::one(
        Solver::new(categories, None, &precond, quiet())
            .expect("categories solver")
            .solve([&y], &params, quiet()),
    );

    let eff = common::one(
        Solver::new(
            vec![
                Effect::new(&col0, true, []).expect("effect 0"),
                Effect::new(&col1, true, []).expect("effect 1"),
            ],
            None,
            &precond,
            quiet(),
        )
        .expect("effect solver")
        .solve([&y], &params, quiet()),
    );

    // Bit-identity is only meaningful if both solves actually converged:
    // `Solver::solve` returns `Ok` even at `maxiter`, so without this the
    // assert_eqs could pass on two identical non-converged states.
    assert!(
        eff.converged() && cat.converged(),
        "both solves must converge for bit-identity to be meaningful"
    );
    assert_eq!(eff.x, cat.x, "coefficients must be bit-identical");
    assert_eq!(
        eff.demeaned, cat.demeaned,
        "residuals must be bit-identical"
    );
}

/// Weakly-connected slope design: firms form a chain linked only by two
/// mover observations per adjacent pair, and the worker factor carries a
/// slope. On the full system, `1/√c` weights on the firm block, where the
/// intercept and slope subdomains overlap, blew this design up to hundreds of
/// LSMR iterations that grew with slope count and scale (issue #94). On the
/// reduced system the worker term is eliminated and every firm DOF has the
/// same overlap; it converges in a few dozen. Regression guard for the
/// slope-chain blind spot.
#[test]
fn test_slope_chain_design_converges_fast() {
    use within::{Effect, LsmrOptions, Solver};

    let (n_firms, wpf, t) = (60usize, 3usize, 4usize);
    let n_workers = n_firms * wpf;
    let n_obs = n_workers * t;
    let mut worker = Vec::with_capacity(n_obs);
    let mut firm = Vec::with_capacity(n_obs);
    for w in 0..n_workers {
        let home = (w / wpf) as u32;
        for obs in 0..t {
            worker.push(w as u32);
            // first worker of each firm block spends its last obs at the
            // next firm in the chain
            let moves = w % wpf == 0 && obs == t - 1 && (home as usize) < n_firms - 1;
            firm.push(if moves { home + 1 } else { home });
        }
    }
    let z: Vec<f64> = (0..n_obs).map(|i| (i as f64 * 3.7 + 0.5).sin()).collect();
    let y: Vec<f64> = (0..n_obs).map(|i| (i as f64 * 0.17 + 1.0).sin()).collect();

    let effects = vec![
        Effect::new(&worker, true, [&z[..]]).expect("slope effect"),
        Effect::new(&firm, true, []).expect("plain effect"),
    ];
    let solver = Solver::new(effects, None, additive(), quiet()).expect("solver build");
    let params = LsmrOptions {
        tol: 1e-8,
        maxiter: 500,
        ..Default::default()
    };
    let result = common::solve_one(&solver, &y, &params);

    assert!(
        result.converged(),
        "slope-chain solve did not converge (residual: {:.2e})",
        result.normal_eq_residual
    );
    assert!(
        result.iterations < 100,
        "slope-chain solve took {} iterations — preconditioner regression on \
         weakly-connected slope designs",
        result.iterations
    );
}
