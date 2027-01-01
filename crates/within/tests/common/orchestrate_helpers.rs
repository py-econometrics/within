#![allow(dead_code)]

use ndarray::{Array2, ArrayView2};
use within::config::Staleness;
use within::{
    Channel, CoefficientAddress, Control, Design, Effect, LsmrOptions, PreconditionerConfig,
    Solution, SolveResult, Solver, Step, WithinError,
};

/// One-level additive Schwarz, pinned so a test names the rung the ladder would escalate to.
pub fn additive() -> PreconditionerConfig {
    PreconditionerConfig::Schwarz(within::Schwarz::default())
}

/// The diagonal→Schwarz ladder, named rather than reached through `default()`.
pub fn adaptive() -> PreconditionerConfig {
    PreconditionerConfig::Adaptive {
        stall: Staleness::default(),
        schwarz: within::Schwarz::default(),
    }
}

/// The canonical 2-factor, 5-observation categorical structure used across the
/// orchestration tests. `categories[f][i]` is observation `i`'s level in factor `f`.
pub fn test_categories() -> Vec<Vec<u32>> {
    vec![vec![0, 1, 0, 1, 2], vec![0, 0, 1, 1, 0]]
}

/// [`test_categories`] as the observation-major `(n_obs, n_factors)` matrix the
/// high-level `solve` entry point consumes.
pub fn test_categories_array() -> Array2<u32> {
    let cats = test_categories();
    let (n_factors, n_obs) = (cats.len(), cats[0].len());
    Array2::from_shape_fn((n_obs, n_factors), |(i, f)| cats[f][i])
}

pub fn make_test_design() -> Design<'static> {
    make_design(test_categories()).expect("valid test design")
}

pub fn make_design(categories: Vec<Vec<u32>>) -> Result<Design<'static>, within::BuildError> {
    let effects = categories
        .iter()
        .map(|c| Effect::new(c, true, []))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Design::new(effects)?.into_owned())
}

/// Deterministic, non-trivial RHS sized to the design's observation count.
/// Used to drive convergence assertions where the exact x is irrelevant.
pub fn make_deterministic_y(design: &Design<'_>) -> Vec<f64> {
    (0..design.n_obs())
        .map(|i| (i as f64 * 0.17 + 1.0).sin())
        .collect()
}

/// Nothing stops the call or hears it.
pub fn quiet() -> Control<'static, Step> {
    Control::default()
}

/// [`one`] of a solver.
pub fn solve_one<'o>(
    solver: &Solver<'_>,
    y: &[f64],
    lsmr: impl Into<Option<&'o LsmrOptions>>,
) -> Solution {
    one(solver.solve([y], lsmr, quiet()))
}

/// The solution of a solve for one response.
pub fn one(result: Result<SolveResult, WithinError>) -> Solution {
    let mut solutions = result.expect("solve").solutions;
    assert_eq!(solutions.len(), 1);
    solutions.remove(0)
}

/// The solve certified its tolerance. `result.normal_eq_residual` is an estimate that bounds the certified
/// quantity in neither direction, so accuracy is checked against an oracle such as
/// [`assert_normal_equations_satisfied`], never through it.
pub fn assert_converged(result: &Solution) {
    assert!(
        result.converged(),
        "solver did not converge in {} iterations",
        result.iterations
    );
}

/// Independent optimality oracle for a purely categorical fixed-effects design:
/// recomputes the relative normal-equation residual `‖DᵀW(y−Dx)‖ / ‖DᵀWy‖` from
/// `result.demeaned` (`y − Dx`, produced by a matvec separate from the LSMR
/// recurrence) and the raw categories. Unlike `result.normal_eq_residual`, which is now the
/// solver's own stopping estimate, this cannot be satisfied by the solver merely
/// reporting convergence. `categories[f][i]` is observation `i`'s level in factor `f`.
pub fn assert_normal_equations_satisfied(
    categories: &[Vec<u32>],
    weights: Option<&[f64]>,
    y: &[f64],
    result: &Solution,
    tol: f64,
) {
    // ‖DᵀW v‖² = Σ_f Σ_level (Σ_{i in level} w_i v_i)²  for a categorical D.
    let dtw_sq_norm = |v: &[f64]| -> f64 {
        let mut acc = 0.0;
        for levels in categories {
            let n_levels = levels.iter().copied().max().map_or(0, |m| m as usize + 1);
            let mut sums = vec![0.0f64; n_levels];
            for (i, &level) in levels.iter().enumerate() {
                let w = weights.map_or(1.0, |ws| ws[i]);
                sums[level as usize] += w * v[i];
            }
            acc += sums.iter().map(|s| s * s).sum::<f64>();
        }
        acc
    };

    let numerator = dtw_sq_norm(&result.demeaned).sqrt();
    let denominator = dtw_sq_norm(y).sqrt().max(1e-15);
    let relative = numerator / denominator;
    assert!(
        relative < tol,
        "independent normal-equation residual {relative} exceeds {tol} \
         (‖DᵀW(y−Dx)‖ = {numerator}, ‖DᵀWy‖ = {denominator})"
    );
}

pub fn assert_solution_finite(result: &Solution) {
    assert!(
        result.x.iter().all(|v| v.is_finite()),
        "Non-finite solution"
    );
}

/// Assert two solution vectors agree element-wise within `tol`.
pub fn assert_solutions_close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len(), "solution lengths differ");
    for (i, (&ai, &bi)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            (ai - bi).abs() <= tol,
            "solutions differ at index {i}: {ai} vs {bi} (tol {tol})"
        );
    }
}

/// `demeaned[i] == y[i] − Σ_q x[dof(i, q)]`, the identity every solve path owes its caller.
pub fn assert_demeaned_is_residual(
    categories: ArrayView2<u32>,
    ys: &[&[f64]],
    result: &SolveResult,
    tol: f64,
) {
    assert_eq!(result.solutions.len(), ys.len());
    for (y, solution) in ys.iter().zip(&result.solutions) {
        assert_eq!(solution.demeaned.len(), y.len());
        for (i, (&yi, &di)) in y.iter().zip(&solution.demeaned).enumerate() {
            let dx: f64 = (0..result.layout.n_terms())
                .map(|term| {
                    let at = CoefficientAddress {
                        channel: Channel { term, column: 0 },
                        level: categories[[i, term]],
                    };
                    solution.x[result
                        .layout
                        .index(at)
                        .expect("an observed label has a coefficient")]
                })
                .sum();
            assert!(
                (di - (yi - dx)).abs() <= tol,
                "row {i}: demeaned {di} but y − D x is {}",
                yi - dx
            );
        }
    }
}
