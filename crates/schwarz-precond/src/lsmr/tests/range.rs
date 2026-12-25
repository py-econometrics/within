//! Extreme scales: no vector leaves the double range unless the answer itself does.

use rstest::rstest;

use super::super::*;
use crate::lsmr::fixtures::*;
use crate::Operator;

#[derive(Clone, Copy, Debug)]
enum Metric {
    Identity,
    Diagonal,
}

fn solve<A: Operator>(
    a: &A,
    b: &[f64],
    metric: Metric,
    local_size: Option<usize>,
    warm_start: Option<&[f64]>,
) -> Result<LsmrResult, SolveError> {
    let n = a.ncols();
    let diagonal = DiagOp(
        (0..n)
            .map(|j| if j % 2 == 0 { 4.0 } else { 0.25 })
            .collect(),
    );
    let options = MlsmrOptions {
        local_size,
        ..Default::default()
    };
    match metric {
        Metric::Identity => mlsmr(a, b, &IdentityOp { n }, 1e-10, 50, warm_start, options),
        Metric::Diagonal => mlsmr(a, b, &diagonal, 1e-10, 50, warm_start, options),
    }
}

/// `α₁ = ‖Aᵀb‖ / ‖b‖ ≈ 1e-310` is subnormal although `‖A‖` and `‖b‖` are not, so `1/α₁` is ∞.
#[rstest]
fn a_subnormal_initial_gradient_normalizes_its_basis_vector(
    #[values(Metric::Identity, Metric::Diagonal)] metric: Metric,
    #[values(None, Some(2))] local_size: Option<usize>,
) {
    let r = solve(
        &DiagOp(vec![0.0, 1.0]),
        &[1e200, 1e-110],
        metric,
        local_size,
        None,
    )
    .expect("subnormal-gradient solve");

    assert!(r.converged(), "{:?}", r.stop_reason);
    assert_eq!(r.x[0], 0.0);
    assert!((r.x[1] / 1e-110 - 1.0).abs() < 1e-9, "{:?}", r.x);
}

/// A subnormal `‖b‖` has no representable reciprocal either.
#[rstest]
fn a_subnormal_rhs_normalizes_its_first_vector(
    #[values(Metric::Identity, Metric::Diagonal)] metric: Metric,
) {
    let r = solve(&IdentityOp { n: 2 }, &[1e-310, 0.0], metric, None, None)
        .expect("subnormal-rhs solve");

    assert!(r.converged(), "{:?}", r.stop_reason);
    assert!((r.x[0] / 1e-310 - 1.0).abs() < 1e-9, "{:?}", r.x);
    assert_eq!(r.x[1], 0.0);
}

/// Auditing `x = 0` meets a residual `2^(p−q)` times the correction's, `2^1040` at the corner.
#[rstest]
fn a_warm_start_far_below_the_rhs_scale_certifies(
    #[values(-1000, 0, 1000)] p: i32,
    #[values(-40, 0)] q: i32,
    #[values(0.0, 1.0)] rho: f64,
    #[values(Metric::Identity, Metric::Diagonal)] metric: Metric,
) {
    let a = DenseOp {
        rows: 3,
        cols: 2,
        data: vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    };
    let (big, small) = (2f64.powi(p), 2f64.powi(q));
    let b = [big, small, rho * small];
    let r = solve(&a, &b, metric, None, Some(&[big, 0.0])).expect("warm solve");

    assert!(r.converged(), "{:?}", r.stop_reason);
    assert!((r.x[0] / big - 1.0).abs() < 1e-12, "{:?}", r.x);
    assert!((r.x[1] / small - 1.0).abs() < 1e-9, "{:?}", r.x);
    assert!((r.residual_norm - rho * small).abs() <= 1e-9 * small);
}

/// `⟨v, M⁻¹v⟩` is positive, but its raw terms overflow to `+∞` and `−∞`, which sum to NaN.
#[test]
fn a_definite_metric_whose_raw_dot_product_overflows_is_rescaled() {
    let m = DenseOp {
        rows: 2,
        cols: 2,
        data: vec![1.0, -1.0, -1.0, 1.5],
    };
    let r = mlsmr(
        &DiagOp(vec![2e200, 1e200]),
        &[1.0, 1.0],
        &m,
        1e-10,
        50,
        None,
        MlsmrOptions::default(),
    )
    .expect("overflowing-dot solve");

    assert!(r.converged(), "{:?}", r.stop_reason);
    assert!((r.x[0] / 5e-201 - 1.0).abs() < 1e-8, "{:?}", r.x);
    assert!((r.x[1] / 1e-200 - 1.0).abs() < 1e-8, "{:?}", r.x);
}

/// `‖A‖ = f64::MAX` leaves `1/α₁` subnormal; a stop dropping column 2 must hold its backward error.
#[test]
fn an_operator_at_the_top_of_the_range_solves_to_its_backward_error() {
    let a = DiagOp(vec![f64::MAX, 1.0]);
    let b = [1.0, 1.0];
    let r = lsmr(&a, &b, 1e-10, 50, None).expect("top-of-range solve");

    assert!(r.converged(), "{:?}", r.stop_reason);
    assert!((r.x[0] * f64::MAX - 1.0).abs() < 1e-9, "{:?}", r.x);
    let normr = vec_norm(&[b[0] - f64::MAX * r.x[0], b[1] - r.x[1]]);
    let backward_error = normal_equation_residual(&a, &r.x, &b) / f64::MAX / normr;
    assert!(backward_error <= 1e-10, "{backward_error:e}");
}

/// Past raw `‖A‖ ≈ 1e244` the unnormalized-`u` products overflow, which the solve reports.
#[rstest]
#[case::adjoint_product(&[1e300, 0.0, 1e50, 1e300])]
#[case::next_step_coefficient(&[1.0, 0.0, 1e-50, 1e300])]
#[case::pivot(&[1.5e308, 0.0, 1.5e308, 0.0])]
fn an_operator_past_the_unnormalized_headroom_fails_loudly(#[case] data: &[f64]) {
    let a = DenseOp {
        rows: 2,
        cols: 2,
        data: data.to_vec(),
    };
    let r = mlsmr(
        &a,
        &[1.0, 0.0],
        &IdentityOp { n: 2 },
        0.0,
        2,
        None,
        MlsmrOptions::default(),
    );
    assert!(
        matches!(r, Err(SolveError::NonFinite { .. })),
        "{:?}",
        r.map(|r| r.x)
    );
}

/// The second `ᾱ` and `β` are both 0, so the recurrence stops at a zero pivot.
#[test]
fn a_pivot_that_underflows_leaves_the_last_x_to_measure() {
    let eps = f64::from_bits(1);
    let (rows, cols, data) = (2, 2, vec![eps, 0.0, 0.75, 0.46875]);
    let r = lsmr(&DenseOp { rows, cols, data }, &[1.0, 0.0], 0.0, 2, None).expect("solve");
    assert_eq!(r.stop_reason, LsmrStopReason::FalseConvergence);
    assert_eq!((r.x, r.iterations), (vec![2.0 * eps, 0.0], 2));
}

/// Past Krylov exhaustion `h̄` grows by `~1/ε` a step; once it overflows, `x += t_x·h̄` is `0·∞`.
#[rstest]
#[case::budget_stop(true, 1e244)]
#[case::refuted_stop(false, 1e300)]
fn a_run_past_krylov_exhaustion_never_returns_a_non_finite_x(
    #[case] metric: bool,
    #[case] scale: f64,
) {
    let a = DenseOp {
        rows: 2,
        cols: 2,
        data: vec![1.0, 0.0, 1e-36, scale],
    };
    let b = [1.0, 0.0];
    let r = if metric {
        mlsmr(
            &a,
            &b,
            &IdentityOp { n: 2 },
            0.0,
            5,
            None,
            MlsmrOptions::default(),
        )
    } else {
        lsmr(&a, &b, 0.0, 5, None)
    };
    if let Ok(r) = r {
        assert!(
            r.x.iter().all(|x| x.is_finite()),
            "{:?}: {:?}",
            r.stop_reason,
            r.x
        );
    }
}

/// The metric-blind audit bounds `‖A‖` by `Aᵀ(b/‖b‖)`, which a clamped subnormal `‖b‖` deflates.
#[test]
fn a_subnormal_rhs_bounds_the_operator_by_its_own_norm() {
    let a = DenseOp {
        rows: 3,
        cols: 2,
        data: vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    };
    let r = mlsmr(
        &a,
        &[1e-310, 0.0, 1e-310],
        &DiagOp(vec![1.0, 0.0]),
        1e-10,
        50,
        Some(&[1e-310, 1e-320]),
        MlsmrOptions::default(),
    )
    .expect("subnormal-rhs warm solve");

    assert!(r.converged(), "{:?}", r.stop_reason);
    assert_eq!(
        r.stop_reason,
        LsmrStopReason::InitialNormalEquationResidualZero
    );
}

/// A warm start's reference `‖Aᵀb‖` leaves the double range while `‖A‖` and `‖b‖` do not.
#[test]
fn a_warm_reference_past_the_double_range_reports_against_b() {
    let solve = |s: f64, t: f64| {
        mlsmr(
            &DiagOp(vec![s, 2.0 * s]),
            &[t, t],
            &IdentityOp { n: 2 },
            1e-10,
            1,
            Some(&[0.5 * t / s, 0.0]),
            MlsmrOptions::default(),
        )
        .expect("warm solve")
    };
    let (unit, scaled) = (solve(1.0, 1.0), solve(2f64.powi(600), 2f64.powi(500)));
    assert!(
        (scaled.normal_eq_residual / unit.normal_eq_residual - 1.0).abs() < 1e-12,
        "{:e} vs {:e}",
        scaled.normal_eq_residual,
        unit.normal_eq_residual
    );
}

/// `b / ‖b‖` flushes `b₂ = 2^-500`, whose `2^300` column carries the metric reference.
#[test]
fn a_warm_reference_keeps_an_rhs_entry_far_below_its_norm() {
    let r = mlsmr(
        &DiagOp(vec![1.0, 2f64.powi(300)]),
        &[2f64.powi(600), 2f64.powi(-500)],
        &DiagOp(vec![2f64.powi(-1000), 2f64.powi(700)]),
        1e-10,
        0,
        Some(&[2f64.powi(600), 0.0]),
        MlsmrOptions::default(),
    )
    .expect("warm solve");
    assert!(
        (r.normal_eq_residual - 1.0).abs() < 1e-12,
        "{:e}",
        r.normal_eq_residual
    );
}

/// A subnormal `Aᵀb` made unit meets a metric near `f64::MAX`, overflowing `M⁻¹g` the raw one fits.
#[test]
fn a_subnormal_warm_gradient_stays_raw_under_a_huge_metric() {
    let r = mlsmr(
        &DiagOp(vec![1e-310, 1e-310]),
        &[1.0, 1.0],
        &DenseOp {
            rows: 2,
            cols: 2,
            data: vec![1.6e308, 8e307, 8e307, 1.6e308],
        },
        1e-10,
        0,
        Some(&[1.0, 1.0]),
        MlsmrOptions::default(),
    )
    .expect("warm solve");
    assert!(
        (r.normal_eq_residual - 1.0).abs() < 1e-9,
        "{:e}",
        r.normal_eq_residual
    );
}

/// `‖[ε, ε]‖` rounds to `ε`, so `b / ‖b‖` is `[1, 1]` and would bound `‖A‖ = 1` by `1.118`.
#[test]
fn a_rounded_subnormal_rhs_norm_does_not_overstate_the_operator() {
    let eps = f64::from_bits(1);
    let r = mlsmr(
        &DiagOp(vec![1.0, 0.5]),
        &[eps, eps],
        &DiagOp(vec![eps, eps]),
        0.0046,
        50,
        Some(&[0.0, 2.0]),
        MlsmrOptions::default(),
    )
    .expect("warm solve");
    assert!(!r.converged(), "{:?}", r.stop_reason);
    assert_eq!(r.stop_reason, LsmrStopReason::FalseConvergence);
}

/// Small cosines keep their digits on graded columns, and no product of two `‖A‖` is formed: a lost
/// digit costs iterations, an overflow the solve.
#[rstest]
#[case::graded(&[1.0, 1e-2, 1e-4, 1e-6, 1e-8], &[1.0, -0.3, 0.7, 0.2, -0.9], 20)]
#[case::near_the_top(&[1e297, 1e307], &[1.0, 1e-22], 2)]
#[case::smallest_rhs(&[1.0, 2.0], &[5e-324, 0.0], 1)]
fn a_graded_diagonal_solves_to_its_last_digits(
    #[case] d: &[f64],
    #[case] b: &[f64],
    #[case] iterations: usize,
) {
    let a = DiagOp(d.to_vec());
    let r = lsmr(&a, b, 1e-14, 100, None).expect("graded solve");

    assert!(r.converged(), "{:?}", r.stop_reason);
    assert!(r.iterations <= iterations, "{} iterations", r.iterations);
    let (miss, bound) = (residual(&a, &r.x, b), 1e-14 * vec_norm(b));
    assert!(miss.iter().all(|r| r.abs() <= bound), "{:?}", r.x);
}

/// `2^-1050`.
const TINY: f64 = f64::from_bits(1 << 24);

/// `x` and the factors it comes from fit the range, products of those factors do not.
#[rstest]
#[case::tiny_operator_and_rhs(
    &[2e-100, 1e-100, 1e-100, 3e-100],
    [TINY, 0.0],
    &[TINY * 1e100 * 0.6, TINY * 1e100 * -0.2]
)]
#[case::both_ends(&[1e-200, 1e200], [1e300, 0.0], &[1e-300])]
#[case::a_pivot_of_max(
    &[1.545765283994036e308, 9.177746422351936e307],
    [1.0, 0.0],
    &[4.783132696708156e-309]
)]
fn no_product_on_the_way_to_x_leaves_the_range(
    #[case] data: &[f64],
    #[case] b: [f64; 2],
    #[case] want: &[f64],
) {
    let (rows, cols, data) = (2, want.len(), data.to_vec());
    let r = lsmr(&DenseOp { rows, cols, data }, &b, 1e-14, 10, None).expect("extreme solve");

    let close = |(x, want): (&f64, &f64)| (x / want - 1.0).abs() < 1e-12;
    assert!(r.x.iter().zip(want).all(close), "{:?}", r.x);
}
