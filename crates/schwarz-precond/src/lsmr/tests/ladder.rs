//! Warm starts and escalation: the preconditioner ladder.

use rstest::rstest;

use super::super::*;
use crate::lsmr::fixtures::*;
use crate::{Operator, SolveError};

#[test]
fn test_mlsmr_warm_tolerance_is_relative_to_original_rhs() {
    let op = DenseOp::vandermonde(30, 12);
    let x_true: Vec<f64> = (0..op.cols).map(|j| 1.0 / (1.0 + j as f64)).collect();
    let b = consistent_rhs(&op, &x_true);
    let x0: Vec<f64> = x_true.iter().map(|v| v * 0.9999).collect();
    let tol = 1e-6;
    let window = Some(12);
    let m = jacobi(&op);
    let base = MlsmrOptions {
        local_size: window,
        ..MlsmrOptions::new(tol, 200)
    };
    let warm = single(&op, &b, &m, Some(&x0), base).expect("warm solve");
    assert_eq!(warm.stop_reason, LsmrStopReason::ResidualTolerance);

    let mut r = vec![0.0; op.rows];
    op.apply(&x0, &mut r).expect("apply");
    for (ri, bi) in r.iter_mut().zip(&b) {
        *ri = bi - *ri;
    }
    let naive = single(&op, &r, &m, None, base).expect("naive restart");
    assert!(
        warm.iterations < naive.iterations,
        "warm took {} iters, naive restart {} — the tolerance basis is not `‖b‖`",
        warm.iterations,
        naive.iterations
    );
}

/// A zero RHS must not shadow warm-start validation: the same bad `x0` has to be
/// rejected whether or not `b` short-circuits the solve.
#[rstest]
#[case::short_x0(&[1.0, 2.0, 3.0], &[0.0, 0.0])]
#[case::nan_x0(&[1.0, 2.0, 3.0], &[0.0, f64::NAN, 0.0])]
#[case::short_x0_zero_rhs(&[0.0, 0.0, 0.0], &[0.0, 0.0])]
#[case::nan_x0_zero_rhs(&[0.0, 0.0, 0.0], &[0.0, f64::NAN, 0.0])]
fn test_mlsmr_rejects_bad_warm_start_for_any_rhs(#[case] b: &[f64], #[case] x0: &[f64]) {
    let op = IdentityOp { n: 3 };
    assert!(matches!(
        single(&op, b, &op, Some(x0), MlsmrOptions::new(1e-8, 10)),
        Err(SolveError::InvalidInput { .. })
    ));
}

/// Regression: `A·x₀` overflowing made `b - A·x₀` norm to NaN, which `init` read
/// as β₁ = 0 and reported as a converged solve with `x = x₀` and a NaN residual.
#[test]
fn test_mlsmr_warm_rejects_overflowing_warm_start_residual() {
    let op = DiagOp(vec![1e200; 3]);
    let m = IdentityOp { n: 3 };
    let x0 = [1e200; 3];
    assert!(matches!(
        single(
            &op,
            &[1.0, 2.0, 3.0],
            &m,
            Some(&x0),
            MlsmrOptions::new(1e-8, 10)
        ),
        Err(SolveError::NonFinite { .. })
    ));
}

/// `‖b‖` sets the tolerance even when the warm-start residual it is measured against is finite.
#[test]
fn test_mlsmr_warm_rejects_overflowing_rhs_norm() {
    let op = DiagOp(vec![1.0, 1.1]);
    let m = DiagOp(vec![1e-310; 2]);
    let x0 = [1.2e308, 1.1e308];
    let err = single(
        &op,
        &[1.3e308; 2],
        &m,
        Some(&x0),
        MlsmrOptions::new(1e-10, 10),
    )
    .expect_err("an infinite ‖b‖ certified the warm start");
    assert!(
        matches!(&err, SolveError::InvalidInput { message, .. } if message.contains("right-hand side 0: norm")),
        "{err}"
    );
}

#[test]
fn test_mlsmr_zero_rhs_corrects_non_exact_warm_start() {
    let op = IdentityOp { n: 3 };
    let x0 = [1.0, 2.0, 3.0];
    let result = single(
        &op,
        &[0.0, 0.0, 0.0],
        &op,
        Some(&x0),
        MlsmrOptions::new(1e-10, 10),
    )
    .expect("warm correction");

    assert!(result.converged());
    // `b = 0` leaves `‖b − A x₀‖` as the only scale, so the residual leg is satisfiable.
    assert_eq!(result.stop_reason, LsmrStopReason::ResidualTolerance);
    assert!(vec_norm(&result.x) < 1e-12);
    // `‖Aᵀb‖ = 0` here, so the audit's reference falls back to the stream's own.
    assert!(result.normal_eq_residual.is_finite());
    assert!(result.iterations > 0);
}

#[rstest]
#[case::identity(&IdentityOp { n: 3 }, &[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0])]
#[case::null_direction(&DiagOp(vec![1.0, 0.0]), &[0.0, 0.0], &[0.0, 7.0])]
fn test_mlsmr_exact_warm_start_is_returned_untouched(
    #[case] op: &dyn Operator,
    #[case] b: &[f64],
    #[case] x0: &[f64],
) {
    let m = IdentityOp { n: op.ncols() };
    let result =
        single(op, b, &m, Some(x0), MlsmrOptions::new(1e-10, 50)).expect("exact warm start");
    assert_eq!(result.stop_reason, LsmrStopReason::WarmStartExact);
    assert!(result.converged());
    assert_eq!(result.x, x0);
    assert_eq!(result.iterations, 0);
}

#[test]
fn test_mlsmr_options_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<MlsmrOptions<'static>>();
}

#[test]
fn test_mlsmr_converged_solve_is_never_escalated() {
    let opts = MlsmrOptions {
        escalation: Some(&FixedIterations(0)),
        ..MlsmrOptions::new(1e-10, 50)
    };
    let m = IdentityOp { n: 3 };
    let result = single(&IdentityOp { n: 3 }, &[1.0, 2.0, 3.0], &m, None, opts).expect("solve");
    assert!(result.converged());
    assert_ne!(result.stop_reason, LsmrStopReason::Escalated);
}

/// An escalation is a stop like any other: a warm-started one reports its residuals against the
/// original `b`, not against the restart's own initial residual.
#[test]
fn test_warm_escalated_stop_is_measured_against_the_original_rhs() {
    let (op, b) = vandermonde_ls();
    let (tol, window) = (1e-12, Some(12));
    let m = jacobi(&op);
    let cold = single(&op, &b, &m, None, MlsmrOptions::new(tol, 4)).expect("cold rung");

    let warm = |maxiter, escalation| {
        single(
            &op,
            &b,
            &m,
            Some(&cold.x),
            MlsmrOptions {
                escalation,
                local_size: window,
                ..MlsmrOptions::new(tol, maxiter)
            },
        )
        .expect("warm rung")
    };
    // Same three iterations either way; only the exit taken differs. A rule firing on the last
    // permitted iteration is a budget stop, so the escalated run gets one to spare.
    let escalated = warm(4, Some(&FixedIterations(3)));
    let exhausted = warm(3, None);

    assert_eq!(escalated.stop_reason, LsmrStopReason::Escalated);
    assert_eq!(exhausted.stop_reason, LsmrStopReason::MaxIterations);
    assert_eq!(escalated.iterations, exhausted.iterations);
    assert!(
        (escalated.normal_eq_residual - exhausted.normal_eq_residual).abs()
            <= 1e-12 * exhausted.normal_eq_residual,
        "escalated stop reported {} against the restart's base, not {}",
        escalated.normal_eq_residual,
        exhausted.normal_eq_residual
    );
}

#[test]
fn test_mlsmr_ladder_warm_starts_and_escalates() {
    let (op, b) = vandermonde_ls();
    let (tol, window) = (1e-9, Some(12));
    let weak = IdentityOp { n: op.cols };
    let strong = jacobi(&op);
    let rung = MlsmrOptions {
        escalation: Some(&FixedIterations(3)),
        local_size: window,
        ..MlsmrOptions::new(tol, 200)
    };
    let next_rung = MlsmrOptions {
        escalation: Some(&FixedIterations(6)),
        ..rung
    };
    let final_rung = MlsmrOptions {
        local_size: window,
        ..MlsmrOptions::new(tol, 200)
    };

    let resume = |below: LsmrResult<'static>, m: &dyn Operator, options| {
        let rhs = below.resume().expect("unconverged");
        mlsmr(&op, vec![rhs], m, options, Control::default())
            .expect("a rung")
            .remove(0)
    };
    let first = single(&op, &b, &weak, None, rung).expect("first rung");
    let x = first.x.clone();
    let middle = resume(first, &weak, next_rung);
    assert_eq!(middle.stop_reason, LsmrStopReason::Escalated);
    // The rule, the result and the budget count the iterations of both rungs.
    assert_eq!(middle.iterations, 6);
    let warm = single(&op, &b, &weak, Some(&x), rung).expect("a warm start");
    assert_eq!((warm.iterations, &warm.x), (3, &middle.x));

    let short = MlsmrOptions {
        maxiter: 7,
        ..final_rung
    };
    let spent = resume(middle.clone(), &strong, short);
    assert_eq!(spent.stop_reason, LsmrStopReason::MaxIterations);
    assert_eq!(spent.iterations, 7);

    // A start whose residual overflows would fail the call, for every right-hand side of it.
    let overflowed = LsmrResult {
        x: vec![f64::MAX; op.cols],
        residual_norm: f64::INFINITY,
        ..middle.clone()
    };
    assert!(resume(overflowed, &strong, final_rung).converged());

    let last = resume(middle, &strong, final_rung);
    assert!(last.converged() && last.clone().resume().is_none());

    let cold = single(&op, &b, &strong, None, final_rung).expect("cold solve");
    let ladder = normal_equation_residual(&op, &last.x, &b);
    assert!(
        ladder <= 10.0 * normal_equation_residual(&op, &cold.x, &b).max(1e-14),
        "ladder landed short of a cold solve: {ladder}"
    );
}

#[test]
fn test_staleness_escalates_only_the_stalling_preconditioner() {
    let rule = Staleness::try_new(4, 0.7).expect("valid staleness policy");
    let progress = |iteration, normal_eq_residual| Progress {
        iteration,
        normal_eq_residual,
    };
    let mut stalled = rule.handler();
    for (iteration, residual) in [1.0, 0.8, 0.64, 0.512].into_iter().enumerate() {
        assert!(!stalled.should_escalate(progress(iteration + 1, residual)));
    }
    assert!(stalled.should_escalate(progress(5, 0.4096)));

    let mut contracting = rule.handler();
    for (iteration, residual) in [1.0, 0.5, 0.25, 0.125, 0.0625].into_iter().enumerate() {
        assert!(!contracting.should_escalate(progress(iteration + 1, residual)));
    }
}

#[test]
fn test_staleness_default_exposes_its_fields() {
    let default = Staleness::default();
    assert_eq!(default.window(), 4);
    assert_eq!(default.threshold(), 0.7);
}

#[cfg(feature = "serde")]
#[test]
fn test_staleness_serde_round_trips() {
    let default = Staleness::default();
    let bytes = postcard::to_stdvec(&default).expect("serialize");
    assert_eq!(
        postcard::from_bytes::<Staleness>(&bytes).expect("deserialize"),
        default
    );
}

#[cfg(feature = "serde")]
#[rstest]
#[case::zero_window(0, 0.7)]
#[case::threshold_one(4, 1.0)]
fn test_staleness_serde_validates(#[case] window: usize, #[case] threshold: f64) {
    let bytes = postcard::to_stdvec(&(window, threshold)).expect("serialize");
    assert!(postcard::from_bytes::<Staleness>(&bytes).is_err());
}

#[test]
fn test_staleness_rejects_a_zero_window() {
    assert!(matches!(
        Staleness::try_new(0, 0.7),
        Err(StalenessError::ZeroWindow)
    ));
}

#[rstest]
fn test_staleness_rejects_an_invalid_threshold(
    #[values(f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 1.0, 1.5)] threshold: f64,
) {
    assert!(matches!(
        Staleness::try_new(4, threshold),
        Err(StalenessError::InvalidThreshold { .. })
    ));
}

/// A budget-exhausted warm start reports against `‖Aᵀb‖` like every other exit. `x₀ = 0.9 x*`
/// makes `rhs = 0.1 b` exactly, so the un-rebased stream reference is 10× too small.
#[test]
fn test_mlsmr_maxiter_residuals_are_rebased_onto_the_original_rhs() {
    let op = DenseOp::vandermonde(30, 12);
    let x_true: Vec<f64> = (0..op.cols).map(|j| 1.0 / (1.0 + j as f64)).collect();
    let b = consistent_rhs(&op, &x_true);
    let x0: Vec<f64> = x_true.iter().map(|v| v * 0.9).collect();

    let result = single(
        &op,
        &b,
        &IdentityOp { n: op.cols },
        Some(&x0),
        MlsmrOptions::new(1e-15, 3),
    )
    .expect("warm solve");

    assert_eq!(result.stop_reason, LsmrStopReason::MaxIterations);
    assert!(!result.converged());

    let expected = normal_equation_residual(&op, &result.x, &b)
        / normal_equation_residual(&op, &vec![0.0; op.cols], &b);
    assert!(
        (result.normal_eq_residual - expected).abs() <= 1e-9 * expected,
        "reported {} vs true relative {expected}",
        result.normal_eq_residual,
    );

    let true_normr = vec_norm(&residual(&op, &result.x, &b));
    assert!((result.residual_norm - true_normr).abs() <= 1e-9 * true_normr);
}

/// The cold audit's metric product `⟨Aᵀb, M⁻¹Aᵀb⟩` overflows at `‖b‖ ≳ 1e154` unless the
/// gradient is scaled first, which failed every warm-started solve at that scale as soon as it
/// converged.
#[test]
fn test_mlsmr_warm_start_audits_at_extreme_magnitude() {
    let b = [1e160, 5e159];
    let x0 = [9e159, 4.5e159];
    let result = single(
        &IdentityOp { n: 2 },
        &b,
        &IdentityOp { n: 2 },
        Some(&x0),
        MlsmrOptions::new(1e-15, 5),
    )
    .expect("the audit must stay representable");

    assert!(result.converged(), "{:?}", result.stop_reason);
}
