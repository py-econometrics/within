//! The true-residual check of tolerance stops, and the restarts it triggers.
use crate::{Pack, PackMut};
use rstest::rstest;

use super::super::block::{solve, BlockOptions};
use super::super::magnitude::Magnitude;
use super::super::tolerances::{backward_error, Tolerances, Verdict};
use super::super::{
    mlsmr, EscalationHandler, EscalationPolicy, LsmrResult, LsmrStopReason, MlsmrOptions,
    MAX_RESTARTS,
};
use crate::lsmr::fixtures::{
    lsmr, normal_equation_residual, residual, DenseOp, DiagOp, FixedIterations, OverdeterminedOp,
};
use crate::lsmr::{vec_norm, IdentityOp};
use crate::{MemStack, Operator, SolveError};

/// Counts the handlers a run asks for, one per pass.
#[derive(Default)]
struct CountingPolicy(std::sync::atomic::AtomicUsize);

impl CountingPolicy {
    fn passes(&self) -> usize {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl EscalationPolicy for CountingPolicy {
    fn handler(&self) -> Box<dyn EscalationHandler> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::new(FixedIterations(usize::MAX))
    }
}

/// Delegates to `inner` but reports `floor` as its norm floor.
struct Floored<'a, A: Operator> {
    inner: &'a A,
    floor: f64,
}

impl<A: Operator> Operator for Floored<'_, A> {
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }
    fn ncols(&self) -> usize {
        self.inner.ncols()
    }
    fn scratch(&self, width: usize) -> crate::StackReq {
        self.inner.scratch(width)
    }
    fn apply_with(&self, x: Pack, y: PackMut, s: &mut MemStack) -> Result<(), SolveError> {
        self.inner.apply_with(x, y, s)
    }
    fn apply_adjoint_with(&self, x: Pack, y: PackMut, s: &mut MemStack) -> Result<(), SolveError> {
        self.inner.apply_adjoint_with(x, y, s)
    }
    fn norm_floor(&self) -> Result<f64, SolveError> {
        Ok(self.floor)
    }
}

/// The Krylov space ends at the first step and the recurrence claims a zero residual, which the
/// measured one confirms to rounding.
#[test]
fn a_stop_the_true_residual_confirms_is_certified() {
    let b = [1.0, 2.0];
    let r = lsmr(&IdentityOp { n: 2 }, &b, 1e-10, 5, None).expect("solve");
    assert!(r.converged());
    assert_eq!(r.stop_reason, LsmrStopReason::ResidualTolerance);
    assert_eq!(r.iterations, 1);
    assert!(
        r.residual_norm <= 1e-15 * vec_norm(&b),
        "{:e}",
        r.residual_norm
    );
    let measured = r
        .true_residual
        .expect("a certified stop keeps its residual");
    assert!((vec_norm(&measured) - r.residual_norm).abs() <= 1e-15);
}

/// One column and an inconsistent `b`: the space ends at the first step with `‖r‖ = √½`, which
/// misses the tolerance alone; the measured `Aᵀr`, 0 to rounding, certifies, and the result names
/// the certificate that held and the measured `‖r‖`.
#[test]
fn a_residual_stop_the_gradient_certifies_reports_the_normal_equation() {
    let op = DenseOp {
        rows: 2,
        cols: 1,
        data: vec![1.0, 1.0],
    };
    let r = lsmr(&op, &[1.0, 0.0], 1e-10, 5, None).expect("solve");
    assert!(r.converged());
    assert_eq!(r.stop_reason, LsmrStopReason::NormalEquationTolerance);
    assert_eq!(r.iterations, 1);
    assert!((r.residual_norm - 0.5f64.sqrt()).abs() <= 1e-15);
    let measured = r
        .true_residual
        .expect("a certified stop keeps its residual");
    assert!((vec_norm(&measured) - r.residual_norm).abs() <= 1e-15);
    assert!((measured[0] - 0.5).abs() <= 1e-15 && (measured[1] + 0.5).abs() <= 1e-15);
}

/// `A = [1]`, `b = [1]` from `x₀ = 1e20`: the pass's correction `1 − 1e20` rounds `x₀ + Δx` to 0.
/// The stop is refuted there, where the measured `‖r‖ = 1`: the run restarts from that iterate,
/// and the second pass's step solves it. A restart starts `ζ̄₀` afresh, so it asks for a handler
/// of its own.
#[test]
fn a_refuted_stop_restarts_from_its_iterate() {
    let op = DenseOp {
        rows: 1,
        cols: 1,
        data: vec![1.0],
    };
    let policy = CountingPolicy::default();
    let options = MlsmrOptions {
        escalation: Some(&policy),
        ..Default::default()
    };
    let identity = IdentityOp { n: 1 };
    let r = mlsmr(&op, &[1.0], &identity, 1e-12, 5, Some(&[1e20]), options).expect("solve");
    assert!(r.converged());
    assert_eq!(r.stop_reason, LsmrStopReason::ResidualTolerance);
    assert_eq!(r.iterations, 2);
    assert_eq!(r.residual_norm, 0.0);
    assert_eq!(r.x, vec![1.0]);
    assert_eq!(policy.passes(), 2);
}

/// A floor of 0 certifies nothing, so every stop of an inconsistent system is refuted: the run
/// restarts [`MAX_RESTARTS`] times and is then refused, reporting what it measured of its last
/// iterate.
#[test]
fn restarts_are_capped_before_the_stop_is_refused() {
    let op = Floored {
        inner: &OverdeterminedOp,
        floor: 0.0,
    };
    let b = [1.0, 2.0, 3.0, 5.0];
    let policy = CountingPolicy::default();
    let options = MlsmrOptions {
        escalation: Some(&policy),
        ..Default::default()
    };
    let r = mlsmr(&op, &b, &IdentityOp { n: 3 }, 1e-10, 100, None, options).expect("solve");
    assert!(!r.converged());
    assert_eq!(r.stop_reason, LsmrStopReason::FalseConvergence);
    assert_eq!(policy.passes(), MAX_RESTARTS + 1);
    assert!(r.true_residual.is_none());
    let measured = vec_norm(&residual(&OverdeterminedOp, &r.x, &b));
    assert!((r.residual_norm - measured).abs() <= 1e-14 * measured);
    let relative = normal_equation_residual(&OverdeterminedOp, &r.x, &b)
        / normal_equation_residual(&OverdeterminedOp, &[0.0; 3], &b);
    assert!(
        (r.normal_eq_residual - relative).abs() <= 1e-12,
        "{:e} vs {relative:e}",
        r.normal_eq_residual
    );
}

/// `diag(1, 2)` whose forward applies past the second are scaled by `fails`, a NaN or an ∞: the
/// two steps that end its Krylov space are clean, the audit's `A x` is not finite.
struct FailingForward {
    applied: std::sync::atomic::AtomicUsize,
    fails: f64,
}

impl Operator for FailingForward {
    fn nrows(&self) -> usize {
        2
    }
    fn ncols(&self) -> usize {
        2
    }
    fn scratch(&self, width: usize) -> crate::StackReq {
        Pack::by_column_scratch(width, self.ncols(), self.nrows(), crate::StackReq::EMPTY)
    }
    fn apply_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        x.by_column(y, stack, |x, y, _| {
            let applied = (self.applied).fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let fails = if applied < 2 { 1.0 } else { self.fails };
            (y[0], y[1]) = (fails * x[0], fails * 2.0 * x[1]);
            Ok(())
        })
    }
    fn apply_adjoint_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        x.by_column(y, stack, |x, y, _| {
            (y[0], y[1]) = (x[0], 2.0 * x[1]);
            Ok(())
        })
    }
}

/// A measured residual that is not finite has no verdict and nothing to restart from: the stop
/// is refused at once, reporting it, and no relative value in place of its absolute norm.
#[rstest]
#[case::nan_residual(f64::NAN)]
#[case::infinite_residual(f64::INFINITY)]
fn a_stop_whose_residual_is_not_finite_is_refused(#[case] fails: f64) {
    let op = FailingForward {
        applied: 0.into(),
        fails,
    };
    let policy = CountingPolicy::default();
    let options = MlsmrOptions {
        escalation: Some(&policy),
        ..Default::default()
    };
    let r = mlsmr(
        &op,
        &[1.0, 1.0],
        &IdentityOp { n: 2 },
        1e-10,
        5,
        None,
        options,
    )
    .expect("solve");
    assert!(!r.converged());
    assert_eq!(r.stop_reason, LsmrStopReason::FalseConvergence);
    assert_eq!(r.iterations, 2);
    assert!(!r.residual_norm.is_finite(), "{}", r.residual_norm);
    assert!(r.normal_eq_residual.is_nan(), "{}", r.normal_eq_residual);
    assert!(r.true_residual.is_none());
    assert_eq!(policy.passes(), 1);
}

/// A warm start on `b = 0` whose gradient `M⁻¹ = diag(0, 1)` hides: `Aᵀr = (−1, 0)` refutes the
/// start, and with `Aᵀb = 0` there is no relative value to report.
#[test]
fn a_hidden_gradient_against_a_zero_rhs_reports_no_relative_value() {
    let r = mlsmr(
        &DiagOp(vec![1.0, 1.0]),
        &[0.0, 0.0],
        &DiagOp(vec![0.0, 1.0]),
        1e-10,
        10,
        Some(&[1.0, 0.0]),
        MlsmrOptions::default(),
    )
    .expect("solve");
    assert_eq!(r.stop_reason, LsmrStopReason::FalseConvergence);
    assert_eq!(r.iterations, 0);
    assert!(r.normal_eq_residual.is_nan(), "{}", r.normal_eq_residual);
}

/// `x₀ + Δx` cancels to `x = 0` on the only step allowed, so the stop is refused unrestarted.
#[rstest]
fn a_refused_stop_reports_its_iterates_normal_equation_residual(#[values(1.0, 4.0)] m_inv: f64) {
    let op = DenseOp {
        rows: 1,
        cols: 1,
        data: vec![1.0],
    };
    let r = mlsmr(
        &op,
        &[1.0],
        &DiagOp(vec![m_inv]),
        1e-12,
        1,
        Some(&[1e20]),
        MlsmrOptions::default(),
    )
    .expect("solve");
    assert_eq!(r.stop_reason, LsmrStopReason::FalseConvergence);
    assert_eq!(r.iterations, 1);
    assert_eq!(r.x, vec![0.0]);
    assert_eq!(r.residual_norm, 1.0);
    assert_eq!(r.normal_eq_residual, 1.0);
    assert!(r.true_residual.is_none());
}

/// A warm run reports `‖Âᵀr‖` against `‖Âᵀb‖`; a `b` with no gradient of its own leaves the
/// pass's first `‖Âᵀr‖` to report against.
#[rstest]
#[case::usable(&[1.0, 0.0], &[0.25, 0.0], 0.5)]
#[case::no_gradient(&[0.0, 1.0], &[1.0, 0.0], 1.0)]
fn a_report_only_moves_to_a_usable_reference(
    #[case] b: &[f64],
    #[case] start: &[f64],
    #[case] expected: f64,
) {
    let r = mlsmr(
        &DiagOp(vec![2.0, 0.0]),
        b,
        &IdentityOp { n: 2 },
        1e-10,
        0,
        Some(start),
        MlsmrOptions::default(),
    )
    .expect("warm solve");
    assert_eq!(r.stop_reason, LsmrStopReason::MaxIterations);
    assert_eq!(r.normal_eq_residual, expected);
}

/// `tol = 1e-10` against `‖b‖ = 1`: `‖r‖` certifies alone, or `‖Aᵀr‖ / (ν‖r‖)` does. A floor below
/// `‖A‖₂` only refuses more, and nothing unmeasurable certifies.
#[rstest]
#[case::residual_alone(1e-11, 1.0, 1.0, true)]
#[case::gradient_meets(1.0, 1e-10, 1.0, true)]
#[case::gradient_misses(1.0, 1e-9, 1.0, false)]
#[case::looser_floor_refuses(1.0, 1e-10, 0.5, false)]
#[case::nan_gradient(1.0, f64::NAN, 1.0, false)]
#[case::zero_floor(1.0, 0.0, 0.0, false)]
#[case::nan_residual(f64::NAN, 0.0, 1.0, false)]
fn each_certificate_leg_is_explicit(
    #[case] residual: f64,
    #[case] normar: f64,
    #[case] floor: f64,
    #[case] expected: bool,
) {
    let tolerances = Tolerances::new(1.0, 1e-10);
    let verdict = tolerances
        .certify(residual, || Ok((Magnitude::from(normar), floor)))
        .unwrap();
    assert_eq!(matches!(verdict, Some(Verdict::Certified(_))), expected);
}

/// `M⁻¹ = diag(1, 1e-20)` cannot certify the solution direction it hides.
#[test]
fn a_deflating_preconditioner_cannot_certify_the_direction_it_hides() {
    let op = DenseOp {
        rows: 3,
        cols: 2,
        data: vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    };
    let result = mlsmr(
        &op,
        &[1.0, 1.0, 1.0],
        &DiagOp(vec![1.0, 1e-20]),
        1e-8,
        20,
        None,
        MlsmrOptions::default(),
    )
    .expect("deflated solve");

    assert!(
        !result.converged() || (result.x[1] - 1.0).abs() <= 1e-8,
        "a converged solve left the deflated coordinate at {} after {} iterations",
        result.x[1],
        result.iterations,
    );
}

/// The warm-start certificate keeps the original right-hand side as its reference.
#[test]
fn a_warm_start_near_the_solution_keeps_its_certificate() {
    let op = DenseOp {
        rows: 4,
        cols: 2,
        data: vec![1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, -1.0],
    };
    let rhs = [1.0, 2.0, 3.0, 5.0];
    let solution = lsmr(&op, &rhs, 1e-14, 100, None).expect("cold solve").x;
    let warm_start = [solution[0] + 1e-11, solution[1] - 2e-11];

    let result = mlsmr(
        &op,
        &rhs,
        &IdentityOp { n: 2 },
        1e-8,
        20,
        Some(&warm_start),
        MlsmrOptions::default(),
    )
    .expect("warm solve");

    assert!(result.converged(), "{:?}", result.stop_reason);
}

/// `‖Aᵀr‖ / (‖A‖‖r‖)` at the ends of the float range, where the obvious spellings certify an
/// unsolved stop: the product overflows, dividing by the larger factor first underflows to a zero
/// ratio, clamping a subnormal `‖A‖` up deflates it, and `f64::min` would launder a NaN residual.
#[rstest]
#[case::ordinary(1.0, 4.0, 0.5, 0.5)]
#[case::product_overflows(1e308, 2.0, 1e308, 0.5)]
#[case::double_rounding(f64::from_bits(1), 0.75, 2.0, f64::from_bits(1))]
#[case::representable_product(1e308, 0.5, 1e308, 2.0)]
#[case::quotient_underflows(1e-316, 1e10, 1e-320, 1e-6)]
#[case::subnormal_norm(5e-324, 1.647e-316, 3e-8, 0.99993)]
#[case::vanished_norm(1.0, 0.0, 1.0, f64::INFINITY)]
#[case::overflowed_norm(1.0, f64::INFINITY, 1.0, f64::INFINITY)]
#[case::nan_norm(1.0, f64::NAN, 1.0, f64::INFINITY)]
#[case::nan_residual(1.0, 1.0, f64::NAN, f64::INFINITY)]
#[case::infinite_residual(1.0, 1.0, f64::INFINITY, f64::INFINITY)]
#[case::vanished_residual(1.0, 1.0, 0.0, f64::INFINITY)]
fn the_backward_error_survives_the_ends_of_the_range(
    #[case] normar: f64,
    #[case] norm_bound: f64,
    #[case] residual: f64,
    #[case] expected: f64,
) {
    let ratio = backward_error(Magnitude::from(normar), norm_bound, residual);
    if expected.is_infinite() {
        assert_eq!(ratio, expected);
    } else if expected < f64::MIN_POSITIVE {
        assert_eq!(ratio.to_bits(), expected.to_bits());
    } else {
        assert!(
            (ratio - expected).abs() <= 1e-3 * expected.max(f64::MIN_POSITIVE),
            "{ratio:e} vs {expected:e}"
        );
    }
}

/// An inconsistent system stops on its normal equation, which only the operator's floor certifies:
/// a floor of 0 certifies nothing, so the same solve is refused after its restarts.
#[rstest]
#[case::exact_floor(3f64.sqrt(), true)]
#[case::zero_floor(0.0, false)]
fn the_operators_floor_certifies_a_normal_equation_stop(
    #[case] floor: f64,
    #[case] certifies: bool,
) {
    let op = Floored {
        inner: &OverdeterminedOp,
        floor,
    };
    let r = lsmr(&op, &[1.0, 2.0, 3.0, 5.0], 1e-10, 100, None).expect("solve");
    assert_eq!(r.converged(), certifies, "{:?}", r.stop_reason);
    if !certifies {
        assert_eq!(r.stop_reason, LsmrStopReason::FalseConvergence);
    }
}

/// The default floor stays below `‖A‖₂ = max |dᵢ|` up to the rounding of its norms, comes within 1%
/// of it on a clear gap, stays finite where `‖A‖₂²` would overflow, and is 0 with nothing to apply.
#[rstest]
#[case::gap(&[1.0, 2.0, 3.0, 10.0], 10.0)]
#[case::overflowing_square(&[1e200, 1.0], 1e200)]
#[case::tiny(&[1e-200, 3e-200], 3e-200)]
#[case::zero_operator(&[0.0, 0.0], 0.0)]
#[case::no_columns(&[], 0.0)]
fn the_default_floor_approaches_the_norm_from_below(#[case] d: &[f64], #[case] norm: f64) {
    let floor = DiagOp(d.to_vec()).norm_floor().expect("floor");
    assert!(floor <= norm * (1.0 + 1e-15), "{floor:e} above {norm:e}");
    assert!(floor >= 0.99 * norm, "{floor:e} far below {norm:e}");
}

/// `b = e₁` and the lower bidiagonal `A` with diagonal `1, ½, ½, …` under a subdiagonal of ones:
/// the bidiagonalization is `A` itself, `α₁ = β₁ = 1` and `(α, β) = (½, 1)` from then on, which
/// halves the backward-error estimate each iteration and holds `‖r‖`. The floor is `reading`
/// times the first column's `√2`, so every audit measures the estimate's error over `reading`.
/// Returns the run at `tol = 1e-4` and the iterations its audits came at.
fn calibration_run(reading: f64) -> (LsmrResult, Vec<usize>) {
    const STEPS: usize = 40;
    let mut data = vec![0.0; (STEPS + 1) * STEPS];
    for k in 0..STEPS {
        data[k * STEPS + k] = if k == 0 { 1.0 } else { 0.5 };
        data[(k + 1) * STEPS + k] = 1.0;
    }
    let inner = DenseOp {
        rows: STEPS + 1,
        cols: STEPS,
        data,
    };
    let op = Floored {
        inner: &inner,
        floor: reading * 2f64.sqrt(),
    };
    let mut b = vec![0.0; STEPS + 1];
    b[0] = 1.0;
    let identity = IdentityOp { n: STEPS };
    let (mut results, stats) =
        solve(&op, &mut [b], &identity, 1e-4, 100, BlockOptions::default()).expect("solve");
    let audited_at = stats.audits.iter().map(|&(at, ..)| at).collect();
    (results.pop().expect("one column"), audited_at)
}

/// With the floor at `‖A‖`'s own, the early audit (where the estimate reaches 100 times the
/// tolerance) is refuted at what the estimate reads, and the pass goes on to where the estimate
/// meets `tol`.
#[test]
fn an_early_audit_that_agrees_leaves_the_trigger_at_the_tolerance() {
    let (r, audited_at) = calibration_run(1.0);
    assert!(r.converged());
    assert_eq!(audited_at, [6, 12]);
    assert_eq!(r.iterations, 12);
}

/// An early audit that certifies ends the run there, six iterations before the estimate meets
/// `tol`.
#[test]
fn an_early_audit_that_certifies_ends_the_run() {
    let (r, audited_at) = calibration_run(128.0);
    assert!(r.converged());
    assert_eq!(audited_at, [6]);
    assert_eq!(r.iterations, 6);
}

/// A refuted early audit moves the trigger to where the measured error meets `tol`, and the pass
/// goes on to it: two iterations sooner where the estimate reads 4 times high, one later where it
/// reads twice low.
#[rstest]
#[case::reads_high(4.0, 10)]
#[case::reads_low(0.5, 13)]
fn a_refuted_early_audit_moves_the_trigger(#[case] reading: f64, #[case] stop: usize) {
    let (r, audited_at) = calibration_run(reading);
    assert!(r.converged());
    assert_eq!(audited_at, [6, stop]);
    assert_eq!(r.iterations, stop);
}
