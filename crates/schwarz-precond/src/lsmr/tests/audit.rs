//! The true-residual check of tolerance stops, and the restarts it triggers.
use rstest::rstest;

use super::super::bidiag::{BidiagStep, Bidiagonalization, Staged, TrueResidual};
use super::super::magnitude::Magnitude;
use super::super::recurrence::{Tolerances, Verdict};
use super::super::{
    lsmr_from_bidiag, mlsmr, EscalationHandler, EscalationPolicy, LsmrResult, LsmrStopReason,
    MlsmrOptions, NormalEqReference, SolveStart,
};
use crate::lsmr::fixtures::{lsmr, DenseOp, DiagOp, FixedIterations, OverdeterminedOp};
use crate::lsmr::IdentityOp;
use crate::{MemStack, Operator, SolveError};

/// Takes `step` every iteration and answers each audit from `audits`, `(‖r‖, ‖Aᵀr‖)` against
/// `‖A‖₂ ≥ 1`, logging the iteration it came at. Step `(0, 0)` zeroes `φ̄`, so the
/// recurrence claims a converged residual at once; `(0.5, 1)` halves the backward-error estimate
/// each iteration and holds the residual's; `(1, 0.5)` does the reverse.
struct ScriptedStream<'a> {
    v: Vec<f64>,
    step: BidiagStep,
    audits: std::slice::Iter<'a, (f64, f64)>,
    gradient: f64,
    steps: usize,
    audited: &'a std::cell::RefCell<Vec<usize>>,
}

impl Bidiagonalization for ScriptedStream<'_> {
    fn step(&mut self) -> Result<BidiagStep, SolveError> {
        self.steps += 1;
        Ok(self.step)
    }
    fn v(&self) -> &[f64] {
        &self.v
    }
    fn stage(mut self, _x: &[f64], _rhs: &[f64]) -> Result<Staged<Self>, SolveError> {
        self.audited.borrow_mut().push(self.steps);
        let &(residual, gradient) = self.audits.next().expect("a scripted audit");
        self.gradient = gradient;
        Ok(Staged::new(self, TrueResidual::scripted(residual)))
    }
    fn unpreconditioned_gradient(
        &mut self,
        _staged: &TrueResidual,
    ) -> Result<Magnitude, SolveError> {
        Ok(Magnitude::from(self.gradient))
    }
    fn norm_floor(&mut self) -> Result<f64, SolveError> {
        Ok(1.0)
    }
    fn start(&mut self, _staged: TrueResidual) -> Result<BidiagStep, SolveError> {
        Ok(BidiagStep {
            alpha: 1.0,
            beta: 1.0,
        })
    }
    fn resume(&mut self, _staged: TrueResidual) {}
    fn hidden_gradient(
        &mut self,
        _b: &[f64],
        _b_norm: f64,
    ) -> Result<Option<(f64, Magnitude)>, SolveError> {
        unreachable!("every scripted pass starts at α₁ = 1")
    }
}

/// Counts the handlers a run asks for, one per pass.
#[derive(Default)]
struct CountingPolicy(std::sync::atomic::AtomicUsize);

impl EscalationPolicy for CountingPolicy {
    fn handler(&self) -> Box<dyn EscalationHandler> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::new(FixedIterations(usize::MAX))
    }
}

/// A scripted run against `‖b‖ = 1`; returns it and the iterations its audits came at.
fn run_script(
    step: (f64, f64),
    audits: &[(f64, f64)],
    tol: f64,
    maxiter: usize,
    escalation: Option<&dyn EscalationPolicy>,
) -> (LsmrResult, Vec<usize>) {
    run_heard(step, audits, tol, maxiter, escalation, &())
}

/// The convergence a run reports, in order.
#[derive(Default)]
struct Readings(std::sync::Mutex<Vec<inflight::Convergence>>);

impl inflight::Listen<crate::Lsmr> for Readings {
    fn converge(&self, convergence: inflight::Convergence) {
        self.0.lock().unwrap().push(convergence);
    }
}

/// [`calibration_run`]'s convergence readings, with whether it converged.
fn calibration_readings(step: (f64, f64), audits: &[(f64, f64)]) -> (bool, Vec<f64>) {
    let readings = Readings::default();
    let (r, _) = run_heard(step, audits, 1e-4, 100, None, &readings);
    let readings = readings.0.into_inner().unwrap();
    assert!(readings.iter().all(|reading| reading.tol == 1e-4));
    (
        r.converged(),
        readings.iter().map(|reading| reading.estimate).collect(),
    )
}

/// [`run_script`], heard by `listener`.
fn run_heard(
    step: (f64, f64),
    audits: &[(f64, f64)],
    tol: f64,
    maxiter: usize,
    escalation: Option<&dyn EscalationPolicy>,
    listener: &dyn inflight::Listen<crate::Lsmr>,
) -> (LsmrResult, Vec<usize>) {
    let audited = std::cell::RefCell::new(Vec::new());
    let stream = ScriptedStream {
        v: vec![1.0, 2.0],
        step: BidiagStep {
            alpha: step.0,
            beta: step.1,
        },
        audits: audits.iter(),
        gradient: 0.0,
        steps: 0,
        audited: &audited,
    };
    let step1 = BidiagStep {
        alpha: 1.0,
        beta: 1.0,
    };
    let root = crate::Lsmr {
        n: 2,
        tol,
        maxiter,
        warm: false,
    };
    let r = inflight::try_run(inflight::ControlRef::listening(listener), root, |scope| {
        lsmr_from_bidiag(
            stream,
            step1,
            &[1.0, 1.0],
            SolveStart {
                x0: None,
                b_norm: std::f64::consts::SQRT_2,
                reference: NormalEqReference::new(None, step1),
            },
            Tolerances::new(1.0, tol),
            maxiter,
            escalation,
            scope,
        )
    })
    .expect("scripted run")
    .completed()
    .expect("never interrupted");
    (r, audited.into_inner())
}

/// Triggers an audit at every pass's first step, `tol = 1e-10`: `true_residuals` scripts each
/// audit, and every audit that reaches for it measures `‖Aᵀr‖ = gradient`.
fn scripted_run(
    true_residuals: &[f64],
    gradient: f64,
    maxiter: usize,
    escalation: Option<&dyn EscalationPolicy>,
) -> LsmrResult {
    let audits: Vec<_> = true_residuals.iter().map(|&r| (r, gradient)).collect();
    run_script((0.0, 0.0), &audits, 1e-10, maxiter, escalation).0
}

/// `tol = 1e-4`; returns the run and the iterations its audits came at.
fn calibration_run(step: (f64, f64), audits: &[(f64, f64)]) -> (LsmrResult, Vec<usize>) {
    run_script(step, audits, 1e-4, 100, None)
}

#[test]
fn a_stop_the_true_residual_confirms_is_certified() {
    let r = scripted_run(&[1e-12], 1.0, 5, None);
    assert!(r.converged());
    assert_eq!(r.stop_reason, LsmrStopReason::ResidualTolerance);
    assert_eq!(r.iterations, 1);
    assert_eq!(r.residual_norm, 1e-12);
}

/// A measured `‖Aᵀr‖ / (ν‖r‖) = 1e-11` certifies a residual stop that `‖r‖ = 0.5` alone does not, and
/// the result names the certificate that held.
#[test]
fn a_residual_stop_the_gradient_certifies_reports_the_normal_equation() {
    let r = scripted_run(&[0.5], 0.5e-11, 5, None);
    assert!(r.converged());
    assert_eq!(r.stop_reason, LsmrStopReason::NormalEquationTolerance);
    assert_eq!(r.iterations, 1);
    assert_eq!(r.residual_norm, 0.5);
}

/// `v` is constant, so each pass adds the same correction on top of the refuted iterate. A
/// residual 10× over the tolerance is refuted, however close it sits to the stream's estimate.
#[rstest]
fn a_refuted_stop_restarts_from_its_iterate(#[values(1.0, 1e-9)] refuted: f64) {
    let r = scripted_run(&[refuted, 1e-12], 1.0, 5, None);
    assert!(r.converged());
    assert_eq!(r.stop_reason, LsmrStopReason::ResidualTolerance);
    assert_eq!(r.iterations, 2);
    assert_eq!(r.residual_norm, 1e-12);
    assert_eq!(r.x, vec![2.0, 4.0]);
}

#[test]
fn restarts_are_capped_before_the_stop_is_refused() {
    let r = scripted_run(&[1.0, 1.0, 1.0], 1.0, 5, None);
    assert!(!r.converged());
    assert_eq!(r.stop_reason, LsmrStopReason::FalseConvergence);
    assert_eq!(r.iterations, 3);
    assert_eq!(r.residual_norm, 1.0);
    assert_eq!(r.normal_eq_residual, 1.0);
    assert_eq!(r.x, vec![3.0, 6.0]);
    assert!(r.true_residual.is_none());
}

/// A spent budget or a non-numeric residual leaves nothing to restart with.
#[rstest]
#[case::budget_exhausted(1.0, 1)]
#[case::nan_residual(f64::NAN, 5)]
#[case::infinite_residual(f64::INFINITY, 5)]
fn a_refuted_stop_without_a_restart_is_refused(#[case] true_residual: f64, #[case] maxiter: usize) {
    let r = scripted_run(&[true_residual], 1.0, maxiter, None);
    assert!(!r.converged());
    assert_eq!(r.stop_reason, LsmrStopReason::FalseConvergence);
    assert_eq!(r.iterations, 1);
    // The scripted restart's first step is `(1, 1)`: the refuted iterate's `‖Âᵀr‖`, not the
    // claimed 0. A residual that is not finite leaves no relative value, not its absolute norm.
    if true_residual.is_finite() {
        assert_eq!(r.normal_eq_residual, 1.0);
    } else {
        assert!(r.normal_eq_residual.is_nan(), "{}", r.normal_eq_residual);
    }
    assert!(r.true_residual.is_none());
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
    assert_eq!(r.x, vec![0.0]);
    assert_eq!(r.normal_eq_residual, 1.0);
}

/// An unusable `‖Âᵀb‖` falls back to `ζ̄₀ = 2` from `step1 = (2, 1)`, reporting `1.0 / 2`.
#[rstest]
#[case::usable(4.0, 0.25)]
#[case::zero(0.0, 0.5)]
#[case::overflowed(f64::INFINITY, 0.5)]
#[case::nan(f64::NAN, 0.5)]
fn a_report_only_moves_to_a_usable_reference(#[case] metric: f64, #[case] expected: f64) {
    let step1 = BidiagStep {
        alpha: 2.0,
        beta: 1.0,
    };
    assert_eq!(
        NormalEqReference::new(Some(Magnitude::from(metric)), step1).relative(Magnitude::from(1.0)),
        expected
    );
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
    let ratio =
        super::super::recurrence::backward_error(Magnitude::from(normar), norm_bound, residual);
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

/// A restart starts `ζ̄₀` afresh, so its drops need a fresh handler, not the refuted pass's
/// `previous`.
#[test]
fn a_restarted_pass_gets_its_own_escalation_handler() {
    let policy = CountingPolicy::default();
    let r = scripted_run(&[1.0, 1e-12], 1.0, 5, Some(&policy));

    assert!(r.converged());
    assert_eq!(r.iterations, 2);
    assert_eq!(policy.0.load(std::sync::atomic::Ordering::Relaxed), 2);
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
    fn apply_with(&self, x: &[f64], y: &mut [f64], s: &mut MemStack) -> Result<(), SolveError> {
        self.inner.apply_with(x, y, s)
    }
    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        s: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.inner.apply_adjoint_with(x, y, s)
    }
    fn norm_floor(&self) -> Result<f64, SolveError> {
        Ok(self.floor)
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

/// An early audit that certifies ends the run there, six iterations before the estimate meets `tol`.
#[test]
fn an_early_audit_that_certifies_ends_the_run() {
    let (r, audited_at) = calibration_run((0.5, 1.0), &[(1.0, 1e-6)]);
    assert!(r.converged());
    assert_eq!(audited_at, [6]);
    assert_eq!(r.iterations, 6);
}

/// The audit certified what the tolerance asks, so the convergence reads as met, though the
/// metric estimate stands 64 times above `tol`.
#[test]
fn a_certified_early_audit_reads_the_tolerance_met() {
    let (converged, estimates) = calibration_readings((0.5, 1.0), &[(1.0, 1e-6)]);
    assert!(converged);
    assert!(estimates[..estimates.len() - 1].iter().all(|&e| e > 1e-4));
    assert!(*estimates.last().unwrap() <= 1e-4, "{estimates:?}");
}

/// An audit that refutes reads what it measured, and the estimates after it read on that scale:
/// the early audit finds the metric 125 times the unpreconditioned error's 1.25e-4, the trigger
/// moves to where the estimate meets `tol` on that scale, and the next iteration's meets it.
#[test]
fn a_refuted_audit_reads_what_it_measured_and_calibrates_the_estimate() {
    let (converged, estimates) = calibration_readings((0.5, 1.0), &[(1.0, 1.25e-4), (1.0, 1e-6)]);
    assert!(converged);
    let n = estimates.len();
    // Iteration 6's estimate, the audit's measurement, iteration 7's estimate at half of it,
    // and its audit's certificate.
    assert_eq!(estimates[n - 3], 1.25e-4, "{estimates:?}");
    assert!(
        estimates[n - 2] <= 1e-4 && estimates[n - 2] > 0.5e-4,
        "{estimates:?}"
    );
    assert!(estimates[n - 1] <= 1e-4, "{estimates:?}");
}

/// A trigger whose audit finds the metric reading low ends the pass: the restart measures that
/// ratio and tightens the next pass's trigger, which makes no early audit of its own: it meets it 12
/// iterations into the pass, as the first pass met `tol`.
#[test]
fn a_trigger_the_metric_reads_low_ends_the_pass() {
    let (r, audited_at) = calibration_run((0.5, 1.0), &[(1.0, 1.25e-4), (1.0, 1e-2), (1.0, 1e-6)]);
    assert!(r.converged());
    assert_eq!(audited_at, [6, 7, 19]);
}

/// Three refuted audits at 6, 7 and 8 each find the metric high, the first moving the trigger from
/// 12 to 7; the third sets it back to `tol`. Past the cap, a refuted exit audit at 12 restarts as
/// main's does, the next pass meeting its trigger 12 iterations in.
#[test]
fn a_refuted_exit_audit_past_the_cap_restarts() {
    let refuted = (1.0, 1.5e-4);
    let (r, audited_at) = calibration_run(
        (0.5, 1.0),
        &[(1.0, 1.25e-4), refuted, refuted, (1.0, 1e-3), (1.0, 1e-6)],
    );
    assert!(r.converged());
    assert_eq!(audited_at, [6, 7, 8, 12, 24]);
}
