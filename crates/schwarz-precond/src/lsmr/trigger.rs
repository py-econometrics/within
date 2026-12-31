//! One pass's trigger: when the stream's estimate asks for an audit, and how what an audit
//! measures moves it. It reads the run's [`Tolerances`], which audits certify against, and
//! never moves them.

use super::recurrence::{Tolerances, Verdict};

/// How far above its trigger a first pass's metric estimate is measured once. On #606's 19 panels
/// under the ladder and fixed Schwarz (tol 1e-8): without it, 73,264 iterations in all, as with no
/// calibration (a trigger's audit comes after the over-solve); at 10, 100, 1000: 47,200, 21,776,
/// 31,071, 1000 losing mobility 0.001 under the ladder (4,364 → 15,105).
const CALIBRATION_LEVEL: f64 = 100.0;

/// The leg of a trigger: a measurement refuting the residual leg finds the stream's residual
/// drifted, which no trigger level corrects.
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) enum Leg {
    Residual,
    BackwardError,
}

/// A calibration audit the trigger asks for: measure the pass's `x` now and hand what it finds to
/// [`Trigger::ends_pass`]. The leg that met its level, if any (none for the early audit), and the
/// estimate it read.
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct Asked {
    leg: Option<Leg>,
    estimate: f64,
}

/// One pass's trigger: the level the stream's backward-error estimate must meet, and the early level of
/// a first pass.
pub(super) struct Trigger {
    tolerances: Tolerances,
    level: f64,
    early: Option<f64>,
}

impl Trigger {
    /// A first pass (`ratio` none) triggers at `tol`, measured once early where the metric
    /// estimate reaches [`CALIBRATION_LEVEL`] times it, so a metric reading far above the
    /// unpreconditioned error loosens it. A pass after a refuted audit triggers at the tolerance
    /// times the measured `ratio`, the metric backward error over the unpreconditioned one, where
    /// the metric estimate must reach for the unpreconditioned one to meet it: never looser than
    /// the tolerance, so no early audit. A `ratio` of 0 (the restart's `α₁` underflowing) sets the
    /// level to 0, which turns the backward-error leg off for that pass.
    ///
    /// A block's pass triggers at the early level: its estimate misses what deflation dropped, and
    /// where that reads better than the truth no level tells when to stop.
    pub(super) fn new(tolerances: Tolerances, ratio: Option<f64>, width: usize) -> Self {
        let tol = tolerances.rel_tol();
        let (level, early) = match ratio {
            None if width > 1 => (CALIBRATION_LEVEL * tol, None),
            None => (tol, Some(CALIBRATION_LEVEL * tol)),
            Some(ratio) => (tol * ratio.clamp(0.0, 1.0), None),
        };
        Self {
            tolerances,
            level,
            early,
        }
    }

    /// The audit to make after an iteration whose stream reads `‖r_k‖ = residual` and the backward error
    /// `estimate`, if any; the residual leg first. Only measuring `x` can certify a stop.
    #[must_use]
    pub(super) fn ask(&mut self, residual: f64, estimate: f64) -> Option<Asked> {
        let leg = if residual <= self.tolerances.abs_tol() {
            Some(Leg::Residual)
        } else if estimate <= self.level {
            Some(Leg::BackwardError)
        } else {
            None
        };
        let early = self.early.take_if(|level| estimate <= *level).is_some();
        (leg.is_some() || early).then_some(Asked { leg, estimate })
    }

    /// Whether the audit `asked` for ends the pass; `None` for a residual that is not finite.
    ///
    /// A refuted audit measures the ratio of the metric backward error to the unpreconditioned
    /// one, and the trigger moves to the estimate at which the unpreconditioned error meets the
    /// tolerance, the pass going on. An estimate reading better than the truth at a trigger is drift,
    /// or a ratio the restart measures: it ends the pass.
    pub(super) fn ends_pass(&mut self, asked: Asked, verdict: Option<&Verdict>) -> bool {
        let ratio = match verdict {
            Some(&Verdict::Refuted { backward_error }) => Some(asked.estimate / backward_error),
            _ => None,
        };
        // A ratio that is not finite, from a NaN backward error or an overflow against a subnormal
        // one, moves nothing.
        let moves = ratio.filter(|ratio| {
            ratio.is_finite()
                && match asked.leg {
                    None => true,
                    Some(Leg::BackwardError) => *ratio >= 1.0,
                    Some(Leg::Residual) => false,
                }
        });
        match moves {
            Some(ratio) => {
                self.level = self.tolerances.rel_tol() * ratio;
                false
            }
            None => asked.leg.is_some() || matches!(verdict, Some(Verdict::Certified(_))),
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::lsmr::LsmrStopReason;

    /// Powers of two, so each level a test reads is exact.
    const TOL: f64 = 1.0 / 16384.0;
    /// Far above every level: neither leg nor the early audit.
    const FAR: f64 = 1.0;

    fn tolerances() -> Tolerances {
        Tolerances::new(1.0, TOL)
    }

    fn refuted(backward_error: f64) -> Option<Verdict> {
        Some(Verdict::Refuted { backward_error })
    }

    fn certified(stop: LsmrStopReason) -> Option<Verdict> {
        Some(Verdict::Certified(stop))
    }

    /// The audit `ask` asks for, which the case expects.
    fn audit_asked(trigger: &mut Trigger, residual: f64, estimate: f64) -> Asked {
        let asked = trigger.ask(residual, estimate);
        asked.unwrap_or_else(|| panic!("no audit at ({residual:e}, {estimate:e})"))
    }

    /// A first pass whose early audit at 16·tol found the metric 8 times the unpreconditioned
    /// error: the trigger at 8·tol.
    fn loosened() -> Trigger {
        let mut trigger = Trigger::new(tolerances(), None, 1);
        let asked = audit_asked(&mut trigger, FAR, 16.0 * TOL);
        assert!(!trigger.ends_pass(asked, refuted(2.0 * TOL).as_ref()));
        assert_eq!(trigger.level, 8.0 * TOL);
        trigger
    }

    /// The audit asked at `estimate` by `leg`, none for the early audit.
    fn audit_by(leg: Option<Leg>, estimate: f64) -> Option<Asked> {
        Some(Asked { leg, estimate })
    }

    /// The residual leg first, then the backward error's, then a first pass's early level.
    #[rstest]
    #[case::neither(FAR, 200.0 * TOL, None)]
    #[case::early(FAR, 50.0 * TOL, audit_by(None, 50.0 * TOL))]
    #[case::backward_error(FAR, TOL, audit_by(Some(Leg::BackwardError), TOL))]
    #[case::residual_first(TOL, TOL, audit_by(Some(Leg::Residual), TOL))]
    fn a_first_pass_asks_for_an_audit(
        #[case] residual: f64,
        #[case] estimate: f64,
        #[case] expected: Option<Asked>,
    ) {
        assert_eq!(
            Trigger::new(tolerances(), None, 1).ask(residual, estimate),
            expected
        );
    }

    #[test]
    fn the_early_audit_comes_once() {
        let mut trigger = Trigger::new(tolerances(), None, 1);
        audit_asked(&mut trigger, FAR, 50.0 * TOL);
        assert_eq!(trigger.ask(FAR, 20.0 * TOL), None);
    }

    /// A block's first audit ends the pass where the estimate reads better than the truth.
    #[test]
    fn a_block_trusts_no_low_estimate() {
        let mut trigger = Trigger::new(tolerances(), None, 4);
        let asked = audit_asked(&mut trigger, FAR, 50.0 * TOL);
        assert!(trigger.ends_pass(asked, refuted(64.0 * TOL).as_ref()));
    }

    /// A restarted pass's trigger is `tol` times the ratio, never looser, and makes no early audit.
    #[rstest]
    #[case::tighter(0.125, TOL / 8.0)]
    #[case::never_looser(8.0, TOL)]
    fn a_restarted_pass_triggers_at_tol_times_the_ratio(#[case] ratio: f64, #[case] level: f64) {
        let mut trigger = Trigger::new(tolerances(), Some(ratio), 1);
        assert_eq!(trigger.level, level);
        assert_eq!(trigger.ask(FAR, 50.0 * level), None);
        audit_asked(&mut trigger, FAR, level);
    }

    /// An audit asked at `(residual, estimate)`, on a first pass or on one `loosened` to 8·tol:
    /// where the trigger moves, and whether the pass ends. The ratio is the estimate over the
    /// refuted backward error.
    #[rstest]
    #[case::early_loosens(false, FAR, 16.0 * TOL, refuted(2.0 * TOL), Some(8.0 * TOL), false)]
    #[case::early_tightens(false, FAR, 16.0 * TOL, refuted(128.0 * TOL), Some(TOL / 8.0), false)]
    #[case::early_certifies(false, FAR, 16.0 * TOL, certified(LsmrStopReason::NormalEquationTolerance { backward_error: TOL }), None, true)]
    #[case::early_unmeasured(false, FAR, 16.0 * TOL, None, None, false)]
    #[case::early_no_ratio(false, FAR, 16.0 * TOL, refuted(f64::NAN), None, false)]
    #[case::metric_high(true, FAR, 4.0 * TOL, refuted(2.0 * TOL), Some(2.0 * TOL), false)]
    #[case::metric_low(true, FAR, 4.0 * TOL, refuted(64.0 * TOL), None, true)]
    #[case::residual_drifted(true, TOL, 4.0 * TOL, refuted(2.0 * TOL), None, true)]
    #[case::trigger_certifies(true, TOL, 4.0 * TOL, certified(LsmrStopReason::ResidualTolerance), None, true)]
    fn an_audit_moves_the_trigger_or_ends_the_pass(
        #[case] loosen: bool,
        #[case] residual: f64,
        #[case] estimate: f64,
        #[case] verdict: Option<Verdict>,
        #[case] moved_to: Option<f64>,
        #[case] ends: bool,
    ) {
        let mut trigger = if loosen {
            loosened()
        } else {
            Trigger::new(tolerances(), None, 1)
        };
        let before = trigger.level;
        let asked = audit_asked(&mut trigger, residual, estimate);
        assert_eq!(trigger.ends_pass(asked, verdict.as_ref()), ends);
        assert_eq!(trigger.level, moved_to.unwrap_or(before));
    }
}
