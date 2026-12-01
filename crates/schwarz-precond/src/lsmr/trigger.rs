//! One pass's trigger: when the stream's estimate asks for an audit, and how what an audit
//! measures moves it. It reads the run's [`Tolerances`], which audits certify against, and
//! never moves them.

use super::recurrence::{Audit, Tolerances};

/// How far above its trigger a first pass's metric estimate is measured once. On #606's 19 panels
/// under the ladder and fixed Schwarz (tol 1e-8): without it, 73,264 iterations in all, as with no
/// calibration (a trigger's audit comes after the over-solve); at 10, 100, 1000: 47,200, 21,776,
/// 31,071, 1000 losing mobility 0.001 under the ladder (4,364 → 15,105).
const CALIBRATION_LEVEL: f64 = 100.0;

/// Audits a pass makes mid-pass, the early one included: each moves the trigger, or certifies or
/// refutes a stop and ends the pass. Past them, a trigger ends the pass in an exit audit, at the
/// uncalibrated level the last one hands back. On #606's 19
/// panels under the ladder and fixed Schwarz (tol 1e-8): 1, 2, 3, 5 take 33,679, 22,073, 21,776,
/// 21,691 iterations in all, every stop certified.
const MAX_CALIBRATIONS: usize = 3;

/// The leg of a trigger: a measurement refuting the residual leg finds the stream's residual
/// drifted, which no trigger level corrects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Leg {
    Residual,
    BackwardError,
}

/// What a pass does after an iteration.
#[derive(Debug, PartialEq)]
pub(super) enum Next {
    Continue,
    /// Measure the pass's `x` now and hand the audit to [`Trigger::ends_pass`].
    Audit(Asked),
    /// A trigger with no calibration audit left: the exit audit measures `x` after the pass.
    EndPass,
}

/// A calibration audit the trigger asked for: the leg that met its level, if any (none for the
/// early audit), and the estimate it read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Asked {
    leg: Option<Leg>,
    estimate: f64,
}

/// One pass's trigger: the level the stream's backward-error estimate must meet, the early level of
/// a first pass, and the calibration audits the pass has made.
pub(super) struct Trigger<'t> {
    tolerances: &'t Tolerances,
    level: f64,
    early: Option<f64>,
    calibrations: usize,
}

impl<'t> Trigger<'t> {
    /// A first pass: the trigger at `tol`, measured once early where the metric estimate reaches
    /// [`CALIBRATION_LEVEL`] times it, so a metric that reads far above the plain error loosens it.
    pub(super) fn first(tolerances: &'t Tolerances) -> Self {
        let level = tolerances.rel_tol();
        Self {
            tolerances,
            level,
            early: Some(CALIBRATION_LEVEL * level),
            calibrations: 0,
        }
    }

    /// The pass after a refuted audit: the tolerance over the measured ratio of the plain backward
    /// error to the metric one, which the metric estimate must undercut for the plain one to meet
    /// it. Never looser than the tolerance, so no early audit.
    pub(super) fn restarted(tolerances: &'t Tolerances, gap: f64) -> Self {
        Self {
            tolerances,
            level: tolerances.rel_tol() / gap.clamp(1.0, f64::MAX),
            early: None,
            calibrations: 0,
        }
    }

    /// The pass's next move after an iteration whose stream reads `‖r_k‖ = residual` and the
    /// backward error `estimate`; the residual leg first. Only measuring `x` can certify a stop.
    pub(super) fn ask(&mut self, residual: f64, estimate: f64) -> Next {
        let leg = if residual <= self.tolerances.abs_tol() {
            Some(Leg::Residual)
        } else if estimate <= self.level {
            Some(Leg::BackwardError)
        } else {
            None
        };
        let early = self.early.is_some_and(|level| estimate <= level);
        if (leg.is_some() || early) && self.calibrations < MAX_CALIBRATIONS {
            self.early = None;
            self.calibrations += 1;
            Next::Audit(Asked { leg, estimate })
        } else if leg.is_some() {
            Next::EndPass
        } else {
            Next::Continue
        }
    }

    /// Whether the audit `asked` for ends the pass; `None` for a residual that is not finite.
    ///
    /// A refuted audit measures the ratio of the metric backward error to the plain one, and the
    /// trigger moves to the estimate at which the plain error meets the tolerance, the pass going
    /// on; the pass's last calibration sets it back to the tolerance. An estimate reading better
    /// than the truth at a trigger is drift, or a gap the restart measures: it ends the pass.
    pub(super) fn ends_pass(&mut self, asked: Asked, audit: Option<&Audit>) -> bool {
        let ratio = match audit {
            Some(&Audit::Refuted { backward_error }) => Some(asked.estimate / backward_error),
            _ => None,
        };
        // A ratio that is no number moves nothing.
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
                let last = self.calibrations == MAX_CALIBRATIONS;
                self.level = self.tolerances.rel_tol() * if last { 1.0 } else { ratio };
                false
            }
            None => asked.leg.is_some() || matches!(audit, Some(Audit::Certified(_))),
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
    /// The estimate an audit's ratio is read from: 16 times the tolerance.
    const AT: f64 = 16.0 * TOL;

    fn tolerances() -> Tolerances {
        Tolerances::new(1.0, TOL)
    }

    fn refuted(backward_error: f64) -> Option<Audit> {
        Some(Audit::Refuted { backward_error })
    }

    fn certified(stop: LsmrStopReason) -> Option<Audit> {
        Some(Audit::Certified(stop))
    }

    fn asked(leg: Option<Leg>, estimate: f64) -> Next {
        Next::Audit(Asked { leg, estimate })
    }

    /// The residual leg first, then the backward error's, then a first pass's early level.
    #[rstest]
    #[case::neither(FAR, 200.0 * TOL, Next::Continue)]
    #[case::early(FAR, 50.0 * TOL, asked(None, 50.0 * TOL))]
    #[case::backward_error(FAR, TOL, asked(Some(Leg::BackwardError), TOL))]
    #[case::residual_first(TOL, TOL, asked(Some(Leg::Residual), TOL))]
    fn a_first_pass_asks_for_an_audit(
        #[case] residual: f64,
        #[case] estimate: f64,
        #[case] expected: Next,
    ) {
        let tolerances = tolerances();
        assert_eq!(
            Trigger::first(&tolerances).ask(residual, estimate),
            expected
        );
    }

    /// The early audit comes once; past the cap, a trigger ends the pass and nothing else asks.
    #[test]
    fn the_cap_leaves_the_exit_audit() {
        let tolerances = tolerances();
        let mut trigger = Trigger::first(&tolerances);
        assert!(matches!(trigger.ask(FAR, 50.0 * TOL), Next::Audit(_)));
        assert_eq!(trigger.ask(FAR, 20.0 * TOL), Next::Continue);
        for _ in 1..MAX_CALIBRATIONS {
            assert!(matches!(trigger.ask(FAR, TOL), Next::Audit(_)));
        }
        assert_eq!(trigger.ask(FAR, TOL), Next::EndPass);
        assert_eq!(trigger.ask(FAR, 2.0 * TOL), Next::Continue);
    }

    /// A restarted pass's trigger is `tol` over the gap, never looser, and makes no early audit.
    #[rstest]
    #[case::tighter(8.0, TOL / 8.0)]
    #[case::never_looser(0.125, TOL)]
    fn a_restarted_pass_triggers_at_tol_over_the_gap(#[case] gap: f64, #[case] level: f64) {
        let tolerances = tolerances();
        let mut trigger = Trigger::restarted(&tolerances, gap);
        assert_eq!(trigger.level, level);
        assert_eq!(trigger.ask(FAR, 50.0 * level), Next::Continue);
        assert!(matches!(trigger.ask(FAR, level), Next::Audit(_)));
    }

    /// A pass's first calibration audit, asked at `AT` by `leg`: where the trigger moves, and
    /// whether the pass ends. The ratio is `AT` over the refuted backward error.
    #[rstest]
    #[case::early_loosens(None, refuted(2.0 * TOL), Some(8.0 * TOL), false)]
    #[case::early_tightens(None, refuted(128.0 * TOL), Some(TOL / 8.0), false)]
    #[case::early_certifies(None, certified(LsmrStopReason::NormalEquationTolerance), None, true)]
    #[case::early_unmeasured(None, None, None, false)]
    #[case::early_no_ratio(None, refuted(f64::NAN), None, false)]
    #[case::metric_high(Some(Leg::BackwardError), refuted(2.0 * TOL), Some(8.0 * TOL), false)]
    #[case::metric_low(Some(Leg::BackwardError), refuted(128.0 * TOL), None, true)]
    #[case::residual_drifted(Some(Leg::Residual), refuted(2.0 * TOL), None, true)]
    #[case::trigger_unmeasured(Some(Leg::BackwardError), None, None, true)]
    #[case::trigger_certifies(
        Some(Leg::Residual),
        certified(LsmrStopReason::ResidualTolerance),
        None,
        true
    )]
    fn an_audit_moves_the_trigger_or_ends_the_pass(
        #[case] leg: Option<Leg>,
        #[case] audit: Option<Audit>,
        #[case] moved_to: Option<f64>,
        #[case] ends: bool,
    ) {
        let tolerances = tolerances();
        let mut trigger = Trigger::first(&tolerances);
        trigger.calibrations = 1;
        let asked = Asked { leg, estimate: AT };
        assert_eq!(trigger.ends_pass(asked, audit.as_ref()), ends);
        assert_eq!(trigger.level, moved_to.unwrap_or(TOL));
    }

    /// The pass's last calibration audit sets a trigger it would move back to `tol`.
    #[test]
    fn the_last_calibration_resets_the_trigger() {
        let tolerances = tolerances();
        let mut trigger = Trigger::first(&tolerances);
        trigger.level = 8.0 * TOL;
        trigger.calibrations = MAX_CALIBRATIONS;
        let asked = Asked {
            leg: Some(Leg::BackwardError),
            estimate: AT,
        };
        assert!(!trigger.ends_pass(asked, refuted(2.0 * TOL).as_ref()));
        assert_eq!(trigger.level, TOL);
    }
}
