//! The solver's preconditioner ladder: the rungs of its configuration, each built at most once,
//! the first at construction and each later one on a stall of the rung below.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use once_cell::sync::OnceCell;
use schwarz_precond::{
    mlsmr, EscalationHandler, EscalationPolicy, IdentityOp, LsmrResult, MlsmrOptions, Operator,
    Progress, SolveError,
};

use crate::config::{LsmrOptions, PreconditionerConfig, RungConfig, Staleness};
use crate::precond::{Preconditioner, Rung};
use crate::system::{CoarseDecline, CoarseSpace, Gramian, ReducedDesign, SystemMatrix};
use crate::{BuildError, BuildWarning};

/// A rung's settled build: its map, or `None` where it has nothing to act on.
type Built = Result<RungBuild, BuildError>;

struct RungBuild {
    map: Option<Preconditioner>,
    warnings: Vec<BuildWarning>,
}

/// The rungs of one configuration on one system, climbed upward only.
pub(crate) struct Ladder {
    config: PreconditionerConfig,
    /// One cell per rung; a rung the system does not offer settles without a map at construction,
    /// a design's own build failure settles too, a failed isolation pool retries.
    built: Vec<OnceCell<Built>>,
}

/// What a rung's build reads of the system, handed to it by the ladder: `S` through its
/// [`Gramian`], and `A_r`'s rows through the coarse space.
#[derive(Clone, Copy)]
pub(crate) struct RungInput<'p> {
    design: &'p ReducedDesign<'p>,
}

impl<'p> RungInput<'p> {
    pub(crate) fn new(design: &'p ReducedDesign<'p>) -> Self {
        Self { design }
    }

    /// `S` as the one-level rungs read it.
    pub(crate) fn gramian(self) -> Gramian<'p> {
        Gramian::new(self.design)
    }
    /// The rigid coarse space the `Coarse` rung glues from `A_r`'s rows, or why there is none.
    pub(crate) fn coarse_space(self) -> Result<CoarseSpace, CoarseDecline> {
        CoarseSpace::rigid(self.design)
    }

    /// Whether a kept term can anchor the coarse space's gauges, read from the layout alone.
    pub(crate) fn has_anchor_term(self) -> bool {
        CoarseSpace::anchored(self.design)
    }
}

/// The rung a solve runs on, and the stall that hands it to the next.
#[derive(Clone, Copy)]
pub(crate) struct Current<'l> {
    ladder: &'l Ladder,
    top: Option<(usize, &'l Preconditioner)>,
    stall: Option<&'l Staleness>,
    /// Whether the stall builds the rung above inside the run, read with `stall` from one look at
    /// the ladder: a run that starts before a sibling's decline still goes on with its pass.
    in_run: bool,
}

impl<'l> Current<'l> {
    /// LSMR on `a` from `start` within what `spent` leaves of `lsmr.maxiter`, on this rung's map
    /// (`I` without one), handing off on its stall; with the time spent building the rung above
    /// inside the run.
    ///
    /// Only the coarse rung, whose offer cannot settle whether its space builds, is built
    /// inside the run, so that a decline keeps LSMR's Krylov space; any other rung is built after
    /// the run has returned and freed its state.
    pub(crate) fn run(
        &self,
        input: RungInput<'_>,
        a: &SystemMatrix<'_>,
        b: &[f64],
        lsmr: &LsmrOptions,
        spent: usize,
        start: Option<&[f64]>,
    ) -> Result<(LsmrResult, Duration), SolveError> {
        let identity = IdentityOp { n: a.ncols() };
        let m: &dyn Operator = match self.top {
            Some((_, map)) => map,
            None => &identity,
        };
        let handoff = self.stall.filter(|_| self.in_run).map(|stall| Handoff {
            stall,
            current: *self,
            input,
            built: AtomicU64::new(0),
        });
        let escalation = match &handoff {
            Some(handoff) => Some(handoff as &dyn EscalationPolicy),
            None => self.stall.map(|stall| stall as &dyn EscalationPolicy),
        };
        let options = MlsmrOptions {
            escalation,
            local_size: lsmr.local_size,
        };
        let result = mlsmr(a, b, m, lsmr.tol, lsmr.maxiter - spent, start, options)?;
        let built = handoff.map_or(0, |h| h.built.into_inner());
        Ok((result, Duration::from_nanos(built)))
    }
}

/// Schwarz's stall, handing the solve on only once the coarse rung above has a map, built
/// then: a space that declines leaves LSMR on Schwarz with its Krylov space.
struct Handoff<'l, 'p> {
    stall: &'l Staleness,
    current: Current<'l>,
    input: RungInput<'p>,
    /// Nanoseconds this run spent building the rung above.
    built: AtomicU64,
}

impl EscalationPolicy for Handoff<'_, '_> {
    fn handler(&self) -> Box<dyn EscalationHandler + '_> {
        Box::new(HandoffRun {
            policy: self,
            stall: self.stall.handler(),
            armed: true,
        })
    }
}

struct HandoffRun<'h, 'l, 'p> {
    policy: &'h Handoff<'l, 'p>,
    stall: Box<dyn EscalationHandler + 'h>,
    /// Cleared once the rung above settles without a map.
    armed: bool,
}

impl EscalationHandler for HandoffRun<'_, '_, '_> {
    fn should_escalate(&mut self, progress: Progress) -> bool {
        if !(self.stall.should_escalate(progress) && self.armed) {
            return false;
        }
        let Handoff {
            current,
            input,
            built,
            ..
        } = self.policy;
        match current.ladder.above(*input, current) {
            Ok((above, spent)) => {
                built.fetch_add(spent.as_nanos() as u64, Ordering::Relaxed);
                self.armed = above.top.map(|(at, _)| at) != current.top.map(|(at, _)| at);
                self.armed
            }
            // The solve's own climb reports the settled failure.
            Err(_) => true,
        }
    }
}

impl Ladder {
    /// Build the first rung now; the rest wait for a stall.
    pub(crate) fn new(
        input: RungInput<'_>,
        config: PreconditionerConfig,
    ) -> Result<Self, BuildError> {
        // Fail before the first build, so a deferred rung never meets an invalid config.
        config.validate()?;
        let ladder = Self::unbuilt(config);
        if let Some((rung, _)) = ladder
            .config
            .rungs()
            .next()
            .filter(|(r, _)| r.offers(input))
        {
            let first = ladder.build(input, 0, rung)?;
            let _ = ladder.built[0].set(Ok(first));
        }
        ladder.decline_unoffered(input);
        Ok(ladder)
    }

    /// Resume the ladder of a map built elsewhere at the rung it was built on.
    pub(crate) fn resume(input: RungInput<'_>, map: Preconditioner) -> Result<Self, BuildError> {
        let n = input.gramian().n();
        if map.nrows() != n || map.ncols() != n {
            return Err(BuildError::PreconditionerDimensionMismatch {
                expected: n,
                actual_rows: map.nrows(),
                actual_cols: map.ncols(),
            });
        }
        // A deserialized map skipped its config's construction-time check.
        map.config.validate()?;
        let ladder = Self::unbuilt(map.config.clone());
        let at = map.rung;
        let _ = ladder.built[at].set(Ok(RungBuild {
            map: Some(map),
            warnings: Vec::new(),
        }));
        ladder.decline_unoffered(input);
        Ok(ladder)
    }

    fn unbuilt(config: PreconditionerConfig) -> Self {
        let built = config.rungs().map(|_| OnceCell::new()).collect();
        Self { config, built }
    }

    /// Settle each rung the system does not offer, without a map; run after the base rung, so each
    /// carries the warnings below it.
    fn decline_unoffered(&self, input: RungInput<'_>) {
        for (cell, (rung, _)) in self.built.iter().zip(self.config.rungs()) {
            if !rung.offers(input) {
                let _ = cell.set(Ok(RungBuild {
                    map: None,
                    warnings: self.warnings().to_vec(),
                }));
            }
        }
    }

    fn build(&self, input: RungInput<'_>, at: usize, rung: RungConfig<'_>) -> Built {
        let started = Instant::now();
        let below = self.built[..at]
            .iter()
            .rev()
            .find_map(|cell| match cell.get() {
                Some(Ok(RungBuild { map: Some(map), .. })) => Some(&map.map),
                _ => None,
            });
        let (map, own) = rung.build(input, below)?;
        // Each build carries the warnings below it, so `warnings()` only ever grows.
        let mut warnings = self.warnings().to_vec();
        warnings.extend(own);
        Ok(RungBuild {
            map: map.map(|map| Preconditioner {
                config: self.config.clone(),
                rung: at,
                map,
                build_duration: started.elapsed(),
            }),
            warnings,
        })
    }

    /// The highest rung with a map.
    fn top(&self) -> Option<(usize, &Preconditioner)> {
        self.built
            .iter()
            .enumerate()
            .rev()
            .find_map(|(at, cell)| match cell.get() {
                Some(Ok(RungBuild { map: Some(map), .. })) => Some((at, map)),
                _ => None,
            })
    }

    /// The first rung above `at` that has not settled without a map.
    fn next(&self, at: Option<usize>) -> Option<(usize, RungConfig<'_>)> {
        self.config
            .rungs()
            .map(|(rung, _)| rung)
            .enumerate()
            .skip(at.map_or(0, |at| at + 1))
            .find(|(at, _)| !matches!(self.built[*at].get(), Some(Ok(RungBuild { map: None, .. }))))
    }

    /// The top map, where a solve starts.
    pub(crate) fn current(&self) -> Result<Current<'_>, BuildError> {
        self.on(self.top())
    }

    /// `top`'s map, with the stall that leaves it armed only while a rung above can still be built.
    fn on<'l>(
        &'l self,
        top: Option<(usize, &'l Preconditioner)>,
    ) -> Result<Current<'l>, BuildError> {
        let at = top.map(|(at, _)| at);
        let (stall, in_run) = match (at, self.next(at)) {
            (Some(at), Some((next, rung))) => {
                // A settled build failure is final: every later solve reports it.
                if let Some(Err(e)) = self.built[next].get() {
                    return Err(e.clone());
                }
                let stall = self.config.rungs().nth(at).and_then(|(_, stall)| stall);
                (stall, rung.settles_in_solve())
            }
            _ => (None, false),
        };
        Ok(Current {
            ladder: self,
            top,
            stall,
            in_run,
        })
    }

    /// The rung above the one `stalled` ran on, built once by whichever solve stalls first, and
    /// this call's build time. A solve climbs one rung at a time, whatever its siblings built.
    pub(crate) fn above<'l>(
        &'l self,
        input: RungInput<'_>,
        stalled: &Current<'l>,
    ) -> Result<(Current<'l>, Duration), BuildError> {
        let Some((next, rung)) = self.next(stalled.top.map(|(at, _)| at)) else {
            return Ok((self.on(stalled.top)?, Duration::ZERO));
        };
        let mut spent = Duration::ZERO;
        let built = self.built[next].get_or_try_init(|| {
            let started = Instant::now();
            // A worker stealing a solve that waits on this build is the #371 deadlock.
            let built = inflight::parallel::isolated(|| self.build(input, next, rung))
                .map_err(|e| BuildError::ThreadPool(e.to_string()))?;
            spent = started.elapsed();
            Ok::<_, BuildError>(built)
        })?;
        let top = match built {
            Ok(RungBuild { map: Some(map), .. }) => Some((next, map)),
            Ok(RungBuild { map: None, .. }) => stalled.top,
            Err(e) => return Err(e.clone()),
        };
        Ok((self.on(top)?, spent))
    }

    /// The map a solve starts on: the highest rung built so far.
    pub(crate) fn preconditioner(&self) -> Option<&Preconditioner> {
        self.top().map(|(_, map)| map)
    }

    /// What that map is.
    pub(crate) fn rung(&self) -> Option<Rung> {
        self.preconditioner().map(|p| p.map.rung())
    }

    /// Whether this solver has built a rung above the one it started on.
    pub(crate) fn has_escalated(&self) -> bool {
        let start = self.built.iter().position(|cell| cell.get().is_some());
        self.top().map(|(at, _)| at) > start
    }

    /// Every settled rung's warnings, in rung order. Each settled rung carries every warning
    /// settled before it, an unoffered one those of construction, so the longest list holds them
    /// all.
    pub(crate) fn warnings(&self) -> &[BuildWarning] {
        self.built
            .iter()
            .filter_map(|cell| cell.get()?.as_ref().ok())
            .max_by_key(|build| build.warnings.len())
            .map_or(&[], |build| &build.warnings)
    }
}

#[cfg(test)]
mod tests {
    use schwarz_precond::{LsmrStopReason, Staleness};

    use super::*;
    use crate::config::Schwarz;
    use crate::precond::Rung;
    use crate::system::panel;
    use crate::{Design, Effect};

    /// `Adaptive` whose stall fires on every slowing step, so each rung hands off on its second.
    fn eager() -> PreconditionerConfig {
        PreconditionerConfig::Adaptive {
            stall: Staleness::try_new(1, 0.0).unwrap(),
            schwarz: Schwarz::default(),
        }
    }

    /// A solve up `ladder` as the solver runs it: each run's rung and how it stopped.
    fn runs(ladder: &Ladder, design: &ReducedDesign<'_>) -> Vec<(Option<Rung>, LsmrStopReason)> {
        let (input, a) = (RungInput::new(design), SystemMatrix::new(design));
        let b: Vec<f64> = (0..a.nrows()).map(|i| (i as f64).sin()).collect();
        let lsmr = LsmrOptions {
            tol: 1e-10,
            maxiter: 2000,
            local_size: None,
        };
        let (mut current, mut x, mut spent, mut runs) =
            (ladder.current().unwrap(), None, 0, vec![]);
        loop {
            let (result, _) = current
                .run(input, &a, &b, &lsmr, spent, x.as_deref())
                .unwrap();
            runs.push((current.top.map(|(_, p)| p.map.rung()), result.stop_reason));
            if result.stop_reason != LsmrStopReason::Escalated {
                return runs;
            }
            spent += result.iterations;
            current = ladder.above(input, &current).unwrap().0;
            x = Some(result.x);
        }
    }

    /// `Adaptive` climbs Diagonal → Schwarz → Schwarz's coarse correction, one stall each.
    #[test]
    fn adaptive_climbs_to_the_coarse_correction() {
        let panel = panel(12, 2, 6, 7);
        let design = panel.design(1, true, false);
        let ladder = Ladder::new(RungInput::new(&design), eager()).unwrap();
        let rungs: Vec<_> = runs(&ladder, &design).into_iter().map(|(r, _)| r).collect();
        let climbed = [Rung::Diagonal, Rung::Schwarz, Rung::Coarse].map(Some);
        assert_eq!(rungs, climbed);
        assert!(ladder.warnings().is_empty());
    }

    /// Where the coarse space declines (intercepts alone glue nothing live), Schwarz's stall
    /// builds nothing and LSMR runs on, without a stop or a warning.
    #[test]
    fn a_declined_correction_leaves_lsmr_running_on_schwarz() {
        let panel = panel(12, 2, 6, 7);
        let design = panel.design(0, true, false);
        assert!(CoarseSpace::rigid(&design).is_err());
        let ladder = Ladder::new(RungInput::new(&design), eager()).unwrap();
        let runs = runs(&ladder, &design);
        assert_eq!(runs.len(), 2, "{runs:?}");
        assert_eq!(runs[1].0, Some(Rung::Schwarz));
        assert_ne!(runs[1].1, LsmrStopReason::Escalated);
        assert!(matches!(
            ladder.built[2].get(),
            Some(Ok(RungBuild { map: None, .. }))
        ));
        assert!(ladder.warnings().is_empty());
    }

    /// A response already on Schwarz when a sibling's coarse build declines goes on with its pass:
    /// its stall was armed to build inside the run, and the settled decline answers it with no
    /// stop, as a run started after the decline runs unarmed.
    #[test]
    fn a_run_begun_before_a_siblings_decline_goes_on() {
        let panel = panel(12, 2, 6, 7);
        let design = panel.design(0, true, false);
        let (input, a) = (RungInput::new(&design), SystemMatrix::new(&design));
        let b: Vec<f64> = (0..a.nrows()).map(|i| (i as f64).sin()).collect();
        let lsmr = LsmrOptions {
            tol: 1e-10,
            maxiter: 2000,
            local_size: None,
        };
        let ladder = Ladder::new(input, eager()).unwrap();
        let schwarz = ladder.above(input, &ladder.current().unwrap()).unwrap().0;
        // The sibling's stall settles the coarse rung without a map.
        let _ = ladder.above(input, &schwarz).unwrap();
        assert!(matches!(
            ladder.built[2].get(),
            Some(Ok(RungBuild { map: None, .. }))
        ));
        let (result, _) = schwarz.run(input, &a, &b, &lsmr, 0, None).unwrap();
        assert_ne!(result.stop_reason, LsmrStopReason::Escalated);
        assert!(ladder.current().unwrap().stall.is_none());
    }

    /// Without an anchor term the correction is not offered: it settles at construction, and
    /// Schwarz runs with its stall unarmed.
    #[test]
    fn without_an_anchor_term_schwarz_runs_unarmed() {
        // The worker term, eliminated, has a slope no firm column matches.
        let worker: Vec<u32> = (0..60).map(|i| i / 3).collect();
        let firm: Vec<u32> = (0..60).map(|i| i % 3 + 3 * (i / 18)).collect();
        let z: Vec<f64> = (0..60).map(|i| f64::from(i * 7 % 11)).collect();
        let effects = vec![
            Effect::new(&worker, true, [&z[..]]).unwrap(),
            Effect::new(&firm, true, []).unwrap(),
        ];
        let design = Design::new(effects).unwrap().reduce(None).unwrap();
        let input = RungInput::new(&design);
        let ladder = Ladder::new(input, eager()).unwrap();
        assert!(ladder.built[2].get().is_some());
        let diagonal = ladder.current().unwrap();
        let schwarz = ladder.above(input, &diagonal).unwrap().0;
        assert!(schwarz.top.is_some() && schwarz.stall.is_none());
    }
}
