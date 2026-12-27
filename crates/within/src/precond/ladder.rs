//! The solver's preconditioner ladder: the rungs of its configuration, each built at most once,
//! the first at construction and each later one on a stall of the rung below.

use std::time::{Duration, Instant};

use inflight::{Control, Interrupting, Scope};
use once_cell::sync::OnceCell;
use schwarz_precond::{
    block_mlsmr_with, mlsmr_with, IdentityOp, Lsmr, LsmrResult, LsmrStopReason, MlsmrOptions,
    Operator, RightHandSide, SolveError,
};

use crate::config::{LsmrOptions, PreconditionerConfig, Rung, Staleness};
use crate::precond::Preconditioner;
use crate::system::{ReducedDesign, SystemMatrix};
use crate::{BuildError, BuildWarning, Step};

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

/// The rung a solve runs on, and the stall that hands it to the next.
pub(crate) struct Current<'l> {
    top: Option<(usize, &'l Preconditioner)>,
    stall: Option<&'l Staleness>,
}

/// A column's result and, where it stalled, its `b` back for the rung above.
type Ran = (LsmrResult, Option<Vec<f64>>);

/// `rhs`, its `b` left with the caller.
fn borrowed<'r>(rhs: &'r RightHandSide<'_>) -> RightHandSide<'r> {
    RightHandSide {
        b: std::borrow::Cow::Borrowed(&rhs.b),
        ..*rhs
    }
}

impl Current<'_> {
    /// LSMR on `a` with this rung's map (`I` without one).
    pub(crate) fn run(
        &self,
        a: &SystemMatrix<'_>,
        columns: Vec<RightHandSide<'_>>,
        lsmr: &LsmrOptions,
        control: Control<'_, Lsmr>,
    ) -> Result<Vec<Ran>, SolveError> {
        let identity = IdentityOp { n: a.ncols() };
        let m: &dyn Operator = match self.top {
            Some((_, map)) => map,
            None => &identity,
        };
        let Some(stall) = self.stall else {
            let results = block_mlsmr_with(a, columns, m, lsmr.tol, lsmr.local_size, control)?;
            return Ok(results.into_iter().map(|result| (result, None)).collect());
        };
        let options = MlsmrOptions {
            escalation: Some(stall),
            local_size: lsmr.local_size,
        };
        let alone = |rhs: RightHandSide<'_>| {
            let result = mlsmr_with(a, borrowed(&rhs), m, lsmr.tol, options, control)?;
            let stalled = result.stop_reason == LsmrStopReason::Escalated;
            Ok((result, stalled.then(|| rhs.b.into_owned())))
        };
        columns.into_iter().map(alone).collect()
    }

    /// How many of `columns` to [run](Self::run) at once: a stall is a column's own, so a rung that
    /// can hand off takes each alone, and the last one all together.
    pub(crate) fn together(&self, columns: usize) -> usize {
        self.stall.map_or(columns, |_| 1)
    }
}

/// Every rung's config checked, so a deferred rung never meets an invalid one.
fn validate(config: &PreconditionerConfig) -> Result<(), BuildError> {
    config.rungs().try_for_each(|(rung, _)| rung.validate())
}

impl Ladder {
    /// Build the first rung now; the rest wait for a stall.
    pub(crate) fn new(
        design: &ReducedDesign<'_>,
        config: PreconditionerConfig,
        scope: &Scope<'_, Step>,
    ) -> Result<Self, BuildError> {
        // Fail before the first build, so a deferred rung never meets an invalid config.
        validate(&config)?;
        let ladder = Self::unbuilt(config);
        if let Some((rung, _)) = ladder
            .config
            .rungs()
            .next()
            .filter(|(r, _)| r.offers(design))
        {
            let first = ladder.build(design, 0, rung, scope)?;
            let _ = ladder.built[0].set(Ok(first));
        }
        ladder.decline_unoffered(design);
        Ok(ladder)
    }

    /// Resume the ladder of a map built elsewhere at the rung it was built on.
    pub(crate) fn resume(
        design: &ReducedDesign<'_>,
        map: Preconditioner,
    ) -> Result<Self, BuildError> {
        let n = design.unknowns().len();
        if map.nrows() != n || map.ncols() != n {
            return Err(BuildError::PreconditionerDimensionMismatch {
                expected: n,
                actual_rows: map.nrows(),
                actual_cols: map.ncols(),
            });
        }
        // A deserialized map skipped its config's construction-time check.
        validate(&map.config)?;
        let ladder = Self::unbuilt(map.config.clone());
        let at = map.rung;
        let _ = ladder.built[at].set(Ok(RungBuild {
            map: Some(map),
            warnings: Vec::new(),
        }));
        ladder.decline_unoffered(design);
        Ok(ladder)
    }

    fn unbuilt(config: PreconditionerConfig) -> Self {
        let built = config.rungs().map(|_| OnceCell::new()).collect();
        Self { config, built }
    }

    /// Settle each rung the system does not offer, without a map; run after the base rung, so each
    /// carries the warnings below it.
    fn decline_unoffered(&self, design: &ReducedDesign<'_>) {
        for (cell, (rung, _)) in self.built.iter().zip(self.config.rungs()) {
            if !rung.offers(design) {
                let _ = cell.set(Ok(RungBuild {
                    map: None,
                    warnings: self.warnings().to_vec(),
                }));
            }
        }
    }

    fn build(
        &self,
        design: &ReducedDesign<'_>,
        at: usize,
        rung: Rung<'_>,
        scope: &Scope<'_, Step>,
    ) -> Built {
        let started = Instant::now();
        let (map, own) = rung.build(design, scope)?;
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
    fn next(&self, at: Option<usize>) -> Option<(usize, Rung<'_>)> {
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
        let stall = match (at, self.next(at)) {
            (Some(at), Some((next, _))) => {
                // A settled build failure is final: every later solve reports it.
                if let Some(Err(e)) = self.built[next].get() {
                    return Err(e.clone());
                }
                self.config.rungs().nth(at).and_then(|(_, stall)| stall)
            }
            _ => None,
        };
        Ok(Current { top, stall })
    }

    /// The rung above the one `stalled` ran on, built once by whichever solve stalls first, in a
    /// [`Step::Escalation`] of that solve's `scope`, and this call's build time. A solve climbs
    /// one rung at a time, whatever its siblings built; one that finds the rung built, or waits
    /// for a sibling's build, opens no scope.
    pub(crate) fn above<'l>(
        &'l self,
        design: &ReducedDesign<'_>,
        stalled: &Current<'l>,
        iteration: usize,
        scope: &Scope<'_, Step>,
    ) -> Result<(Current<'l>, Duration), BuildError> {
        let Some((next, rung)) = self.next(stalled.top.map(|(at, _)| at)) else {
            return Ok((self.on(stalled.top)?, Duration::ZERO));
        };
        let mut spent = Duration::ZERO;
        let built = self.built[next].get_or_try_init(|| {
            let started = Instant::now();
            let mut pool = None;
            let built = scope.within(Step::Escalation { iteration }, |escalation| {
                // A worker stealing a solve that waits on this build is the #371 deadlock.
                inflight::parallel::isolated(|| self.build(design, next, rung, escalation))
                    .unwrap_or_else(|e| {
                        let e = BuildError::ThreadPool(e.to_string());
                        pool = Some(e.clone());
                        Err(e)
                    })
            });
            if let Some(e) = pool {
                return Err(e);
            }
            // An interrupted build settles nothing: a later solve builds it again.
            if let Err(e) = &built {
                if e.interruption().is_some() {
                    return Err(e.clone());
                }
            }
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

    /// Whether this solver has built a rung above the one it started on.
    pub(crate) fn has_escalated(&self) -> bool {
        let start = self.built.iter().position(|cell| cell.get().is_some());
        self.top().map(|(at, _)| at) > start
    }

    /// The rungs and the rule that climbs each, as a log words them.
    pub(crate) fn describe(&self) -> String {
        let rungs: Vec<String> = (self.config.rungs())
            .map(|(rung, stall)| match stall {
                Some(stall) => format!("{} (climbs on {stall})", rung.kind()),
                None => rung.kind().to_string(),
            })
            .collect();
        match rungs.is_empty() {
            true => "none".to_string(),
            false => rungs.join(" → "),
        }
    }

    /// Every settled rung's warnings, in rung order.
    pub(crate) fn warnings(&self) -> &[BuildWarning] {
        self.built
            .iter()
            .rev()
            .find_map(|cell| cell.get()?.as_ref().ok())
            .map_or(&[], |build| &build.warnings)
    }
}
