//! The solver's preconditioner ladder: the rungs of its configuration, each built at most once,
//! the first at construction and each later one on a stall of the rung below.

use std::process;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;
use std::time::Duration;

use inflight::Scope;
use once_cell::race::OnceBox;
use schwarz_precond::{
    mlsmr, EscalationPolicy, IdentityOp, LsmrResult, MlsmrOptions, Operator, RightHandSide,
    SolveError,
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
    /// a design's own build failure settles too, a failed isolation pool or a stopped build retries.
    /// Not a `OnceLock`, on which a child forked within its store would wait for ever (#845).
    built: Vec<OnceBox<Built>>,
    /// The process whose solve builds a deferred rung, 0 for none.
    builder: AtomicU32,
}

/// The right to build a deferred rung, for one solve of this process at a time. A child forked within
/// the build inherits the claim, not the thread that gives it back (#845), and takes it over.
struct Claim<'l>(&'l AtomicU32);

impl<'l> Claim<'l> {
    fn try_new(builder: &'l AtomicU32) -> Option<Self> {
        let here = process::id();
        (builder.swap(here, Ordering::Acquire) != here).then(|| Self(builder))
    }
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        self.0.store(0, Ordering::Release);
    }
}

/// The rung a solve runs on, and the stall that hands it to the next.
pub(crate) struct Current<'l> {
    top: Option<(usize, &'l Preconditioner)>,
    stall: Option<&'l Staleness>,
}

impl Current<'_> {
    /// LSMR on `a` with this rung's map (`I` without one).
    pub(crate) fn run<'b>(
        &self,
        a: &SystemMatrix<'_>,
        rhs: Vec<RightHandSide<'b>>,
        lsmr: &LsmrOptions,
        scope: &Scope<'_, Step>,
    ) -> Result<Vec<LsmrResult<'b>>, SolveError> {
        let identity = IdentityOp { n: a.ncols() };
        let m: &dyn Operator = match self.top {
            Some((_, map)) => map,
            None => &identity,
        };
        let options = MlsmrOptions {
            tol: lsmr.tol,
            maxiter: lsmr.maxiter,
            escalation: self.stall.map(|stall| stall as &dyn EscalationPolicy),
            local_size: lsmr.local_size,
        };
        scope.nest(|control| mlsmr(a, rhs, m, options, control))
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
            let _ = ladder.built[0].set(Box::new(Ok(first)));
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
        let _ = ladder.built[at].set(Box::new(Ok(RungBuild {
            map: Some(map),
            warnings: Vec::new(),
        })));
        ladder.decline_unoffered(design);
        Ok(ladder)
    }

    fn unbuilt(config: PreconditionerConfig) -> Self {
        let built = config.rungs().map(|_| OnceBox::new()).collect();
        Self {
            config,
            built,
            builder: AtomicU32::new(0),
        }
    }

    /// Settle each rung the system does not offer, without a map; run after the base rung, so each
    /// carries the warnings below it.
    fn decline_unoffered(&self, design: &ReducedDesign<'_>) {
        for (cell, (rung, _)) in self.built.iter().zip(self.config.rungs()) {
            if !rung.offers(design) {
                let _ = cell.set(Box::new(Ok(RungBuild {
                    map: None,
                    warnings: self.warnings().to_vec(),
                })));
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
        let (map, own) = scope.within(Step::Preconditioner, |scope| rung.build(design, scope))?;
        // Each build carries the warnings below it, so `warnings()` only ever grows.
        let mut warnings = self.warnings().to_vec();
        warnings.extend(own);
        Ok(RungBuild {
            map: map.map(|map| Preconditioner {
                config: self.config.clone(),
                rung: at,
                map,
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

    /// The rung above the one `stalled` ran on, built once by whichever solve stalls first.
    /// A solve climbs one rung at a time, whatever its siblings built.
    pub(crate) fn above<'l>(
        &'l self,
        design: &ReducedDesign<'_>,
        stalled: &Current<'l>,
        scope: &Scope<'_, Step>,
    ) -> Result<Current<'l>, BuildError> {
        let Some((next, rung)) = self.next(stalled.top.map(|(at, _)| at)) else {
            return self.on(stalled.top);
        };
        let top = match self.settle(design, next, rung, scope)? {
            Ok(RungBuild { map: Some(map), .. }) => Some((next, map)),
            Ok(RungBuild { map: None, .. }) => stalled.top,
            Err(e) => return Err(e.clone()),
        };
        self.on(top)
    }

    /// The rung `at`, built here unless another solve has built it or is at it. This one then waits, and
    /// hears its own stop meanwhile.
    fn settle(
        &self,
        design: &ReducedDesign<'_>,
        at: usize,
        rung: Rung<'_>,
        scope: &Scope<'_, Step>,
    ) -> Result<&Built, BuildError> {
        let _claim = loop {
            if let Some(claim) = Claim::try_new(&self.builder) {
                break claim;
            }
            scope.check()?;
            thread::sleep(Duration::from_millis(1));
        };
        self.built[at].get_or_try_init(|| {
            // A worker stealing a solve that waits on this build is the #371 deadlock.
            let built = inflight::parallel::isolated(|| self.build(design, at, rung, scope))
                .map_err(|e| BuildError::ThreadPool(e.to_string()))?;
            match built {
                // A stop settles nothing: a later solve builds it again.
                Err(e @ BuildError::Interrupted(_)) => Err(e),
                built => Ok(Box::new(built)),
            }
        })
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

    /// Every settled rung's warnings, in rung order.
    pub(crate) fn warnings(&self) -> &[BuildWarning] {
        self.built
            .iter()
            .rev()
            .find_map(|cell| cell.get()?.as_ref().ok())
            .map_or(&[], |build| &build.warnings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_claim_keeps_out_its_own_process_only() {
        let parent = process::id() + 1;
        let builder = AtomicU32::new(parent);
        let claim = Claim::try_new(&builder);
        assert!(claim.is_some() && Claim::try_new(&builder).is_none());
        drop(claim);
        assert!(Claim::try_new(&builder).is_some());
    }
}
