//! The additive Schwarz rung over channel-pair subdomains.
//!
//! Each cross-factor channel pair hands approx-chol its Gram factor `V`, one column per
//! observation, and its block-diagonal approximate inverse becomes one Schwarz subdomain.
//! Overlap is handled by partition-of-unity weights — see [`schwarz_precond::domain`] for
//! the math.

use approx_chol::{ApproxInverse, Clamp, ScalingOutcome};
use rayon::prelude::*;
use schwarz_precond::{
    LocalSolveError, LocalSolver, MemStack, Operator, PartitionWeights, SchwarzPreconditioner,
    StackReq, SubdomainCore, SubdomainEntry, Threads,
};
use serde::{Deserialize, Serialize};

use crate::config::{LocalSolverConfig, ScalingFailure};
use crate::design::ChannelPair;
use crate::system::{FormedPair, Gramian};
use crate::{BuildError, BuildWarning};

/// The rung's map: additive Schwarz over the channel-pair subdomains.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct FeSchwarz {
    inner: SchwarzPreconditioner<BlockSolver>,
}

impl std::fmt::Debug for FeSchwarz {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeSchwarz")
            .field("n_subdomains", &self.inner.subdomains().len())
            .finish()
    }
}

impl FeSchwarz {
    pub(super) fn operator(&self) -> &dyn Operator {
        &self.inner
    }
}

/// The Schwarz map over every cross-term channel pair; `None` without a pair to act on.
pub(super) fn build(
    gramian: Gramian<'_>,
    config: &LocalSolverConfig,
) -> Result<(Option<FeSchwarz>, Vec<BuildWarning>), BuildError> {
    let (domains, warnings) = build_local_domains(gramian, config)?;
    if domains.is_empty() {
        return Ok((None, warnings));
    }
    Ok((Some(build_additive(domains, gramian.n())?), warnings))
}

/// `n_dofs` may exceed the span of subdomain indices; an uncovered column resolves to `0`.
fn build_additive(domains: Vec<LocalDomain>, n_dofs: usize) -> Result<FeSchwarz, BuildError> {
    let entries = domains
        .into_par_iter()
        .map(build_entry)
        .collect::<Result<Vec<_>, BuildError>>()?;
    Ok(FeSchwarz {
        inner: SchwarzPreconditioner::with_n_dofs(entries, n_dofs),
    })
}

fn build_entry(domain: LocalDomain) -> Result<SubdomainEntry<BlockSolver>, BuildError> {
    let LocalDomain { core, solver } = domain;
    SubdomainEntry::try_new(core, solver).map_err(BuildError::Preconditioner)
}

/// A factor-pair Schwarz domain paired with its factored local operator.
#[derive(Clone)]
struct LocalDomain {
    core: SubdomainCore,
    solver: BlockSolver,
}

/// One subdomain per pair block of `S` with a component to act on.
fn build_local_domains(
    gramian: Gramian<'_>,
    config: &LocalSolverConfig,
) -> Result<(Vec<LocalDomain>, Vec<BuildWarning>), BuildError> {
    let (approx, scaling) = (config.factor_config(), config.scaling_policy()?);
    let on_failure = config.scaling.on_failure;
    let blocks = gramian.pair_blocks();
    let mut domains: Vec<Option<LocalDomain>> = blocks.iter().map(|_| None).collect();
    let mut warnings: Vec<Vec<BuildWarning>> = vec![Vec::new(); blocks.len()];
    let mut queue: Vec<_> = domains.iter_mut().zip(&mut warnings).zip(blocks).collect();
    // The largest block forms first, so its factor, the longest, runs beside the others' forming.
    queue.sort_by_key(|(_, block)| std::cmp::Reverse(block.n_vertices()));
    // One block forms at a time, so only one block's forming transients are held at once.
    rayon::scope(|scope| {
        for ((domain_slot, pair_warnings), block) in queue {
            let pair = block.pair;
            let formed = block.form(approx, scaling, |clamps| {
                *pair_warnings = unscalable(pair, clamps, on_failure)?;
                Ok(())
            })?;
            scope.spawn(move |_| *domain_slot = domain(formed));
        }
        Ok::<(), BuildError>(())
    })?;
    let mut domain_pairs: Vec<LocalDomain> = domains.into_iter().flatten().collect();
    let warnings = warnings.into_iter().flatten().collect();

    compute_partition_weights(&mut domain_pairs, gramian.n());

    Ok((domain_pairs, warnings))
}

/// The warnings `pair`'s unscalable components raise, from its reduction's `clamps`, or under
/// [`ScalingFailure::Error`] the error the first one does.
fn unscalable(
    pair: ChannelPair,
    clamps: &mut dyn Iterator<Item = &Clamp>,
    on_failure: ScalingFailure,
) -> Result<Vec<BuildWarning>, BuildError> {
    let mut warnings = Vec::new();
    for clamp in clamps {
        if clamp.scaling == ScalingOutcome::Certified {
            continue;
        }
        match on_failure {
            ScalingFailure::Warn => warnings.push(BuildWarning::UnscalableComponent {
                pair,
                violation: clamp.violation,
            }),
            ScalingFailure::Error => return Err(BuildError::UnscalableComponent { pair }),
        }
    }
    Ok(warnings)
}

/// `formed`'s subdomain over its vertices, `None` without a component to act on.
fn domain(formed: FormedPair) -> Option<LocalDomain> {
    let (inverse, unknown) = formed.factor();
    if inverse.components().len() == 0 {
        return None;
    }
    let global = |vertex| u32::try_from(unknown(vertex)).expect("the DOF space fits u32");
    // The factor's components are disjoint blocks, so one subdomain per pair solves each alone.
    Some(LocalDomain {
        core: SubdomainCore::uniform((0..inverse.n()).map(global).collect()),
        solver: BlockSolver { inverse },
    })
}

/// Two-sided Schwarz needs `Σ Rᵢᵀ D̃ᵢ² Rᵢ = I`, so a DOF in `c` subdomains gets `1/√c`.
fn compute_partition_weights(domain_pairs: &mut [LocalDomain], n_dofs: usize) {
    use std::sync::atomic::{AtomicU32, Ordering};

    // Atomic increments commute, so the parallel accumulation matches the serial scan.
    let counts: Vec<AtomicU32> = (0..n_dofs).map(|_| AtomicU32::new(0)).collect();
    domain_pairs.par_iter().for_each(|ld| {
        for &idx in ld.core.global_indices() {
            counts[idx as usize].fetch_add(1, Ordering::Relaxed);
        }
    });
    let counts: Vec<u32> = counts.into_iter().map(AtomicU32::into_inner).collect();

    // Each subdomain's weights depend only on shared counts, so per-domain work is independent.
    domain_pairs.par_iter_mut().for_each(|ld| {
        let all_unique = ld
            .core
            .global_indices()
            .iter()
            .all(|&idx| counts[idx as usize] <= 1);
        if all_unique {
            ld.core.set_uniform_partition_weights();
        } else {
            let weights: Vec<f64> = ld
                .core
                .global_indices()
                .iter()
                .map(|&idx| {
                    let c = counts[idx as usize];
                    1.0 / (c as f64).sqrt()
                })
                .collect();
            ld.core
                .set_partition_weights(PartitionWeights::NonUniform(weights))
                .expect("partition weight count must match index count");
        }
    });
}

/// One pair's factor; the subdomain's local order is the factored matrix's numbering.
#[derive(Clone, Serialize, Deserialize)]
struct BlockSolver {
    inverse: ApproxInverse,
}

fn budget(threads: Threads) -> approx_chol::Threads {
    match threads {
        Threads::All => approx_chol::Threads::All,
        Threads::Count(n) => approx_chol::Threads::Count(n),
    }
}

impl LocalSolver for BlockSolver {
    fn n_local(&self) -> usize {
        self.inverse.n()
    }

    fn scratch(&self, threads: Threads) -> StackReq {
        self.inverse.scratch(1, budget(threads))
    }

    fn solve_local(
        &self,
        x: &mut [f64],
        threads: Threads,
        stack: &mut MemStack,
    ) -> Result<(), LocalSolveError> {
        self.inverse
            .apply_with(x, budget(threads), stack)
            .map_err(|e| LocalSolveError::BackendFailed {
                context: "BlockSolver::solve_local",
                message: e.to_string(),
            })
    }

    fn inner_parallelism_work_estimate(&self) -> usize {
        self.inverse.n_steps()
    }
}

#[cfg(test)]
mod build_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::design::Design;
    use crate::system::ReducedDesign;
    use crate::Effect;

    fn make_test_design() -> ReducedDesign<'static> {
        Design::from_levels_for_test(vec![
            vec![0, 1, 2, 0, 1, 2],
            vec![0, 1, 0, 1, 0, 1],
            vec![0, 0, 1, 1, 0, 1],
        ])
        .reduce(None)
        .unwrap()
    }

    #[test]
    fn test_full_cover_domain_count() {
        let design = make_test_design();
        let (domain_pairs, _) =
            build_local_domains(Gramian::new(&design), &LocalSolverConfig::default())
                .expect("plain domains build");
        // 3 factor pairs; each pair may produce multiple components
        assert!(domain_pairs.len() >= 3);
    }

    /// Two-sided PoU: squared weights sum to 1 at every covered DOF. Returns the overlap counts.
    fn assert_partition_of_unity(design: &ReducedDesign<'_>) -> Vec<u32> {
        let (domain_pairs, _) =
            build_local_domains(Gramian::new(design), &LocalSolverConfig::default())
                .expect("domains build");
        let n_dofs = design.unknowns().len();
        let mut weight_sq_sum = vec![0.0; n_dofs];
        let mut counts = vec![0u32; n_dofs];
        for ld in &domain_pairs {
            for (i, &idx) in ld.core.global_indices().iter().enumerate() {
                let w = ld.core.partition_weights().get(i);
                weight_sq_sum[idx as usize] += w * w;
                counts[idx as usize] += 1;
            }
        }
        for &ws in &weight_sq_sum {
            if ws > 0.0 {
                assert!((ws - 1.0).abs() < 1e-12, "Weight² sum {ws} != 1.0");
            }
        }
        counts
    }

    #[test]
    fn test_partition_of_unity() {
        assert_partition_of_unity(&make_test_design());
    }

    #[test]
    fn slope_design_gets_a_partition_of_unity() {
        // `a` is eliminated. Each of kept `b`'s three channels is in a pair with `a` and one with
        // `c`; intercept-only `c` is in one with `a` and three with `b`.
        let levels_a = [0u32, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6];
        let levels_b = [0u32, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0];
        let levels_c = [0u32, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1];
        let z1 = [
            1.0, -2.0, 0.5, 3.0, -1.5, 2.5, 0.7, -0.3, 1.9, -1.1, 0.4, -0.8, 2.2, 1.3,
        ];
        let z2 = [
            0.3, 1.1, -0.7, 0.2, 2.4, -1.6, 0.9, 1.5, -0.4, 0.6, -2.1, 0.8, -0.2, 1.7,
        ];
        let design = Design::new(vec![
            Effect::new(&levels_a, true, []).expect("effect a"),
            Effect::new(&levels_b, true, [&z1[..], &z2[..]]).expect("slope effect"),
            Effect::new(&levels_c, true, []).expect("effect c"),
        ])
        .expect("valid slope design");
        let design = design.reduce(None).unwrap();

        let mut counts = assert_partition_of_unity(&design);
        // Non-vacuity: `1/√c` differs from a uniform scaling only where covered counts differ, and
        // two distinct nonzero counts put one above 1, where uniform weights fail the sum.
        counts.retain(|&c| c > 0);
        counts.sort_unstable();
        counts.dedup();
        assert!(counts.len() > 1, "test is vacuous: counts {counts:?}");
    }

    #[test]
    fn one_subdomain_per_pair_solves_dead_levels_to_zero() {
        use schwarz_precond::{LocalSolver, MemBuffer, MemStack, Threads};
        // Firms tie workers at five levels and come last, so they are eliminated; worker 4's zero
        // z leaves its column of `S` dead.
        let workers = [0u32, 0, 1, 1, 2, 2, 3, 3, 4];
        let firms = [0u32, 0, 2, 2, 0, 1, 3, 3, 4];
        let z = [1.0, -1.0, 2.0, -2.0, 1.0, 1.0, 3.0, -3.0, 0.0];
        let design = Design::new(vec![
            Effect::new(&workers, false, [&z[..]]).expect("slope effect"),
            Effect::new(&firms, true, []).expect("firm effect"),
        ])
        .expect("valid design");
        let design = design.reduce(None).unwrap();
        let (domains, _) =
            build_local_domains(Gramian::new(&design), &LocalSolverConfig::default())
                .expect("domains");
        let [domain] = &domains[..] else {
            panic!("one subdomain per pair, got {}", domains.len())
        };
        // The workers' slopes are the only unknowns.
        assert_eq!(domain.core.global_indices(), (0..5).collect::<Vec<u32>>());
        let mut x = vec![1.0; 5];
        let mut buffer = MemBuffer::new(domain.solver.scratch(Threads::All));
        domain
            .solver
            .solve_local(&mut x, Threads::All, MemStack::new(&mut buffer))
            .expect("solve");
        assert_eq!(x[4], 0.0);
        assert!(
            x.iter().enumerate().all(|(i, v)| i == 4 || *v != 0.0),
            "{x:?}"
        );
    }

    #[test]
    fn test_domains_cover_all_dofs() {
        let design = make_test_design();
        let (domain_pairs, _) =
            build_local_domains(Gramian::new(&design), &LocalSolverConfig::default())
                .expect("plain domains build");
        let mut covered = vec![false; design.unknowns().len()];
        for ld in &domain_pairs {
            for &idx in ld.core.global_indices() {
                covered[idx as usize] = true;
            }
        }
        assert!(covered.iter().all(|&c| c), "Not all DOFs covered");
    }
}
