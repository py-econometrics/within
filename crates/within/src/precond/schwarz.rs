//! The additive Schwarz rung over channel-pair subdomains and one level subdomain.
//!
//! Each cross-factor channel pair hands approx-chol its Gram factor `V`, one column per
//! observation, and its block-diagonal approximate inverse becomes one Schwarz subdomain. No pair
//! holds two channels of one level, so one more subdomain holds `S`'s level blocks of the kept
//! terms with more than one channel, each inverted exactly. Overlap is handled by
//! partition-of-unity weights — see [`schwarz_precond::domain`] for the math.

use approx_chol::{ApproxInverse, Clamp, ScalingOutcome};
use rayon::prelude::*;
use schwarz_precond::{
    LocalSolveError, LocalSolver, MemStack, Operator, PartitionWeights, SchwarzPreconditioner,
    StackReq, SubdomainCore, SubdomainEntry, Threads,
};
use serde::{Deserialize, Serialize};

use crate::config::{LocalSolverConfig, ScalingFailure};
use crate::design::ChannelPair;
use crate::linalg::{dot, GramBasisWorkspace};
use crate::system::{FormedPair, Gramian, LevelBlocks};
use crate::{BuildError, BuildWarning};

/// The rung's map: additive Schwarz over the channel-pair subdomains and the level subdomain.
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

/// The Schwarz map over every cross-term channel pair and the level blocks; `None` without a
/// subdomain to act on.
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

/// A Schwarz subdomain with its local solver.
#[derive(Clone)]
struct LocalDomain {
    core: SubdomainCore,
    solver: BlockSolver,
}

/// One subdomain per pair block of `S` with a component to act on, and one over its level blocks.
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
    let mut domains: Vec<LocalDomain> = domains.into_iter().flatten().collect();
    let warnings = warnings.into_iter().flatten().collect();

    // One more subdomain over the level blocks: the pairs hold no two channels of one level.
    domains.extend(gramian.level_blocks().map(level_domain));

    compute_partition_weights(&mut domains, gramian.n());

    Ok((domains, warnings))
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
        solver: BlockSolver::Pair { inverse },
    })
}

/// The subdomain over `blocks`' channels, its local solve each block's generalized inverse `WᵀW`:
/// `W` the pivoted Gram–Schmidt basis with `W S_gg Wᵀ = I`, so `S_gg`'s inverse on the channels it
/// keeps and 0 on those whose residual falls below the rank tolerance.
fn level_domain(blocks: LevelBlocks) -> LocalDomain {
    let LevelBlocks {
        indices,
        offsets,
        mut values,
    } = blocks;
    // One workspace per block width, so the sweep allocates per width, not per block.
    let mut bases: Vec<Option<GramBasisWorkspace>> = Vec::new();
    let mut at = 0;
    for w in offsets.windows(2) {
        let k = (w[1] - w[0]) as usize;
        let block = &mut values[at..at + k * k];
        bases.resize_with(bases.len().max(k + 1), || None);
        let basis = bases[k].get_or_insert_with(|| GramBasisWorkspace::new(k));
        let gb = basis.orthonormalize(|g| g.copy_from_slice(block));
        for a in 0..k {
            for b in 0..k {
                block[a * k + b] = gb.rows.chunks_exact(k).map(|r| r[a] * r[b]).sum();
            }
        }
        at += k * k;
    }
    LocalDomain {
        core: SubdomainCore::uniform(indices),
        solver: BlockSolver::Levels(LevelInverses {
            offsets,
            inverses: values,
        }),
    }
}

/// Two-sided Schwarz needs `Σ Rᵢᵀ D̃ᵢ² Rᵢ = I`, so a DOF in `c` subdomains gets `1/√c`.
fn compute_partition_weights(domains: &mut [LocalDomain], n_dofs: usize) {
    use std::sync::atomic::{AtomicU32, Ordering};

    // Atomic increments commute, so the parallel accumulation matches the serial scan.
    let counts: Vec<AtomicU32> = (0..n_dofs).map(|_| AtomicU32::new(0)).collect();
    domains.par_iter().for_each(|ld| {
        for &idx in ld.core.global_indices() {
            counts[idx as usize].fetch_add(1, Ordering::Relaxed);
        }
    });
    let counts: Vec<u32> = counts.into_iter().map(AtomicU32::into_inner).collect();

    // Each subdomain's weights depend only on shared counts, so per-domain work is independent.
    domains.par_iter_mut().for_each(|ld| {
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

/// One pair's factor, its local order the factored matrix's numbering; or the level blocks.
#[derive(Clone, Serialize, Deserialize)]
enum BlockSolver {
    Pair { inverse: ApproxInverse },
    Levels(LevelInverses),
}

/// The level blocks' inverses: block `b` on local slots `offsets[b]..offsets[b + 1]`, its `k × k`
/// row-major inverse next in `inverses`. Decoded bytes are checked to have that shape, each block
/// at least one wide.
#[derive(Clone, Serialize, Deserialize)]
#[serde(try_from = "LevelInversesWire")]
struct LevelInverses {
    offsets: Vec<u32>,
    inverses: Vec<f64>,
}

#[derive(Deserialize)]
struct LevelInversesWire {
    offsets: Vec<u32>,
    inverses: Vec<f64>,
}

impl TryFrom<LevelInversesWire> for LevelInverses {
    type Error = &'static str;

    fn try_from(wire: LevelInversesWire) -> Result<Self, Self::Error> {
        let LevelInversesWire { offsets, inverses } = wire;
        if offsets.first() != Some(&0) {
            return Err("level block offsets must start at 0");
        }
        let mut values = 0usize;
        for w in offsets.windows(2) {
            if w[1] <= w[0] {
                return Err("level block offsets must increase");
            }
            let k = (w[1] - w[0]) as usize;
            values = (k.checked_mul(k))
                .and_then(|kk| values.checked_add(kk))
                .ok_or("level block sizes overflow")?;
        }
        if values != inverses.len() {
            return Err("level block inverses must hold k² values per block");
        }
        Ok(Self { offsets, inverses })
    }
}

impl LevelInverses {
    fn n_local(&self) -> usize {
        *self.offsets.last().expect("offsets start at 0") as usize
    }

    fn widest(&self) -> usize {
        let widths = self.offsets.windows(2).map(|w| w[1] - w[0]);
        widths.max().unwrap_or(0) as usize
    }

    /// `x ← blockdiag(inverses) x`, a block at a time through `stack`.
    fn solve(&self, x: &mut [f64], stack: &mut MemStack) {
        let mut inverse = self.inverses.as_slice();
        for w in self.offsets.windows(2) {
            let (x, k) = (&mut x[w[0] as usize..w[1] as usize], (w[1] - w[0]) as usize);
            let (block, rest) = inverse.split_at(k * k);
            let (mut y, _) = stack.make_with(k, |_| 0.0);
            for (y, row) in y.iter_mut().zip(block.chunks_exact(k)) {
                *y = dot(row, x);
            }
            x.copy_from_slice(&y);
            inverse = rest;
        }
    }
}

fn budget(threads: Threads) -> approx_chol::Threads {
    match threads {
        Threads::All => approx_chol::Threads::All,
        Threads::Count(n) => approx_chol::Threads::Count(n),
    }
}

impl LocalSolver for BlockSolver {
    fn n_local(&self) -> usize {
        match self {
            Self::Pair { inverse } => inverse.n(),
            Self::Levels(levels) => levels.n_local(),
        }
    }

    fn scratch(&self, threads: Threads) -> StackReq {
        match self {
            Self::Pair { inverse } => inverse.scratch(1, budget(threads)),
            Self::Levels(levels) => StackReq::new::<f64>(levels.widest()),
        }
    }

    fn solve_local(
        &self,
        x: &mut [f64],
        threads: Threads,
        stack: &mut MemStack,
    ) -> Result<(), LocalSolveError> {
        match self {
            Self::Pair { inverse } => inverse.apply_with(x, budget(threads), stack).map_err(|e| {
                LocalSolveError::BackendFailed {
                    context: "BlockSolver::solve_local",
                    message: e.to_string(),
                }
            }),
            Self::Levels(levels) => {
                levels.solve(x, stack);
                Ok(())
            }
        }
    }

    fn inner_parallelism_work_estimate(&self) -> usize {
        match self {
            Self::Pair { inverse } => inverse.n_steps(),
            // Its blocks run one after another on the thread that applies it, whatever its size.
            Self::Levels(_) => 0,
        }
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
        let (domains, _) =
            build_local_domains(Gramian::new(&design), &LocalSolverConfig::default())
                .expect("plain domains build");
        // 3 factor pairs; each pair may produce multiple components
        assert!(domains.len() >= 3);
    }

    /// Two-sided PoU: squared weights sum to 1 at every covered DOF. Returns the overlap counts.
    fn assert_partition_of_unity(design: &ReducedDesign<'_>) -> Vec<u32> {
        let (domains, _) = build_local_domains(Gramian::new(design), &LocalSolverConfig::default())
            .expect("domains build");
        let n_dofs = design.unknowns().len();
        let mut weight_sq_sum = vec![0.0; n_dofs];
        let mut counts = vec![0u32; n_dofs];
        for ld in &domains {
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
        // `a` is eliminated. Each of kept `b`'s three channels is in a pair with `a`, one with `c`
        // and `b`'s level subdomain; intercept-only `c` is in one with `a` and three with `b`.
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

    /// Level blocks decode only in their shape: offsets from 0, not decreasing, `k²` values each.
    #[test]
    fn malformed_level_inverses_do_not_decode() {
        #[derive(Serialize)]
        struct Wire {
            offsets: Vec<u32>,
            inverses: Vec<f64>,
        }
        let bytes = |offsets: Vec<u32>, inverses: Vec<f64>| {
            postcard::to_stdvec(&Wire { offsets, inverses }).expect("serialize")
        };
        for (offsets, inverses) in [
            (vec![], vec![]),
            (vec![1, 2], vec![1.0]),
            (vec![0, 2], vec![1.0]),
            (vec![0, 2, 1], vec![0.0; 4]),
            (vec![0, 0, 2], vec![0.0; 4]),
        ] {
            let decoded = postcard::from_bytes::<LevelInverses>(&bytes(offsets.clone(), inverses));
            assert!(decoded.is_err(), "offsets {offsets:?} decoded");
        }
        let levels = postcard::from_bytes::<LevelInverses>(&bytes(vec![0, 1, 3], vec![0.0; 5]))
            .expect("a 1×1 and a 2×2 block decode");
        assert_eq!((levels.n_local(), levels.widest()), (3, 2));
    }

    /// The level solve applies each block's inverse where it has full rank, and on a singular
    /// block a generalized inverse `X` (`S X S = S`) that is 0 on the channel the basis drops.
    #[test]
    fn level_solve_inverts_each_block() {
        use schwarz_precond::MemBuffer;
        // How-it-works 6.4's F1 block, a 3×3 one, and a singular 2×2 one.
        let blocks: [(usize, Vec<f64>, bool); 3] = [
            (2, vec![1.0, -0.426, -0.426, 0.455], true),
            (3, vec![4.0, 1.0, 0.5, 1.0, 3.0, -0.7, 0.5, -0.7, 2.0], true),
            (2, vec![1.0, 1.0, 1.0, 1.0], false),
        ];
        let mut offsets = vec![0u32];
        for (k, ..) in &blocks {
            offsets.push(offsets.last().unwrap() + *k as u32);
        }
        let n = *offsets.last().unwrap() as usize;
        let domain = level_domain(LevelBlocks {
            indices: (0..n as u32).collect(),
            offsets: offsets.clone(),
            values: blocks.iter().flat_map(|(_, v, _)| v.clone()).collect(),
        });
        let mut buffer = MemBuffer::new(domain.solver.scratch(Threads::All));
        // `map[j]`: column `j` of the applied map.
        let map: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                let mut x = vec![0.0; n];
                x[j] = 1.0;
                let stack = MemStack::new(&mut buffer);
                domain
                    .solver
                    .solve_local(&mut x, Threads::All, stack)
                    .expect("solve");
                x
            })
            .collect();
        for ((k, s, full), w) in blocks.iter().zip(offsets.windows(2)) {
            let (k, at) = (*k, w[0] as usize);
            let x = |a: usize, b: usize| map[at + b][at + a];
            let sx = |a: usize, b: usize| (0..k).map(|d| s[a * k + d] * x(d, b)).sum::<f64>();
            for a in 0..k {
                for b in 0..k {
                    let sxs: f64 = (0..k).map(|c| sx(a, c) * s[c * k + b]).sum();
                    assert!(
                        (sxs - s[a * k + b]).abs() < 1e-12,
                        "block at {at}: SXS {sxs}"
                    );
                    if *full {
                        let id = f64::from(u8::from(a == b));
                        assert!(
                            (sx(a, b) - id).abs() < 1e-12,
                            "block at {at}: SX {}",
                            sx(a, b)
                        );
                    }
                }
            }
            // The other blocks' columns stay out of this one.
            for (j, col) in map.iter().enumerate() {
                if !(at..at + k).contains(&j) {
                    assert!(col[at..at + k].iter().all(|&v| v == 0.0));
                }
            }
        }
        // The singular block keeps one channel: the other's column is 0.
        let at = offsets[2] as usize;
        let dropped = (0..2)
            .filter(|&c| map[at + c][at..at + 2] == [0.0, 0.0])
            .count();
        assert_eq!(dropped, 1, "{:?}", &map[at..at + 2]);
    }

    #[test]
    fn test_domains_cover_all_dofs() {
        let design = make_test_design();
        let (domains, _) =
            build_local_domains(Gramian::new(&design), &LocalSolverConfig::default())
                .expect("plain domains build");
        let mut covered = vec![false; design.unknowns().len()];
        for ld in &domains {
            for &idx in ld.core.global_indices() {
                covered[idx as usize] = true;
            }
        }
        assert!(covered.iter().all(|&c| c), "Not all DOFs covered");
    }
}
