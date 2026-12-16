//! The additive Schwarz rung over channel-pair subdomains and one level subdomain.
//!
//! Each cross-factor channel pair hands approx-chol its Gram factor `V`, one column per
//! observation, and its block-diagonal approximate inverse becomes one Schwarz subdomain. No pair
//! holds two channels of one level, so one more subdomain holds `S`'s level blocks of the kept
//! terms with more than one channel, each inverted exactly. Overlap is handled by
//! partition-of-unity weights — see [`schwarz_precond::domain`] for the math.

use std::ops::Range;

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
use crate::system::{LevelBlocks, ReducedDesign};
use crate::{BuildError, BuildWarning};
use pairs::{factor_config, form, pair_blocks, FormedPair};
pub(super) use pairs::{has_pair_blocks, scaling_policy};

mod pairs;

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
    design: &ReducedDesign<'_>,
    config: &LocalSolverConfig,
) -> Result<(Option<FeSchwarz>, Vec<BuildWarning>), BuildError> {
    let (domains, warnings) = build_local_domains(design, config)?;
    if domains.is_empty() {
        return Ok((None, warnings));
    }
    Ok((
        Some(build_additive(domains, design.unknowns().len())?),
        warnings,
    ))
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
    design: &ReducedDesign<'_>,
    config: &LocalSolverConfig,
) -> Result<(Vec<LocalDomain>, Vec<BuildWarning>), BuildError> {
    let (approx, scaling) = (factor_config(config), scaling_policy(config)?);
    let on_failure = config.scaling.on_failure;
    let blocks = pair_blocks(design);
    let mut domains: Vec<Option<LocalDomain>> = blocks.iter().map(|_| None).collect();
    let mut warnings: Vec<Vec<BuildWarning>> = vec![Vec::new(); blocks.len()];
    let mut queue: Vec<_> = domains.iter_mut().zip(&mut warnings).zip(blocks).collect();
    // The largest block forms first, so its factor, the longest, runs beside the others' forming.
    queue.sort_by_key(|(_, block)| std::cmp::Reverse(block.n_vertices()));
    // One block forms at a time, so only one block's forming transients are held at once.
    rayon::scope(|scope| {
        for ((domain_slot, pair_warnings), block) in queue {
            let pair = block.pair;
            let formed = form(block, approx, scaling, |clamps| {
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
    // Built inside the closure: its gathered entries are freed once the level subdomain is.
    domains.extend(level_domain(|block| {
        LevelBlocks::of(design).for_each(block)
    }));

    compute_partition_weights(&mut domains, design.unknowns().len());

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

/// The subdomain over the channels of the level blocks `blocks` hands over, `None` without one.
/// Its local solve is each block's generalized inverse `WᵀW`: `W` the pivoted Gram–Schmidt basis
/// with `W S_gg Wᵀ = I`, so `S_gg`'s inverse on the channels it keeps and 0 on those whose residual
/// falls below the rank tolerance.
fn level_domain(blocks: impl FnOnce(&mut dyn FnMut(&[usize], &[f64]))) -> Option<LocalDomain> {
    let (mut indices, mut inverses) = (Vec::new(), LevelInverses::default());
    // One workspace per block width, so the sweep allocates per width, not per block.
    let mut bases: Vec<Option<GramBasisWorkspace>> = Vec::new();
    blocks(&mut |unknowns, s| {
        let k = unknowns.len();
        bases.resize_with(bases.len().max(k + 1), || None);
        let basis = bases[k].get_or_insert_with(|| GramBasisWorkspace::new(k));
        let gb = basis.orthonormalize(|g| g.copy_from_slice(s));
        let entry = |a: usize, b: usize| gb.rows.chunks_exact(k).map(|r| r[a] * r[b]).sum();
        (inverses.push(k, (0..k * k).map(|ab| entry(ab / k, ab % k))))
            .expect("a level block is a live channel or more, its unknowns fit u32");
        let dof = |&j: &usize| u32::try_from(j).expect("the DOF space fits u32");
        indices.extend(unknowns.iter().map(dof));
    });
    (!indices.is_empty()).then(|| LocalDomain {
        core: SubdomainCore::uniform(indices),
        solver: BlockSolver::Levels(inverses),
    })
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
/// row-major inverse next in `inverses`, each block at least one wide. [`push`](Self::push) holds
/// that shape, for the build and for decoded bytes alike.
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
        let (mut levels, mut values) = (Self::default(), inverses.into_iter());
        for w in offsets.windows(2) {
            let k = w[1]
                .checked_sub(w[0])
                .ok_or("level block offsets must increase")? as usize;
            let kk = k.checked_mul(k).ok_or("level block sizes overflow")?;
            levels.push(k, values.by_ref().take(kk))?;
        }
        if values.next().is_some() {
            return Err("level block inverses must hold k² values per block");
        }
        Ok(levels)
    }
}

impl Default for LevelInverses {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            inverses: Vec::new(),
        }
    }
}

impl LevelInverses {
    /// Appends a block `k` wide, its `k × k` row-major `inverse`; refuses any other shape, or a
    /// slot past `u32`, and is then left as it was.
    fn push(
        &mut self,
        k: usize,
        inverse: impl IntoIterator<Item = f64>,
    ) -> Result<(), &'static str> {
        let end = (self.n_local().checked_add(k))
            .and_then(|end| u32::try_from(end).ok())
            .ok_or("level block slots overflow u32")?;
        let before = self.inverses.len();
        self.inverses.extend(inverse);
        if k == 0 || Some(self.inverses.len() - before) != k.checked_mul(k) {
            self.inverses.truncate(before);
            return Err("a level block is k × k values, k at least 1");
        }
        self.offsets.push(end);
        Ok(())
    }

    /// Each block's local slots and inverse.
    fn blocks(&self) -> impl Iterator<Item = (Range<usize>, &[f64])> {
        let mut rest = self.inverses.as_slice();
        self.offsets.windows(2).map(move |w| {
            let slots = w[0] as usize..w[1] as usize;
            let (block, tail) = rest.split_at(slots.len() * slots.len());
            rest = tail;
            (slots, block)
        })
    }

    fn n_local(&self) -> usize {
        *self.offsets.last().expect("offsets start at 0") as usize
    }

    fn widest(&self) -> usize {
        self.blocks()
            .map(|(slots, _)| slots.len())
            .max()
            .unwrap_or(0)
    }

    /// `x ← blockdiag(inverses) x`, a block at a time through `stack`.
    fn solve(&self, x: &mut [f64], stack: &mut MemStack) {
        for (slots, block) in self.blocks() {
            let k = slots.len();
            let x = &mut x[slots];
            let (mut y, _) = stack.make_with(k, |_| 0.0);
            for (y, row) in y.iter_mut().zip(block.chunks_exact(k)) {
                *y = dot(row, x);
            }
            x.copy_from_slice(&y);
        }
    }

    /// [`solve`](Self::solve) on `K` row-major columns, each as alone.
    fn solve_block<const K: usize>(&self, x: &mut [[f64; K]], stack: &mut MemStack) {
        for (slots, block) in self.blocks() {
            let k = slots.len();
            let x = &mut x[slots];
            let (mut y, _) = stack.make_with(k, |_| [0.0; K]);
            for (y, row) in y.iter_mut().zip(block.chunks_exact(k)) {
                *y =
                    std::array::from_fn(|c| row.iter().zip(x.iter()).map(|(&r, x)| r * x[c]).sum());
            }
            x.copy_from_slice(&y);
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

    fn block_scratch(&self, k: usize, threads: Threads) -> StackReq {
        match self {
            Self::Pair { inverse } => inverse.scratch(k, budget(threads)),
            Self::Levels(levels) => StackReq::new::<f64>(levels.widest() * k),
        }
    }

    fn solve_local_block<const K: usize>(
        &self,
        x: &mut [[f64; K]],
        threads: Threads,
        stack: &mut MemStack,
    ) -> Result<(), LocalSolveError> {
        match self {
            Self::Pair { inverse } => inverse.apply_with(x, budget(threads), stack).map_err(|e| {
                LocalSolveError::BackendFailed {
                    context: "BlockSolver::solve_local_block",
                    message: e.to_string(),
                }
            }),
            Self::Levels(levels) => {
                levels.solve_block(x, stack);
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
        let (domains, _) = build_local_domains(&design, &LocalSolverConfig::default())
            .expect("plain domains build");
        // 3 factor pairs; each pair may produce multiple components
        assert!(domains.len() >= 3);
    }

    /// Two-sided PoU: squared weights sum to 1 at every covered DOF. Returns the overlap counts.
    fn assert_partition_of_unity(design: &ReducedDesign<'_>) -> Vec<u32> {
        let (domains, _) =
            build_local_domains(design, &LocalSolverConfig::default()).expect("domains build");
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

    /// PROTOTYPE(#660): Schwarz and the diagonal, on pair and level subdomains alike, give each
    /// column of a block apply its own bits.
    #[test]
    fn a_block_apply_is_each_column_alone() {
        let n = 400;
        let levels = |m: u32, s: usize| -> Vec<u32> {
            (0..n).map(|i| ((i * s + i / 7) as u32) % m).collect()
        };
        let (a, b, c) = (levels(37, 1), levels(11, 3), levels(5, 7));
        let z =
            |s: usize| -> Vec<f64> { (0..n).map(|i| ((i * s % 97) as f64 / 13.0).sin()).collect() };
        let (z1, z2) = (z(5), z(11));
        let w: Vec<f64> = (0..n).map(|i| 0.5 + (i % 7) as f64 / 3.0).collect();
        for weights in [None, Some(&w[..])] {
            let design = Design::new(vec![
                Effect::new(&a, true, []).expect("a"),
                Effect::new(&b, true, [&z1[..], &z2[..]]).expect("b"),
                Effect::new(&c, true, [&z1[..]]).expect("c"),
            ])
            .expect("design")
            .reduce(weights)
            .unwrap();
            let (schwarz, _) = build(&design, &LocalSolverConfig::default()).expect("build");
            let schwarz = schwarz.expect("subdomains");
            let has_levels = schwarz
                .inner
                .subdomains()
                .iter()
                .any(|e| matches!(e.solver(), BlockSolver::Levels(_)));
            assert!(has_levels, "test is vacuous without a level subdomain");
            for k in 1..=schwarz_precond::block::MAX_WIDTH {
                schwarz_precond::block::assert_columns_alone(schwarz.operator(), k);
            }
        }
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
            build_local_domains(&design, &LocalSolverConfig::default()).expect("domains");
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

    /// The level solve applies each block's inverse where it has full rank (how-it-works 6.4's F1
    /// block), and on a singular one a generalized inverse `X`, `S X S = S`, 0 on the channel the
    /// basis drops; nothing crosses between blocks.
    #[test]
    fn level_solve_inverts_each_block() {
        use schwarz_precond::MemBuffer;
        let (full, singular) = ([1.0, -0.426, -0.426, 0.455], [1.0, 1.0, 1.0, 1.0]);
        let domain = level_domain(|block| {
            block(&[0, 1], &full);
            block(&[2, 3], &singular);
        })
        .expect("two blocks");
        let mut buffer = MemBuffer::new(domain.solver.scratch(Threads::All));
        // `x[j][i]`: entry `i` of the applied map's column `j`.
        let x: Vec<Vec<f64>> = (0..4)
            .map(|j| {
                let mut e = vec![0.0; 4];
                e[j] = 1.0;
                let stack = MemStack::new(&mut buffer);
                domain
                    .solver
                    .solve_local(&mut e, Threads::All, stack)
                    .expect("solve");
                e
            })
            .collect();
        let product = |s: &[f64; 4], at: usize| -> [f64; 4] {
            let sx = |a: usize, b: usize| (0..2).map(|d| s[2 * a + d] * x[at + b][at + d]).sum();
            [sx(0, 0), sx(0, 1), sx(1, 0), sx(1, 1)]
        };
        let close = |a: [f64; 4], b: [f64; 4]| a.iter().zip(&b).all(|(p, q)| (p - q).abs() < 1e-12);
        assert!(close(product(&full, 0), [1.0, 0.0, 0.0, 1.0]), "S X = I");
        let sx = product(&singular, 2);
        let sxs = [0, 1, 2, 3].map(|k| {
            (0..2)
                .map(|c| sx[2 * (k / 2) + c] * singular[2 * c + k % 2])
                .sum()
        });
        assert!(close(sxs, singular), "S X S = S: {sxs:?}");
        assert_eq!(
            x[2..].iter().filter(|col| col[2..] == [0.0, 0.0]).count(),
            1
        );
        assert!((0..2).all(|j| x[j][2..] == [0.0, 0.0] && x[j + 2][..2] == [0.0, 0.0]));
    }

    #[test]
    fn test_domains_cover_all_dofs() {
        let design = make_test_design();
        let (domains, _) = build_local_domains(&design, &LocalSolverConfig::default())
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
