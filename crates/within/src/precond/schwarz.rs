//! The additive Schwarz rung over channel-pair subdomains and one level subdomain.
//!
//! Each cross-factor channel pair hands approx-chol its Gram factor `V`, one column per
//! observation, and its block-diagonal approximate inverse becomes one Schwarz subdomain. No pair
//! holds two channels of one level, so one more subdomain holds `S`'s level blocks of the kept
//! terms with more than one channel, each inverted exactly. Overlap is handled by
//! partition-of-unity weights, which [`SchwarzPreconditioner`] holds.
//!
//! A covariate that two terms' slopes share gets one more subdomain ([`shared`]).

use std::ops::Range;

use approx_chol::{ApplyError, ApproxInverse, Clamp, ScalingOutcome};
use inflight::pack::{by_packs, pack_scratch, with_width, Packing};
use schwarz_precond::{
    LocalSolveError, LocalSolver, MemStack, PackMut, SchwarzPreconditioner, StackReq, Subdomain,
    Threads,
};
use serde::{Deserialize, Serialize};

use crate::config::{LocalSolverConfig, ScalingFailure};
use crate::design::ChannelPair;
use crate::linalg::GramBasisWorkspace;
use crate::system::{LevelBlocks, ReducedDesign};
use crate::{BuildError, BuildWarning, Note, Step};
use inflight::{log::Bytes, Part, Scope};
use pairs::{factor_config, form, pair_blocks, FormedPair, PairBlock};
pub(super) use pairs::{has_pair_blocks, scaling_policy};

mod pairs;
mod shared;

/// The rung's map: additive Schwarz over the channel pairs, the shared covariates and the level blocks.
pub(super) type SchwarzMap = SchwarzPreconditioner<BlockSolver>;

/// The Schwarz map over the subdomains [`build_subdomains`] makes; `None` without a
/// subdomain to act on; in the rung's scope `rung`, which counts the vertices it factors. A column no
/// subdomain covers resolves to `0`.
pub(super) fn build(
    design: &ReducedDesign<'_>,
    config: &LocalSolverConfig,
    rung: &Scope<'_, Step>,
) -> Result<(Option<SchwarzMap>, Vec<BuildWarning>), BuildError> {
    let (subdomains, warnings) = build_subdomains(design, config, rung)?;
    rung.debug(|| {
        let (mut pairs, mut shared, mut nnz, mut bytes) = (0, 0, 0, 0);
        let mut levels = false;
        for domain in &subdomains {
            let inverse = match &domain.solver {
                BlockSolver::Pair { inverse } => {
                    pairs += 1;
                    inverse
                }
                BlockSolver::Shared(solver) => {
                    shared += 1;
                    &solver.inverse
                }
                BlockSolver::Levels(_) => {
                    levels = true;
                    continue;
                }
            };
            nnz += inverse.nnz();
            bytes += inverse.bytes();
        }
        let shared = match shared {
            0 => String::new(),
            n => format!(", {n} over shared covariates"),
        };
        let levels = if levels { " and a level domain" } else { "" };
        let bytes = Bytes(bytes);
        Note::Line(format!(
            "schwarz: {pairs} pair domains{shared}{levels}, factors nnz = {nnz}, {bytes}"
        ))
    });
    if subdomains.is_empty() {
        return Ok((None, warnings));
    }
    let map = SchwarzPreconditioner::new(subdomains, design.unknowns().len())
        .map_err(BuildError::Preconditioner)?;
    Ok((Some(map), warnings))
}

/// A pair block's subdomain, `None` without a component to act on, and its warnings.
type Built = Result<(Option<Subdomain<BlockSolver>>, Vec<BuildWarning>), BuildError>;

/// One subdomain per pair block of `S` and per shared covariate with a component to act on, and one
/// over its level blocks.
fn build_subdomains(
    design: &ReducedDesign<'_>,
    config: &LocalSolverConfig,
    rung: &Scope<'_, Step>,
) -> Result<(Vec<Subdomain<BlockSolver>>, Vec<BuildWarning>), BuildError> {
    let (approx, scaling) = (factor_config(config), scaling_policy(config)?);
    let on_failure = config.scaling.on_failure;
    let formed = |block: PairBlock<'_>| {
        let pair = block.pair;
        form(block, approx, scaling, rung, |clamps| {
            unscalable(pair, clamps, on_failure, rung)
        })
    };
    let factored = |(formed, warned), pair, part: Part<'_, Step>| {
        let domain = part.within(Step::Domain { pair }, |scope| domain(formed, scope))?;
        Ok((domain, warned))
    };
    let blocks = pair_blocks(design);
    // Counted in the vertices to factor, where the time goes: a design of two terms has one block.
    let paired: usize = blocks.iter().map(PairBlock::n_vertices).sum();
    let over: usize = (design.shared().iter()).map(|z| z.n_vertices(design)).sum();
    let count = rung.count(paired + over, "vertices");
    let mut built: Vec<Built> = blocks.iter().map(|_| Ok(Default::default())).collect();
    let mut over_shared = vec![None; design.shared().len()];
    let mut small: Vec<_> = built.iter_mut().zip(blocks).collect();
    small.sort_by_key(|(_, block)| block.n_cells());
    let cells: Vec<usize> = small.iter().map(|(_, block)| block.n_cells()).collect();
    let mut large = small.split_off(n_small(&cells, design.n_obs(), Threads::All.tasks()));
    // The largest forms first, so its factor, the longest, runs beside the others' forming.
    large.sort_by_key(|(_, block)| std::cmp::Reverse(block.n_vertices()));
    rayon::scope(|scope| {
        for (slot, block) in small {
            let (pair, part) = (block.pair, count.part(block.n_vertices()));
            scope.spawn(move |_| *slot = formed(block).and_then(|f| factored(f, pair, part)));
        }
        for (slot, block) in large {
            let (pair, part) = (block.pair, count.part(block.n_vertices()));
            let formed = formed(block);
            scope.spawn(move |_| *slot = formed.and_then(|f| factored(f, pair, part)));
        }
        for (slot, covariate) in over_shared.iter_mut().zip(design.shared()) {
            if rung.check().is_err() {
                return;
            }
            let part = count.part(covariate.n_vertices(design));
            let columns = covariate.columns(design);
            let block = PairBlock::shared(design, covariate.terms(), &columns);
            let pair = block.pair;
            let formed = form(block, approx, scaling, rung, |clamps| {
                unscalable(pair, clamps, ScalingFailure::Error, rung)
            });
            // It is only there for speed: it must not fail the build, or warn.
            let Ok((formed, _)) = formed else {
                part.complete();
                continue;
            };
            scope.spawn(move |_| {
                let step = Step::Shared {
                    terms: covariate.terms(),
                };
                let built = part.within(step, |s| shared::subdomain(design, covariate, formed, s));
                *slot = built.ok().flatten();
            });
        }
    });
    let (mut domains, mut warnings) = (Vec::new(), Vec::new());
    for built in built {
        let (domain, warned) = built?;
        domains.extend(domain);
        warnings.extend(warned);
    }
    domains.extend(over_shared.into_iter().flatten());

    // One more subdomain over the level blocks: the pairs hold no two channels of one level.
    // Built inside the closure: its gathered entries are freed once the level subdomain is.
    domains.extend(level_domain(|block| {
        LevelBlocks::of(design).for_each(block)
    }));
    // A shared covariate's block hides an interruption.
    rung.check()?;

    Ok((domains, warnings))
}

/// [`build_subdomains`] outside a call.
#[cfg(test)]
fn subdomains_of(
    design: &ReducedDesign<'_>,
    config: &LocalSolverConfig,
) -> Result<(Vec<Subdomain<BlockSolver>>, Vec<BuildWarning>), BuildError> {
    crate::report::unheard(|rung| build_subdomains(design, config, rung))
}

/// How many blocks, of `cells` cells each in ascending order, form side by side; the others form one
/// at a time beside them. What forming a block holds beside its result grows with its cells, up to a
/// few words per observation, so one small block per thread has together no more cells than
/// observations. A thread waiting on another inside a block may start one more.
fn n_small(cells: &[usize], n_obs: usize, threads: usize) -> usize {
    let at_once = |end: usize| {
        let largest = &cells[end.saturating_sub(threads)..end];
        largest
            .iter()
            .fold(0, |sum: usize, &n| sum.saturating_add(n))
    };
    let ends = 1..=cells.len();
    ends.take_while(|&end| at_once(end) <= n_obs).count()
}

/// The warnings `pair`'s unscalable components raise, from its reduction's `clamps`, or under
/// [`ScalingFailure::Error`] the error the first one does.
fn unscalable(
    pair: ChannelPair,
    clamps: &mut dyn Iterator<Item = &Clamp>,
    on_failure: ScalingFailure,
    scope: &Scope<'_, Step>,
) -> Result<Vec<BuildWarning>, BuildError> {
    let mut warnings = Vec::new();
    for clamp in clamps {
        if clamp.scaling == ScalingOutcome::Certified {
            continue;
        }
        match on_failure {
            ScalingFailure::Warn => {
                let violation = clamp.violation;
                // At debug: the caller gets it as a warning of the build.
                scope.debug(|| {
                    Note::Line(format!(
                        "domain {pair}: a component clamped to dominance, violation {violation:.2e}"
                    ))
                });
                warnings.push(BuildWarning::UnscalableComponent { pair, violation });
            }
            ScalingFailure::Error => return Err(BuildError::UnscalableComponent { pair }),
        }
    }
    Ok(warnings)
}

/// Says what a factor came to, in its subdomain's `scope`.
fn factored(inverse: &ApproxInverse, scope: &Scope<'_, Step>) {
    scope.debug(|| {
        Note::Line(format!(
            "{} vertices, {} components, nnz = {}, {}",
            inverse.n(),
            inverse.components().len(),
            inverse.nnz(),
            Bytes(inverse.bytes())
        ))
    });
}

/// `formed`'s subdomain over its vertices, `None` without a component to act on.
fn domain(
    formed: FormedPair,
    scope: &Scope<'_, Step>,
) -> Result<Option<Subdomain<BlockSolver>>, BuildError> {
    let (inverse, unknown) = formed.factor(scope)?;
    factored(&inverse, scope);
    if inverse.components().len() == 0 {
        return Ok(None);
    }
    let global = |vertex| u32::try_from(unknown(vertex)).expect("the DOF space fits u32");
    // The factor's components are disjoint blocks, so one subdomain per pair solves each alone.
    Ok(Some(Subdomain {
        dofs: (0..inverse.n()).map(global).collect(),
        solver: BlockSolver::Pair {
            inverse: Box::new(inverse),
        },
    }))
}

/// The subdomain over the channels of the level blocks `blocks` hands over, `None` without one.
/// Its local solve is each block's generalized inverse `WᵀW`: `W` the pivoted Gram–Schmidt basis
/// with `W S_gg Wᵀ = I`, so `S_gg`'s inverse on the channels it keeps and 0 on those whose residual
/// falls below the rank tolerance.
fn level_domain(
    blocks: impl FnOnce(&mut dyn FnMut(&[usize], &[f64])),
) -> Option<Subdomain<BlockSolver>> {
    let (mut dofs, mut inverses) = (Vec::new(), LevelInverses::default());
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
        dofs.extend(unknowns.iter().map(dof));
    });
    (!dofs.is_empty()).then_some(Subdomain {
        dofs,
        solver: BlockSolver::Levels(inverses),
    })
}

/// One pair's factor, its local order the factored matrix's numbering; or the level blocks.
#[derive(Clone, Serialize, Deserialize)]
pub(super) enum BlockSolver {
    Pair { inverse: Box<ApproxInverse> },
    Levels(LevelInverses),
    Shared(shared::SharedSolver),
}

/// The level blocks' inverses: block `b` on local slots `offsets[b]..offsets[b + 1]`, its `k × k`
/// row-major inverse next in `inverses`, each block at least one wide. [`push`](Self::push) holds
/// that shape, for the build and for decoded bytes alike.
#[derive(Clone, Serialize, Deserialize)]
#[serde(try_from = "LevelInversesWire")]
pub(super) struct LevelInverses {
    offsets: Vec<u32>,
    inverses: Vec<f64>,
    /// The widest block.
    #[serde(skip)]
    widest: usize,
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
            widest: 0,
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
        self.widest = self.widest.max(k);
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

    /// `x ← blockdiag(inverses) x` on `K` columns, a block at a time through `stack`.
    fn solve<const K: usize>(&self, x: &mut [[f64; K]], stack: &mut MemStack) {
        for (slots, block) in self.blocks() {
            let k = slots.len();
            let x = &mut x[slots];
            let (y, _) = stack.collect(block.chunks_exact(k).map(|row| {
                // From -0.0, the additive identity, as a sum of floats starts.
                (row.iter().zip(&*x)).fold([-0.0; K], |sum, (a, x)| {
                    std::array::from_fn(|c| sum[c] + a * x[c])
                })
            }));
            x.copy_from_slice(&y);
        }
    }
}

/// How the level blocks split more columns than they solve at once.
const PACKING: Packing = Packing::exact();

impl LocalSolver for BlockSolver {
    fn n_local(&self) -> usize {
        match self {
            Self::Pair { inverse } => inverse.n(),
            Self::Levels(levels) => levels.n_local(),
            Self::Shared(shared) => shared.lift.len(),
        }
    }

    fn scratch(&self, width: usize, threads: Threads) -> StackReq {
        match self {
            Self::Pair { inverse } => inverse.pack_scratch(width, threads),
            Self::Levels(levels) => {
                pack_scratch::<f64>(levels.n_local(), width, PACKING, |width| {
                    StackReq::new::<f64>(levels.widest * width)
                })
            }
            Self::Shared(shared) => shared.scratch(width, threads),
        }
    }

    fn solve_local(
        &self,
        mut x: PackMut,
        threads: Threads,
        stack: &mut MemStack,
    ) -> Result<(), LocalSolveError> {
        let failed = |e: ApplyError| LocalSolveError::BackendFailed {
            context: "BlockSolver::solve_local",
            message: e.to_string(),
        };
        match self {
            Self::Pair { inverse } => (inverse.apply_with(&mut x, threads, stack)).map_err(failed),
            Self::Shared(shared) => shared.solve(x, threads, stack).map_err(failed),
            Self::Levels(levels) => by_packs(&mut x, PACKING, stack, |x, stack| {
                with_width!(x.width(), K => levels.solve::<K>(x.into_rows(), stack));
                Ok(())
            }),
        }
    }

    fn inner_parallelism_work_estimate(&self) -> usize {
        match self {
            Self::Pair { inverse } => inverse.n_steps(),
            Self::Shared(shared) => shared.inverse.n_steps(),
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
            subdomains_of(&design, &LocalSolverConfig::default()).expect("plain domains build");
        // 3 factor pairs; each pair may produce multiple components
        assert!(domains.len() >= 3);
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
        let (domains, _) = subdomains_of(&design, &LocalSolverConfig::default()).expect("domains");
        let [domain] = &domains[..] else {
            panic!("one subdomain per pair, got {}", domains.len())
        };
        // The workers' slopes are the only unknowns.
        assert_eq!(domain.dofs, (0..5).collect::<Vec<u32>>());
        let mut x = vec![1.0; 5];
        let mut buffer = MemBuffer::new(domain.solver.scratch(1, Threads::All));
        domain
            .solver
            .solve_local((&mut x).into(), Threads::All, MemStack::new(&mut buffer))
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
        assert_eq!((levels.n_local(), levels.widest), (3, 2));
    }

    /// The level solve applies each block's inverse where it has full rank (how-it-works 6.4's F1
    /// block), and on a singular one a generalized inverse `X`, `S X S = S`, 0 on the channel the
    /// basis drops; nothing crosses between blocks.
    #[test]
    fn level_solve_inverts_each_block() {
        use schwarz_precond::MemBuffer;
        use std::array::from_fn;
        let (full, singular) = ([1.0, -0.426, -0.426, 0.455], [1.0, 1.0, 1.0, 1.0]);
        let domain = level_domain(|block| {
            block(&[0, 1], &full);
            block(&[2, 3], &singular);
        })
        .expect("two blocks");
        let mut buffer = MemBuffer::new(domain.solver.scratch(12, Threads::All));
        // The map applied to the identity three times over: `x[i][j]` is its entry `(i, j % 4)`.
        let mut x: [[f64; 12]; 4] = from_fn(|i| from_fn(|j| f64::from(i == j % 4)));
        let stack = MemStack::new(&mut buffer);
        (domain.solver)
            .solve_local((&mut x[..]).into(), Threads::All, stack)
            .expect("solve");
        assert!(x.iter().all(|x| x[..4] == x[4..8] && x[..4] == x[8..]));
        let product = |s: &[f64; 4], at: usize| -> [f64; 4] {
            let sx = |a: usize, b: usize| (0..2).map(|d| s[2 * a + d] * x[at + d][at + b]).sum();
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
            x[2..].iter().filter(|row| row[2..4] == [0.0, 0.0]).count(),
            1
        );
        assert!((0..2).all(|j| x[j][2..4] == [0.0, 0.0] && x[j + 2][..2] == [0.0, 0.0]));
    }

    #[test]
    fn test_domains_cover_all_dofs() {
        let design = make_test_design();
        let (domains, _) =
            subdomains_of(&design, &LocalSolverConfig::default()).expect("plain domains build");
        let mut covered = vec![false; design.unknowns().len()];
        for subdomain in &domains {
            for &idx in &subdomain.dofs {
                covered[idx as usize] = true;
            }
        }
        assert!(covered.iter().all(|&c| c), "Not all DOFs covered");
    }
}
