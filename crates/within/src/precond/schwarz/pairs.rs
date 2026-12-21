//! Schwarz's pair subdomains: which cross-term channel pairs of `G` it takes, and how each is
//! brought to an approximate inverse (reduced to dominance, complemented onto the kept channel
//! where the pair holds one of `e`'s, factored), from `G`'s pair factor over the system's channel
//! blocks of `D̃`.

use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use approx_chol::input::{BipartiteFactorWidth2, FactorWidth1, Side};
use approx_chol::{
    ApproxInverse, Build, Clamp, Complement, Config, FormedComplement, ScalingPolicy, Sgdd, Threads,
};

use crate::config::{ApproxSchurConfig, LocalSolverConfig, ScalingConfig, SchurMode};
use crate::design::{Channel, ChannelPair};
use crate::system::{ChannelBlock, ReducedDesign};
use crate::{BuildError, Step};
use inflight::{
    Closed, Control, Ended, Interrupting, Level, Listen, Opened, Progress, Scope, Work,
};

/// approx-chol's error as within's: its interruption carried out as within's own.
fn failed(e: approx_chol::BuildError) -> BuildError {
    match e.interruption() {
        Some(reason) => BuildError::Interrupted(reason),
        None => BuildError::LocalSolverBuild(e.to_string()),
    }
}

/// One call of approx-chol's as `vertices` of the build's count: the count moves by the share of
/// its own vertices the call has counted, and by the rest once the call completes.
struct Counted<'w> {
    count: Work<'w, Step>,
    vertices: u64,
    moved: AtomicU64,
}

impl Counted<'_> {
    // The call has done `vertices` of its own; calls report from any thread.
    fn reach(&self, vertices: u64) {
        let moved = self.moved.fetch_max(vertices, Ordering::Relaxed);
        if vertices > moved {
            self.count.advance((vertices - moved) as usize);
        }
    }
}

/// Hears the call's root, which counts the call's vertices, and nothing inside it.
impl Listen<Build> for Counted<'_> {
    fn open(&self, _: &Build) -> Opened<'_, Build> {
        Opened::With(Box::new(Root(self)))
    }
    fn hears(&self, _: Level) -> bool {
        false
    }
}

struct Root<'c, 'w>(&'c Counted<'w>);

impl Listen<Build> for Root<'_, '_> {
    fn open(&self, _: &Build) -> Opened<'_, Build> {
        Opened::Skip
    }
    fn progress(&self, Progress { done, total }: Progress) {
        if let Some(total) = total.filter(|&total| total > 0) {
            let share = u128::from(self.0.vertices) * u128::from(done.min(total));
            self.0.reach((share / u128::from(total)) as u64);
        }
    }
    fn hears(&self, _: Level) -> bool {
        false
    }
    fn closed(&self, closed: Closed) {
        if closed.ended == Ended::Completed {
            self.0.reach(self.0.vertices);
        }
    }
}

/// `call` of approx-chol's inside `scope`, counted as `vertices` of `count`.
fn counted<R>(
    scope: &Scope<'_, Step>,
    count: Work<'_, Step>,
    vertices: usize,
    call: impl FnOnce(Control<'_, Build>) -> Result<R, approx_chol::BuildError>,
) -> Result<R, BuildError> {
    let counted = Counted {
        count,
        vertices: vertices as u64,
        moved: AtomicU64::new(0),
    };
    scope
        .nest(|control| {
            call(Control::new(
                control.interrupt(),
                &(control.listen(), &counted),
            ))
        })
        .map_err(failed)
}

/// Whether `G` has a pair block, hence a local operator: two terms, each kept channel pairing
/// with `e`'s.
pub(in crate::precond) fn has_pair_blocks(design: &ReducedDesign<'_>) -> bool {
    design.layout().n_terms() >= 2
}

/// `config`'s certification policy for the dominance scaling; an error where its tolerance is out
/// of range.
pub(in crate::precond) fn scaling_policy(
    config: &LocalSolverConfig,
) -> Result<approx_chol::ScalingPolicy, BuildError> {
    let ScalingConfig {
        tolerance,
        max_iterations,
        ..
    } = config.scaling;
    approx_chol::ScalingPolicy::new(tolerance, max_iterations)
        .ok_or(BuildError::InvalidScalingTolerance { value: tolerance })
}

/// `config` as approx-chol's factorization configuration.
pub(super) fn factor_config(config: &LocalSolverConfig) -> approx_chol::Config {
    // `split_merge: None` and a split of `1` are standard AC; a count above one is AC2.
    let sampling = |copies: Option<NonZeroU32>| approx_chol::Sampling::CliqueTree {
        copies: copies.unwrap_or(NonZeroU32::MIN),
    };
    approx_chol::Config {
        seed: config.approx_chol.seed,
        sampling: sampling(config.approx_chol.split_merge.and_then(NonZeroU32::new)),
        // A frustrated component above the dense threshold goes through its Gremban cover (exact by
        // A.11): the route within has always taken, now named here rather than taken as a default.
        frustrated: approx_chol::FrustratedRoute::Cover(approx_chol::CoverSurplus::Auto),
        exact_max_dim: config.dense_threshold,
        complement: match config.schur {
            SchurMode::Approximate(ApproxSchurConfig { split }) => {
                approx_chol::SchurMode::Approximate {
                    sampling: sampling(Some(split)),
                }
            }
            SchurMode::Exact => approx_chol::SchurMode::Exact,
        },
    }
}

/// A local operator on the channel pair `pair` of two terms, from `G`'s pair factor `V`. Two kept
/// channels `q, r` get `G_qr`: `S`'s block there without `e`'s Schur term `G_qe G_ee⁻¹ G_er`. A
/// kept channel `q` with one of `e`'s, `c`, gets `G_qc`'s complement onto `q`: `Δ_q` less `c`'s
/// share of that term.
pub(super) struct PairBlock<'p> {
    pub(super) pair: ChannelPair,
    /// `G`'s block on `pair`: `G = V Vᵀ`, one column per observation.
    factor: BipartiteFactorWidth2<'p, f64>,
    /// The vertices of `factor`'s graph: both channels' levels.
    graph: usize,
    shape: BlockShape,
}

impl PairBlock<'_> {
    /// The vertices of its operator, which the build queues it by.
    pub(super) fn n_vertices(&self) -> usize {
        self.shape.n_vertices()
    }

    /// What its build counts, as approx-chol's calls that build it count their own work: its
    /// graph's vertices for the reduction, again for a complement's forming, and its operator's
    /// for the factor.
    pub(super) fn counted(&self) -> usize {
        let forming = match self.shape {
            BlockShape::Kept { .. } => 0,
            BlockShape::Complement { .. } => self.graph,
        };
        self.graph + forming + self.shape.n_vertices()
    }
}

/// Which operator a pair block is, `G`'s block or its complement, and where its vertices sit
/// among the unknowns.
enum BlockShape {
    /// Both channels kept: `G`'s block itself, its vertices the rows' slots, then the columns'.
    Kept {
        rows: Range<usize>,
        cols: Range<usize>,
    },
    /// One channel is `e`'s: `G`'s block complemented onto the kept channel, which is on `side`
    /// of the factor; its vertices are that channel's slots.
    Complement { kept: Range<usize>, side: Side },
}

impl BlockShape {
    fn n_vertices(&self) -> usize {
        match self {
            Self::Kept { rows, cols } => rows.len() + cols.len(),
            Self::Complement { kept, .. } => kept.len(),
        }
    }

    /// The unknown at vertex `vertex` of the block's operator.
    fn unknown(&self, vertex: usize) -> usize {
        match self {
            Self::Kept { rows, .. } if vertex < rows.len() => rows.start + vertex,
            Self::Kept { rows, cols } => cols.start + vertex - rows.len(),
            Self::Complement { kept, .. } => kept.start + vertex,
        }
    }
}

/// `pair`'s block of `G` as its factor `V`, `√w_k (z_q(k) e_{a_k} + z_r(k) e_{n_q + b_k})`:
/// left `pair.rows`, right `pair.cols`, channels of two terms; and the vertices of its graph.
fn pair_factor<'d>(
    design: &'d ReducedDesign<'_>,
    pair: ChannelPair,
) -> (BipartiteFactorWidth2<'d, f64>, usize) {
    let side = |block: ChannelBlock<'d>| {
        match block.loading {
            Some(z) => FactorWidth1::valued(block.n_levels, block.levels, z),
            None => FactorWidth1::new(block.n_levels, block.levels),
        }
        .expect("levels index their term")
    };
    let (rows, cols) = (
        design.channel_block(pair.rows),
        design.channel_block(pair.cols),
    );
    let graph = rows.n_levels + cols.n_levels;
    let factor = match design.sqrt_weights() {
        Some(s) => BipartiteFactorWidth2::scaled(side(rows), side(cols), s),
        None => BipartiteFactorWidth2::new(side(rows), side(cols)),
    }
    .expect("both sides read the same observations");
    (factor, graph)
}

/// The local operators: every pair of kept channels of different terms, then every kept channel
/// with each of `e`'s. Same-term channels are orthogonal, so their block is 0.
pub(super) fn pair_blocks<'d>(design: &'d ReducedDesign<'_>) -> Vec<PairBlock<'d>> {
    let layout = design.layout();
    let channels: Vec<(Channel, Range<usize>)> = design.unknowns().channels(layout).collect();
    let block = |pair, shape| {
        let (factor, graph) = pair_factor(design, pair);
        PairBlock {
            pair,
            factor,
            graph,
            shape,
        }
    };
    let mut blocks = Vec::new();
    for (i, (rows, at_rows)) in channels.iter().enumerate() {
        for (cols, at_cols) in &channels[i + 1..] {
            if cols.term != rows.term {
                let pair = ChannelPair {
                    rows: *rows,
                    cols: *cols,
                };
                let (rows, cols) = (at_rows.clone(), at_cols.clone());
                blocks.push(block(pair, BlockShape::Kept { rows, cols }));
            }
        }
    }
    for (channel, at) in &channels {
        for e in layout.channels(design.eliminated()) {
            let (pair, side) = if e.term < channel.term {
                let (rows, cols) = (e, *channel);
                (ChannelPair { rows, cols }, Side::Right)
            } else {
                let (rows, cols) = (*channel, e);
                (ChannelPair { rows, cols }, Side::Left)
            };
            let kept = at.clone();
            blocks.push(block(pair, BlockShape::Complement { kept, side }));
        }
    }
    blocks
}

/// `block`'s operator brought, on every thread, to where only its factor is left: reduced to
/// dominance, then, once `admit` accepts the components the reduction clamped, a complement
/// formed onto its kept channel, its coupling to `e`'s channel and its fill freed.
pub(super) fn form(
    block: PairBlock<'_>,
    approx: Config,
    scaling: ScalingPolicy,
    scope: &Scope<'_, Step>,
    count: Work<'_, Step>,
    admit: impl FnOnce(&mut dyn Iterator<Item = &Clamp>) -> Result<(), BuildError>,
) -> Result<FormedPair, BuildError> {
    let PairBlock {
        factor,
        graph,
        shape,
        ..
    } = block;
    let stage = match &shape {
        BlockShape::Kept { .. } => {
            let reduced = counted(scope, count, graph, |control| {
                Sgdd::reduce(factor, scaling, Threads::All, control)
            })?;
            admit(&mut reduced.components().filter_map(|c| c.clamp()))?;
            Stage::Kept(reduced, approx)
        }
        BlockShape::Complement { side, .. } => {
            let reduced = counted(scope, count, graph, |control| {
                Complement::reduce_onto(factor, *side, scaling, Threads::All, control)
            })?;
            admit(&mut reduced.components().filter_map(|c| c.clamp()))?;
            let formed = counted(scope, count, graph, |control| {
                reduced.form(approx, Threads::All, control)
            })?;
            Stage::Complement(formed)
        }
    };
    Ok(FormedPair { shape, stage })
}

/// A [`PairBlock`] formed: only its factor left to build.
pub(super) struct FormedPair {
    shape: BlockShape,
    stage: Stage,
}

/// What a formed pair has left to factor.
enum Stage {
    /// A kept pair's reduction, and the configuration it factors under.
    Kept(Sgdd, Config),
    Complement(FormedComplement),
}

impl FormedPair {
    /// Its approximate inverse, bit for bit the one forming and factoring in one call makes, and
    /// the unknown at each of its vertices.
    pub(super) fn factor(
        self,
        scope: &Scope<'_, Step>,
        count: Work<'_, Step>,
    ) -> Result<(ApproxInverse, impl Fn(usize) -> usize), BuildError> {
        let (vertices, shape) = (self.shape.n_vertices(), self.shape);
        let inverse = match self.stage {
            Stage::Kept(reduced, approx) => counted(scope, count, vertices, |control| {
                reduced.factor(approx, Threads::All, control)
            }),
            Stage::Complement(formed) => counted(scope, count, vertices, |control| {
                formed.factor(Threads::All, control)
            }),
        }?;
        Ok((inverse, move |vertex| shape.unknown(vertex)))
    }
}
