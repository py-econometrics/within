//! Schwarz's pair subdomains: which cross-term channel pairs of `G` it takes, and how each is
//! brought to an approximate inverse (reduced to dominance, complemented onto the kept channel
//! where the pair holds one of `e`'s, factored), from `G`'s pair factor over the system's channel
//! blocks of `D̃`.

use std::num::NonZeroU32;
use std::ops::Range;

use approx_chol::input::{BipartiteFactorWidth2, FactorWidth1, Side};
use approx_chol::{
    ApproxInverse, Clamp, Complement, Config, Control, FormedComplement, ScalingPolicy, Sgdd,
    Threads,
};
use rayon::prelude::*;

use crate::config::{ApproxSchurConfig, LocalSolverConfig, ScalingConfig, SchurMode};
use crate::design::{Channel, ChannelPair};
use crate::system::{ChannelBlock, ReducedDesign, SharedCovariate};
use crate::{BuildError, BuildWarning};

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
    design: &'p ReducedDesign<'p>,
    /// `pair.rows`' side of its factor, then `pair.cols`'.
    sides: [FactorWidth1<'p, f64>; 2],
    shape: BlockShape,
    /// The covariate it is over, if not over `pair`'s own columns.
    pub(super) shared: Option<&'p SharedCovariate>,
}

impl<'p> PairBlock<'p> {
    /// The block of two terms' sides, at most one of them `e`'s.
    fn new(design: &'p ReducedDesign<'p>, q: &ChannelSide<'p>, r: &ChannelSide<'p>) -> Self {
        let in_order = q.channel.term < r.channel.term;
        let (rows, cols) = if in_order { (q, r) } else { (r, q) };
        let complement = |kept, side| BlockShape::Complement { kept, side };
        let shape = match (rows.at.clone(), cols.at.clone()) {
            (Some(rows), Some(cols)) => BlockShape::Kept { rows, cols },
            (Some(kept), None) => complement(kept, Side::Left),
            (None, kept) => complement(kept.expect("only one term is eliminated"), Side::Right),
        };
        let (rows, cols, sides) = (rows.channel, cols.channel, [rows.side, cols.side]);
        Self {
            pair: ChannelPair { rows, cols },
            design,
            sides,
            shape,
            shared: None,
        }
    }

    /// The block of two terms over a covariate they share, `columns` per term.
    fn over_shared(
        design: &'p ReducedDesign<'p>,
        (shared, columns): &'p (&'p SharedCovariate, [Vec<f64>; 2]),
    ) -> Self {
        let side = |k: usize| {
            let (term, column) = (shared.sides[k].0, 0);
            let channel = Channel { term, column };
            let mut unknowns = design.unknowns().channels(design.layout());
            let at = unknowns.find(|(c, _)| *c == channel).map(|(_, at)| at);
            let mut block = design.channel_block(channel);
            block.loading = Some(&columns[k]);
            ChannelSide::new(block, channel, at)
        };
        let shared = Some(*shared);
        Self {
            shared,
            ..Self::new(design, &side(0), &side(1))
        }
    }

    /// The vertices of its operator, which order the blocks that form one at a time.
    pub(super) fn n_vertices(&self) -> usize {
        match &self.shape {
            BlockShape::Kept { rows, cols } => rows.len() + cols.len(),
            BlockShape::Complement { kept, .. } => kept.len(),
        }
    }

    /// The cells of `G`'s block, stored or not, which decide whether it forms beside others: its
    /// rows' levels times its columns'.
    pub(super) fn n_cells(&self) -> usize {
        let levels = |channel: Channel| self.design.layout().term(channel.term).n_levels();
        levels(self.pair.rows).saturating_mul(levels(self.pair.cols))
    }

    /// `G`'s block on `pair` as its factor `V`, one column per observation: `G = V Vᵀ`, column `k`
    /// `√w_k (z_q(k) e_{a_k} + z_r(k) e_{n_q + b_k})`.
    fn factor(&self) -> BipartiteFactorWidth2<'p, f64> {
        let [left, right] = self.sides;
        match self.design.sqrt_weights() {
            Some(s) => BipartiteFactorWidth2::scaled(left, right, s),
            None => BipartiteFactorWidth2::new(left, right),
        }
        .expect("both sides read the same observations")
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
    /// The unknown at vertex `vertex` of the block's operator.
    fn unknown(&self, vertex: usize) -> usize {
        match self {
            Self::Kept { rows, .. } if vertex < rows.len() => rows.start + vertex,
            Self::Kept { rows, cols } => cols.start + vertex - rows.len(),
            Self::Complement { kept, .. } => kept.start + vertex,
        }
    }
}

/// A channel and its side of every pair factor it is in.
struct ChannelSide<'p> {
    channel: Channel,
    side: FactorWidth1<'p, f64>,
    /// Its slots among the unknowns; `None` for one of `e`'s.
    at: Option<Range<usize>>,
}

impl<'p> ChannelSide<'p> {
    /// Checks every observation, so made once per channel, not per pair.
    fn new(block: ChannelBlock<'p>, channel: Channel, at: Option<Range<usize>>) -> Self {
        let side = match block.loading {
            Some(z) => FactorWidth1::valued(block.n_levels, block.levels, z),
            None => FactorWidth1::new(block.n_levels, block.levels),
        }
        .expect("levels index their term");
        Self { channel, side, at }
    }
}

/// The local operators: every pair of kept channels of different terms, then every kept channel
/// with each of `e`'s, then the terms over each covariate they share. Same-term channels are
/// orthogonal, so their block is 0.
pub(super) fn pair_blocks<'d>(
    design: &'d ReducedDesign<'_>,
    shared: &'d [(&'d SharedCovariate, [Vec<f64>; 2])],
) -> Vec<PairBlock<'d>> {
    let layout = design.layout();
    let sides = |channels: Vec<(Channel, Option<Range<usize>>)>| -> Vec<ChannelSide<'d>> {
        let sides = channels.into_par_iter();
        (sides.map(|(c, at)| ChannelSide::new(design.channel_block(c), c, at))).collect()
    };
    let kept = design.unknowns().channels(layout);
    let kept = sides(kept.map(|(c, at)| (c, Some(at))).collect());
    let eliminated = layout.channels(design.eliminated());
    let eliminated = sides(eliminated.map(|c| (c, None)).collect());
    let mut blocks = Vec::new();
    for (i, q) in kept.iter().enumerate() {
        let others = kept[i + 1..].iter();
        let others = others.filter(|r| r.channel.term != q.channel.term);
        blocks.extend(others.map(|r| PairBlock::new(design, q, r)));
    }
    for q in &kept {
        blocks.extend(eliminated.iter().map(|e| PairBlock::new(design, q, e)));
    }
    blocks.extend(shared.iter().map(|s| PairBlock::over_shared(design, s)));
    blocks
}

/// `block`'s operator brought, on every thread, to where only its factor is left: reduced to
/// dominance, then, once `admit` accepts the components the reduction clamped, a complement
/// formed onto its kept channel, its coupling to `e`'s channel and its fill freed. With it, the
/// warnings `admit` raised.
pub(super) fn form(
    block: PairBlock<'_>,
    approx: Config,
    scaling: ScalingPolicy,
    admit: impl FnOnce(&mut dyn Iterator<Item = &Clamp>) -> Result<Vec<BuildWarning>, BuildError>,
) -> Result<(FormedPair<'_>, Vec<BuildWarning>), BuildError> {
    let failed = |e: approx_chol::BuildError| BuildError::LocalSolverBuild(e.to_string());
    let factor = block.factor();
    let (shape, shared) = (block.shape, block.shared);
    let (stage, warnings) = match &shape {
        BlockShape::Kept { .. } => {
            let reduced =
                Sgdd::reduce(factor, scaling, Threads::All, Control::default()).map_err(failed)?;
            let warnings = admit(&mut reduced.components().filter_map(|c| c.clamp()))?;
            (Stage::Kept(reduced, approx), warnings)
        }
        BlockShape::Complement { side, .. } => {
            let reduced =
                Complement::reduce_onto(factor, *side, scaling, Threads::All, Control::default())
                    .map_err(failed)?;
            let warnings = admit(&mut reduced.components().filter_map(|c| c.clamp()))?;
            let formed = reduced.form(approx, Threads::All, Control::default());
            (Stage::Complement(formed.map_err(failed)?), warnings)
        }
    };
    let formed = FormedPair {
        shape,
        stage,
        shared,
    };
    Ok((formed, warnings))
}

/// A [`PairBlock`] formed: only its factor left to build.
pub(super) struct FormedPair<'p> {
    shape: BlockShape,
    stage: Stage,
    pub(super) shared: Option<&'p SharedCovariate>,
}

/// What a formed pair has left to factor.
enum Stage {
    /// A kept pair's reduction, and the configuration it factors under.
    Kept(Sgdd, Config),
    Complement(FormedComplement),
}

impl FormedPair<'_> {
    /// Its approximate inverse, bit for bit the one forming and factoring in one call makes, and
    /// the unknown at each of its vertices.
    pub(super) fn factor(self) -> (ApproxInverse, impl Fn(usize) -> usize) {
        let inverse = match self.stage {
            Stage::Kept(reduced, approx) => {
                reduced.factor(approx, Threads::All, Control::default())
            }
            Stage::Complement(formed) => formed.factor(Threads::All, Control::default()),
        }
        .expect("a default control never interrupts");
        let shape = self.shape;
        (inverse, move |vertex| shape.unknown(vertex))
    }
}
