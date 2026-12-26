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

use crate::config::{ApproxSchurConfig, LocalSolverConfig, ScalingConfig, SchurMode};
use crate::design::{Channel, ChannelPair};
use crate::system::{ChannelBlock, ReducedDesign};
use crate::BuildError;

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
    /// `pair.rows`' side of `G`'s pair factor, then `pair.cols`', each checked once for all pairs.
    sides: [FactorWidth1<'p, f64>; 2],
    shape: BlockShape,
}

impl PairBlock<'_> {
    /// The vertices of its operator, which the build queues it by.
    pub(super) fn n_vertices(&self) -> usize {
        match &self.shape {
            BlockShape::Kept { rows, cols } => rows.len() + cols.len(),
            BlockShape::Complement { kept, .. } => kept.len(),
        }
    }

    /// The cells of `G`'s block, stored or not: its rows' levels times its columns'.
    pub(super) fn n_cells(&self) -> usize {
        let levels = |channel| self.design.channel_block(channel).n_levels;
        levels(self.pair.rows).saturating_mul(levels(self.pair.cols))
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

/// `channel`'s side of the pair factors it is in. Checks every observation, so call it once a channel.
fn side<'d>(design: &'d ReducedDesign<'_>, channel: Channel) -> FactorWidth1<'d, f64> {
    let block: ChannelBlock<'d> = design.channel_block(channel);
    match block.loading {
        Some(z) => FactorWidth1::valued(block.n_levels, block.levels, z),
        None => FactorWidth1::new(block.n_levels, block.levels),
    }
    .expect("levels index their term")
}

/// `G`'s block on a pair as its factor `V`, `√w_k (z_q(k) e_{a_k} + z_r(k) e_{n_q + b_k})`:
/// `G = V Vᵀ`, one column per observation, its sides channels of two terms.
fn pair_factor<'d>(
    design: &'d ReducedDesign<'_>,
    [left, right]: [FactorWidth1<'d, f64>; 2],
) -> BipartiteFactorWidth2<'d, f64> {
    match design.sqrt_weights() {
        Some(s) => BipartiteFactorWidth2::scaled(left, right, s),
        None => BipartiteFactorWidth2::new(left, right),
    }
    .expect("both sides read the same observations")
}

/// The local operators: every pair of kept channels of different terms, then every kept channel
/// with each of `e`'s. Same-term channels are orthogonal, so their block is 0.
pub(super) fn pair_blocks<'d>(design: &'d ReducedDesign<'_>) -> Vec<PairBlock<'d>> {
    let layout = design.layout();
    let kept: Vec<_> = (design.unknowns().channels(layout))
        .map(|(channel, at)| ((channel, side(design, channel)), at))
        .collect();
    let eliminated: Vec<_> = (layout.channels(design.eliminated()))
        .map(|channel| (channel, side(design, channel)))
        .collect();
    let block = |(rows, left), (cols, right), shape| PairBlock {
        pair: ChannelPair { rows, cols },
        design,
        sides: [left, right],
        shape,
    };
    let mut blocks = Vec::new();
    for (i, (q, at_rows)) in kept.iter().enumerate() {
        for (r, at_cols) in &kept[i + 1..] {
            if r.0.term != q.0.term {
                let (rows, cols) = (at_rows.clone(), at_cols.clone());
                blocks.push(block(*q, *r, BlockShape::Kept { rows, cols }));
            }
        }
    }
    for (q, at) in &kept {
        for e in &eliminated {
            let (rows, cols, side) = match e.0.term < q.0.term {
                true => (*e, *q, Side::Right),
                false => (*q, *e, Side::Left),
            };
            let kept = at.clone();
            blocks.push(block(rows, cols, BlockShape::Complement { kept, side }));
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
    admit: impl FnOnce(&mut dyn Iterator<Item = &Clamp>) -> Result<(), BuildError>,
) -> Result<FormedPair, BuildError> {
    let failed = |e: approx_chol::BuildError| BuildError::LocalSolverBuild(e.to_string());
    let PairBlock {
        design,
        sides,
        shape,
        ..
    } = block;
    let factor = pair_factor(design, sides);
    let stage = match &shape {
        BlockShape::Kept { .. } => {
            let reduced =
                Sgdd::reduce(factor, scaling, Threads::All, Control::default()).map_err(failed)?;
            admit(&mut reduced.components().filter_map(|c| c.clamp()))?;
            Stage::Kept(reduced, approx)
        }
        BlockShape::Complement { side, .. } => {
            let reduced =
                Complement::reduce_onto(factor, *side, scaling, Threads::All, Control::default())
                    .map_err(failed)?;
            admit(&mut reduced.components().filter_map(|c| c.clamp()))?;
            let formed = reduced.form(approx, Threads::All, Control::default());
            Stage::Complement(formed.map_err(failed)?)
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
