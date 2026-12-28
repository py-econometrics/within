//! Schwarz's pair subdomains: which cross-term channel pairs of `G` it takes, and how each is
//! brought to an approximate inverse (reduced to dominance, complemented onto the kept channel
//! where the pair holds one of `e`'s, factored), from `G`'s pair factor over the system's channel
//! blocks of `D̃`.

use std::num::NonZeroU32;
use std::ops::Range;

use approx_chol::input::{BipartiteFactorWidth2, FactorWidth1, Side};
use approx_chol::{
    ApproxInverse, Clamp, Complement, Config, FormedComplement, ScalingPolicy, Sgdd, Threads,
};
use rayon::prelude::*;

use crate::config::{ApproxSchurConfig, LocalSolverConfig, ScalingConfig, SchurMode};
use crate::design::{Channel, ChannelPair};
use crate::system::{ChannelBlock, ReducedDesign};
use crate::{BuildError, BuildWarning, Step};
use inflight::{Interrupting, Scope};

/// approx-chol's error as within's: its interruption carried out as within's own.
fn failed(e: approx_chol::BuildError) -> BuildError {
    match e.interruption() {
        Some(reason) => BuildError::Interrupted(reason),
        None => BuildError::LocalSolverBuild(e.to_string()),
    }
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
    design: &'p ReducedDesign<'p>,
    /// `pair.rows`' side of its factor, then `pair.cols`'.
    sides: [FactorWidth1<'p, f64>; 2],
    shape: BlockShape,
}

impl<'p> PairBlock<'p> {
    /// The block of two terms over a covariate they share, a column of it each. Its vertices are their
    /// kept levels, not unknowns.
    pub(super) fn shared(
        design: &'p ReducedDesign<'p>,
        terms: [usize; 2],
        columns: &'p [Vec<f64>; 2],
    ) -> Self {
        let [rows, cols] = terms.map(|term| Channel { term, column: 0 });
        let levels = |k: usize| 0..design.layout().term(terms[k]).n_levels();
        let side = |channel, column: usize| {
            let block = design.channel_block(channel);
            FactorWidth1::valued(block.n_levels, block.levels, &columns[column])
                .expect("levels index their term, entries in range")
        };
        let complement = |kept, side| BlockShape::Complement { kept, side };
        let shape = match terms.map(|term| term == design.eliminated()) {
            [true, _] => complement(levels(1), Side::Right),
            [_, true] => complement(levels(0), Side::Left),
            _ => BlockShape::Kept {
                rows: levels(0),
                cols: levels(1),
            },
        };
        Self {
            pair: ChannelPair { rows, cols },
            design,
            sides: [side(rows, 0), side(cols, 1)],
            shape,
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
#[derive(Clone, Copy)]
struct ChannelSide<'p> {
    channel: Channel,
    side: FactorWidth1<'p, f64>,
}

impl<'p> ChannelSide<'p> {
    /// Checks every observation, so made once per channel, not per pair.
    fn new(design: &'p ReducedDesign<'_>, channel: Channel) -> Self {
        let block: ChannelBlock<'p> = design.channel_block(channel);
        let side = match block.loading {
            Some(z) => FactorWidth1::valued(block.n_levels, block.levels, z),
            None => FactorWidth1::new(block.n_levels, block.levels),
        }
        .expect("levels index their term, entries in range");
        Self { channel, side }
    }
}

/// The local operators: every pair of kept channels of different terms, then every kept channel
/// with each of `e`'s. Same-term channels are orthogonal, so their block is 0.
pub(super) fn pair_blocks<'d>(design: &'d ReducedDesign<'_>) -> Vec<PairBlock<'d>> {
    let layout = design.layout();
    let sides = |channels: Vec<Channel>| -> Vec<ChannelSide<'d>> {
        let sides = channels.into_par_iter();
        sides.map(|c| ChannelSide::new(design, c)).collect()
    };
    let (channels, at): (Vec<_>, Vec<_>) = design.unknowns().channels(layout).unzip();
    let kept: Vec<_> = sides(channels).into_iter().zip(at).collect();
    let eliminated = sides(layout.channels(design.eliminated()).collect());
    let block = |rows: &ChannelSide<'d>, cols: &ChannelSide<'d>, shape| PairBlock {
        pair: ChannelPair {
            rows: rows.channel,
            cols: cols.channel,
        },
        design,
        sides: [rows.side, cols.side],
        shape,
    };
    let mut blocks = Vec::new();
    for (i, (q, at_rows)) in kept.iter().enumerate() {
        for (r, at_cols) in &kept[i + 1..] {
            if r.channel.term != q.channel.term {
                let (rows, cols) = (at_rows.clone(), at_cols.clone());
                blocks.push(block(q, r, BlockShape::Kept { rows, cols }));
            }
        }
    }
    for (q, at) in &kept {
        for e in &eliminated {
            let (rows, cols, side) = match e.channel.term < q.channel.term {
                true => (e, q, Side::Right),
                false => (q, e, Side::Left),
            };
            let kept = at.clone();
            blocks.push(block(rows, cols, BlockShape::Complement { kept, side }));
        }
    }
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
    scope: &Scope<'_, Step>,
    admit: impl FnOnce(&mut dyn Iterator<Item = &Clamp>) -> Result<Vec<BuildWarning>, BuildError>,
) -> Result<(FormedPair, Vec<BuildWarning>), BuildError> {
    let factor = block.factor();
    let shape = block.shape;
    let (stage, warnings) = match &shape {
        BlockShape::Kept { .. } => {
            let reduced = scope
                .nest(|control| Sgdd::reduce(factor, scaling, Threads::All, control))
                .map_err(failed)?;
            let warnings = admit(&mut reduced.components().filter_map(|c| c.clamp()))?;
            (Stage::Kept(reduced, approx), warnings)
        }
        BlockShape::Complement { side, .. } => {
            let reduced = scope
                .nest(|control| {
                    Complement::reduce_onto(factor, *side, scaling, Threads::All, control)
                })
                .map_err(failed)?;
            let warnings = admit(&mut reduced.components().filter_map(|c| c.clamp()))?;
            let formed = scope
                .nest(|control| reduced.form(approx, Threads::All, control))
                .map_err(failed)?;
            (Stage::Complement(formed), warnings)
        }
    };
    Ok((FormedPair { shape, stage }, warnings))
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
    /// the unknown at each of its vertices, which `scope` counts as they are factored.
    pub(super) fn factor(
        self,
        scope: &Scope<'_, Step>,
    ) -> Result<(ApproxInverse, impl Fn(usize) -> usize), BuildError> {
        // The scope's own work, so the scope counts its vertices.
        let inverse = scope
            .nest_inline(|control| match self.stage {
                Stage::Kept(reduced, approx) => reduced.factor(approx, Threads::All, control),
                Stage::Complement(formed) => formed.factor(Threads::All, control),
            })
            .map_err(failed)?;
        let shape = self.shape;
        Ok((inverse, move |vertex| shape.unknown(vertex)))
    }
}
