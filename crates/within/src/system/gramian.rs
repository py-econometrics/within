//! What the preconditioners read of `S = A_rᵀA_r = G_kk − G_ke G_ee⁻¹ G_ek`: `diag(S)` from
//! `A_r`'s columns, local operators approximating its blocks from `G`'s pair factors, and its
//! level blocks.

use std::ops::Range;

use approx_chol::input::{BipartiteFactorWidth2, FactorWidth1, Side};
use approx_chol::{
    ApproxInverse, Clamp, Complement, Config, FormedComplement, ScalingPolicy, Sgdd, Threads,
};

use super::{ReducedDesign, SplitDesign, TermBlock};
use crate::design::{Channel, ChannelPair};
use crate::BuildError;

/// What the preconditioners read of `S`: `diag(S)`, local operators on its channel pairs, each
/// built from a pair block of `G = D̃ᵀ W D̃`, and its level blocks.
#[derive(Clone, Copy)]
pub(crate) struct Gramian<'p> {
    design: &'p ReducedDesign<'p>,
}

/// A local operator on the channel pair `pair` of two terms, from `G`'s pair factor `V`. Two kept
/// channels `q, r` get `G_qr`: `S`'s block there without `e`'s Schur term `G_qe G_ee⁻¹ G_er`. A
/// kept channel `q` with one of `e`'s, `c`, gets `G_qc`'s complement onto `q`: `Δ_q` less `c`'s
/// share of that term.
pub(crate) struct PairBlock<'p> {
    pub(crate) pair: ChannelPair,
    /// `G`'s block on `pair`: `G = V Vᵀ`, one column per observation.
    factor: BipartiteFactorWidth2<'p, f64>,
    shape: BlockShape,
}

impl PairBlock<'_> {
    /// The vertices of its operator, which the build queues it by.
    pub(crate) fn n_vertices(&self) -> usize {
        match &self.shape {
            BlockShape::Kept { rows, cols } => rows.len() + cols.len(),
            BlockShape::Complement { kept, .. } => kept.len(),
        }
    }

    /// `G`'s block brought, on every thread, to where only its factor is left: reduced to
    /// dominance, then, once `admit` accepts the components the reduction clamped, a complement
    /// formed onto its kept channel, its coupling to `e`'s channel and its fill freed.
    pub(crate) fn form(
        self,
        approx: Config,
        scaling: ScalingPolicy,
        admit: impl FnOnce(&mut dyn Iterator<Item = &Clamp>) -> Result<(), BuildError>,
    ) -> Result<FormedPair, BuildError> {
        let failed = |e: approx_chol::BuildError| BuildError::LocalSolverBuild(e.to_string());
        let stage = match &self.shape {
            BlockShape::Kept { .. } => {
                let reduced = Sgdd::reduce(self.factor, scaling, Threads::All).map_err(failed)?;
                admit(&mut reduced.clamps().map(|c| c.clamp()))?;
                Stage::Kept(reduced, approx)
            }
            BlockShape::Complement { side, .. } => {
                let reduced = Complement::reduce_onto(self.factor, *side, scaling, Threads::All)
                    .map_err(failed)?;
                admit(&mut reduced.clamps().map(|c| c.clamp()))?;
                Stage::Complement(reduced.form(approx, Threads::All))
            }
        };
        Ok(FormedPair {
            shape: self.shape,
            stage,
        })
    }
}

/// A [`PairBlock`] formed: only its factor left to build.
pub(crate) struct FormedPair {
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
    pub(crate) fn factor(self) -> (ApproxInverse, impl Fn(usize) -> usize) {
        let inverse = match self.stage {
            Stage::Kept(reduced, approx) => reduced.factor(approx, Threads::All),
            Stage::Complement(formed) => formed.factor(Threads::All),
        };
        let shape = self.shape;
        (inverse, move |vertex| shape.unknown(vertex))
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

impl<'p> Gramian<'p> {
    pub(crate) fn new(design: &'p ReducedDesign<'p>) -> Self {
        Self { design }
    }

    /// `S`'s order: the unknowns, which the preconditioners map.
    pub(crate) fn n(&self) -> usize {
        self.design.unknowns().len()
    }

    /// Whether `G` has a pair block, hence a local operator: two terms, each kept channel pairing
    /// with `e`'s.
    pub(crate) fn has_pair_blocks(&self) -> bool {
        self.design.layout().n_terms() >= 2
    }

    /// `diag(S)` over the unknowns: each kept column's norm less its projection onto `e`'s span;
    /// 0 on a column the elimination absorbs.
    pub(crate) fn diagonal(&self) -> Vec<f64> {
        self.design.diag_s.values().to_vec()
    }

    /// The local operators: every pair of kept channels of different terms, then every kept
    /// channel with each of `e`'s. Same-term channels are orthogonal, so their block is 0.
    pub(crate) fn pair_blocks(&self) -> Vec<PairBlock<'p>> {
        let layout = self.design.layout();
        let channels: Vec<(Channel, Range<usize>)> =
            self.design.unknowns().channels(layout).collect();
        let mut blocks = Vec::new();
        for (i, (rows, at_rows)) in channels.iter().enumerate() {
            for (cols, at_cols) in &channels[i + 1..] {
                if cols.term != rows.term {
                    let pair = ChannelPair {
                        rows: *rows,
                        cols: *cols,
                    };
                    let (rows, cols) = (at_rows.clone(), at_cols.clone());
                    blocks.push(self.block(pair, BlockShape::Kept { rows, cols }));
                }
            }
        }
        for (channel, at) in &channels {
            for e in layout.channels(self.design.split.eliminated()) {
                let (pair, side) = if e.term < channel.term {
                    let (rows, cols) = (e, *channel);
                    (ChannelPair { rows, cols }, Side::Right)
                } else {
                    let (rows, cols) = (*channel, e);
                    (ChannelPair { rows, cols }, Side::Left)
                };
                let kept = at.clone();
                blocks.push(self.block(pair, BlockShape::Complement { kept, side }));
            }
        }
        blocks
    }

    /// `S`'s level blocks `S_gg` over each live channel of every level of the kept terms with
    /// more than one channel; `None` without one. A channel is live where `diag(S)` is positive.
    pub(crate) fn level_blocks(&self) -> Option<LevelBlocks> {
        let (terms, n_pairs) = self.design.split.level_terms();
        if terms.is_empty() {
            return None;
        }
        let mut cross = vec![0.0; n_pairs];
        self.design.split.dynamic().level_cross(&terms, &mut cross);
        let diag = self.design.diag_s.values();
        let mut blocks = LevelBlocks {
            indices: Vec::new(),
            offsets: vec![0],
            values: Vec::new(),
        };
        let mut live = Vec::new();
        for t in &terms {
            for level in 0..t.n_levels {
                live.clear();
                live.extend((0..t.width).filter(|&c| diag[t.unknown(level, c)] > 0.0));
                for &c in &live {
                    for &c2 in &live {
                        blocks.values.push(match c.cmp(&c2) {
                            std::cmp::Ordering::Equal => diag[t.unknown(level, c)],
                            std::cmp::Ordering::Less => cross[t.pair(level, c, c2)],
                            std::cmp::Ordering::Greater => cross[t.pair(level, c2, c)],
                        });
                    }
                }
                let dof = |c| u32::try_from(t.unknown(level, c)).expect("the DOF space fits u32");
                blocks.indices.extend(live.iter().map(|&c| dof(c)));
                let end = u32::try_from(blocks.indices.len()).expect("the DOF space fits u32");
                if end > *blocks.offsets.last().expect("offsets start at 0") {
                    blocks.offsets.push(end);
                }
            }
        }
        (!blocks.indices.is_empty()).then_some(blocks)
    }

    /// `pair`'s block of `G` as its factor `V`, `√w_k (z_q(k) e_{a_k} + z_r(k) e_{n_q + b_k})`.
    fn block(&self, pair: ChannelPair, shape: BlockShape) -> PairBlock<'p> {
        let (rows, cols) = (
            self.design.split.term(pair.rows.term),
            self.design.split.term(pair.cols.term),
        );
        fn side<'p>(term: &TermBlock<'p>, column: usize) -> FactorWidth1<'p, f64> {
            let (n, levels) = (term.layout().n_levels(), term.levels());
            match term.loading(column) {
                Some(z) => FactorWidth1::valued(n, levels, z),
                None => FactorWidth1::new(n, levels),
            }
            .expect("levels index their term")
        }
        let (left, right) = (side(&rows, pair.rows.column), side(&cols, pair.cols.column));
        let factor = match self.design.split.weights.sqrt() {
            Some(s) => BipartiteFactorWidth2::scaled(left, right, s),
            None => BipartiteFactorWidth2::new(left, right),
        }
        .expect("both sides read the same observations");
        PairBlock {
            pair,
            factor,
            shape,
        }
    }
}

/// `diag(S) = diag(A_rᵀA_r)` per unknown, 0 on a column the elimination absorbs, and a floor under
/// `‖A_r‖₂` that survives the cancellation in it.
pub(super) struct SchurDiagonal {
    values: Vec<f64>,
    floor: f64,
}

impl SchurDiagonal {
    /// `diag(S)_j = Σ_l (‖a_{j,l}‖² − Σ_c (a_{c,l}ᵀ a_j)² / g_{c,l})` over `e`'s levels `l`: each
    /// level's part of `a_j` less its energy in that level's span, 0 within its
    /// [`rounding_slack`](super::blocks::rounding_slack).
    pub(super) fn of(design: &SplitDesign<'_>) -> Self {
        let n = design.unknowns().len();
        let mut energies = vec![0.0; 2 * n];
        design.dynamic().column_energies(&mut energies);
        let floor = energies[n..].iter().fold(0.0f64, |m, &d| m.max(d)).sqrt();
        energies.truncate(n);
        energies.shrink_to_fit();
        Self {
            values: energies,
            floor,
        }
    }

    pub(super) fn values(&self) -> &[f64] {
        &self.values
    }

    /// `√max_j` of column `j`'s energy less its slack: `≤ ‖A_r e_j‖ ≤ ‖A_r‖₂` while the rounding
    /// stays inside the slack, where a near-absorbed column's own `diag(S)` may not.
    pub(super) fn floor(&self) -> f64 {
        self.floor
    }
}

/// `S`'s level blocks, one after another: block `b` is `S` on
/// `indices[offsets[b]..offsets[b + 1]]`, `k × k` and row-major in `values` after the `Σ k²` of the
/// blocks before it.
pub(crate) struct LevelBlocks {
    pub(crate) indices: Vec<u32>,
    pub(crate) offsets: Vec<u32>,
    pub(crate) values: Vec<f64>,
}
