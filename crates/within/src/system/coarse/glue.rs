//! Gluing: a spell (one of `e`'s levels × one anchor level) whose Gram holds both levels'
//! directions joins them into a rigid component; each component's anchor-side gauges, normalized
//! over it, span one coarse column per channel.

use std::collections::BTreeMap;

use faer::{Mat, Side};
use rayon::prelude::*;

use super::{
    place_by_key, CoarseDecline, MUL_ADD_BLOCK, PARALLEL_MUL_ADD, PARALLEL_T_MUL, ROW_GRAIN,
};
use crate::design::Column;
use crate::system::basis::LEVEL_GROUP;
use crate::system::blocks::{row_dot, KeptTerms, RowScale};
use crate::system::operator::Absorbed;
use crate::system::term::{TermBlock, TermRow};
use crate::system::{diagonal_blocks, ReducedDesign, SplitDesign};

/// A spell glues its two levels when the pencil of its Gram with each level's diagonal block has
/// condition at most this: #607's value, from `feature/reduced-solve`.
const GLUE_RATIO: f64 = 20.0;

/// Whether a level touching `comps` of `n_comps` components is wide: its dense block of `S₀`
/// would outweigh bordering `S₀` with its `p` rows.
fn is_wide(comps: usize, p: usize, n_comps: usize) -> bool {
    (comps * p).pow(2) > 2 * p * (n_comps * p)
}

/// Whether a spell's Gram `s` holds each direction of its level's diagonal block `g`: on `g`'s
/// support, every eigenvalue of `g^{-1/2} s g^{-1/2}` is positive and within [`GLUE_RATIO`] of the
/// largest.
fn holds(s: &[f64], g: &[f64]) -> bool {
    let p = g.len();
    let support: Vec<usize> = (0..p).filter(|&q| g[q] > 0.0).collect();
    if support.is_empty() {
        return false;
    }
    // One root per side: another term's `g` may be subnormal, and `√(g_a g_b)` would underflow.
    let root: Vec<f64> = support.iter().map(|&q| g[q].sqrt()).collect();
    let k = support.len();
    let scaled = Mat::from_fn(k, k, |i, j| {
        s[support[i] * p + support[j]] / root[i] / root[j]
    });
    let Ok(eigenvalues) = scaled.self_adjoint_eigenvalues(Side::Lower) else {
        return false;
    };
    let (lo, hi) = (eigenvalues[0], eigenvalues[k - 1]);
    lo > 0.0 && hi <= GLUE_RATIO * lo
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let g = parent[parent[x as usize] as usize];
        parent[x as usize] = g;
        x = g;
    }
    x
}

/// The kept term with `e`'s columns and the most levels, the first of equals.
pub(super) struct Anchor<'p> {
    term: usize,
    block: TermBlock<'p>,
    /// Its block start among the unknowns.
    start: usize,
    /// Its diagonal blocks, level-major.
    blocks: Vec<f64>,
}

impl<'p> Anchor<'p> {
    /// The anchor term and its block start, read from the layout alone.
    pub(super) fn term(split: &SplitDesign<'_>) -> Option<(usize, usize)> {
        let layout = split.layout();
        let columns = |t: usize| {
            let term = layout.term(t);
            (0..term.n_columns()).map(move |c| term.column(c))
        };
        let e = split.eliminated();
        let (mut best, mut levels) = (None, 0);
        for (t, at) in split.unknowns().blocks() {
            let n = layout.term(t).n_levels();
            if columns(t).eq(columns(e)) && (best.is_none() || n > levels) {
                (best, levels) = (Some((t, at.start)), n);
            }
        }
        best
    }

    fn find(split: &'p SplitDesign<'_>) -> Option<Self> {
        let (term, start) = Self::term(split)?;
        Some(Self {
            term,
            block: split.term(term),
            start,
            blocks: diagonal_blocks(&split.incidence, &split.slopes, &split.weights, term),
        })
    }

    fn width(&self) -> usize {
        self.block.layout().n_columns()
    }

    fn n_levels(&self) -> usize {
        self.block.layout().n_levels()
    }

    /// Row `i`'s level.
    fn level(&self, i: usize) -> usize {
        self.block.levels()[i] as usize
    }

    /// The unknown of column `q` at level `l`.
    fn unknown(&self, q: usize, l: usize) -> usize {
        self.start + q * self.n_levels() + l
    }

    /// Per level and channel `j`, the solve coefficients of the caller's column `j` on the level:
    /// 1 on the intercept, or a slope through [`caller_slopes`]. Zero on the unknowns `e` absorbs:
    /// LSMR keeps `x` off them.
    ///
    /// [`caller_slopes`]: crate::system::basis::OrthogonalSlopes::caller_slopes
    fn gauges(&self, split: &SplitDesign<'_>, absorbed: &Absorbed) -> Vec<f64> {
        let (layout, p) = (self.block.layout(), self.width());
        let v = layout.n_slopes();
        let origin = vec![0.0; v];
        let mut gauge = vec![0.0; self.n_levels() * p * p];
        (gauge.par_chunks_exact_mut(p * p).enumerate())
            .with_min_len(LEVEL_GROUP)
            .for_each_init(
                || vec![0.0; v * (1 + v)],
                |map, (l, gauge)| {
                    if v > 0 {
                        split.slopes[self.term].caller_slopes(l, &origin, map);
                    }
                    for (j, row) in gauge.chunks_exact_mut(p).enumerate() {
                        match layout.column(j) {
                            Column::Intercept => row[j] = 1.0,
                            Column::Slope(s) => {
                                let map = &map[s * (1 + v)..][..1 + v];
                                if let Some(c) = layout.intercept_column() {
                                    row[c] = map[0];
                                }
                                for (k, &g) in map[1..].iter().enumerate() {
                                    row[layout.slope_column(k)] = g;
                                }
                            }
                        }
                        for (q, g) in row.iter_mut().enumerate() {
                            if absorbed.contains(self.unknown(q, l)) {
                                *g = 0.0;
                            }
                        }
                    }
                },
            );
        gauge
    }
}

/// Per level of `e`, the anchor levels its weighted rows reach and, of those, the ones whose spell
/// [`holds`] both levels' directions; each ascending.
fn spells(split: &SplitDesign<'_>, anchor: &Anchor<'_>, eliminated_blocks: &[f64]) -> Spells {
    let (eliminated, p) = (split.term(split.eliminated()), anchor.width());
    let (segments, sqrt) = (split.incidence.segments(), split.weights.sqrt());
    (0..segments.n_levels())
        .into_par_iter()
        .map(|level| {
            // Both spell Grams accumulate per anchor level while the rows stream in order.
            let mut by_anchor: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
            let (mut a, mut b) = (vec![0.0; p], vec![0.0; p]);
            for i in segments.rows(level) {
                let s = sqrt.at(i);
                if s == 0.0 {
                    continue;
                }
                eliminated.row(i, |c, r| a[c] = s * r);
                anchor.block.row(i, |c, r| b[c] = s * r);
                let grams = (by_anchor.entry(anchor.level(i) as u32))
                    .or_insert_with(|| vec![0.0; 2 * p * p]);
                let (ge, ga) = grams.split_at_mut(p * p);
                for i in 0..p {
                    for j in 0..p {
                        ge[i * p + j] += a[i] * a[j];
                        ga[i * p + j] += b[i] * b[j];
                    }
                }
            }
            let (mut reached, mut glued) = (Vec::new(), Vec::new());
            for (l, grams) in by_anchor {
                reached.push(l);
                let (ge, ga) = grams.split_at(p * p);
                let anchored = &anchor.blocks[l as usize * p..][..p];
                if holds(ge, &eliminated_blocks[level * p..][..p]) && holds(ga, anchored) {
                    glued.push(l);
                }
            }
            (reached, glued)
        })
        .unzip()
}

type Spells = (Vec<Vec<u32>>, Vec<Vec<u32>>);

/// The coarse columns: one per glued component `k` and channel `j`, numbered `k p + j`, its gauge
/// on the anchor's levels in `k`, scaled to unit norm over `k`.
pub(super) struct Gauges<'p> {
    anchor: Anchor<'p>,
    /// The component of each anchor level, numbered in anchor-level order; `u32::MAX` without a
    /// weighted row.
    of_anchor: Vec<u32>,
    count: usize,
    /// Per level of `e`, the components its weighted rows touch, ascending.
    touched: Vec<Vec<u32>>,
    /// Per anchor level and channel `j`, its gauge's `p` solve coefficients.
    gauge: Vec<f64>,
    /// `e`'s diagonal blocks, level-major.
    pub(super) eliminated_blocks: Vec<f64>,
}

impl<'p> Gauges<'p> {
    /// Declines without an anchor term, when the components cover more than half the weighted
    /// levels, when no level of `e` touches two, or when the levels' blocks of `S₀` far exceed
    /// `n_obs` values.
    pub(super) fn glue(design: &'p ReducedDesign<'_>) -> Result<Self, CoarseDecline> {
        let split = &design.split;
        let anchor = Anchor::find(split).ok_or(CoarseDecline::NoAnchorTerm)?;
        let eliminated_blocks = diagonal_blocks(
            &split.incidence,
            &split.slopes,
            &split.weights,
            split.eliminated(),
        );
        let (reached, glued) = spells(split, &anchor, &eliminated_blocks);
        let (na, nb, p) = (reached.len(), anchor.n_levels(), anchor.width());
        let mut parent: Vec<u32> = (0..(na + nb) as u32).collect();
        for (le, glued) in glued.into_iter().enumerate() {
            for la in glued {
                let (a, b) = (
                    find(&mut parent, le as u32),
                    find(&mut parent, na as u32 + la),
                );
                if a != b {
                    parent[a.max(b) as usize] = a.min(b);
                }
            }
        }
        // A level with no weighted row is a removed level: it joins and counts nothing.
        let mut weighted: Vec<bool> = reached.iter().map(|levels| !levels.is_empty()).collect();
        weighted.resize(na + nb, false);
        for &la in reached.iter().flatten() {
            weighted[na + la as usize] = true;
        }
        let roots: Vec<u32> = (0..(na + nb) as u32)
            .map(|x| find(&mut parent, x))
            .collect();
        let n_roots = (roots.iter().enumerate())
            .filter(|&(x, &r)| weighted[x] && x == r as usize)
            .count();
        if 2 * n_roots > weighted.iter().filter(|&&w| w).count() {
            return Err(CoarseDecline::NoRigidComponent);
        }
        let mut number = vec![u32::MAX; na + nb];
        let mut count = 0;
        let of_anchor: Vec<u32> = (roots[na..].iter().zip(&weighted[na..]))
            .map(|(&r, &weighted)| {
                if weighted && number[r as usize] == u32::MAX {
                    number[r as usize] = count;
                    count += 1;
                }
                number[r as usize]
            })
            .collect();
        let touched: Vec<Vec<u32>> = (reached.into_par_iter())
            .map(|levels| {
                let mut comps: Vec<u32> = (levels.into_iter())
                    .map(|l| of_anchor[l as usize])
                    .collect();
                comps.sort_unstable();
                comps.dedup();
                comps
            })
            .collect();
        // A level inside one component absorbs the gauges on its rows exactly.
        if touched.iter().all(|comps| comps.len() < 2) {
            return Err(CoarseDecline::NoLiveColumn);
        }
        check_budget(&touched, p, count as usize, split.n_obs())?;
        let mut gauge = anchor.gauges(split, &design.absorbed);
        normalize(&mut gauge, &of_anchor, count as usize, p);
        Ok(Self {
            anchor,
            of_anchor,
            count: count as usize,
            touched,
            gauge,
            eliminated_blocks,
        })
    }

    pub(super) fn width(&self) -> usize {
        self.anchor.width()
    }

    pub(super) fn n_components(&self) -> usize {
        self.count
    }

    /// Per level of `e`, the components its weighted rows touch, ascending.
    pub(super) fn touched(&self) -> &[Vec<u32>] {
        &self.touched
    }

    /// The component of row `i`.
    pub(super) fn component(&self, i: usize) -> u32 {
        self.of_anchor[self.anchor.level(i)]
    }

    /// Whether level `level` of `e` is wide; see [`is_wide`].
    pub(super) fn is_wide(&self, level: usize) -> bool {
        is_wide(self.touched[level].len(), self.width(), self.count)
    }

    /// `(A_k Z)_{i,c}` for channel `j` of row `i`'s component, `c = k p + j`, `scale` row `i`'s
    /// `√w`: through [`row_dot`], as LSMR's `A_k x` rounds it, over the anchor's row slots in
    /// channel coordinates.
    pub(super) fn lifted(&self, i: usize, j: usize, scale: f64) -> f64 {
        let p = self.width();
        let g = &self.gauge[(self.anchor.level(i) * p + j) * p..][..p];
        row_dot(&ByChannel(self.anchor.block), i, scale, |q| g[q])
    }

    /// Column `comp p + j` of `Z` over `n` unknowns, dense.
    #[cfg(test)]
    pub(super) fn column(&self, comp: u32, j: usize, n: usize) -> Vec<f64> {
        let p = self.width();
        let mut z = vec![0.0; n];
        for (l, _) in (self.of_anchor.iter().enumerate()).filter(|&(_, &c)| c == comp) {
            for q in 0..p {
                z[self.anchor.unknown(q, l)] = self.gauge[(l * p + j) * p + q];
            }
        }
        z
    }

    /// `Z` over the columns `live` numbers (`u32::MAX`: not live), from the gauges.
    pub(super) fn into_basis(self, live: &[u32]) -> GaugeBasis {
        let (p, n_levels) = (self.width(), self.anchor.n_levels());
        let mut gauge = self.gauge;
        for (g, &comp) in gauge.chunks_exact_mut(p * p).zip(&self.of_anchor) {
            for (j, g) in g.chunks_exact_mut(p).enumerate() {
                if comp == u32::MAX || live[comp as usize * p + j] == u32::MAX {
                    g.fill(0.0);
                }
            }
        }
        let levels: Vec<(u32, u32)> = (self.of_anchor.iter().enumerate())
            .filter(|&(_, &comp)| comp != u32::MAX)
            .map(|(l, &comp)| (comp, l as u32))
            .collect();
        let (mut by_comp, mut ptr) = (vec![0u32; levels.len()], vec![0; self.count + 1]);
        let (key, entry) = (|e: &(u32, u32)| e.0 as usize, |_, e: &(u32, u32)| e.1);
        place_by_key(
            ROW_GRAIN,
            &levels,
            key,
            entry,
            &mut by_comp,
            &mut ptr[..self.count],
            0,
        );
        ptr[self.count] = levels.len();
        let columns: Vec<u32> = (live.iter().enumerate())
            .filter(|&(_, &k)| k != u32::MAX)
            .map(|(c, _)| c as u32)
            .collect();
        let nnz = (columns.iter())
            .map(|&c| p * (ptr[c as usize / p + 1] - ptr[c as usize / p]))
            .sum();
        GaugeBasis {
            start: self.anchor.start,
            n_levels,
            p,
            of_level: self.of_anchor,
            gauge,
            live: live.to_vec(),
            columns,
            ptr,
            by_comp,
            nnz,
        }
    }
}

/// `Z` in the gauges' own layout: per anchor level its component and `p × p` gauge, grouped by
/// component, one layout serving both products (about 8 B a nonzero, against 24 held both ways).
pub(super) struct GaugeBasis {
    /// The anchor's block start among the unknowns, and its level count.
    start: usize,
    n_levels: usize,
    p: usize,
    of_level: Vec<u32>,
    /// Per anchor level and channel `j`, its `p` solve coefficients; zero off the live columns.
    gauge: Vec<f64>,
    /// Per component and channel, its live column; `u32::MAX` where none.
    live: Vec<u32>,
    /// Per live column, its component and channel, `k p + j`.
    columns: Vec<u32>,
    /// Each component's anchor levels at `by_comp[ptr[k]..ptr[k + 1]]`, ascending.
    ptr: Vec<usize>,
    by_comp: Vec<u32>,
    /// `Z`'s entries on its live columns, `p` per anchor level of each: what its products read.
    nnz: usize,
}

impl GaugeBasis {
    pub(super) fn n_columns(&self) -> usize {
        self.columns.len()
    }

    /// `out = Zᵀx`, one live column a task.
    pub(super) fn t_mul(&self, x: &[f64], out: &mut [f64]) {
        let p = self.p;
        let column = |(k, o): (usize, &mut f64)| {
            let (comp, j) = (self.columns[k] as usize / p, self.columns[k] as usize % p);
            let mut sum = 0.0;
            for &l in &self.by_comp[self.ptr[comp]..self.ptr[comp + 1]] {
                let (l, g) = (l as usize, &self.gauge[(l as usize * p + j) * p..][..p]);
                for (q, g) in g.iter().enumerate() {
                    sum += g * x[self.start + q * self.n_levels + l];
                }
            }
            *o = sum;
        };
        if self.nnz >= PARALLEL_T_MUL {
            out.par_iter_mut().enumerate().for_each(column);
        } else {
            out.iter_mut().enumerate().for_each(column);
        }
    }

    /// `out += Z c`, a channel's block of the anchor's unknowns at a time.
    pub(super) fn mul_add(&self, c: &[f64], out: &mut [f64]) {
        let p = self.p;
        let anchor = &mut out[self.start..][..p * self.n_levels];
        for (q, out) in anchor.chunks_exact_mut(self.n_levels).enumerate() {
            let level = |l: usize, o: &mut f64| {
                let comp = self.of_level[l];
                if comp == u32::MAX {
                    return;
                }
                for j in 0..p {
                    let k = self.live[comp as usize * p + j];
                    if k != u32::MAX {
                        *o += self.gauge[(l * p + j) * p + q] * c[k as usize];
                    }
                }
            };
            if self.nnz >= PARALLEL_MUL_ADD {
                (out.par_chunks_mut(MUL_ADD_BLOCK).enumerate()).for_each(|(b, block)| {
                    let base = b * MUL_ADD_BLOCK;
                    (block.iter_mut().enumerate()).for_each(|(l, o)| level(base + l, o));
                });
            } else {
                out.iter_mut().enumerate().for_each(|(l, o)| level(l, o));
            }
        }
    }
}

/// A term's rows with each slot indexed by its channel, not its unknown: the anchor's row read
/// against one level's gauge, in the entries and order `A_k` reads it.
#[derive(Clone, Copy)]
struct ByChannel<'p>(TermBlock<'p>);

impl KeptTerms for ByChannel<'_> {
    #[inline(always)]
    fn slots(&self, i: usize, f: impl FnMut(usize, f64)) {
        self.0.row(i, f);
    }
}

/// Scales each component's gauge of each channel to unit norm over the component's levels.
fn normalize(gauge: &mut [f64], of_anchor: &[u32], count: usize, p: usize) {
    let mut norm2 = vec![0.0f64; count * p];
    for (gauge, &comp) in gauge.chunks_exact(p * p).zip(of_anchor) {
        if comp != u32::MAX {
            for (j, g) in gauge.chunks_exact(p).enumerate() {
                norm2[comp as usize * p + j] += g.iter().map(|v| v * v).sum::<f64>();
            }
        }
    }
    for (gauge, &comp) in gauge.chunks_exact_mut(p * p).zip(of_anchor) {
        if comp != u32::MAX {
            for (j, g) in gauge.chunks_exact_mut(p).enumerate() {
                let n2 = norm2[comp as usize * p + j];
                let inv = if n2 > 0.0 { n2.sqrt().recip() } else { 0.0 };
                g.iter_mut().for_each(|v| *v *= inv);
            }
        }
    }
}

/// Declines when the levels' blocks of `S₀`, before merging, far exceed `n_obs` values; a wide
/// level counts as bordering `S₀` with its `p` rows.
pub(super) fn check_budget(
    touched: &[Vec<u32>],
    p: usize,
    n_comps: usize,
    n_obs: usize,
) -> Result<(), CoarseDecline> {
    let bound: usize = (touched.iter())
        .map(|comps| {
            let t = comps.len() * p;
            match is_wide(comps.len(), p, n_comps) {
                true => t * (p + 1) / 2 + p * t + p * (p + 1) / 2,
                false => t * (t + 1) / 2,
            }
        })
        .sum();
    // The bound overcounts `S₀` by 3–50×, so it only turns away factors far past the budget.
    match bound > 2 * n_obs {
        true => Err(CoarseDecline::OverBudget),
        false => Ok(()),
    }
}
