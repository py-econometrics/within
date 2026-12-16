//! `D̃`'s rows split around `e`, read a row at a time as `A`'s ([`SplitRows`]): `A_k`'s rows and
//! `P_l` over `e`'s segments, each at fixed widths where [`with_split`] fuses them. The rows are
//! sorted by `e`, so `A_e` is block-diagonal by segment and `G_ee` diagonal: `P_e` acts on each
//! level's segment alone, `P_l = A_{e,l} G_l⁻¹ A_{e,l}ᵀ`.

use std::ops::Range;

use rayon::prelude::*;
use schwarz_precond::{MemBuffer, MemStack, StackReq};

use super::term::{Row, Rows, TermBlock, TermRow};
use super::SplitDesign;
use crate::design::{FittedMap, FittedSum, LevelSegments};

/// `D̃_k`, the kept terms' block, read a row at a time.
pub(super) trait KeptTerms: Sync {
    /// Whether the shape is matched once a call: a product then calls a segment at a time
    /// ([`dot_rows`](Self::dot_rows), [`add_rows`](Self::add_rows)), never a row.
    const BY_SEGMENT: bool = false;

    /// `f(j, d)` for each `d = D̃_k[i, j]` of row `i`, zero or not.
    fn slots(&self, i: usize, f: impl FnMut(usize, f64));

    /// `out_k = scale(i) · (D̃_k x)_i`, `i = start + k`, on `K` columns, each as alone.
    #[inline(always)]
    fn dot_rows<const K: usize>(
        &self,
        start: usize,
        x: &[[f64; K]],
        scale: impl Fn(usize) -> f64,
        out: &mut [[f64; K]],
    ) {
        for (k, y) in out.iter_mut().enumerate() {
            let i = start + k;
            // Fold from -0.0, the additive identity, so it folds away.
            let mut acc = [-0.0; K];
            self.slots(i, |j, d| {
                let xj = &x[j];
                for c in 0..K {
                    acc[c] += xj[c] * d;
                }
            });
            let s = scale(i);
            *y = acc.map(|a| s * a);
        }
    }

    /// `acc += (scale(i) · values_k) · D̃_k[i, :]ᵀ`, `i = start + k`, on `K` columns.
    #[inline(always)]
    fn add_rows<const K: usize>(
        &self,
        start: usize,
        values: &[[f64; K]],
        scale: impl Fn(usize) -> f64,
        acc: &mut [[f64; K]],
    ) {
        for (k, value) in values.iter().enumerate() {
            let i = start + k;
            let s = scale(i);
            let value = value.map(|v| s * v);
            self.slots(i, |j, d| {
                let a = &mut acc[j];
                for c in 0..K {
                    a[c] += value[c] * d;
                }
            });
        }
    }
}

/// A kept term's rows placed in `x`: column `c` of level `l` at `start + c · n_levels + l`.
#[derive(Clone, Copy)]
pub(super) struct KeptRow<'p, R> {
    row: R,
    levels: &'p [u32],
    /// Where the term's block starts in `x`.
    start: usize,
    /// The term's level count: the stride between its columns.
    n_levels: usize,
}

impl<'p, R> KeptRow<'p, R> {
    fn new(term: &TermBlock<'p>, row: R, start: usize) -> Self {
        Self {
            row,
            levels: term.levels(),
            start,
            n_levels: term.layout().n_levels(),
        }
    }
}

impl<R: TermRow> KeptTerms for KeptRow<'_, R> {
    #[inline(always)]
    fn slots(&self, i: usize, mut f: impl FnMut(usize, f64)) {
        let at = self.start + self.levels[i] as usize;
        self.row.row(i, |c, d| f(at + c * self.n_levels, d));
    }
}

impl<A: KeptTerms, B: KeptTerms> KeptTerms for (A, B) {
    #[inline(always)]
    fn slots(&self, i: usize, mut f: impl FnMut(usize, f64)) {
        self.0.slots(i, &mut f);
        self.1.slots(i, &mut f);
    }
}

impl<T: KeptTerms + ?Sized> KeptTerms for &T {
    const BY_SEGMENT: bool = T::BY_SEGMENT;

    #[inline(always)]
    fn slots(&self, i: usize, f: impl FnMut(usize, f64)) {
        (**self).slots(i, f);
    }

    #[inline(always)]
    fn dot_rows<const K: usize>(
        &self,
        start: usize,
        x: &[[f64; K]],
        scale: impl Fn(usize) -> f64,
        out: &mut [[f64; K]],
    ) {
        (**self).dot_rows(start, x, scale, out);
    }

    #[inline(always)]
    fn add_rows<const K: usize>(
        &self,
        start: usize,
        values: &[[f64; K]],
        scale: impl Fn(usize) -> f64,
        acc: &mut [[f64; K]],
    ) {
        (**self).add_rows(start, values, scale, acc);
    }
}

impl<K: KeptTerms> KeptTerms for [K] {
    #[inline(always)]
    fn slots(&self, i: usize, mut f: impl FnMut(usize, f64)) {
        for term in self {
            term.slots(i, &mut f);
        }
    }
}

/// Every kept term at any count, built once per solve, not per row: intercept-only terms at their
/// fixed width, any other mix each read through its block, as `e` is. The fixed width is what keeps
/// a solve of three or more intercept-only kept terms fast: read through their blocks, it takes
/// 36–46% longer.
pub(super) enum DynamicKept<'p> {
    Plain(Vec<KeptRow<'p, Row<'p, true, 0>>>),
    Mixed(Vec<KeptRow<'p, TermBlock<'p>>>),
}

impl<'p> DynamicKept<'p> {
    pub(super) fn new(design: &'p SplitDesign<'_>) -> Self {
        let terms = || (design.unknowns().blocks()).map(|(t, at)| (design.term(t), at.start));
        let plain: Option<Vec<_>> = terms()
            .map(|(term, at)| match term.rows() {
                Rows::I0(row) => Some(KeptRow::new(&term, row, at)),
                _ => None,
            })
            .collect();
        plain.map_or_else(
            || {
                Self::Mixed(
                    terms()
                        .map(|(term, at)| KeptRow::new(&term, term, at))
                        .collect(),
                )
            },
            Self::Plain,
        )
    }
}

impl KeptTerms for DynamicKept<'_> {
    #[inline(always)]
    fn slots(&self, i: usize, f: impl FnMut(usize, f64)) {
        match self {
            Self::Plain(terms) => terms[..].slots(i, f),
            Self::Mixed(terms) => terms[..].slots(i, f),
        }
    }
}

/// `W^{1/2}`'s diagonal, read a row at a time.
pub(super) trait RowScale: Copy + Sync {
    /// Row `i`'s entry.
    fn at(&self, i: usize) -> f64;
}

/// `W = I`: its unit scale folds away.
#[derive(Clone, Copy)]
pub(super) struct Unweighted;

impl RowScale for Unweighted {
    #[inline(always)]
    fn at(&self, _: usize) -> f64 {
        1.0
    }
}

impl RowScale for &[f64] {
    #[inline(always)]
    fn at(&self, i: usize) -> f64 {
        self[i]
    }
}

impl RowScale for Option<&[f64]> {
    #[inline(always)]
    fn at(&self, i: usize) -> f64 {
        self.map_or(1.0, |s| s[i])
    }
}

/// What rounding leaves of a column's part on `rows` rows of `e`'s level, `own` its energy there:
/// within it, the level's part is 0, so a light level that identifies the column is not lost in a
/// heavy one's cancellation. Measured, absorbed slopes round to at most 0.04·rows·ε, to 10⁶ rows,
/// weighted or not; the near-combination slope the solver must keep lies 11ε above its 8-row span.
/// A worst-case bound, `(2√w + 3 + 6v)·rows·ε/2` with CholeskyQR2's orthogonality, would mask it.
pub(super) fn rounding_slack(rows: usize, own: f64) -> f64 {
    rows as f64 * f64::EPSILON * own
}

/// `A = W^{1/2} D̃`'s rows split around `e`: `A_k`'s rows, and `P_l` on each of `e`'s segments
/// from `A_e`'s rows and `G_ee⁻¹`. A fit holds [`width`](Self::width) values.
#[derive(Clone, Copy)]
pub(super) struct SplitRows<'s, T, R, W = Option<&'s [f64]>> {
    /// `D̃_k`.
    kept: T,
    /// `D̃_e`.
    eliminated: R,
    sqrt: W,
    /// `G_ee⁻¹`, level-major.
    inverse: &'s [f64],
    /// `e`'s segments.
    segments: &'s LevelSegments,
}

impl<T: KeptTerms, R: TermRow, W: RowScale> SplitRows<'_, T, R, W> {
    /// `W^{1/2}`'s entry for row `i`.
    #[inline(always)]
    fn scale(&self, i: usize) -> f64 {
        self.sqrt.at(i)
    }

    /// `f(j, a)` for each `a = A_k[i, j]` of row `i`.
    #[inline(always)]
    fn slots(&self, i: usize, mut f: impl FnMut(usize, f64)) {
        let s = self.scale(i);
        self.kept.slots(i, |j, d| f(j, s * d));
    }

    /// `(A_k x)_i`.
    #[inline(always)]
    fn dot(&self, i: usize, x: &[f64]) -> f64 {
        self.dot_block::<1>(i, x.as_chunks().0)[0]
    }

    /// `(A_k x)_i` on `K` columns, each as alone.
    #[inline(always)]
    fn dot_block<const K: usize>(&self, i: usize, x: &[[f64; K]]) -> [f64; K] {
        // Fold from -0.0, the additive identity, so it folds away.
        let mut acc = [-0.0; K];
        self.kept.slots(i, |j, d| {
            let xj = &x[j];
            for c in 0..K {
                acc[c] += xj[c] * d;
            }
        });
        let s = self.scale(i);
        acc.map(|a| s * a)
    }

    /// `acc += value · A_k[i, :]ᵀ` on `K` columns.
    #[inline(always)]
    fn add<const K: usize>(&self, i: usize, value: [f64; K], acc: &mut [[f64; K]]) {
        let s = self.scale(i);
        let value = value.map(|v| s * v);
        self.kept.slots(i, |j, d| {
            let a = &mut acc[j];
            for c in 0..K {
                a[c] += value[c] * d;
            }
        });
    }

    /// `e`'s column count.
    #[inline(always)]
    fn width(&self) -> usize {
        self.eliminated.width()
    }

    /// `G_l⁻¹`, level `level`'s diagonal: 0 where `G_l`'s is.
    #[inline(always)]
    fn inverse(&self, level: usize) -> &[f64] {
        let width = self.width();
        &self.inverse[level * width..(level + 1) * width]
    }

    /// `f(c, a)` for each `a = A_e[i, c]` of row `i`.
    #[inline(always)]
    fn row(&self, i: usize, mut f: impl FnMut(usize, f64)) {
        let s = self.scale(i);
        self.eliminated.row(i, |c, r| f(c, s * r));
    }

    /// `A_e[i, c]`.
    #[inline(always)]
    fn entry(&self, i: usize, c: usize) -> f64 {
        let mut a = 0.0;
        self.row(i, |cc, v| {
            if cc == c {
                a = v;
            }
        });
        a
    }

    /// `m = A_eᵀ (scale · v)` over the rows of `v` from row `start`.
    #[inline(always)]
    fn moments<const K: usize>(
        &self,
        start: usize,
        v: &[[f64; K]],
        scale: f64,
        m: &mut [[f64; K]],
    ) {
        let weight = |i: usize| self.scale(i) * scale;
        self.eliminated.moments(start, v, weight, m);
    }

    /// `fit = G_l⁻¹ fit`, unrescued as in [`sum_projected`](Self::sum_projected): an overflowed
    /// moment stays non-finite, which only [`join`](Self::join)'s refold from the segment repairs.
    #[inline(always)]
    pub(super) fn solve<const K: usize>(&self, level: usize, fit: &mut [[f64; K]]) {
        for (f, &g) in fit.iter_mut().zip(self.inverse(level)) {
            f.iter_mut().for_each(|f| *f *= g);
        }
    }

    /// `fit = G_l⁻¹ m`, `m = A_{e,l}ᵀ v` in `fit`, refolded from `v`, level `level`'s segment
    /// from row `start`, if a moment overflowed.
    /// A column whose fit overflowed refolds alone, so the others keep the bits of their own.
    #[inline(always)]
    fn join<const K: usize>(
        &self,
        level: usize,
        start: usize,
        v: &[[f64; K]],
        fit: &mut [[f64; K]],
    ) {
        self.solve(level, fit);
        if fit.iter().any(|f| f.iter().any(|f| !f.is_finite())) {
            for c in 0..K {
                if fit.iter().all(|f| f[c].is_finite()) {
                    continue;
                }
                let column: Vec<[f64; 1]> = v.iter().map(|v| [v[c]]).collect();
                let mut alone: Vec<[f64; 1]> = vec![[0.0]; fit.len()];
                self.refold(level, start, &column, &mut alone);
                fit.iter_mut().zip(&alone).for_each(|(f, a)| f[c] = a[0]);
            }
        }
    }

    /// `v_i − A_e[i, :] · fit` on `K` columns.
    #[inline(always)]
    pub(super) fn remove<const K: usize>(
        &self,
        i: usize,
        v_i: [f64; K],
        fit: &[[f64; K]],
    ) -> [f64; K] {
        let mut f = [0.0; K];
        self.eliminated.row(i, |c, r| {
            let fc = &fit[c];
            for l in 0..K {
                f[l] += r * fc[l];
            }
        });
        let s = self.scale(i);
        std::array::from_fn(|l| v_i[l] - s * f[l])
    }

    /// `segment ← segment − A_e fit` over the rows of `segment` from row `start`.
    #[inline(always)]
    fn remove_fit<const K: usize>(&self, start: usize, segment: &mut [[f64; K]], fit: &[[f64; K]]) {
        (self.eliminated).remove_rows(start, segment, |i| self.scale(i), fit);
    }

    /// `fit` from `v` scaled to a unit peak, so its moments stay finite.
    #[cold]
    fn refold(&self, level: usize, start: usize, v: &[[f64; 1]], fit: &mut [[f64; 1]]) {
        let peak = v.iter().fold(0.0f64, |m, x| m.max(x[0].abs()));
        // A segment with no finite value has no scale; its fit stays non-finite.
        if peak == 0.0 || !peak.is_finite() {
            return;
        }
        let exponent = (peak.log2().floor() as i32).clamp(-1022, 1022);
        self.moments(start, v, 2f64.powi(-exponent), fit);
        self.solve(level, fit);
        let unscale = 2f64.powi(exponent);
        fit.iter_mut().for_each(|f| f[0] *= unscale);
    }

    /// What [`map_projected`](Self::map_projected) and [`sum_projected`](Self::sum_projected)
    /// take from a stack for a sum of length `n`.
    pub(super) fn scratch(&self, n: usize) -> StackReq {
        self.segments.scratch(n, self.width())
    }

    /// PROTOTYPE(#660): [`scratch`](Self::scratch) for a block apply of `K` columns.
    pub(super) fn block_scratch<const K: usize>(&self, n: usize) -> StackReq {
        self.segments.block_scratch::<K>(n, self.width())
    }

    /// `y = (I − P_e) A_k x`, rescued, on `K` columns, each as alone.
    pub(super) fn map_projected<const K: usize>(
        &self,
        y: &mut [[f64; K]],
        stack: &mut MemStack,
        x: &[[f64; K]],
    ) where
        T: Copy,
    {
        let pass = ProjectMap { rows: self, x };
        self.segments
            .map_fitted(y, self.width(), stack, &pass, None);
    }

    /// `out = A_kᵀ (I − P_e) v`, unrescued, on `K` columns, each as alone.
    pub(super) fn sum_projected<const K: usize>(
        &self,
        out: &mut [[f64; K]],
        stack: &mut MemStack,
        v: &[[f64; K]],
    ) where
        T: Copy,
    {
        let pass = ProjectSum { rows: self, v };
        self.segments.sum_fitted(out, self.width(), stack, &pass);
    }

    /// `v ← (I − P_e) v` twice, rescued, the second pass removing what the first left in
    /// rounding. Returns `G_ee⁻¹ A_eᵀ v`, both passes' fits summed, level-major.
    pub(super) fn partial_out(&self, v: &mut [f64]) -> Vec<f64> {
        let width = self.width();
        let mut buffer = MemBuffer::new(self.segments.scratch(0, width));
        let mut fits = [vec![0.0; self.inverse.len()], vec![0.0; self.inverse.len()]];
        for fits in &mut fits {
            let (pass, stack) = (PartialOut { rows: self }, MemStack::new(&mut buffer));
            let (v, fits) = (v.as_chunks_mut().0, fits.as_chunks_mut().0);
            (self.segments).map_fitted::<1>(v, width, stack, &pass, Some(fits));
        }
        let [mut first, second] = fits;
        for (f, s) in first.iter_mut().zip(&second) {
            *f += s;
        }
        first
    }

    /// `W^{1/2} y − A_k x`.
    pub(super) fn residual(&self, y: &[f64], x: &[f64]) -> Vec<f64> {
        (y.par_iter().enumerate())
            .map(|(i, &y_i)| self.scale(i) * y_i - self.dot(i, x))
            .collect()
    }

    /// `out_j = Σ_l (‖a_{j,l}‖² − Σ_c (a_{c,l}ᵀ a_j)² / g_{c,l})` over `e`'s levels `l`: each
    /// level's part of `A_k`'s column `a_j` less its energy in that level's span, counted where it
    /// exceeds the [`rounding_slack`] of the level's rows and `own = ‖a_{j,l}‖²`.
    pub(super) fn column_energies(&self, out: &mut [f64]) {
        let n = out.len() / 2;
        let mut buffer = MemBuffer::new(self.segments.sum_scratch(2 * n, 3 * n));
        // Per level, `own[j] = ‖a_{j,l}‖²` and `absorbed[j]` gather over its rows; per column `c`,
        // `a_{c,l}ᵀ a_j` gathers in `cross`, over the columns `c` with `g_{c,l} ≠ 0`. `own` gathers
        // in the first such column's pass, and the last one's clearing pass also settles each `j` on
        // its first touch and clears it, so later touches add nothing: two passes over the rows
        // where `e` has one such column.
        let level = |level: usize, rows: Range<usize>, acc: &mut [f64], scratch: &mut [f64]| {
            let (cross, rest) = scratch.split_at_mut(n);
            let (own, absorbed) = rest.split_at_mut(n);
            let inverse = self.inverse(level);
            let mut settle = |j: usize, own: &mut [f64], absorbed: &mut [f64]| {
                let (energy, slack) = (own[j] - absorbed[j], rounding_slack(rows.len(), own[j]));
                if energy > slack {
                    acc[j] += energy;
                    acc[n + j] += energy - slack;
                }
                (own[j], absorbed[j]) = (0.0, 0.0);
            };
            let Some(first) = inverse.iter().position(|&g| g != 0.0) else {
                // `G_l⁻¹` is zero: nothing is absorbed.
                for i in rows.clone() {
                    self.slots(i, |j, d| own[j] += d * d);
                }
                for i in rows.clone() {
                    self.slots(i, |j, _| settle(j, own, absorbed));
                }
                return;
            };
            let last = inverse.iter().rposition(|&g| g != 0.0).unwrap_or(first);
            for (c, &g) in inverse.iter().enumerate().skip(first) {
                if g == 0.0 {
                    continue;
                }
                // `own` once per level: in the first column's pass only.
                if c == first {
                    for i in rows.clone() {
                        let a = self.entry(i, c);
                        self.slots(i, |j, d| {
                            own[j] += d * d;
                            cross[j] += a * d;
                        });
                    }
                } else {
                    for i in rows.clone() {
                        let a = self.entry(i, c);
                        self.slots(i, |j, d| cross[j] += a * d);
                    }
                }
                let finish = c == last;
                for i in rows.clone() {
                    self.slots(i, |j, _| {
                        // `g` before the second factor, so large weights do not overflow `cross²`.
                        absorbed[j] += cross[j] * g * cross[j];
                        cross[j] = 0.0;
                        if finish {
                            settle(j, own, absorbed);
                        }
                    });
                }
            }
        };
        (self.segments).sum(out, 3 * n, MemStack::new(&mut buffer), &level);
    }

    /// `S`'s entries between two channels of one kept level, for the kept terms in `terms`: per
    /// level and channel pair `c < c'`, `out[pair] = S[j, j']` at [`LevelTerm::pair`]. Per `e`'s
    /// level `l`, `Σ_i a_j(i) a_j'(i) − Σ_c (a_{c,l}ᵀ a_j)(a_{c,l}ᵀ a_j') g_{c,l}`, as
    /// [`column_energies`](Self::column_energies) gathers the diagonal, without its slack. Each
    /// leaf holds `out`'s length, one value per slot of `terms` and one per channel of the widest.
    pub(super) fn level_cross(&self, terms: &[LevelTerm], out: &mut [f64]) {
        let n_slots: usize = terms.iter().map(|t| t.range.len()).sum();
        let widest = terms.iter().map(|t| t.width).max().unwrap_or(0);
        let mut buffer = MemBuffer::new(self.segments.sum_scratch(out.len(), n_slots + widest));
        // Per channel `ce` of `e`'s level `l`, `a_{ce,l}ᵀ a_j` gathers in `cross`; the pass after
        // it reads each touched slot and clears it, so a kept level its rows share counts once.
        let level = |l: usize, rows: Range<usize>, acc: &mut [f64], scratch: &mut [f64]| {
            let (cross, row) = scratch.split_at_mut(n_slots);
            for i in rows.clone() {
                self.level_rows(i, terms, row, |term, kept, d| {
                    term.pairs(kept, |p, c, c2| acc[p] += d[c] * d[c2]);
                });
            }
            for (ce, &g) in self.inverse(l).iter().enumerate() {
                if g == 0.0 {
                    continue;
                }
                for i in rows.clone() {
                    let a_e = self.entry(i, ce);
                    self.level_rows(i, terms, row, |term, kept, d| {
                        for (c, d) in d.iter().enumerate() {
                            cross[term.slot(kept, c)] += a_e * d;
                        }
                    });
                }
                for i in rows.clone() {
                    self.level_rows(i, terms, row, |term, kept, _| {
                        let cr = |c| cross[term.slot(kept, c)];
                        term.pairs(kept, |p, c, c2| acc[p] -= cr(c) * g * cr(c2));
                        for c in 0..term.width {
                            cross[term.slot(kept, c)] = 0.0;
                        }
                    });
                }
            }
        };
        (self.segments).sum(out, n_slots + widest, MemStack::new(&mut buffer), &level);
    }

    /// `f(term, level, d)` for each of `terms` on row `i`: the term's level there, and its
    /// channels' entries `d` in `row`.
    #[inline(always)]
    fn level_rows(
        &self,
        i: usize,
        terms: &[LevelTerm],
        row: &mut [f64],
        mut f: impl FnMut(&LevelTerm, usize, &[f64]),
    ) {
        // The kept terms give their slots in order, each its channels in order at one level, so
        // a cursor follows `terms` and channel 0's slot names the level.
        let (mut t, mut c, mut level) = (0, 0, 0);
        self.slots(i, |j, d| {
            while t < terms.len() && j >= terms[t].range.end {
                t += 1;
            }
            let Some(term) = terms.get(t).filter(|term| j >= term.range.start) else {
                return;
            };
            if c == 0 {
                level = j - term.range.start;
                debug_assert!(level < term.n_levels, "a kept term's channel 0 comes first");
            }
            debug_assert_eq!(
                j,
                term.unknown(level, c),
                "a kept term gives every channel in order"
            );
            row[c] = d;
            c += 1;
            if c == term.width {
                f(term, level, &row[..c]);
                c = 0;
            }
        });
    }
}

/// A kept term with more than one channel, whose levels' blocks of `S` [`SplitRows::level_cross`]
/// gathers: its unknowns, level count and width, and where its slots and level pairs start among
/// all such terms'.
pub(super) struct LevelTerm {
    pub(super) range: Range<usize>,
    pub(super) n_levels: usize,
    pub(super) width: usize,
    base: usize,
    pair_base: usize,
}

impl LevelTerm {
    /// Level `level`'s channel pair `c < c2` in `level_cross`'s output.
    pub(super) fn pair(&self, level: usize, c: usize, c2: usize) -> usize {
        let w = self.width;
        self.pair_base + level * self.pairs_per_level() + c * w - c * (c + 1) / 2 + (c2 - c - 1)
    }

    fn pairs_per_level(&self) -> usize {
        self.width * (self.width - 1) / 2
    }

    /// Where its level pairs end among all the terms'.
    fn pairs_end(&self) -> usize {
        self.pair_base + self.n_levels * self.pairs_per_level()
    }

    /// Channel `c` of level `level`'s unknown.
    pub(super) fn unknown(&self, level: usize, c: usize) -> usize {
        self.range.start + c * self.n_levels + level
    }

    /// Channel `c` of level `level`'s place among all the terms' slots.
    fn slot(&self, level: usize, c: usize) -> usize {
        self.base + self.unknown(level, c) - self.range.start
    }

    /// `f(pair, c, c2)` for each of level `level`'s channel pairs `c < c2`. Here and in its other
    /// methods `level` is the term's own level.
    #[inline(always)]
    fn pairs(&self, level: usize, mut f: impl FnMut(usize, usize, usize)) {
        for c in 0..self.width {
            for c2 in c + 1..self.width {
                f(self.pair(level, c, c2), c, c2);
            }
        }
    }
}

/// [`SplitRows::map_projected`]'s pass.
struct ProjectMap<'a, 's, T, R, W, const K: usize> {
    rows: &'a SplitRows<'s, T, R, W>,
    x: &'a [[f64; K]],
}

impl<T: KeptTerms + Copy, R: TermRow, W: RowScale, const K: usize> FittedMap<K>
    for ProjectMap<'_, '_, T, R, W, K>
{
    #[inline]
    fn moments(&self, _: usize, start: usize, segment: &mut [[f64; K]], m: &mut [[f64; K]]) {
        // Copied: read through `self`, each row reloads `rows` after a store to `segment`.
        let rows = *self.rows;
        (rows.kept).dot_rows(start, self.x, |i| rows.scale(i), segment);
        rows.moments(start, segment, 1.0, m);
    }

    #[inline]
    fn fit(&self, level: usize, start: usize, segment: &[[f64; K]], m: &mut [[f64; K]]) {
        self.rows.join(level, start, segment, m);
    }

    #[inline]
    fn apply(&self, _: usize, start: usize, segment: &mut [[f64; K]], fit: &[[f64; K]]) {
        self.rows.remove_fit(start, segment, fit);
    }
}

/// [`SplitRows::partial_out`]'s pass: `v ← (I − P_e) v`, rescued.
struct PartialOut<'a, 's, T, R, W> {
    rows: &'a SplitRows<'s, T, R, W>,
}

impl<T: KeptTerms, R: TermRow, W: RowScale> FittedMap<1> for PartialOut<'_, '_, T, R, W> {
    #[inline]
    fn moments(&self, _: usize, start: usize, segment: &mut [[f64; 1]], m: &mut [[f64; 1]]) {
        self.rows.moments(start, segment, 1.0, m);
    }

    #[inline]
    fn fit(&self, level: usize, start: usize, segment: &[[f64; 1]], m: &mut [[f64; 1]]) {
        self.rows.join(level, start, segment, m);
    }

    #[inline]
    fn apply(&self, _: usize, start: usize, segment: &mut [[f64; 1]], fit: &[[f64; 1]]) {
        self.rows.remove_fit(start, segment, fit);
    }
}

/// Rows [`ProjectSum`] holds between `e`'s part and the kept terms' where they run apart.
const STAGE: usize = 64;

/// [`SplitRows::sum_projected`]'s pass.
struct ProjectSum<'a, 's, T, R, W, const K: usize> {
    rows: &'a SplitRows<'s, T, R, W>,
    v: &'a [[f64; K]],
}

impl<T: KeptTerms + Copy, R: TermRow, W: RowScale, const K: usize> FittedSum<K>
    for ProjectSum<'_, '_, T, R, W, K>
{
    #[inline]
    fn moments(&self, _: usize, rows: Range<usize>, m: &mut [[f64; K]]) {
        self.rows.moments(rows.start, &self.v[rows], 1.0, m);
    }

    #[inline]
    fn fit(&self, level: usize, m: &mut [[f64; K]]) {
        self.rows.solve(level, m);
    }

    #[inline]
    fn apply(&self, _: usize, rows: Range<usize>, fit: &[[f64; K]], acc: &mut [[f64; K]]) {
        // Copied: read through `self`, each row reloads `split` after a store to `acc`.
        let split = *self.rows;
        if !T::BY_SEGMENT {
            for (i, &v_i) in rows.clone().zip(&self.v[rows]) {
                split.add(i, split.remove(i, v_i, fit), acc);
            }
            return;
        }
        // Each shape is matched once a call, so the rows go a stage at a time: `e`'s part
        // removed from a stage's copy, then the copy added through the kept terms.
        let mut stage = [[0.0; K]; STAGE];
        for (c, v) in self.v[rows.clone()].chunks(STAGE).enumerate() {
            let (start, stage) = (rows.start + c * STAGE, &mut stage[..v.len()]);
            stage.copy_from_slice(v);
            (split.eliminated).remove_rows(start, stage, |i| split.scale(i), fit);
            (split.kept).add_rows(start, stage, |i| split.scale(i), acc);
        }
    }
}

impl<'s> SplitDesign<'s> {
    /// `A` split around `e` with `kept` for `A_k`, `eliminated` for `A_e` and `sqrt` for `W^{1/2}`.
    fn split<T, R, W>(&'s self, kept: T, eliminated: R, sqrt: W) -> SplitRows<'s, T, R, W> {
        SplitRows {
            kept,
            eliminated,
            sqrt,
            inverse: &self.eliminated_inverse,
            segments: self.incidence.segments(),
        }
    }

    /// The kept terms with more than one channel, in [`SplitRows::level_cross`]'s order, and the
    /// length of its output.
    pub(super) fn level_terms(&self) -> (Vec<LevelTerm>, usize) {
        let layout = self.layout();
        let (mut base, mut pair_base) = (0, 0);
        let terms: Vec<LevelTerm> = (self.unknowns().blocks())
            .filter(|&(t, _)| layout.terms()[t].n_columns() > 1)
            .map(|(t, range)| {
                let term = LevelTerm {
                    n_levels: layout.terms()[t].n_levels(),
                    width: layout.terms()[t].n_columns(),
                    base,
                    pair_base,
                    range,
                };
                (base, pair_base) = (base + term.range.len(), term.pairs_end());
                term
            })
            .collect();
        (terms, pair_base)
    }

    /// `A` split around `e` at any shape.
    pub(super) fn dynamic(&'s self) -> SplitRows<'s, DynamicKept<'s>, TermBlock<'s>> {
        self.split(
            DynamicKept::new(self),
            self.term(self.eliminated()),
            self.weights.sqrt(),
        )
    }
}

/// A product over `A`'s rows split around `e`.
pub(super) trait ReducedKernel {
    fn run<T: KeptTerms + Copy, R: TermRow, W: RowScale>(self, rows: &SplitRows<'_, T, R, W>);
}

/// Runs `kernel` on `A` split around `e` at fixed widths where fused: `e` at every [`Rows`] shape,
/// `A_k` at `kept`'s, and `W^{1/2}` as [`Unweighted`] where `W = I`.
pub(super) fn with_split(
    design: &SplitDesign<'_>,
    kept: &KeptSide<'_>,
    kernel: impl ReducedKernel,
) {
    match design.term(design.eliminated()).rows() {
        Rows::I0(row) => with_kept(design, kept, kernel, row),
        Rows::I1(row) => with_kept(design, kept, kernel, row),
        Rows::I2(row) => with_kept(design, kept, kernel, row),
        Rows::I3(row) => with_kept(design, kept, kernel, row),
        Rows::S1(row) => with_kept(design, kept, kernel, row),
        Rows::S2(row) => with_kept(design, kept, kernel, row),
        Rows::S3(row) => with_kept(design, kept, kernel, row),
        Rows::Dynamic(block) => with_kept(design, kept, kernel, block),
    }
}

/// Runs `kernel` on `A` split around `e` with every term's shape matched as it runs, once a
/// segment ([`KeptSide`], [`Rows`]): two copies of the kernel, where [`with_split`] makes one
/// per fused shape, around the same loops over a segment's rows, so each value is as
/// [`with_split`] gives it.
pub(super) fn with_any_shape(
    design: &SplitDesign<'_>,
    kept: &KeptSide<'_>,
    kernel: impl ReducedKernel,
) {
    let eliminated = design.term(design.eliminated()).rows();
    match design.weights.sqrt() {
        None => kernel.run(&design.split(kept, eliminated, Unweighted)),
        Some(sqrt) => kernel.run(&design.split(kept, eliminated, sqrt)),
    }
}

/// Runs `$body` with `$kept` the kept terms of `$side` at the shape they run at.
macro_rules! at_kept {
    ($side:expr, $kept:ident => $body:expr) => {{
        use FusedKept::{OneSlope, Plain, TwoSlopes};
        match $side {
            KeptSide::One(a) => match *a {
                Plain($kept) => $body,
                OneSlope($kept) => $body,
                TwoSlopes($kept) => $body,
            },
            // Narrower first, whichever comes first in `x`.
            KeptSide::Pair(a, b) => match (*a, *b) {
                (Plain(a), Plain(b)) => at_kept!(@pair $kept, a, b, $body),
                (OneSlope(a), OneSlope(b)) => at_kept!(@pair $kept, a, b, $body),
                (TwoSlopes(a), TwoSlopes(b)) => at_kept!(@pair $kept, a, b, $body),
                (Plain(a), OneSlope(b)) | (OneSlope(b), Plain(a)) => {
                    at_kept!(@pair $kept, a, b, $body)
                }
                (Plain(a), TwoSlopes(b)) | (TwoSlopes(b), Plain(a)) => {
                    at_kept!(@pair $kept, a, b, $body)
                }
                (OneSlope(a), TwoSlopes(b)) | (TwoSlopes(b), OneSlope(a)) => {
                    at_kept!(@pair $kept, a, b, $body)
                }
            },
            KeptSide::Dynamic(dynamic) => match dynamic {
                DynamicKept::Plain(terms) => at_kept!(@slice $kept, terms, $body),
                DynamicKept::Mixed(terms) => at_kept!(@slice $kept, terms, $body),
            },
        }
    }};
    (@pair $kept:ident, $a:ident, $b:ident, $body:expr) => {{
        let $kept = ($a, $b);
        $body
    }};
    (@slice $kept:ident, $terms:ident, $body:expr) => {{
        let $kept = &$terms[..];
        $body
    }};
}

/// `A_k`'s rows at the shape they run at, classified once per solve: one or two kept terms at
/// fixed widths, each an intercept with at most two slopes, else [`DynamicKept`].
pub(super) enum KeptSide<'p> {
    One(FusedKept<'p>),
    Pair(FusedKept<'p>, FusedKept<'p>),
    Dynamic(DynamicKept<'p>),
}

impl<'p> KeptSide<'p> {
    pub(super) fn new(design: &'p SplitDesign<'_>) -> Self {
        let mut kept =
            (design.unknowns().blocks()).map(|(t, at)| FusedKept::of(design.term(t), at.start));
        match (kept.next(), kept.next(), kept.next()) {
            (Some(Some(a)), None, None) => Self::One(a),
            (Some(Some(a)), Some(Some(b)), None) => Self::Pair(a, b),
            _ => Self::Dynamic(DynamicKept::new(design)),
        }
    }
}

/// Any shape, matched once a segment where a product runs over one, so the loop inside is the
/// shape's own.
impl KeptTerms for KeptSide<'_> {
    const BY_SEGMENT: bool = true;

    #[inline(always)]
    fn slots(&self, i: usize, f: impl FnMut(usize, f64)) {
        at_kept!(self, kept => kept.slots(i, f))
    }

    #[inline(always)]
    fn dot_rows<const K: usize>(
        &self,
        start: usize,
        x: &[[f64; K]],
        scale: impl Fn(usize) -> f64,
        out: &mut [[f64; K]],
    ) {
        at_kept!(self, kept => kept.dot_rows(start, x, scale, out))
    }

    #[inline(always)]
    fn add_rows<const K: usize>(
        &self,
        start: usize,
        values: &[[f64; K]],
        scale: impl Fn(usize) -> f64,
        acc: &mut [[f64; K]],
    ) {
        at_kept!(self, kept => kept.add_rows(start, values, scale, acc))
    }
}

/// A kept term at a shape the kept side fuses.
#[derive(Clone, Copy)]
pub(super) enum FusedKept<'p> {
    Plain(KeptRow<'p, Row<'p, true, 0>>),
    OneSlope(KeptRow<'p, Row<'p, true, 1>>),
    TwoSlopes(KeptRow<'p, Row<'p, true, 2>>),
}

impl<'p> FusedKept<'p> {
    /// `term`, its block from `start` in `x`, if an intercept with at most two slopes.
    fn of(term: TermBlock<'p>, start: usize) -> Option<Self> {
        match term.rows() {
            Rows::I0(row) => Some(Self::Plain(KeptRow::new(&term, row, start))),
            Rows::I1(row) => Some(Self::OneSlope(KeptRow::new(&term, row, start))),
            Rows::I2(row) => Some(Self::TwoSlopes(KeptRow::new(&term, row, start))),
            _ => None,
        }
    }
}

/// Runs `kernel` with `eliminated` and `A_k` at `kept`'s shape.
#[inline(always)]
fn with_kept<R: TermRow>(
    design: &SplitDesign<'_>,
    kept: &KeptSide<'_>,
    kernel: impl ReducedKernel,
    eliminated: R,
) {
    macro_rules! run {
        ($kept:expr) => {
            match design.weights.sqrt() {
                None => kernel.run(&design.split($kept, eliminated, Unweighted)),
                Some(sqrt) => kernel.run(&design.split($kept, eliminated, sqrt)),
            }
        };
    }
    at_kept!(kept, shape => run!(shape))
}
