//! `D̃`'s rows split around `e`, read a row at a time as `A`'s ([`SplitRows`]): `A_k`'s rows and
//! `P_l` over `e`'s segments, each at fixed widths where [`with_split`] fuses them. The rows are
//! sorted by `e`, so `A_e` is block-diagonal by segment and `G_ee` diagonal: `P_e` acts on each
//! level's segment alone, `P_l = A_{e,l} G_l⁻¹ A_{e,l}ᵀ`.

use std::ops::Range;

use inflight::Interruption;
use rayon::prelude::*;
use schwarz_precond::{MemBuffer, MemStack, Pack, PackMut, StackReq};

use super::term::{axpy, scaled, Row, Rows, TermBlock, TermRow};
use super::{Check, SplitDesign};
use crate::design::{Columns, FittedMap, FittedSum, Group, LevelSegments, RowMap, Whole};

/// `D̃_k`, the kept terms' block, read a row at a time.
pub(super) trait KeptTerms: Sync {
    /// `f(j, d)` for each `d = D̃_k[i, j]` of row `i`, zero or not.
    fn slots(&self, i: usize, f: impl FnMut(usize, f64));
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
    pub(super) fn new(term: &TermBlock<'p>, row: R, start: usize) -> Self {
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
    #[inline(always)]
    fn slots(&self, i: usize, f: impl FnMut(usize, f64)) {
        (**self).slots(i, f);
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
/// heavy one's cancellation. The 2 covers the subtraction itself, which dominates on few rows.
/// Measured, absorbed slopes round to at most 2.9ε on 2 rows and 0.04·rows·ε on up to 10⁶ rows,
/// weighted or not; the near-combination slope the solver must keep lies 11ε above its 8-row span.
/// A worst-case bound, `(2√w + 3 + 6v)·rows·ε/2` with CholeskyQR2's orthogonality, would mask it.
pub(super) fn rounding_slack(rows: usize, own: f64) -> f64 {
    (rows as f64 + 2.0) * f64::EPSILON * own
}

/// What rounding leaves of a row of size `y` in `b = (I − P_e) y` and in sums over the `rows` rows of
/// `b`. The first part does not grow with a level's rows: the second pass over `y` takes out what the
/// first's sums leave. Half of it is enough on small random designs, a quarter is not.
pub(super) fn row_rounding(rows: usize, y: f64, b: f64) -> f64 {
    4.0 * f64::EPSILON * y + rounding_slack(rows, b)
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

    /// `(A_k x)_i` in columns `at`.
    #[inline(always)]
    pub(super) fn dot<const K: usize>(&self, at: impl Columns<K>, i: usize, x: &[f64]) -> [f64; K] {
        // Fold from -0.0, the additive identity, so it folds away; `const`, or each row calls
        // `memset_pattern16`.
        let mut acc = const { [-0.0; K] };
        self.kept.slots(i, |j, d| axpy(&mut acc, d, at.row(x, j)));
        scaled(self.scale(i), &acc)
    }

    /// `acc += value · A_k[i, :]ᵀ` in columns `at`.
    #[inline(always)]
    fn add<const K: usize>(&self, at: impl Columns<K>, i: usize, value: [f64; K], acc: &mut [f64]) {
        let value = scaled(self.scale(i), &value);
        (self.kept).slots(i, |j, d| axpy(at.row_mut(acc, j), d, &value));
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

    /// `fit = G_l⁻¹ fit`, unrescued as in [`sum_projected`](Self::sum_projected): an overflowed
    /// moment stays non-finite, which only [`refold`](ProjectMap::refold) repairs.
    #[inline(always)]
    fn solve<const K: usize>(&self, at: impl Columns<K>, level: usize, fit: &mut [f64]) {
        for (c, &g) in self.inverse(level).iter().enumerate() {
            let f = at.row_mut(fit, c);
            *f = scaled(g, f);
        }
    }

    /// `v_i − A_e[i, :] · fit` in columns `at` of `fit`.
    #[inline(always)]
    pub(super) fn remove<const K: usize>(
        &self,
        at: impl Columns<K>,
        i: usize,
        v_i: &[f64; K],
        fit: &[f64],
    ) -> [f64; K] {
        let mut f = [0.0; K];
        (self.eliminated).row(i, |c, r| axpy(&mut f, r, at.row(fit, c)));
        let s = self.scale(i);
        // Not written out for one column: optimised, unweighted slopes then lose 11% a product.
        std::array::from_fn(|c| v_i[c] - s * f[c])
    }

    /// What [`map_projected`](Self::map_projected) and [`sum_projected`](Self::sum_projected)
    /// take from a stack for a sum of length `n` in each of `columns` columns.
    pub(super) fn scratch(&self, n: usize, columns: usize) -> StackReq {
        self.segments.scratch(n, self.width(), columns)
    }

    /// `y ← f(y) + (I − P_e) A_k x`, rescued, each column as it is alone; partial once `stop` says
    /// yes, as [`sum_projected`](Self::sum_projected)'s `out` is.
    pub(super) fn map_projected<const SEVERAL: bool>(
        &self,
        y: PackMut,
        f: RowMap,
        stack: &mut MemStack,
        x: Pack,
        stop: &(dyn Fn() -> bool + Sync),
    ) where
        T: Copy,
    {
        let pass = ProjectMap {
            rows: self,
            x: Some(x.as_flat()),
        };
        (self.segments).map_fitted::<SEVERAL>(y, stack, f, &pass, None, stop);
    }

    /// `out = A_kᵀ (I − P_e) v`, unrescued, each column as it is alone.
    pub(super) fn sum_projected<const SEVERAL: bool>(
        &self,
        out: PackMut,
        stack: &mut MemStack,
        v: Pack,
        stop: &(dyn Fn() -> bool + Sync),
    ) where
        T: Copy,
    {
        let pass = ProjectSum {
            rows: self,
            v: v.as_flat(),
        };
        (self.segments).sum_fitted::<SEVERAL>(out, stack, &pass, stop);
    }

    /// `v ← (I − P_e) v` twice, rescued, the second pass removing what the first left in
    /// rounding. Returns `G_ee⁻¹ A_eᵀ v`, both passes' fits summed, level-major.
    fn partial_out(&self, v: &mut [f64], stop: &(dyn Fn() -> bool + Sync)) -> Vec<f64>
    where
        T: Copy,
    {
        let mut buffer = MemBuffer::new(self.segments.scratch(0, self.width(), 1));
        let mut fits = [vec![0.0; self.inverse.len()], vec![0.0; self.inverse.len()]];
        let pass = ProjectMap {
            rows: self,
            x: None,
        };
        for fits in &mut fits {
            let (v, stack) = (PackMut::new(v, 1), MemStack::new(&mut buffer));
            (self.segments).map_fitted::<false>(v, stack, &|_| (), &pass, Some(fits), stop);
        }
        let [mut first, second] = fits;
        for (f, s) in first.iter_mut().zip(&second) {
            *f += s;
        }
        first
    }

    /// Whether `A_kᵀ b` is only rounding off the columns where `diagonal` is 0, `b = y − A_e x_e` the
    /// residual of `y`'s fit on `e`. An entry `b_i` is within its slack `((I + |P_e|) h)_i`, `h` what
    /// [`row_rounding`] leaves of the rows it is made of; and an entry of `A_kᵀ b` within the slacks
    /// of the other `b_i`, so a light row that `A_k` explains is not lost in a heavy one's rounding.
    /// Means nothing once `stop` says yes.
    pub(super) fn annihilates(
        &self,
        b: &[f64],
        x_e: &[f64],
        diagonal: &[f64],
        stop: &(dyn Fn() -> bool + Sync),
    ) -> bool {
        let (n, width) = (diagonal.len(), self.width());
        let rounding = |v: f64, slack: f64| v.abs() <= slack && slack < f64::INFINITY;
        let mut sums = vec![0.0; 2 * n];
        let mut buffer = MemBuffer::new(self.segments.sum_scratch(2 * n, width));
        let level = |level: usize, rows: Range<usize>, acc: &mut [f64], fit: &mut [f64]| {
            let h = |i: usize| {
                let mut y = b[i];
                self.row(i, |c, a| y += a * x_e[level * width + c]);
                row_rounding(b.len(), y.abs(), b[i].abs())
            };
            // `G_l⁻¹` first, so large weights do not overflow the sums.
            let inverse = self.inverse(level);
            fit.fill(0.0);
            for i in rows.clone() {
                let h = h(i);
                self.row(i, |c, a| fit[c] += inverse[c] * a.abs() * h);
            }
            for i in rows.clone() {
                let mut slack = h(i);
                self.row(i, |c, a| slack += a.abs() * fit[c]);
                if !rounding(b[i], slack) {
                    self.slots(i, |j, a| {
                        acc[j] += a * b[i];
                        acc[n + j] += a.abs() * slack;
                    });
                }
            }
        };
        (self.segments).sum(&mut sums, width, MemStack::new(&mut buffer), &level, stop);
        let (gradient, slacks) = sums.split_at(n);
        let mut entries = gradient.iter().zip(slacks).zip(diagonal);
        entries.all(|((&g, &slack), &d)| d == 0.0 || rounding(g, slack))
    }

    /// `W^{1/2} y − A_k x`.
    pub(super) fn residual(&self, y: &[f64], x: &[f64]) -> Vec<f64> {
        (y.par_iter().enumerate())
            .map(|(i, &y_i)| self.scale(i) * y_i - self.dot(Whole::<1>, i, x)[0])
            .collect()
    }

    /// `out_j = Σ_l (‖a_{j,l}‖² − Σ_c (a_{c,l}ᵀ a_j)² / g_{c,l})` over `e`'s levels `l`: each
    /// level's part of `A_k`'s column `a_j` less its energy in that level's span, counted where it
    /// exceeds the [`rounding_slack`] of the level's rows and `own = ‖a_{j,l}‖²`.
    pub(super) fn column_energies(&self, out: &mut [f64], interrupted: &(dyn Fn() -> bool + Sync)) {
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
        // `interrupted` is asked between the sum's tasks: once it says yes, the remaining levels
        // are skipped and the caller's check ends the call.
        let stack = MemStack::new(&mut buffer);
        (self.segments).sum(out, 3 * n, stack, &level, interrupted);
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
        let stack = MemStack::new(&mut buffer);
        (self.segments).sum(out, n_slots + widest, stack, &level, &|| false);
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

/// [`SplitRows::map_projected`]'s pass, and with no `x` [`SplitRows::partial_out`]'s, `v ← (I − P_e) v`.
struct ProjectMap<'a, 's, T, R, W> {
    rows: &'a SplitRows<'s, T, R, W>,
    x: Option<&'a [f64]>,
}

impl<T: KeptTerms, R: TermRow, W: RowScale> ProjectMap<'_, '_, T, R, W> {
    /// Column `at` of `fit` from the level's `A_k x`, or `segment`, scaled to a unit peak, so its
    /// moments stay finite.
    #[cold]
    fn refold(&self, at: Group<1>, level: usize, segment: &[f64], fit: &mut [f64]) {
        let (rows, range) = (self.rows, self.rows.segments.rows(level));
        let v = |i| match self.x {
            Some(x) => rows.dot(at, i, x),
            None => *at.row(segment, i - range.start),
        };
        let peak = range.clone().fold(0.0f64, |m, i| m.max(v(i)[0].abs()));
        // A segment with no finite value has no scale; its fit stays non-finite.
        if peak == 0.0 || !peak.is_finite() {
            return;
        }
        let exponent = (peak.log2().floor() as i32).clamp(-1022, 1022);
        let scale = 2f64.powi(-exponent);
        let v = range.clone().map(v);
        (rows.eliminated).moments(at, range.start, v, |i| rows.scale(i) * scale, fit);
        rows.solve(at, level, fit);
        let unscale = 2f64.powi(exponent);
        (0..rows.width()).for_each(|c| at.row_mut(fit, c)[0] *= unscale);
    }
}

impl<T: KeptTerms + Copy, R: TermRow, W: RowScale> FittedMap for ProjectMap<'_, '_, T, R, W> {
    fn len(&self) -> usize {
        self.rows.width()
    }

    #[inline]
    fn moments<const K: usize>(
        &self,
        at: impl Columns<K>,
        start: usize,
        segment: &mut [f64],
        m: &mut [f64],
    ) {
        // Copied: read through `self`, each row reloads `rows` after a store to `segment`.
        let rows = *self.rows;
        let scale = |i| rows.scale(i);
        let Some(x) = self.x else {
            let v = at.rows(segment).copied();
            return (rows.eliminated).moments(at, start, v, scale, m);
        };
        // The fit is of `A_k x` alone: what a row held is no part of the projection.
        let v = at.rows_mut(segment).enumerate().map(|(k, y)| {
            let v = rows.dot(at, start + k, x);
            axpy(y, 1.0, &v);
            v
        });
        (rows.eliminated).moments(at, start, v, scale, m);
    }

    #[inline]
    fn fit<const K: usize>(
        &self,
        at: impl Columns<K>,
        level: usize,
        segment: &[f64],
        m: &mut [f64],
    ) {
        let rows = self.rows;
        rows.solve(at, level, m);
        let finite = |c| at.row(m, c).iter().fold(true, |ok, f| ok & f.is_finite());
        if (0..rows.width()).all(finite) {
            return;
        }
        // A column whose moments overflowed is refolded by itself.
        for at in (0..K).map(|c| at.column(c)) {
            if (0..rows.width()).any(|c| !at.row(m, c)[0].is_finite()) {
                self.refold(at, level, segment, m);
            }
        }
    }

    #[inline]
    fn apply<const K: usize>(
        &self,
        at: impl Columns<K>,
        start: usize,
        segment: &mut [f64],
        fit: &[f64],
    ) {
        for (k, v) in at.rows_mut(segment).enumerate() {
            *v = self.rows.remove(at, start + k, v, fit);
        }
    }
}

/// [`SplitRows::sum_projected`]'s pass.
struct ProjectSum<'a, 's, T, R, W> {
    rows: &'a SplitRows<'s, T, R, W>,
    v: &'a [f64],
}

impl<T: KeptTerms + Copy, R: TermRow, W: RowScale> FittedSum for ProjectSum<'_, '_, T, R, W> {
    fn len(&self) -> usize {
        self.rows.width()
    }

    #[inline]
    fn moments<const K: usize>(&self, at: impl Columns<K>, rows: Range<usize>, m: &mut [f64]) {
        let (split, v) = (self.rows, &self.v[at.values(&rows)]);
        let v = at.rows(v).copied();
        (split.eliminated).moments(at, rows.start, v, |i| split.scale(i), m);
    }

    #[inline]
    fn fit<const K: usize>(&self, at: impl Columns<K>, level: usize, m: &mut [f64]) {
        self.rows.solve(at, level, m);
    }

    #[inline]
    fn apply<const K: usize>(
        &self,
        at: impl Columns<K>,
        rows: Range<usize>,
        fit: &[f64],
        acc: &mut [f64],
    ) {
        // Copied: read through `self`, each row reloads `split` after a store to `acc`.
        let split = *self.rows;
        let v = &self.v[at.values(&rows)];
        for (i, v_i) in rows.zip(at.rows(v)) {
            split.add(at, i, split.remove(at, i, v_i, fit), acc);
        }
    }
}

/// `$body` with `$row` `e`'s rows at their shape.
macro_rules! at_eliminated {
    ($design:expr, $row:ident => $body:expr) => {
        match $design.term($design.eliminated()).rows() {
            Rows::I0($row) => $body,
            Rows::I1($row) => $body,
            Rows::I2($row) => $body,
            Rows::I3($row) => $body,
            Rows::S1($row) => $body,
            Rows::S2($row) => $body,
            Rows::S3($row) => $body,
            Rows::Dynamic($row) => $body,
        }
    };
}

impl<'s> SplitDesign<'s> {
    /// `A` split around `e` with `kept` for `A_k`, `eliminated` for `A_e` and `sqrt` for `W^{1/2}`.
    pub(super) fn split<T, R, W>(
        &'s self,
        kept: T,
        eliminated: R,
        sqrt: W,
    ) -> SplitRows<'s, T, R, W> {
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

    /// [`SplitRows::partial_out`] at `e`'s shape, `check` asked inside its passes.
    pub(super) fn partial_out(
        &self,
        v: &mut [f64],
        check: Check,
    ) -> Result<Vec<f64>, Interruption> {
        let (kept, stop) = (DynamicKept::new(self), || check().is_err());
        let fits = at_eliminated!(self, row => {
            self.split(&kept, row, self.weights.sqrt()).partial_out(v, &stop)
        });
        check().map(|()| fits)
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

/// A product over `A`'s rows split around `e`, compiled for several columns if `SEVERAL`.
pub(super) trait ReducedKernel {
    fn run<const SEVERAL: bool, T: KeptTerms + Copy, R: TermRow, W: RowScale>(
        self,
        rows: &SplitRows<'_, T, R, W>,
    );
}

/// Runs `kernel`, of `columns` columns, on `A` split around `e` at fixed widths where fused: `e` at
/// every [`Rows`] shape, `A_k` at `kept`'s, and `W^{1/2}` as [`Unweighted`] where `W = I`.
pub(super) fn with_split(
    design: &SplitDesign<'_>,
    kept: &KeptSide<'_>,
    columns: usize,
    kernel: impl ReducedKernel,
) {
    at_eliminated!(design, row => with_kept(design, kept, columns, kernel, row));
}

/// `A_k`'s rows at the shapes they run at, classified once per solve.
pub(super) struct KeptSide<'p> {
    /// The kept terms at fixed widths, if each is an intercept with at most two slopes: one or two
    /// run fused.
    fused: Vec<FusedKept<'p>>,
    /// Every kept term, a fused pair's narrower first.
    all: DynamicKept<'p>,
}

impl<'p> KeptSide<'p> {
    pub(super) fn new(design: &'p SplitDesign<'_>) -> Self {
        let terms = design.unknowns().blocks();
        let fused = terms.map(|(t, at)| FusedKept::of(design.term(t), at.start));
        let fused: Vec<_> = fused.collect::<Option<_>>().unwrap_or_default();
        let mut all = DynamicKept::new(design);
        if let (1..=2, DynamicKept::Mixed(terms)) = (fused.len(), &mut all) {
            terms.sort_by_key(|term| term.row.width());
        }
        Self { fused, all }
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

/// Runs `kernel` with `eliminated` and `A_k` at `kept`'s shape. Several columns fuse intercepts
/// alone, else read the list: fused at every width, the shapes with slopes would triple the build.
#[inline(always)]
fn with_kept<R: TermRow>(
    design: &SplitDesign<'_>,
    kept: &KeptSide<'_>,
    columns: usize,
    kernel: impl ReducedKernel,
    eliminated: R,
) {
    use FusedKept::{OneSlope, Plain, TwoSlopes};
    macro_rules! run {
        ($several:literal, $kept:expr) => {
            match design.weights.sqrt() {
                None => {
                    kernel.run::<$several, _, _, _>(&design.split($kept, eliminated, Unweighted))
                }
                Some(sqrt) => {
                    kernel.run::<$several, _, _, _>(&design.split($kept, eliminated, sqrt))
                }
            }
        };
    }
    let one = columns == 1;
    match kept.fused[..] {
        [Plain(a)] => run!(true, a),
        [Plain(a), Plain(b)] => run!(true, (a, b)),
        [OneSlope(a)] if one => run!(false, a),
        [TwoSlopes(a)] if one => run!(false, a),
        [OneSlope(a), OneSlope(b)] if one => run!(false, (a, b)),
        [TwoSlopes(a), TwoSlopes(b)] if one => run!(false, (a, b)),
        // Narrower first, whichever comes first in `x`.
        [Plain(a), OneSlope(b)] | [OneSlope(b), Plain(a)] if one => run!(false, (a, b)),
        [Plain(a), TwoSlopes(b)] | [TwoSlopes(b), Plain(a)] if one => run!(false, (a, b)),
        [OneSlope(a), TwoSlopes(b)] | [TwoSlopes(b), OneSlope(a)] if one => run!(false, (a, b)),
        _ => match &kept.all {
            DynamicKept::Plain(terms) => run!(true, &terms[..]),
            DynamicKept::Mixed(terms) => run!(true, &terms[..]),
        },
    }
}
