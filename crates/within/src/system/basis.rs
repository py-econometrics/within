//! `R`: each term's slopes orthogonalized by a weighted QR over the term's levels.

use std::borrow::Cow;

use rayon::prelude::*;

mod level_moments;

use super::RowWeights;
use crate::design::Slopes;
use crate::design::{TermIncidence, TermLayout};
use crate::linalg::{dot, GramBasisWorkspace, PivotOrder};
use level_moments::{LevelMean, LevelMoments, WeightedRows};

/// Rows per parallel task of a sweep's row pass.
const ROW_CHUNK: usize = 1 << 14;

/// An entry of `X̃_t` within this of its row's largest, the intercept's `1/√w_l` included, is what
/// rounding leaves of a 0. Kept, it can be a column's only entry on a level of `e`, and pass for a
/// direction that level identifies.
const ENTRY_ROUNDING: f64 = 4.0 * f64::EPSILON;

/// The least entry of `X̃_t` but 0: approx-chol takes none below it, whose products may be subnormal.
const LEAST_ENTRY: f64 = f64::MIN_POSITIVE / f64::EPSILON;

/// Levels per parallel task of a per-level pass.
const LEVEL_GROUP: usize = 1024;

/// `X_t = X̃_t·R_t⁻¹`: the term's slopes `W`-orthogonal within each level, with `R_t`.
pub(super) struct OrthogonalSlopes {
    /// `X̃_t`; empty for a slope-free term, whose `R_t` is the identity.
    columns: Vec<Vec<f64>>,
    /// Per level `u = factor·z − shift`, a row-major `V×V` block whose rows past the rank are zero.
    /// Triangular in the order of [`pivot`].
    factor: Vec<f64>,
    shift: Vec<f64>,
    /// The caller's slopes the data cannot identify, per level, each through the ones it keeps.
    unidentified: DroppedSlopes,
}

impl Slopes<'_> {
    /// `X̃_t` and `R_t` by two weighted Cholesky QR passes over each level of `term`, in place.
    /// Unidentified directions become zero columns, so they solve to `0`.
    /// Two passes (CholeskyQR2) leave an orthonormality error of eps, not eps·κ(G). `Err` is a slope
    /// whose squares overflow.
    pub(super) fn orthogonalize(
        self,
        term: TermIncidence<'_>,
        weights: &RowWeights,
    ) -> Result<OrthogonalSlopes, usize> {
        let mut columns: Vec<Vec<f64>> = self
            .columns
            .into_iter()
            .map(|z| match z {
                Cow::Owned(z) => z,
                Cow::Borrowed(z) => z.par_iter().with_min_len(ROW_CHUNK).copied().collect(),
            })
            .collect();
        let (layout, v) = (term.layout(), columns.len());
        let n_levels = layout.n_levels();
        if v == 0 {
            return Ok(OrthogonalSlopes {
                columns,
                factor: Vec::new(),
                shift: Vec::new(),
                unidentified: DroppedSlopes::default(),
            });
        }
        let rows = WeightedRows::new(term, weights);
        let intercept = rows.intercept();
        let moments = LevelMoments::build(&rows, &views(&columns));
        if let Some(slope) = moments.overflowed() {
            return Err(slope);
        }
        let (first, kept) = Sweeps::orthonormalize(&moments, PivotOrder::Largest, n_levels, v);
        let unidentified = DroppedSlopes::build(&moments, &first, &kept);
        drop(moments);
        first.apply(term.levels(), &intercept, &mut columns);

        // The rank tolerance keeps the first pass well-conditioned, so this one drops nothing. The
        // first one's order leaves `factor` triangular.
        let moments = LevelMoments::build(&rows, &views(&columns));
        let (second, kept_again) = Sweeps::orthonormalize(&moments, PivotOrder::Given, n_levels, v);
        drop(moments);
        debug_assert_eq!(
            kept_again.iter().filter(|&&k| k).count(),
            kept.iter().filter(|&&k| k).count(),
            "the second pass dropped a slope the first kept"
        );
        second.apply(term.levels(), &intercept, &mut columns);

        let (factor, shift) = first.compose(&second);
        Ok(OrthogonalSlopes {
            columns,
            factor,
            shift,
            unidentified,
        })
    }
}

impl OrthogonalSlopes {
    pub(super) fn columns(&self) -> &[Vec<f64>] {
        &self.columns
    }

    /// The caller's slopes the data cannot identify in `level`.
    pub(super) fn dropped(&self, level: usize) -> impl Iterator<Item = usize> + '_ {
        self.unidentified.of_level(level).map(|(j, _)| j)
    }

    /// How many slopes the data identify in `level`.
    pub(super) fn rank(&self, level: usize) -> usize {
        self.columns.len() - self.dropped(level).count()
    }

    /// Level `level`'s solve slopes in the caller's: `u = factor·z − shift`, `factor` row-major
    /// `V×V` with its rows past the rank zero.
    fn to_solve(&self, level: usize) -> (&[f64], &[f64]) {
        let v = self.columns.len();
        (
            &self.factor[level * v * v..][..v * v],
            &self.shift[level * v..][..v],
        )
    }

    /// The caller's slopes by row, back from `X̃_t`: up to rounding, which grows with the largest
    /// ratio of mean to spread among a level's slopes, and on a slope its level drops up to the rank
    /// tolerance. A row of weight 0 may get another value.
    pub(super) fn caller_columns(&self, levels: &[u32]) -> Vec<Vec<f64>> {
        let v = self.columns.len();
        if v == 0 {
            return Vec::new();
        }
        let size = (1 + v) * v;
        let mut maps = vec![0.0; self.shift.len() * (1 + v)];
        maps.par_chunks_exact_mut(size)
            .enumerate()
            .with_min_len(LEVEL_GROUP)
            .for_each(|(level, map)| self.to_caller(level, map));
        let column = |j: usize| {
            let entry = |(i, &level): (usize, &u32)| {
                let map = &maps[level as usize * size..][..size];
                let along = map[v..].chunks_exact(v).zip(&self.columns);
                map[j] + along.map(|(g, u)| g[j] * u[i]).sum::<f64>()
            };
            let rows = levels.par_iter().enumerate().with_min_len(ROW_CHUNK);
            rows.map(entry).collect()
        };
        (0..v).map(column).collect()
    }

    /// Level `level`'s slopes in the caller's from its solve slopes, `z_j = a_j + Σ_k γ_jk·u_k`: `map`
    /// (row-major `(1 + V) × V`, zeros) gets `a`, then `γ`'s columns. The kept slopes solve
    /// `factor·z = u + shift` by substitution; a dropped one reads through the ones it combines.
    fn to_caller(&self, level: usize, map: &mut [f64]) {
        let v = self.columns.len();
        let (factor, shift) = self.to_solve(level);
        // Each row of `map` is `z` for one right-hand side, 0 where it is not solved yet.
        for (k, (w, &shift)) in factor.chunks_exact(v).zip(shift).enumerate() {
            let Some(p) = pivot(factor, v, k) else {
                break;
            };
            for (c, z) in map.chunks_exact_mut(v).enumerate() {
                let own = if c == 0 { shift } else { f64::from(c == 1 + k) };
                z[p] = (own - dot(w, z)) / w[p];
            }
        }
        for (j, combination) in self.unidentified.of_level(level) {
            for (c, z) in map.chunks_exact_mut(v).enumerate() {
                let own = if c == 0 { combination[0] } else { 0.0 };
                z[j] = own + dot(&combination[1..], z);
            }
        }
    }

    /// Map this term's block of solve-basis coefficients back: `block ← R_t·block`.
    pub(super) fn back_transform(&self, layout: &TermLayout, block: &mut [f64]) {
        let slope = slope_slot(layout);
        let v = self.columns.len();
        debug_assert_eq!(v, layout.n_slopes());
        if v == 0 {
            return;
        }
        let mut b = vec![0.0; v];
        for l in 0..layout.n_levels() {
            let (w, shift) = self.to_solve(l);
            b.fill(0.0);
            let mut offset = 0.0;
            for ((k, w_row), s) in w.chunks_exact(v).enumerate().zip(shift) {
                let bk = block[slope(k, l)];
                offset += bk * s;
                for (bj, wj) in b.iter_mut().zip(w_row) {
                    *bj += wj * bk;
                }
            }
            for (j, &bj) in b.iter().enumerate() {
                block[slope(j, l)] = bj;
            }
            if let Some(intercept) = layout.intercept_column() {
                block[layout.block_column(intercept)][l] -= offset;
            }
        }
    }

    /// The inverse of [`Self::back_transform`], `block ← R_t⁻¹·block`, on the slopes each level keeps;
    /// it leaves out what `block` holds for a dropped one.
    pub(super) fn transform(&self, layout: &TermLayout, block: &mut [f64]) {
        let slope = slope_slot(layout);
        let v = self.columns.len();
        debug_assert_eq!(v, layout.n_slopes());
        if v == 0 {
            return;
        }
        let (mut gram, mut z) = (GramBasisWorkspace::new(v), vec![0.0; v]);
        for l in 0..layout.n_levels() {
            let (w, shift) = self.to_solve(l);
            // `Wᵀa = β` as `a = W z`, `z = (WᵀW)⁻¹β = QᵀQβ`. Squaring `W` costs digits a start can spare.
            let q = gram.orthonormalize(PivotOrder::Largest, |g| {
                for (at, g) in g.iter_mut().enumerate() {
                    *g = w.chunks_exact(v).map(|w| w[at / v] * w[at % v]).sum();
                }
            });
            z.fill(0.0);
            for q in q.rows.chunks_exact(v) {
                let c: f64 = (0..v).map(|j| q[j] * block[slope(j, l)]).sum();
                z.iter_mut().zip(q).for_each(|(z, q)| *z += c * q);
            }
            let mut offset = 0.0;
            for ((k, w_row), s) in w.chunks_exact(v).enumerate().zip(shift) {
                let a = dot(w_row, &z);
                offset += a * s;
                block[slope(k, l)] = a;
            }
            if let Some(intercept) = layout.intercept_column() {
                block[layout.block_column(intercept)][l] += offset;
            }
        }
    }
}

/// The slot of slope `j` at a level in its term's block.
fn slope_slot(layout: &TermLayout) -> impl Fn(usize, usize) -> usize + '_ {
    |j, level| layout.block_column(layout.slope_column(j)).start + level
}

/// The slope row `k` of a level's `factor` adds to those of the rows above; `None` past the rank.
fn pivot(factor: &[f64], v: usize, k: usize) -> Option<usize> {
    let (above, row) = factor[..(k + 1) * v].split_at(k * v);
    let new = |&j: &usize| row[j] != 0.0 && above.chunks_exact(v).all(|above| above[j] == 0.0);
    let mut new = (0..v).filter(new);
    let pivot = new.next();
    debug_assert!(new.next().is_none(), "`factor` is not triangular");
    pivot
}

/// The slopes each level drops, each as `α + Σᵢ βᵢ·zᵢ` over the slopes the level keeps, which holds
/// on the level's weighted rows to the rank tolerance: the dropped slope's regression on the kept
/// ones.
#[derive(Default)]
struct DroppedSlopes {
    /// `V`.
    v: usize,
    /// `(level, slope)`, ascending.
    entries: Vec<(u32, u32)>,
    /// Per entry, `α` and then `β` (`V` values, zero off the kept slopes).
    combinations: Vec<f64>,
}

impl DroppedSlopes {
    /// From the first sweep `u = W·(z − c)` and its `kept`: `β = WᵀW·G·e_j`, as `WᵀW` inverts `G`
    /// on the kept slopes and is zero off them, and `α = c_j − β·c`.
    fn build(moments: &LevelMoments, sweep: &Sweeps, kept: &[bool]) -> Self {
        let v = sweep.v;
        let entries: Vec<(u32, u32)> = kept
            .par_chunks_exact(v)
            .enumerate()
            .with_min_len(LEVEL_GROUP)
            .flat_map_iter(|(level, kept)| {
                let dropped = (0..v).filter(|&j| !kept[j]);
                dropped.map(move |j| (level as u32, j as u32))
            })
            .collect();
        debug_assert!(
            entries.is_sorted(),
            "of_level's search needs ascending entries"
        );
        let mut combinations = vec![0.0; entries.len() * (1 + v)];
        combinations
            .par_chunks_exact_mut(1 + v)
            .zip(entries.par_iter())
            .with_min_len(LEVEL_GROUP)
            .for_each_init(
                || vec![0.0; v * v],
                |gram, (combination, &(level, j))| {
                    let (level, j) = (level as usize, j as usize);
                    moments.fill_gram(level, gram);
                    let (w, center) = sweep.level(level);
                    for w_row in w.chunks_exact(v) {
                        // `z_j`'s coordinate along this orthonormal slope.
                        let y = dot(w_row, &gram[j * v..][..v]);
                        for (b, wi) in combination[1..].iter_mut().zip(w_row) {
                            *b += wi * y;
                        }
                    }
                    let beta_c: f64 = (combination[1..].iter().zip(center))
                        .map(|(b, c)| b * c.value())
                        .sum();
                    combination[0] = center[j].value() - beta_c;
                },
            );
        Self {
            v,
            entries,
            combinations,
        }
    }

    /// Level `level`'s dropped slopes, each with its `α` and `β`.
    fn of_level(&self, level: usize) -> impl Iterator<Item = (usize, &[f64])> {
        let width = 1 + self.v;
        let start = self.entries.partition_point(|&(l, _)| (l as usize) < level);
        let entries = self.entries[start..].iter().enumerate();
        entries
            .take_while(move |(_, &(l, _))| l as usize == level)
            .map(move |(i, &(_, j))| {
                (
                    j as usize,
                    &self.combinations[(start + i) * width..][..width],
                )
            })
    }
}

/// Per level `u = W·(z − center)`, `W` in a row-major `V×V` slot whose rows past the rank are
/// zero, so an unidentified direction maps to `0`.
struct Sweeps {
    v: usize,
    w: Vec<f64>,
    /// Within-level weighted means; all-zero for slope-only terms.
    center: Vec<LevelMean>,
}

impl Sweeps {
    /// One Cholesky QR pass over each level's Gram in `moments`, its pivots in `order`; `kept[l·V + j]`
    /// says whether slope `j` survived.
    fn orthonormalize(
        moments: &LevelMoments,
        order: PivotOrder,
        n_levels: usize,
        v: usize,
    ) -> (Self, Vec<bool>) {
        let mut w = vec![0.0; n_levels * v * v];
        let mut center = vec![LevelMean::default(); n_levels * v];
        let mut kept = vec![false; n_levels * v];
        w.par_chunks_exact_mut(v * v)
            .zip(center.par_chunks_exact_mut(v))
            .zip(kept.par_chunks_exact_mut(v))
            .enumerate()
            .with_min_len(LEVEL_GROUP)
            .for_each_init(
                || GramBasisWorkspace::new(v),
                |workspace, (level, ((w, center), kept))| {
                    let basis =
                        workspace.orthonormalize(order, |gram| moments.fill_gram(level, gram));
                    w[..basis.rows.len()].copy_from_slice(basis.rows);
                    kept.copy_from_slice(basis.kept);
                    if let Some(mean) = moments.mean(level) {
                        center.copy_from_slice(mean);
                    }
                },
            );
        (Self { v, w, center }, kept)
    }

    fn level(&self, level: usize) -> (&[f64], &[LevelMean]) {
        let v = self.v;
        (
            &self.w[level * v * v..][..v * v],
            &self.center[level * v..][..v],
        )
    }

    /// Rewrites each row of `slopes` (one `Vec` per column) by its level's sweep, 0 for an entry
    /// within its [`ENTRY_ROUNDING`] or below [`LEAST_ENTRY`]; `intercept` is each level's normalized
    /// intercept entry, 0 without one.
    fn apply(&self, levels: &[u32], intercept: &[f64], slopes: &mut [Vec<f64>]) {
        let v = self.v;
        let mut columns: Vec<_> = slopes.iter_mut().map(|c| c.chunks_mut(ROW_CHUNK)).collect();
        let chunks: Vec<Vec<&mut [f64]>> = (0..levels.len().div_ceil(ROW_CHUNK))
            .map(|_| {
                columns
                    .iter_mut()
                    .map(|c| c.next().expect("a chunk per column"))
                    .collect()
            })
            .collect();
        chunks
            .into_par_iter()
            .zip(levels.par_chunks(ROW_CHUNK))
            .for_each(|(mut columns, levels)| {
                let mut z_row = vec![0.0; v];
                for (r, &level) in levels.iter().enumerate() {
                    let (w, center) = self.level(level as usize);
                    for ((zr, col), c) in z_row.iter_mut().zip(&columns).zip(center) {
                        *zr = c.centre(col[r]);
                    }
                    let mut largest = intercept[level as usize];
                    for (col, w_row) in columns.iter_mut().zip(w.chunks_exact(v)) {
                        col[r] = dot(w_row, &z_row);
                        largest = largest.max(col[r].abs());
                    }
                    let least = LEAST_ENTRY.max(ENTRY_ROUNDING * largest);
                    for col in &mut columns {
                        // 0 for ∞ and NaN too. Only a row of weight 0 has them: the fit does not
                        // read it, but its own `demeaned` then lacks the slope.
                        col[r] = if col[r].abs() > least { col[r] } else { 0.0 };
                    }
                }
            });
    }

    /// `u = W₂·(W₁·(z − c₁) − c₂)` as `W = W₂·W₁`, `shift = W₂·(W₁·c₁ + c₂)`, `W` reusing
    /// the first sweep's storage.
    fn compose(self, second: &Self) -> (Vec<f64>, Vec<f64>) {
        let Self { v, mut w, center } = self;
        let mut shift = vec![0.0; center.len()];
        w.par_chunks_exact_mut(v * v)
            .zip(shift.par_chunks_exact_mut(v))
            .enumerate()
            .with_min_len(LEVEL_GROUP)
            .for_each_init(
                || (vec![0.0; v], vec![0.0; v * v]),
                |(centre, composed), (level, (w1, s))| {
                    let c1 = &center[level * v..][..v];
                    let (w2, c2) = second.level(level);
                    for ((cm, w1_row), c2m) in centre.iter_mut().zip(w1.chunks_exact(v)).zip(c2) {
                        let w1c1: f64 = w1_row.iter().zip(c1).map(|(a, c)| a * c.value()).sum();
                        *cm = w1c1 + c2m.value();
                    }
                    composed.fill(0.0);
                    for ((row, w2_row), sk) in composed
                        .chunks_exact_mut(v)
                        .zip(w2.chunks_exact(v))
                        .zip(s.iter_mut())
                    {
                        for (&a, w1_row) in w2_row.iter().zip(w1.chunks_exact(v)) {
                            for (rj, &b) in row.iter_mut().zip(w1_row) {
                                *rj += a * b;
                            }
                        }
                        *sk = dot(w2_row, centre);
                    }
                    w1.copy_from_slice(composed);
                },
            );
        (w, shift)
    }
}

fn views(slopes: &[Vec<f64>]) -> Vec<&[f64]> {
    slopes.iter().map(Vec::as_slice).collect()
}
