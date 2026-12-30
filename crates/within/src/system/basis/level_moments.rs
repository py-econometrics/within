//! Per-level weighted moments of a term's slopes, the input to one orthogonalization pass.

use rayon::prelude::*;

use super::super::RowWeights;
use super::LEVEL_GROUP;
use crate::design::TermIncidence;
use crate::linalg::{two_sum, Sum2};

/// Slope columns one row pass folds into their means.
const MEANS_PER_PASS: usize = 4;
/// Gram entries one row pass folds.
const GRAMS_PER_PASS: usize = 6;

/// Weighted within-level mean and Gram, two-pass so structural zeros stay exact.
pub(super) struct LevelMoments {
    /// Slope columns per level: the stride of the means and the side of each level's Gram.
    n_slopes: usize,
    /// Each level's `v` weighted slope means, row-major; `None` without an intercept.
    means: Option<Vec<LevelMean>>,
    /// Per level, the packed lower triangle of `Σ w (z_j−c_j)(z_k−c_k)`, `c` its means or `0`.
    gram: Vec<f64>,
}

/// Index of `(j, k)`, `k ≤ j`, in a packed row-major lower triangle.
fn tri_index(j: usize, k: usize) -> usize {
    j * (j + 1) / 2 + k
}

/// A term's positive-weight rows, folded per level in the pieces its reduction fixes.
pub(super) struct WeightedRows<'a> {
    term: TermIncidence<'a>,
    n_levels: usize,
    weights: &'a RowWeights,
    /// `None` without an intercept, where no mean needs them.
    levels: Option<Vec<LevelWeight>>,
}

/// A level's weight, and its heaviest row: any row for a level without weight.
#[derive(Clone, Copy, Default)]
struct LevelWeight {
    sum: Sum2,
    heaviest: f64,
    row: usize,
}

impl<'a> WeightedRows<'a> {
    pub(super) fn new(term: TermIncidence<'a>, weights: &'a RowWeights) -> Self {
        let mut rows = Self {
            term,
            n_levels: term.layout().n_levels(),
            weights,
            levels: None,
        };
        rows.levels = term.layout().intercept().then(|| {
            rows.fold(
                LevelWeight::default(),
                |level, _, row, w| {
                    level.sum.add(w);
                    if w > level.heaviest {
                        (level.heaviest, level.row) = (w, row);
                    }
                },
                |l, r| {
                    l.sum.merge(r.sum);
                    if r.heaviest > l.heaviest {
                        (l.heaviest, l.row) = (r.heaviest, r.row);
                    }
                },
            )
        });
        rows
    }

    /// The intercept's `1/√w_l` in each level, 0 without one.
    pub(super) fn intercept(&self) -> Vec<f64> {
        match &self.levels {
            None => vec![0.0; self.n_levels],
            Some(levels) => (levels.iter())
                .map(|level| (level.sum.hi + level.sum.lo).sqrt().recip())
                .collect(),
        }
    }

    /// Per level, `init` folded by `step(state, level, obs, w)`, pieces combined by `merge`.
    fn fold<S: Copy + Send + Sync>(
        &self,
        init: S,
        step: impl Fn(&mut S, usize, usize, f64) + Sync,
        merge: impl Fn(&mut S, &S) + Sync,
    ) -> Vec<S> {
        let mut states = vec![init; self.n_levels];
        self.term.fold(
            init,
            &|s: &mut S, level, obs| {
                let w = self.weights.weight(obs);
                if w > 0.0 {
                    step(s, level, obs, w);
                }
            },
            &merge,
            &mut states[..],
        );
        states
    }
}

impl Sum2 {
    fn add_product(&mut self, a: f64, b: f64) {
        let p = a * b;
        self.add(p);
        self.lo += a.mul_add(b, -p);
    }

    fn quotient(self, divisor: Self) -> Self {
        let (s, s_lo) = two_sum(self.hi, self.lo);
        let (d, d_lo) = two_sum(divisor.hi, divisor.lo);
        let q = s / d;
        // The remainder of a rounded quotient is representable, so this fma is exact.
        let r = (-q).mul_add(d, s) + s_lo - q * d_lo;
        Self { hi: q, lo: r / d }
    }
}

/// A weighted level mean kept as `hi + lo`, so centring carries no eps·|mean| error.
#[derive(Clone, Copy, Default)]
pub(super) struct LevelMean {
    hi: f64,
    lo: f64,
}

impl LevelMean {
    pub(super) fn value(self) -> f64 {
        self.hi + self.lo
    }

    pub(super) fn centre(self, z: f64) -> f64 {
        (z - self.hi) - self.lo
    }
}

/// Columns `first..first + V` of each level's means, in one row pass: `s + Σw(z−s)/Σw`, `s` the value
/// on the level's heaviest row. Summed in halves, as `z` and `s` can lie further apart than the largest
/// float; `0` for a level without weight.
///
/// With `m` the mean, `Q = Σw(z−m)²` and `W` the heaviest weight, `W(s−m)² ≤ Q`. So half the sum over
/// `n` rows is at most `n√(WQ)`: as [`RowWeights`] keeps `W ≤ 2⁹⁶⁰`, finite where `Q` is, up to 2³¹
/// rows. Shifted by a light row far from `m`, the heavy rows' `w(z−s)` could overflow.
fn fold_means<const V: usize>(
    rows: &WeightedRows<'_>,
    levels: &[LevelWeight],
    zs: [&[f64]; V],
    first: usize,
    means: &mut [LevelMean],
) {
    let shifts = levels.par_iter().with_min_len(LEVEL_GROUP);
    let shifts: Vec<[f64; V]> = shifts.map(|l| zs.map(|z| 0.5 * z[l.row])).collect();
    let sums = rows.fold(
        [Sum2::default(); V],
        |sums, level, row, w| {
            for ((sum, z), &s) in sums.iter_mut().zip(&zs).zip(&shifts[level]) {
                let (d, e) = two_sum(0.5 * z[row], -s);
                sum.add_product(w, d);
                sum.lo += w * e;
            }
        },
        |l, r| l.iter_mut().zip(r).for_each(|(l, r)| l.merge(*r)),
    );
    let means = means.chunks_exact_mut(means.len() / rows.n_levels);
    for (((means, level), sums), shifts) in means.zip(levels).zip(&sums).zip(&shifts) {
        if level.sum.hi == 0.0 {
            continue;
        }
        for ((mean, sum), &s) in means[first..].iter_mut().zip(sums).zip(shifts) {
            let q = sum.quotient(level.sum);
            let (hi, lo) = two_sum(s, q.hi);
            let (hi, lo) = two_sum(hi, lo + q.lo);
            *mean = LevelMean {
                hi: 2.0 * hi,
                lo: 2.0 * lo,
            };
        }
    }
}

/// Each level's `v` weighted slope means, row-major, `MEANS_PER_PASS` columns per row pass.
fn level_means(rows: &WeightedRows<'_>, levels: &[LevelWeight], zs: &[&[f64]]) -> Vec<LevelMean> {
    let mut means = vec![LevelMean::default(); rows.n_levels * zs.len()];
    for (pass, group) in zs.chunks(MEANS_PER_PASS).enumerate() {
        let first = pass * MEANS_PER_PASS;
        match *group {
            [a] => fold_means(rows, levels, [a], first, &mut means),
            [a, b] => fold_means(rows, levels, [a, b], first, &mut means),
            [a, b, c] => fold_means(rows, levels, [a, b, c], first, &mut means),
            [a, b, c, d] => fold_means(rows, levels, [a, b, c, d], first, &mut means),
            _ => unreachable!("chunks hold at most MEANS_PER_PASS columns"),
        }
    }
    means
}

/// Packed Gram entries `first..first + P`, the pairs `pairs`, in one row pass.
fn fold_gram<const P: usize>(
    rows: &WeightedRows<'_>,
    zs: &[&[f64]],
    means: Option<&[LevelMean]>,
    pairs: &[(usize, usize)],
    first: usize,
    gram: &mut [f64],
) {
    let pairs: [(usize, usize); P] = pairs.try_into().expect("a chunk of P pairs");
    let v = zs.len();
    let columns = pairs.map(|(j, k)| (zs[j], zs[k]));
    let add = |l: &mut [f64; P], r: &[f64; P]| {
        for (l, r) in l.iter_mut().zip(r) {
            *l += r;
        }
    };
    let levels = match means {
        Some(m) => rows.fold(
            [0.0; P],
            |g, level, obs, w| {
                let c = &m[level * v..];
                for ((g, &(j, k)), &(zj, zk)) in g.iter_mut().zip(&pairs).zip(&columns) {
                    *g += w * c[j].centre(zj[obs]) * c[k].centre(zk[obs]);
                }
            },
            add,
        ),
        None => rows.fold(
            [0.0; P],
            |g, _, obs, w| {
                for (g, &(zj, zk)) in g.iter_mut().zip(&columns) {
                    *g += w * zj[obs] * zk[obs];
                }
            },
            add,
        ),
    };
    let n_pairs = gram.len() / rows.n_levels;
    for (level, g) in levels.iter().enumerate() {
        gram[level * n_pairs + first..][..P].copy_from_slice(g);
    }
}

impl LevelMoments {
    pub(super) fn build(rows: &WeightedRows<'_>, zs: &[&[f64]]) -> Self {
        let v = zs.len();
        let levels = rows.levels.as_deref();
        let means = levels.map(|levels| level_means(rows, levels, zs));
        let m = means.as_deref();
        let pairs: Vec<(usize, usize)> =
            (0..v).flat_map(|j| (0..=j).map(move |k| (j, k))).collect();
        let mut gram = vec![0.0; rows.n_levels * pairs.len()];
        for (pass, group) in pairs.chunks(GRAMS_PER_PASS).enumerate() {
            let first = pass * GRAMS_PER_PASS;
            match group.len() {
                1 => fold_gram::<1>(rows, zs, m, group, first, &mut gram),
                2 => fold_gram::<2>(rows, zs, m, group, first, &mut gram),
                3 => fold_gram::<3>(rows, zs, m, group, first, &mut gram),
                4 => fold_gram::<4>(rows, zs, m, group, first, &mut gram),
                5 => fold_gram::<5>(rows, zs, m, group, first, &mut gram),
                6 => fold_gram::<6>(rows, zs, m, group, first, &mut gram),
                _ => unreachable!("chunks hold at most GRAMS_PER_PASS entries"),
            }
        }
        Self {
            n_slopes: v,
            means,
            gram,
        }
    }

    /// The first slope whose sum of squares overflows in some level.
    pub(super) fn overflowed(&self) -> Option<usize> {
        let v = self.n_slopes;
        let levels = || self.gram.chunks_exact(v * (v + 1) / 2);
        (0..v).find(|&j| levels().any(|gram| !gram[tri_index(j, j)].is_finite()))
    }

    /// The level's weighted slope means, tracked only with an intercept.
    pub(super) fn mean(&self, level: usize) -> Option<&[LevelMean]> {
        self.means
            .as_ref()
            .map(|m| &m[level * self.n_slopes..][..self.n_slopes])
    }

    /// The level's Gram unpacked into a row-major `v×v` matrix.
    pub(super) fn fill_gram(&self, level: usize, gram: &mut [f64]) {
        let v = self.n_slopes;
        let packed = &self.gram[level * v * (v + 1) / 2..];
        for j in 0..v {
            for k in 0..=j {
                let g = packed[tri_index(j, k)];
                gram[j * v + k] = g;
                gram[k * v + j] = g;
            }
        }
    }
}
