//! Shared dense linear-algebra kernels.

pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let b_virtual = s - a;
    (s, (a - (s - b_virtual)) + (b - b_virtual))
}

/// Ogita–Rump–Oishi's Sum2: `hi + lo` is the sum, `lo` what `hi`'s rounded adds lost.
///
/// Prop. 4.5 (SISC 26(6), 2005) bounds one cascade of [`Self::add`] steps; its proof holds for the
/// tree the leaves and [`Self::merge`]s make. The sum plus every TwoSum error is exact (4.2). An
/// error is at most `u` times its TwoSum's sum (3.2), a float sum of the terms below it, so at
/// most `u(1 + γₙ₋₁)` times their magnitudes (2.4). A term lies below at most `n − 1` steps, so the
/// errors total at most `γₙ₋₁ Σ|x|`, (4.4) for a tree; the `lo`s sum them in any order within
/// `γₙ₋₂` of that (2.4), and (4.12) finishes: `n` terms land within `u|Σx| + γ²ₙ₋₁ Σ|x|`.
/// approx-chol's `Sum2` makes the same argument for its lanes. Error terms written to `lo`
/// directly are outside it.
#[derive(Clone, Copy, Default)]
pub(crate) struct Sum2 {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

impl Sum2 {
    pub(crate) fn add(&mut self, x: f64) {
        let (hi, err) = two_sum(self.hi, x);
        self.hi = hi;
        self.lo += err;
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.add(other.hi);
        self.lo += other.lo;
    }
}

pub(crate) fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(&x, &y)| x * y).sum()
}

/// Relative rank tolerance: the residual share of its variance below which a column drops.
const RANK_TOL: f64 = 1e-10;

/// Orthonormalizes `v×v` Gramians; reused, a sweep over Gramians allocates nothing.
pub(crate) struct GramBasisWorkspace {
    gram: Vec<f64>,
    residual: Vec<f64>,
    q: Vec<f64>,
    rows: Vec<f64>,
    kept: Vec<bool>,
}

/// Rows `W` in pivot order (row-major `rank × v`, `W·G·Wᵀ = I`); a dropped column is zero in `W`.
pub(crate) struct GramBasis<'a> {
    pub(crate) rows: &'a [f64],
    pub(crate) kept: &'a [bool],
}

impl GramBasisWorkspace {
    pub(crate) fn new(v: usize) -> Self {
        Self {
            gram: vec![0.0; v * v],
            residual: vec![0.0; v],
            q: vec![0.0; v],
            rows: Vec::with_capacity(v * v),
            kept: vec![false; v],
        }
    }

    /// Orthonormalize the row-major Gramian `fill` writes, by pivoted Gram–Schmidt.
    pub(crate) fn orthonormalize(&mut self, fill: impl FnOnce(&mut [f64])) -> GramBasis<'_> {
        let Self {
            gram,
            residual,
            q,
            rows,
            kept,
        } = self;
        let v = kept.len();
        fill(gram);
        for (r, j) in residual.iter_mut().zip(0..v) {
            *r = gram[j * v + j];
        }
        kept.fill(false);
        rows.clear();
        while let Some(p) = (0..v)
            .filter(|&j| {
                !kept[j] && residual[j].is_finite() && residual[j] > RANK_TOL * gram[j * v + j]
            })
            .max_by(|&a, &b| residual[a].total_cmp(&residual[b]))
        {
            kept[p] = true;

            // q = e_p − Σₜ ⟨e_p, qₜ⟩·qₜ, whose norm is already √residual[p].
            q.fill(0.0);
            q[p] = 1.0;
            for q_t in rows.chunks_exact(v) {
                let c = dot(&gram[p * v..][..v], q_t);
                for (qj, &qtj) in q.iter_mut().zip(q_t) {
                    *qj -= c * qtj;
                }
            }
            let norm = residual[p].sqrt();
            for qj in q.iter_mut() {
                *qj /= norm;
            }

            // Pythagoras: projecting out q costs every column ⟨e_j, q⟩² of variance.
            for (r, g_row) in residual.iter_mut().zip(gram.chunks_exact(v)) {
                let c = dot(g_row, q);
                *r -= c * c;
            }
            rows.extend_from_slice(q);
        }
        GramBasis { rows, kept }
    }
}

/// `x ← m⁻¹·x` for an invertible row-major `r × r` `m` and row-major `r × w` `x`, by Gaussian
/// elimination with partial pivoting, which overwrites `m`.
pub(crate) fn solve_in_place(m: &mut [f64], r: usize, x: &mut [f64], w: usize) {
    for c in 0..r {
        let pivot = (c..r)
            .max_by(|&a, &b| m[a * r + c].abs().total_cmp(&m[b * r + c].abs()))
            .expect("c < r");
        for k in 0..r {
            m.swap(c * r + k, pivot * r + k);
        }
        for k in 0..w {
            x.swap(c * w + k, pivot * w + k);
        }
        for i in c + 1..r {
            let f = m[i * r + c] / m[c * r + c];
            for k in c..r {
                m[i * r + k] -= f * m[c * r + k];
            }
            for k in 0..w {
                x[i * w + k] -= f * x[c * w + k];
            }
        }
    }
    for c in (0..r).rev() {
        for k in 0..w {
            let s: f64 = (c + 1..r).map(|j| m[c * r + j] * x[j * w + k]).sum();
            x[c * w + k] = (x[c * w + k] - s) / m[c * r + c];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orthonormalizes_under_a_non_monotonic_pivot_order() {
        // Diagonals [2, 5, 3] force the pivot sequence 1 → 2 → 0, breaking order assumptions.
        let g = [2.0, 1.0, 0.5, 1.0, 5.0, 2.0, 0.5, 2.0, 3.0];
        let mut workspace = GramBasisWorkspace::new(3);
        let GramBasis { rows: w, kept } = workspace.orthonormalize(|gram| gram.copy_from_slice(&g));
        assert_eq!(kept, [true; 3]);
        assert_eq!(w.len(), 9);

        for r in 0..3 {
            for s in 0..3 {
                let wgw: f64 = (0..3)
                    .flat_map(|j| (0..3).map(move |k| (j, k)))
                    .map(|(j, k)| w[r * 3 + j] * g[j * 3 + k] * w[s * 3 + k])
                    .sum();
                let expected = if r == s { 1.0 } else { 0.0 };
                assert!(
                    (wgw - expected).abs() < 1e-12,
                    "(W·G·Wᵀ)[{r}][{s}] = {wgw}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn solve_in_place_pivots_past_a_zero_leading_entry() {
        // `m[0][0] = 0` needs the row swap; two right-hand sides solve together.
        let m = [0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, 1.0];
        let x_true = [1.0, -2.0, 0.5, 4.0, 3.0, -1.0];
        let mut x = [0.0; 6];
        for i in 0..3 {
            for k in 0..2 {
                x[i * 2 + k] = (0..3).map(|j| m[i * 3 + j] * x_true[j * 2 + k]).sum();
            }
        }
        let mut lu = m;
        solve_in_place(&mut lu, 3, &mut x, 2);
        // Measured: at most 4.4e-16 off; bounded by 8 ulps of the largest entry, 4.
        for (got, want) in x.iter().zip(&x_true) {
            assert!(
                (got - want).abs() <= 8.0 * f64::EPSILON * 4.0,
                "{got} vs {want}"
            );
        }
    }

    #[test]
    fn a_dropped_column_is_zero_in_every_row() {
        // Both [1, 0] and [½, ½] satisfy W·G·Wᵀ = 1 here; only zero on the dropped column is valid.
        let g = [1.0, 1.0, 1.0, 1.0];
        let mut workspace = GramBasisWorkspace::new(2);
        let GramBasis { rows: w, kept } = workspace.orthonormalize(|gram| gram.copy_from_slice(&g));
        assert_eq!(kept.iter().filter(|&&k| k).count(), 1);
        for (j, _) in kept.iter().enumerate().filter(|(_, &k)| !k) {
            assert!(w.chunks_exact(2).all(|row| row[j] == 0.0));
        }
    }
}
