//! An orthonormal basis of a block's columns, without the negligible directions: pivoted Cholesky QR in
//! rounds (Fukaya, Nakatsukasa & Yamamoto, IPDPS 2024), stopped as the deflated QR of block
//! bidiagonalization is (Hallman, arXiv:2101.01247, Algorithm 3.1).

#[cfg(test)]
mod tests;

use super::finite;
use super::kernels::{gram, transform, Square};
use super::magnitude::{exponent, ldexp};
use super::mat::{norms, Mat};
use crate::SolveError;

/// `√ε`: what is this small against a matrix is negligible, the usual choice for band Lanczos (Freund,
/// *Templates for the Solution of Algebraic Eigenvalue Problems*, Algorithm 4.12). Dropping a
/// direction of relative size `τ` perturbs the matrix by `τ`, keeping it divides rounding by `τ`: the
/// two are equal here.
const NEGLIGIBLE: f64 = 1.0 / (1u32 << 26) as f64;

/// The size against `‖Â‖` at which a direction of a block `width` wide is dropped. A single one ends
/// the space, at an exact zero; of several, rounding along one that ended would spoil the others.
pub(super) fn tolerance(width: usize) -> f64 {
    match width {
        1 => 0.0,
        _ => NEGLIGIBLE,
    }
}

/// Squared norms a Gram matrix holds with every digit: `2^±700`.
const SQUARES: std::ops::RangeInclusive<f64> = 1.901e-211..=5.260e210;

/// The binade a column outside [`SQUARES`] is brought to: its squares, however many, stay finite,
/// and an `⟨x, p⟩` far below `‖x‖‖p‖` normal.
const LIFTED: i32 = 300;

/// `Q = X·t` for the block as [`ortho`] leaves it, and `X₀ ≈ Q·coeff` for the block as given.
pub(super) struct Basis<const K: usize> {
    /// `t·r` picks the columns `kept` of `X`, one per direction.
    r: Mat<K>,
    kept: [usize; K],
    pub(super) coeff: Mat<K>,
}

impl<const K: usize> Basis<K> {
    /// No directions of no columns.
    pub(super) fn empty() -> Self {
        let none = Mat::zeros(0, 0);
        Self {
            r: none,
            kept: [0; K],
            coeff: none,
        }
    }

    pub(super) fn t(&self) -> Mat<K> {
        self.t_mul(&Mat::diagonal(self.r.r, 1.0))
    }

    /// `t·m`, by a solve.
    pub(super) fn t_mul(&self, m: &Mat<K>) -> Mat<K> {
        let x = self.r.solve(m).expect("positive pivots");
        let mut t = Mat::zeros(K, m.c);
        (0..self.r.r).for_each(|i| t.a[self.kept[i]] = x.a[i]);
        t
    }
}

/// `x ← M p`.
pub(super) type Image<'a, const K: usize> =
    &'a mut dyn FnMut(&[[f64; K]], &mut [[f64; K]]) -> Result<(), SolveError>;

/// Columns and their inner product: `xᵀx` or, with a [`Metric`], `xᵀp`.
pub(super) struct Block<'a, const K: usize> {
    x: &'a mut [[f64; K]],
    metric: Option<Metric<'a, K>>,
    /// What the coefficients are, for an error.
    name: &'static str,
}

/// The `p` of `x = M p`, for a positive semidefinite `M`, and its image under `M`.
pub(super) type Metric<'a, const K: usize> = (&'a mut [[f64; K]], Image<'a, K>);

impl<'a, const K: usize> Block<'a, K> {
    pub(super) fn new(
        x: &'a mut [[f64; K]],
        metric: Option<Metric<'a, K>>,
        name: &'static str,
    ) -> Self {
        Self { x, metric, name }
    }

    fn p(&self) -> Option<&[[f64; K]]> {
        self.metric.as_ref().map(|(p, _)| &**p)
    }

    fn gram(&self) -> Result<Square<K>, SolveError> {
        self.finite(gram(self.x, self.p()))
    }

    fn finite(&self, a: Square<K>) -> Result<Square<K>, SolveError> {
        for &entry in a.as_flattened() {
            finite(entry, self.name)?;
        }
        Ok(a)
    }

    fn pair(&mut self) -> (&mut [[f64; K]], Option<&mut [[f64; K]]>) {
        (self.x, self.metric.as_mut().map(|(p, _)| &mut **p))
    }

    /// Multiplies column `j` by `2^e[j]`.
    fn scale(&mut self, e: [i32; K]) {
        let (x, p) = self.pair();
        for x in [Some(x), p].into_iter().flatten() {
            x.iter_mut()
                .for_each(|x| *x = std::array::from_fn(|j| ldexp(x[j], e[j])));
        }
    }

    /// The Gram matrix `g`, or that of `x = M p` applied again: the rounds, as a window before them,
    /// change `x` and `p` apart. An error is an `M` that is indefinite in a column whose square is
    /// not `negligible`.
    fn semidefinite(
        &mut self,
        g: Square<K>,
        negligible: &[f64; K],
    ) -> Result<Square<K>, SolveError> {
        if !self.is_indefinite(&g, negligible) {
            return Ok(g);
        }
        if let Some((p, image)) = &mut self.metric {
            image(p, self.x)?;
        }
        let g = self.gram()?;
        match self.is_indefinite(&g, negligible) {
            true => Err(indefinite()),
            false => Ok(g),
        }
    }

    /// Whether some `⟨x, p⟩` is below `−√ε·‖x‖‖p‖`. That covers the product's own rounding, at most
    /// `γₙ ‖x‖‖p‖` with `γₙ ≈ nu` (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
    /// §3.1), up to `n ≈ 1.3e8` terms in the worst case, and far more at the typical `√n·u`. The
    /// error of `x = M p` itself is not bounded here: the tests bracket the bound from both sides.
    fn is_indefinite(&self, g: &Square<K>, negligible: &[f64; K]) -> bool {
        let Some(p) = self.p() else { return false };
        let bound = |j: usize| norms(self.x)[j] * norms(p)[j] * NEGLIGIBLE;
        (0..K).any(|j| -g[j][j] > negligible[j] && -g[j][j] > bound(j))
    }
}

fn indefinite() -> SolveError {
    SolveError::InvalidInput {
        context: "mlsmr",
        message: "preconditioner indefinite (⟨p̃, M⁻¹p̃⟩ < 0)".to_string(),
    }
}

/// Orthonormalizes the first `width` columns of `block`, whose Gram matrix is `g`. A column whose
/// remainder against the ones kept is at most `tau` times its reference is dropped: the largest column
/// or the `norm` of the matrix the columns are images of, else its own norm. A block none of whose
/// columns is kept stays as given.
///
/// The Gram matrix holds a column's square to about `ε`, growing slowly with the rows, so a pivot that
/// keeps a share `s` of it leaves the basis orthonormal to about `ε/s`. Each round accepts the pivots
/// with `ε/s ≤ tau`, no more than dropping costs; the columns left are projected against them in the
/// block and measured again. A round that leaves none is the last: its transform is returned, not
/// applied.
#[inline(always)]
pub(super) fn ortho<const K: usize>(
    mut block: Block<'_, K>,
    width: usize,
    mut g: Square<K>,
    norm: Option<f64>,
    tau: f64,
) -> Result<Basis<K>, SolveError> {
    // Column `j` was multiplied by `2^lift[j]`, which its coefficients undo. A negative square is
    // lifted too: it is judged against `‖x‖‖p‖`, which may overflow beside it.
    let mut lift = [0; K];
    if (0..width).any(|j| !SQUARES.contains(&g[j][j])) {
        lift = lifts(block.x, block.p());
        block.scale(lift);
        g = block.gram()?;
    }
    // Squared, and finite for a `tau` of 0.
    let mut reference: [f64; K] = std::array::from_fn(|j| {
        let own = g[j][j].max(0.0);
        let Some(norm) = norm else { return own };
        let square = |l: usize| ldexp(g[l][l], 2 * (lift[j] - lift[l]));
        let norm = ldexp(norm, lift[j]).powi(2);
        (0..K).fold(norm, |max, l| max.max(square(l))).min(f64::MAX)
    });
    let mut coeff = Mat::diagonal(width, 1.0);
    // A projected column is orthogonal to the ones kept, or rounding: a round settles at least one,
    // unless `M` is not the inner product it is taken for.
    for _ in 0..=width {
        let threshold = reference.map(|r| tau * tau * r);
        g = block.semidefinite(g, &threshold)?;
        let Pivots {
            kept,
            accepted,
            rows,
        } = Pivots::of(&g, &threshold[..coeff.r], (f64::EPSILON / tau).min(1.0));
        coeff = rows.mul(&coeff);
        let mut basis = Basis {
            r: Mat::new(rows.r, rows.r, |i, j| rows.a[i][kept[j]]),
            kept,
            coeff,
        };
        if rows.r == accepted {
            basis.coeff = Mat::new(coeff.r, width, |i, j| ldexp(coeff.a[i][j], -lift[j]));
            block.finite(basis.coeff.a)?;
            if rows.r == 0 {
                block.scale(lift.map(|e| -e));
            }
            return Ok(basis);
        }
        let earlier = reference;
        reference = std::array::from_fn(|i| if i < accepted { 0.0 } else { earlier[kept[i]] });
        let (x, p) = block.pair();
        g = transform(x, p, &basis.t().a);
    }
    Err(indefinite())
}

/// `√⟨x, p⟩`, the norm of `p` in the `M` metric. Leaves both scaled where it had to.
pub(super) fn metric_norm(block: Block<'_, 1>) -> Result<f64, SolveError> {
    let g = gram(block.x, block.p());
    Ok(ortho(block, 1, g, None, 0.0)?.coeff.norms()[0])
}

/// For each column the power of two that brings its largest entry to [`LIFTED`], a pair's two by one
/// power, for their product.
fn lifts<const K: usize>(x: &[[f64; K]], p: Option<&[[f64; K]]>) -> [i32; K] {
    let peak = |x: &[[f64; K]], j: usize| x.iter().fold(0.0f64, |peak, x| peak.max(x[j].abs()));
    std::array::from_fn(|j| {
        let of_x = peak(x, j);
        let of_p = p.map_or(of_x, |p| peak(p, j));
        let (of_x, of_p) = (exponent(of_x), exponent(of_p));
        // A pair far apart stops where the larger would leave the range.
        (LIFTED - (of_x + of_p).div_euclid(2)).min(1000 - of_x.max(of_p))
    })
}

/// One round's pivoted Cholesky, stopped where the pivots lose their digits.
struct Pivots<const K: usize> {
    /// The accepted columns in pivot order, then the ones whose remainder is not measured yet.
    kept: [usize; K],
    accepted: usize,
    /// `X = [Q | rest]·rows` up to what was dropped: a row per kept column.
    rows: Mat<K>,
}

impl<const K: usize> Pivots<K> {
    /// Of the leading columns, one per `threshold`, with pivots that keep `share` of their column.
    fn of(g: &Square<K>, threshold: &[f64], share: f64) -> Self {
        let w = threshold.len();
        let mut s = Mat::<K>::new(w, w, |i, j| g[i.min(j)][i.max(j)]).a;
        let mut free: [bool; K] = std::array::from_fn(|j| j < w);
        let (mut kept, mut rows) = ([0; K], Mat::zeros(0, w));
        loop {
            // The largest against its threshold: the directions accepted earlier, whose is 0, come first,
            // so that rounding along them is projected out of what is left and not taken for a new one.
            let mut pivot: Option<(usize, f64)> = None;
            for j in 0..w {
                let (own, left, threshold) = (g[j][j], s[j][j], threshold[j]);
                let trusted = left >= share * own;
                // At or below its threshold a column is finished, measured or not.
                free[j] &= own > threshold && (left > threshold || !trusted);
                if free[j] && trusted && pivot.is_none_or(|(_, best)| left / threshold > best) {
                    pivot = Some((j, left / threshold));
                }
            }
            let Some((j, _)) = pivot else { break };
            free[j] = false;
            let root = s[j][j].sqrt();
            let mut row = [0.0; K];
            (0..w)
                .filter(|&l| free[l])
                .for_each(|l| row[l] = s[j][l] / root);
            for a in 0..w {
                (0..w).for_each(|b| s[a][b] -= row[a] * row[b]);
            }
            row[j] = root;
            (kept[rows.r], rows.a[rows.r]) = (j, row);
            rows.r += 1;
        }
        let accepted = rows.r;
        for j in (0..w).filter(|&j| free[j]) {
            (kept[rows.r], rows.a[rows.r][j]) = (j, 1.0);
            rows.r += 1;
        }
        Self {
            kept,
            accepted,
            rows,
        }
    }
}
