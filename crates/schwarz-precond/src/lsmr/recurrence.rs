//! LSMR's recurrences on `K` columns (Fong & Saunders 2011, each scalar a matrix), fed by the
//! `(α, β)` of a [`super::bidiag::Bidiagonalization`], the vectors `(x, h, h̄)` they advance, and the
//! stopping criterion.

#[cfg(test)]
mod tests;

use super::bidiag::BidiagStep;
use super::kernels::{each, row_mul};
use super::magnitude::{exponent, ldexp, Magnitude};
use super::mat::{Mat, Rotation};
use super::LsmrStopReason;
use crate::SolveError;

/// The QR of the lower bidiagonal matrix (`ρ`, `θ`, `φ̄`), the QR of its factor's transpose (`ρ̄`,
/// `θ̄`, `ζ`, `ζ̄`), and `F`, which reads `‖r‖`. The first step's factors of the step before are empty.
pub(super) struct Recurrence<const K: usize> {
    /// The columns' `‖b‖`, mantissa and exponent. All else is for columns of norm 1: `ζ̄₁ = α₁β₁` leaves the double range
    /// while `α₁` and `β₁` do not.
    rhs_norm: [(f64, i32); K],
    /// `α_k` after the earlier rotations.
    abar: Mat<K>,
    /// Column `j`'s norm is LSQR's `‖r_j‖`.
    phibar: Mat<K>,
    /// Column `j`'s norm is `‖Âᵀr_j‖`.
    zetabar: Mat<K>,
    /// As [`Mat::unit`] gives them.
    rho: (Mat<K>, i32),
    rhobar: (Mat<K>, i32),
    gbar: Rotation<K>,
    /// Column `j` of `F ζ̄` has the norm of the vector `r_j` less LSQR's. Held times `2^low`, `low`
    /// at most the exponent of `α₁` and of any pivot of `start`'s QR so far.
    f: Mat<K>,
    low: i32,
}

/// What a step hands [`SolutionState::update`], and each column's estimates after it.
pub(super) struct Step<const K: usize> {
    /// `h̄ ← h − h̄·s`.
    s: Mat<K>,
    /// `x ← x + h̄·z`, in the units of `b`.
    z: Mat<K>,
    /// `h ← v_{k+1} − h·t`.
    t: Mat<K>,
    /// `‖r_j‖` and `‖Âᵀr_j‖` for a `b_j` of norm 1.
    pub(super) residual: [f64; K],
    pub(super) normar: [f64; K],
}

impl<const K: usize> Recurrence<K> {
    /// From `α₁` and the coefficients `β₁` of `b` in `u₁`, none of whose columns is zero.
    pub(super) fn start(alpha: &Mat<K>, beta: &Mat<K>) -> Self {
        let none = Mat::zeros(0, 0);
        let rhs_norm = beta.norms();
        let phibar = Mat::new(beta.r, K, |i, j| beta.a[i][j] / rhs_norm[j]);
        Self {
            rhs_norm: rhs_norm.map(|b| (ldexp(b, -exponent(b)), exponent(b))),
            abar: *alpha,
            phibar,
            zetabar: alpha.t().mul(&phibar),
            rho: none.unit(),
            rhobar: none.unit(),
            gbar: Mat::zeros(alpha.c, 0).over(&none).qr().0,
            f: Mat::zeros(0, alpha.c),
            low: alpha.unit().1,
        }
    }

    /// The step of `β_{k+1}` and `α_{k+1}`; an error is the zero or non-finite pivot a
    /// solve met.
    pub(super) fn step(&mut self, beta: &Mat<K>, alpha: &Mat<K>) -> Result<Step<K>, f64> {
        let (before, s, next) = (self.rho.0.c, self.abar.c, alpha.c);
        let zeros = Mat::zeros;

        // First QR: the lower bidiagonal matrix.
        let (g, rho) = self.abar.over(beta).qr();
        let (theta, abar) = g.turn(zeros(self.abar.r, next).over(alpha));
        let phibar = g.turn(self.phibar.over(&zeros(beta.r, K))).1;

        // Second QR: the transpose of the first's factor.
        let (thetabar, start) = self.gbar.turn(zeros(before, s).over(&rho.t()));
        let (g, r) = start.over(&zeros(0, s)).qr();
        let (gbar, rhobar) = r.over(&theta.t()).qr_after(g);
        let (zeta, zetabar) = gbar.turn(self.zetabar.over(&zeros(next, K)));

        // LSMR's residual is LSQR's plus an orthogonal `d` with `R_kᵀ d` the first `k` blocks of
        // `Âᵀr_k`, which are `Ḡ₂₁ᵀ ζ̄` turned back through the earlier second QRs. So `‖d‖ = ‖F ζ̄‖`,
        // `F = T Ḡ₂₁ᵀ`, with `T` the `R` of `[F; start⁻¹]` for the `F` of the step before.
        let low = (0..s).fold(self.low, |low, i| low.min(exponent(r.a[i][i].abs())));
        let identity = Mat::new(s, s, |i, j| if i == j { ldexp(1.0, low) } else { 0.0 });
        let inverse = r.solve(&g.turn(identity.over(&zeros(0, s))).0)?;
        let tail = self.f.scaled(low - self.low).over(&inverse).qr().1.t();
        let f = gbar.turn(tail.over(&zeros(next, s))).1.t();
        let (gradient, k) = zetabar.unit();
        let gap = f.mul(&gradient).scaled(k - low);

        // Each factor's scale is taken out first: these products of four may leave the range on the way
        // to a coefficient inside it.
        let t = rho.solve(&theta)?;
        let [rho, rhobar, thetabar, zeta] = [rho, rhobar, thetabar, zeta].map(|m| m.unit());
        let solve = |rho: &(Mat<K>, i32), rhobar: &(Mat<K>, i32), (m, k): (Mat<K>, i32)| {
            Ok::<_, f64>((rho.0.solve(&rhobar.0.solve(&m)?)?, k - rho.1 - rhobar.1))
        };
        let product = (thetabar.0.mul(&rho.0), thetabar.1 + rho.1);
        let (shrink, k) = solve(&self.rho, &self.rhobar, product)?;
        let (z, l) = solve(&rho, &rhobar, zeta)?;
        let in_units_of_b = |i: usize, j: usize| {
            let (m, e) = self.rhs_norm[j];
            ldexp(z.a[i][j] * m, l + e)
        };
        let step = Step {
            s: shrink.scaled(k),
            z: Mat::new(s, K, in_units_of_b),
            t,
            residual: gap.over(&phibar).norms(),
            normar: zetabar.norms(),
        };
        *self = Self {
            abar,
            phibar,
            zetabar,
            rho,
            rhobar,
            gbar,
            f,
            low,
            ..*self
        };
        Ok(step)
    }
}

/// Vectors carried by the recurrence; `(h, h̄)` let `x` be built without the full `V_k` basis.
pub(super) struct SolutionState<const K: usize> {
    x: Vec<[f64; K]>,
    h: Vec<[f64; K]>,
    h_bar: Vec<[f64; K]>,
}

impl<const K: usize> SolutionState<K> {
    /// Initialize from the first normalized basis vectors: `h₁ = v₁`, `x = 0`, `h̄₀ = 0`.
    pub(super) fn init(v1: &[[f64; K]]) -> Self {
        Self {
            x: vec![[0.0; K]; v1.len()],
            h: v1.to_vec(),
            h_bar: vec![[0.0; K]; v1.len()],
        }
    }

    /// One `(x, h, h̄)` step to `v = v_{k+1}`.
    pub(super) fn update(&mut self, v: &[[f64; K]], Step { s, z, t, .. }: &Step<K>) {
        debug_assert_eq!(v.len(), self.x.len());
        let all = (&mut self.h_bar[..], &mut self.h[..], &mut self.x[..], v);
        each::<K, _>(all, |(h_bar, h, x, v)| {
            for (((h_bar, h), x), v) in h_bar.iter_mut().zip(h).zip(x).zip(v) {
                let (d, e) = (row_mul(h_bar, &s.a), row_mul(h, &t.a));
                *h_bar = std::array::from_fn(|j| h[j] - d[j]);
                let d = row_mul(h_bar, &z.a);
                *x = std::array::from_fn(|j| x[j] + d[j]);
                *h = std::array::from_fn(|j| v[j] - e[j]);
            }
        });
    }

    /// The correction so far, the pass going on.
    pub(super) fn correction(&self) -> &[f64] {
        self.x.as_flattened()
    }

    pub(super) fn into_correction(self) -> Vec<f64> {
        self.x.into_flattened()
    }
}

/// What an audit's measurements decide.
pub(super) enum Verdict {
    /// The measured `r`, or `r` and `Aᵀr`, meet the tolerance.
    Certified(LsmrStopReason),
    /// Neither leg holds; `backward_error` is the measured, unpreconditioned `‖Aᵀr‖ / (ν‖r‖)`.
    Refuted { backward_error: f64 },
}

/// The run's tolerances: what an audit certifies against, fixed for the run.
#[derive(Clone, Copy)]
pub(super) struct Tolerances {
    abs_tol: f64,
    rel_tol: f64,
}

impl Tolerances {
    pub(super) fn new(reference_norm: f64, tol: f64) -> Self {
        Self {
            abs_tol: tol * reference_norm,
            rel_tol: tol,
        }
    }

    /// `tol·‖b‖`, which a measured `‖r‖` must meet.
    pub(super) fn abs_tol(&self) -> f64 {
        self.abs_tol
    }

    /// `tol`, which a measured backward error must meet.
    pub(super) fn rel_tol(&self) -> f64 {
        self.rel_tol
    }

    /// The stop a measured `‖r‖` certifies, asking `gradient` for the measured `‖Aᵀr‖` and a
    /// norm floor `ν ≤ ‖A‖₂` only when `‖r‖` alone misses: their ratio bounds the true backward
    /// error. A non-finite `‖r‖` gets no verdict, and nothing to restart from.
    pub(super) fn certify(
        &self,
        residual: f64,
        gradient: impl FnOnce() -> Result<(Magnitude, f64), SolveError>,
    ) -> Result<Option<Verdict>, SolveError> {
        if !residual.is_finite() {
            return Ok(None);
        }
        if residual <= self.abs_tol {
            return Ok(Some(Verdict::Certified(LsmrStopReason::ResidualTolerance)));
        }
        let (normar, floor) = gradient()?;
        let backward_error = backward_error(normar, floor, residual);
        Ok(Some(if backward_error <= self.rel_tol {
            Verdict::Certified(LsmrStopReason::NormalEquationTolerance)
        } else {
            Verdict::Refuted { backward_error }
        }))
    }
}

/// Mutable convergence observations for one LSMR pass.
pub(super) struct ConvergenceState {
    /// `α_k`, the diagonal of `B_k`'s column that the next `β_{k+1}` completes.
    alpha: f64,
    /// The `‖Â‖` estimate: the largest column norm of `B_k` seen so far, a lower bound on `‖Â‖₂`,
    /// so the trigger cannot read a backward error smaller than the stream's own. Not the norm
    /// floor `ν`, which bounds `‖A‖₂` from below. Never squared, which would leave the double range
    /// from `‖Â‖ ≈ 1e±154`.
    metric_norm_estimate: f64,
}

impl ConvergenceState {
    pub(super) fn start(alpha1: f64) -> Self {
        Self {
            alpha: alpha1,
            metric_norm_estimate: alpha1,
        }
    }

    pub(super) fn observe(&mut self, s: BidiagStep) {
        self.metric_norm_estimate = self
            .metric_norm_estimate
            .max(self.alpha.hypot(s.beta))
            .max(s.alpha);
        self.alpha = s.alpha;
    }

    /// The stream's own metric backward error, `‖Âᵀr_k‖ / (‖Â‖‖r_k‖)` against the `‖Â‖` estimate;
    /// `‖b‖` cancels from it.
    pub(super) fn metric_backward_error_estimate(&self, normar: f64, residual: f64) -> f64 {
        backward_error(Magnitude::from(normar), self.metric_norm_estimate, residual)
    }

    /// The `‖Â‖` estimate this pass has reached, a lower bound on `‖Â‖₂`.
    pub(super) fn metric_norm_estimate(&self) -> f64 {
        self.metric_norm_estimate
    }
}

/// `‖Aᵀr‖ / (‖A‖‖r‖)` with `‖A‖` replaced by `norm_bound`, a lower bound on it: the norm floor `ν`
/// for a measured backward error, the `‖Â‖` estimate for the metric one. Either can only overstate
/// the backward error. An uninformative denominator refuses, since clamping it would certify.
pub(super) fn backward_error(normar: Magnitude, norm_bound: f64, residual: f64) -> f64 {
    if !(norm_bound > 0.0 && norm_bound.is_finite() && residual > 0.0 && residual.is_finite()) {
        return f64::INFINITY;
    }
    (normar / Magnitude::product(norm_bound, residual)).to_f64()
}
