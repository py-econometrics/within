//! What a stop is certified against: the run's tolerances and an audit's verdict on a measured
//! `r = b − A x`.

use super::magnitude::Magnitude;
use super::LsmrStopReason;
use crate::SolveError;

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

/// `‖Aᵀr‖ / (‖A‖‖r‖)` with `‖A‖` replaced by `norm_bound`, a lower bound on it: the norm floor `ν`
/// for a measured backward error, the `‖Â‖` estimate for the metric one. Either can only overstate
/// the backward error. An uninformative denominator refuses, since clamping it would certify.
pub(super) fn backward_error(normar: Magnitude, norm_bound: f64, residual: f64) -> f64 {
    if !(norm_bound > 0.0 && norm_bound.is_finite() && residual > 0.0 && residual.is_finite()) {
        return f64::INFINITY;
    }
    (normar / Magnitude::product(norm_bound, residual)).to_f64()
}
