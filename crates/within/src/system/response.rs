//! The change of variables to and from the caller's problem: `b = (I − P_e) W^{1/2} P y` in;
//! `x_e`, `β = R [x; x_e]` and `y − D β` out. Each pass runs once per response: `b` and
//! `x_e` read `A`'s rows [split](super::blocks), `y − D β` reads `D̃`'s.

use super::blocks::{DynamicKept, Unweighted};
use super::term::TermRow;
use super::SplitDesign;
use crate::design::{Channel, Whole};
use crate::{SolveError, WithinError};

/// Coefficients in the caller's parametrization; `y − D x` in the caller's observation order.
pub(crate) struct Fit {
    pub(crate) x: Vec<f64>,
    pub(crate) demeaned: Vec<f64>,
}

impl SplitDesign<'_> {
    /// `b = (I − P_e) W^{1/2} P y`: `y` in the internal observation order, weighted, and with `e`
    /// partialled out twice, the second pass removing what the first left in rounding.
    pub(super) fn reduce(&self, y: &[f64]) -> Result<Vec<f64>, WithinError> {
        // `W^{1/2} y` zips y with sqrt-weights, silently truncating when `y.len() > n_rows`.
        if y.len() != self.n_obs() {
            return Err(WithinError::ResponseLengthMismatch {
                expected: self.n_obs(),
                got: y.len(),
            });
        }
        if let Some((index, &value)) = y.iter().enumerate().find(|&(_, &v)| !v.is_finite()) {
            return Err(WithinError::InvalidResponse { index, value });
        }
        let y = self.incidence.order().permute_in(y);
        let mut rhs = self.weights.scaled(&y).unwrap_or_else(|| y.to_vec());
        // Constant on each of `e`'s levels, `y` leaves exactly 0, which rounding would hide.
        let e = self.incidence.term(self.eliminated());
        let mut rows = e.levels().windows(2).zip(y.windows(2));
        if e.layout().intercept() && rows.all(|(l, y)| l[0] != l[1] || y[0] == y[1]) {
            rhs.fill(0.0);
        } else {
            self.partial_out(&mut rhs);
        }
        Ok(rhs)
    }

    /// `x_e`, `β = R [x; x_e]` and `y − D β`, read off the measured `b − A_r x` unless a zero
    /// weight erased a row. An error where a coefficient is not finite in the caller's units.
    pub(super) fn fit(
        &self,
        y: &[f64],
        x: &[f64],
        measured: Option<Vec<f64>>,
    ) -> Result<Fit, SolveError> {
        let y = self.incidence.order().permute_in(y);
        let x_e = recover(self, &y, x);
        let demeaned = match measured {
            Some(mut residual) if !self.weights.erases_rows() => {
                self.weights.unscale(&mut residual);
                residual
            }
            _ => demean(self, &y, x, &x_e),
        };
        let mut beta = self.place(x, &x_e);
        self.back_transform(&mut beta);
        if let Some((index, value)) = beta.iter().enumerate().find(|(_, b)| !b.is_finite()) {
            return Err(SolveError::NonFinite {
                context: "back-transform",
                message: format!("coefficient {index} in the caller's units ({value})"),
            });
        }
        Ok(Fit {
            x: beta,
            demeaned: self.incidence.order().permute_out(demeaned),
        })
    }

    /// `[x; x_e]` in the layout's coefficient order: each kept channel's slots, then `e`'s from
    /// the level-major `x_e`.
    fn place(&self, x: &[f64], x_e: &[f64]) -> Vec<f64> {
        let layout = self.layout();
        let mut beta = vec![0.0; layout.n_dofs()];
        for (channel, at) in self.unknowns().channels(layout) {
            beta[layout.dofs(channel)].copy_from_slice(&x[at]);
        }
        let e = self.eliminated();
        let width = layout.term(e).n_columns();
        for column in 0..width {
            let slots = &mut beta[layout.dofs(Channel { term: e, column })];
            for (level, b) in slots.iter_mut().enumerate() {
                *b = x_e[level * width + column];
            }
        }
        beta
    }

    /// Map solve-basis coefficients back to the caller's parametrization: `x ← R·x`.
    pub(super) fn back_transform(&self, x: &mut [f64]) {
        let layout = self.layout();
        for (term, slopes) in self.slopes.iter().enumerate() {
            slopes.back_transform(layout.term(term), &mut x[layout.term_dofs(term)]);
        }
    }
}

/// `x_e = G_ee⁻¹ A_eᵀ (W^{1/2} y − A_k x)` per level, level-major, fitted twice: the second fit
/// recovers what the first left in rounding.
fn recover(design: &SplitDesign<'_>, y: &[f64], x: &[f64]) -> Vec<f64> {
    design.partial_out(&mut design.dynamic().residual(y, x))
}

/// `y − D̃_k x − D̃_e x_e` over `D̃`'s own rows: every row, erased by a zero weight or not.
fn demean(design: &SplitDesign<'_>, y: &[f64], x: &[f64], x_e: &[f64]) -> Vec<f64> {
    let (e, segments) = (
        design.term(design.eliminated()),
        design.incidence.segments(),
    );
    let split = design.split(DynamicKept::new(design), e, Unweighted);
    let (width, mut demeaned) = (e.width(), vec![0.0; y.len()]);
    segments.for_each_level(segments.by_level(&mut demeaned), |level, rows, segment| {
        let fit = &x_e[level * width..][..width];
        for ((i, out), &y_i) in rows.clone().zip(segment).zip(&y[rows]) {
            let [kept] = split.dot(Whole::<1>, i, x);
            [*out] = split.remove(Whole::<1>, i, &[y_i - kept], fit);
        }
    });
    demeaned
}
