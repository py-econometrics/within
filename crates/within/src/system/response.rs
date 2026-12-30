//! The change of variables to and from the caller's problem: `b = (I − P_e) W^{1/2} P y` in;
//! `x_e`, `β = R [x; x_e]` and `y − D β` out. Each pass runs once per response: `b` and
//! `x_e` read `A`'s rows [split](super::blocks), `y − D β` reads `D̃`'s.

use std::ops::Range;

use rayon::prelude::*;

use super::blocks::{row_rounding, DynamicKept, Unweighted};
use super::term::TermRow;
use super::{ReducedDesign, SplitDesign};
use crate::design::{Channel, Whole};
use crate::{SolveError, WithinError};

/// Coefficients in the caller's parametrization; `y − D x` in the caller's observation order.
pub(crate) struct Fit {
    pub(crate) x: Vec<f64>,
    pub(crate) demeaned: Vec<f64>,
}

impl ReducedDesign<'_> {
    /// `b = (I − P_e) W^{1/2} P y`: `y` in the internal observation order, weighted, and with `e`
    /// partialled out twice, the second pass removing what the first left in rounding. 0 where
    /// `A_kᵀ b` is only rounding, along which LSMR's first step would have no bound.
    pub(crate) fn reduce(&self, y: &[f64]) -> Result<Vec<f64>, WithinError> {
        let design = &self.split;
        // `W^{1/2} y` zips y with sqrt-weights, silently truncating when `y.len() > n_rows`.
        if y.len() != design.n_obs() {
            return Err(WithinError::ResponseLengthMismatch {
                expected: design.n_obs(),
                got: y.len(),
            });
        }
        if let Some((index, &value)) = y.iter().enumerate().find(|&(_, &v)| !v.is_finite()) {
            return Err(WithinError::InvalidResponse { index, value });
        }
        let y = design.incidence.order().permute_in(y);
        let mut rhs = (design.weights.scaled(&y)).unwrap_or_else(|| y.into_owned());
        let x_e = design.partial_out(&mut rhs);
        if !self.shows_gradient(&rhs, &x_e)
            && design.dynamic().annihilates(&rhs, &x_e, &self.diagonal)
        {
            rhs.fill(0.0);
        }
        Ok(rhs)
    }

    /// Whether one sweep of the rows shows, as for nearly every `y`, that `A_kᵀ b` is not rounding: a
    /// combination `xᵀ A_kᵀ b = b · A_k x`, `x` fixed on one channel and `|x_j| ≤ 1`, exceeds all the
    /// slack [`annihilates`](super::blocks::SplitRows::annihilates) can allow it, `‖A_k x‖` times
    /// `‖(I + |P_e|) h‖`.
    fn shows_gradient(&self, b: &[f64], x_e: &[f64]) -> bool {
        let design = &self.split;
        let mut channels = design.unknowns().channels(design.layout());
        let live =
            |(_, at): &(_, Range<usize>)| self.diagonal[at.clone()].iter().any(|&d| d != 0.0);
        let Some((channel, at)) = channels.find(live) else {
            return false;
        };
        let hash = |j: usize| (j as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) as i64 as f64;
        let x = self.diagonal[at].iter().enumerate();
        let x: Vec<f64> =
            (x.map(|(j, &d)| f64::from(d != 0.0) * hash(j) / 2f64.powi(63))).collect();
        let (block, sqrt) = (self.channel_block(channel), self.sqrt_weights());
        let row = |i: usize| {
            let s = sqrt.map_or(1.0, |s| s[i]);
            let ax = s * block.loading.map_or(1.0, |z| z[i]) * x[block.levels[i] as usize];
            [b[i] * ax, ax * ax, b[i] * b[i]]
        };
        let add = |a: [f64; 3], b: [f64; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        let rows = (0..b.len()).into_par_iter().with_min_len(1 << 14);
        let [product, ax, b2] = rows.map(row).reduce(|| [0.0; 3], add);
        // `A_eᵀ A_e` is diagonal and `b` orthogonal to `A_e`.
        let fitted = x_e.iter().zip(&design.eliminated_inverse);
        let fitted = fitted
            .filter(|(_, &g)| g != 0.0)
            .map(|(x, g)| (x / g.sqrt()).powi(2));
        let y = (b2 + fitted.sum::<f64>()).sqrt();
        let columns = design.term(design.eliminated()).width();
        let h = row_rounding(b.len(), y, b2.sqrt());
        let slack = (1 + columns) as f64 * ax.sqrt() * h;
        // The squares may underflow where the product does not.
        slack.is_normal() && product.abs() > slack
    }

    /// An estimate of what rounding leaves in `A_r x`, from rows of size `|A_k| |x|`. Part of it lies in
    /// `e`'s span, where no gradient shows it. Not a bound: `e`'s sums add some that grows with a
    /// level's rows; measured, all of it stays below this on up to 250,000 weighted rows.
    pub(crate) fn rounding(&self, x: &[f64]) -> f64 {
        let design = &self.split;
        let channels = design.unknowns().channels(design.layout());
        let blocks: Vec<_> = channels
            .map(|(channel, at)| (self.channel_block(channel), &x[at]))
            .collect();
        let sqrt = self.sqrt_weights();
        let row = |i: usize| {
            let sizes = blocks.iter().map(|(block, x)| {
                (block.loading.map_or(1.0, |z| z[i]) * x[block.levels[i] as usize]).abs()
            });
            sqrt.map_or(1.0, |s| s[i]) * sizes.sum::<f64>()
        };
        let rows = (0..design.n_obs()).into_par_iter().with_min_len(1 << 14);
        let size = rows.map(|i| row(i).powi(2)).sum::<f64>().sqrt();
        row_rounding(0, size, 0.0)
    }

    /// The unknowns `x` at the caller's `β`, whose part for `e` only `y` determines. 0 where `A` has
    /// no column to show it, `e` absorbing it or a zero weight erasing it: LSMR never moves that entry,
    /// and [`Self::fit`] would return it.
    pub(crate) fn start(&self, beta: &[f64]) -> Result<Vec<f64>, WithinError> {
        let (design, layout) = (&self.split, self.layout());
        if beta.len() != layout.n_dofs() {
            return Err(WithinError::StartLengthMismatch {
                expected: layout.n_dofs(),
                got: beta.len(),
            });
        }
        if let Some((index, &value)) = beta.iter().enumerate().find(|&(_, b)| !b.is_finite()) {
            return Err(WithinError::InvalidStart { index, value });
        }
        let mut x = vec![0.0; design.unknowns().len()];
        for (term, at) in design.unknowns().blocks() {
            let block = &mut x[at];
            block.copy_from_slice(&beta[layout.term_dofs(term)]);
            design.slopes[term].transform(layout.term(term), block);
        }
        for &j in &self.absorbed {
            x[j] = 0.0;
        }
        Ok(x)
    }

    /// `x_e`, `β = R [x; x_e]` and `y − D β`, read off the measured `b − A_r x` unless a zero
    /// weight erased a row. An error where a coefficient is not finite in the caller's units.
    pub(crate) fn fit(
        &self,
        y: &[f64],
        x: &[f64],
        measured: Option<Vec<f64>>,
    ) -> Result<Fit, SolveError> {
        let design = &self.split;
        let y = design.incidence.order().permute_in(y);
        let x_e = recover(design, &y, x);
        let demeaned = match measured {
            Some(mut residual) if !design.weights.erases_rows() => {
                design.weights.unscale(&mut residual);
                residual
            }
            _ => demean(design, &y, x, &x_e),
        };
        let mut beta = design.place(x, &x_e);
        design.back_transform(&mut beta);
        if let Some((index, value)) = beta.iter().enumerate().find(|(_, b)| !b.is_finite()) {
            return Err(SolveError::NonFinite {
                context: "back-transform",
                message: format!("coefficient {index} in the caller's units ({value})"),
            });
        }
        Ok(Fit {
            x: beta,
            demeaned: design.incidence.order().permute_out(demeaned),
        })
    }
}

impl SplitDesign<'_> {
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
