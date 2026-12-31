//! The change of variables to and from the caller's problem: `b = (I − P_e) W^{1/2} P y` in;
//! `x_e`, `β = R [x; x_e]` and `y − D β` out. Each pass runs once per solve of a response: `b` and
//! `x_e` read `A`'s rows [split](super::blocks), `y − D β` reads `D̃`'s.

use std::ops::Range;

use rayon::prelude::*;

use super::blocks::{row_rounding, DynamicKept, Unweighted};
use super::term::TermRow;
use super::{ReducedDesign, SplitDesign};
use crate::design::{Channel, Whole};
use crate::linalg::Sum2;
use crate::{SolveError, WithinError};

/// Coefficients in the caller's parametrization; `y − D x` in the caller's observation order.
pub(crate) struct Fit {
    pub(crate) x: Vec<f64>,
    pub(crate) demeaned: Vec<f64>,
    /// Measured on request.
    pub(crate) departure: Option<Departure>,
}

/// How far a [`Fit`]'s two parts are apart, in `W`.
pub(crate) struct Departure {
    /// `‖y − D x − demeaned‖`.
    pub(crate) off: f64,
    /// `‖demeaned‖`.
    pub(crate) residual: f64,
}

/// `‖v‖`, the same on any thread count.
pub(crate) fn norm(v: &[f64]) -> f64 {
    let [square] = sums(v.len(), |i| [v[i] * v[i]]);
    square.sqrt()
}

/// `Σ_i row(i)` over chunks of rows, the same on any thread count.
fn sums<const K: usize>(n: usize, row: impl Fn(usize) -> [f64; K] + Sync) -> [f64; K] {
    const CHUNK: usize = 1 << 14;
    let add = |a: [f64; K], b: [f64; K]| std::array::from_fn(|k| a[k] + b[k]);
    let chunks = (0..n.div_ceil(CHUNK)).into_par_iter();
    let chunk = |c: usize| {
        (c * CHUNK..n.min((c + 1) * CHUNK))
            .map(&row)
            .fold([0.0; K], add)
    };
    let sums: Vec<_> = chunks.map(chunk).collect();
    sums.into_iter().fold([0.0; K], add)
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

    /// The unknowns `x` at the caller's `β`, whose part for `e` follows from them. 0 where `A` has no
    /// column to show it, as LSMR would never move that entry.
    pub(crate) fn start(&self, beta: &[f64]) -> Vec<f64> {
        let (design, layout) = (&self.split, self.layout());
        let mut x = vec![0.0; design.unknowns().len()];
        for (term, at) in design.unknowns().blocks() {
            let block = &mut x[at];
            block.copy_from_slice(&beta[layout.term_dofs(term)]);
            design.slopes[term].transform(layout.term(term), block);
        }
        self.absorbed.iter().for_each(|&j| x[j] = 0.0);
        x
    }

    /// The departure of `β` from the residual `r`, of a `y` and `r` in the internal order. Summed with
    /// the error of each step, as a plain sum over large terms that cancel can make the same error as `r`;
    /// a slope's coefficients keep that of their change of units, a few roundings of the slope's fit.
    fn departure(&self, y: &[f64], beta: &[f64], r: &[f64]) -> Departure {
        let (layout, mut x) = (self.layout(), beta.to_vec());
        for (term, slopes) in self.split.slopes.iter().enumerate() {
            slopes.transform(layout.term(term), &mut x[layout.term_dofs(term)]);
        }
        let mut blocks = Vec::new();
        for (term, t) in layout.terms().iter().enumerate() {
            for column in 0..t.n_columns() {
                let channel = Channel { term, column };
                blocks.push((self.channel_block(channel), &x[layout.dofs(channel)]));
            }
        }
        let sqrt = self.sqrt_weights();
        let row = |i: usize| {
            let mut off = Sum2 {
                hi: y[i],
                lo: -r[i],
            };
            for (block, x) in &blocks {
                let x = -x[block.levels[i] as usize];
                let z = block.loading.map_or(1.0, |z| z[i]);
                off.add(z * x);
                off.lo += z.mul_add(x, -(z * x));
            }
            let s = sqrt.map_or(1.0, |s| s[i]);
            [off.hi + off.lo, r[i]].map(|v| (s * v).powi(2))
        };
        let [off, residual] = sums(y.len(), row).map(f64::sqrt);
        Departure { off, residual }
    }

    /// `x_e`, `β = R [x; x_e]` and `y − D β`, read off the measured `b − A_r x` unless a zero
    /// weight erased a row. An error where a coefficient is not finite in the caller's units. With
    /// `check`, their [`departure`](Self::departure).
    pub(crate) fn fit(
        &self,
        y: &[f64],
        x: &[f64],
        measured: Option<Vec<f64>>,
        check: bool,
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
        let departure = check.then(|| self.departure(&y, &beta, &demeaned));
        Ok(Fit {
            departure,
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
