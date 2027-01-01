//! The change of variables to and from the caller's problem: `b = (I − P_e) W^{1/2} P y` in;
//! `x_e`, `β = R [x; x_e]` and `y − D β` out. Each pass runs once per solve of a response: `b` and
//! `x_e` read `A`'s rows [split](super::blocks), `y − D β` reads `D̃`'s.

use std::ops::Range;

use inflight::parallel::{Blocks, Threads};
use schwarz_precond::Operator;

use super::blocks::{row_rounding, DynamicKept, Unweighted};
use super::term::TermRow;
use super::{ReducedDesign, SplitDesign, SystemMatrix};
use crate::design::{Channel, Whole};
use crate::linalg::Sum2;

/// Coefficients in the caller's parametrization; `y − D x` in the caller's observation order.
pub(crate) struct Fit {
    pub(crate) x: Vec<f64>,
    pub(crate) demeaned: Vec<f64>,
    /// Whether the two agree, checked on request.
    pub(crate) holds: bool,
    /// As in [`Solution::backward_error`](crate::Solution::backward_error), measured on request.
    pub(crate) backward_error: Option<f64>,
}

/// `‖v‖`, the same on any thread count.
pub(crate) fn norm(v: &[f64]) -> f64 {
    let [square] = sums(v.len(), |i| [v[i] * v[i]]);
    if square.is_normal() || square.is_nan() {
        return square.sqrt();
    }
    // The squares leave the range long before the norm does.
    let peak = v.iter().fold(0.0f64, |peak, v| peak.max(v.abs()));
    if peak == 0.0 {
        return 0.0;
    }
    let [square] = sums(v.len(), |i| [(v[i] / peak).powi(2)]);
    peak * square.sqrt()
}

/// `Σ_i row(i)`, the same on any thread count.
fn sums<const K: usize>(n: usize, row: impl Fn(usize) -> [f64; K] + Sync) -> [f64; K] {
    let add = |a: [f64; K], b: [f64; K]| std::array::from_fn(|k| a[k] + b[k]);
    let leaf = |(_, rows): (usize, Range<usize>)| rows.map(&row).fold([0.0; K], add);
    Threads::All.fold_tree(Blocks::new(0..n, 1 << 14), leaf, add)
}

impl ReducedDesign<'_> {
    /// `b = (I − P_e) W^{1/2} P y`: `y` in the internal observation order, weighted, and with `e`
    /// partialled out twice, the second pass removing what the first left in rounding. 0 where
    /// `A_kᵀ b` is only rounding, along which LSMR's first step would have no bound.
    pub(crate) fn reduce(&self, y: &[f64]) -> Vec<f64> {
        let design = &self.split;
        // A longer `y` would be cut short by the zip with the weights.
        debug_assert_eq!(y.len(), design.n_obs());
        let y = design.incidence.order().permute_in(y);
        let mut rhs = (design.weights.scaled(&y)).unwrap_or_else(|| y.into_owned());
        let x_e = design.partial_out(&mut rhs);
        if !self.shows_gradient(&rhs, &x_e)
            && design.dynamic().annihilates(&rhs, &x_e, &self.diagonal)
        {
            rhs.fill(0.0);
        }
        rhs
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
        let [product, ax, b2] = sums(b.len(), row);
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
        debug_assert_eq!(beta.len(), layout.n_dofs());
        let mut x = vec![0.0; design.unknowns().len()];
        for (term, at) in design.unknowns().blocks() {
            let block = &mut x[at];
            block.copy_from_slice(&beta[layout.term_dofs(term)]);
            design.slopes[term].transform(layout.term(term), block);
        }
        self.absorbed.iter().for_each(|&j| x[j] = 0.0);
        x
    }

    /// Whether `x`, `x_e` included, and the residual `r`, of a `y` in the internal order, are a solution
    /// LSMR could certify from zero, to `tol` for a right-hand side of norm `b`. It sees neither an `r`
    /// larger than `b` where the gradient is small, nor what rounding leaves in `e`'s span: `y − D̃ x` must
    /// be `r` within what `tol` is relative to, `b` for an `r` that meets it and else `r`, or within the
    /// rounding of `y`, which a solve from zero has too.
    ///
    /// Summed with the error of each step, as a plain sum over large terms that cancel can make the same
    /// error as `r`.
    fn holds(&self, y: &[f64], x: &[f64], r: &[f64], (b, tol): (f64, f64)) -> bool {
        let layout = self.layout();
        let channels = (0..layout.n_terms()).flat_map(|term| layout.channels(term));
        let blocks: Vec<_> = channels
            .map(|channel| (self.channel_block(channel), &x[layout.dofs(channel)]))
            .collect();
        let sqrt = self.sqrt_weights();
        let row = |i: usize| {
            let mut off = Sum2 {
                hi: y[i],
                lo: -r[i],
            };
            for (block, x) in &blocks {
                let x = -x[block.levels[i] as usize];
                match block.loading {
                    Some(z) => off.add_product(z[i], x),
                    None => off.add(x),
                }
            }
            // Over `b` first, as the square of a large `y` overflows.
            let s = sqrt.map_or(1.0, |s| s[i]) / b;
            [off.hi + off.lo, r[i], y[i]].map(|v| (s * v).powi(2))
        };
        let [off, r, y] = sums(y.len(), row).map(f64::sqrt);
        let scale = if r <= tol { 1.0 } else { r };
        off <= tol * scale + row_rounding(0, y, 0.0) && r <= 1.0 + tol
    }

    /// `‖A_rᵀr‖ / (ν‖r‖)` for `r = W^{1/2}` `demeaned`, one `A_rᵀ` apply.
    fn backward_error(&self, demeaned: &[f64]) -> f64 {
        let weighted = self.split.weights.scaled(demeaned);
        let r = weighted.as_deref().unwrap_or(demeaned);
        let matrix = SystemMatrix::new(self);
        let mut gradient = vec![0.0; matrix.ncols()];
        (matrix.apply_adjoint(r, &mut gradient)).expect("sizes agree");
        norm(&gradient) / norm(r) / self.floor
    }

    /// `x_e`, `β = R [x; x_e]` and `y − D β`, read off the measured `b − A_r x` unless a zero
    /// weight erased a row. They [`hold`](Self::holds) for a `check` of `(‖b‖, tol)`, or without one.
    /// `audit` asks for the backward error. A coefficient can overflow in the caller's units.
    pub(crate) fn fit(
        &self,
        y: &[f64],
        x: &[f64],
        measured: Option<Vec<f64>>,
        check: Option<(f64, f64)>,
        audit: bool,
    ) -> Fit {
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
        let backward_error = audit.then(|| self.backward_error(&demeaned));
        let mut beta = design.place(x, &x_e);
        let holds = check.is_none_or(|check| self.holds(&y, &beta, &demeaned, check));
        design.back_transform(&mut beta);
        Fit {
            holds,
            // None where it overflows.
            backward_error: backward_error.filter(|error| error.is_finite()),
            x: beta,
            demeaned: design.incidence.order().permute_out(demeaned),
        }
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
