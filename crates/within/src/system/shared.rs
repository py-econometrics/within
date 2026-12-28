//! Which slopes of two terms share a covariate, up to its origin, its units and a little noise.

use std::sync::Arc;

use rayon::prelude::*;

use super::blocks::{KeptRow, KeptTerms, RowScale};
use super::weights::RowWeights;
use super::SplitDesign;
use crate::design::{Channel, CoefficientLayout, Slopes};
use crate::linalg::dot;

/// The least `ρ²` of a shared covariate. The block over it saves iterations from about 0.99 and costs
/// a few up to about 0.9; between, it matters little.
const NEAR: f64 = 1.0 - 1.0 / 32.0;

/// Two terms' slopes on nearly one covariate, which each side holds as the unit vector along
/// `√w (z − m)`, `m` its mean if the term has an intercept to take it up, else 0.
pub(crate) struct SharedSlope {
    /// The two slopes, in term order, each side as `W^{1/2} D̃_t c`: its `c`, laid out as its term's
    /// coefficients.
    pub(crate) sides: [(Channel, Vec<f64>); 2],
}

impl SharedSlope {
    /// `sides` in the columns that replace the caller's: these are orthogonal, so each takes its
    /// share, `c = Δ_t⁻¹ D̃_tᵀ W^{1/2} v`.
    pub(super) fn new(design: &SplitDesign<'_>, sides: [Side; 2]) -> Self {
        let fit = |(slope, side): Side| {
            let term = slope.term;
            let (block, layout) = (design.term(term), design.layout().term(term));
            let mut c = vec![0.0; layout.n_dofs()];
            let rows = KeptRow::new(&block, block, 0);
            for (i, v) in side.iter().enumerate() {
                let v = design.weights.sqrt().at(i) * v;
                rows.slots(i, |at, d| c[at] += d * v);
            }
            if layout.intercept() {
                let sums = design.weights.level_weights(design.incidence.term(term));
                for (c, w) in c.iter_mut().zip(sums) {
                    *c /= if w > 0.0 { w } else { 1.0 };
                }
            }
            (slope, c)
        };
        let sides = sides.map(fit);
        Self { sides }
    }

    /// Per side and row `D̃_t c`, 0 where its energy is within rounding of the whole: the block's
    /// inverse would answer such a row with a shift too large for the rounding of the others.
    pub(super) fn columns(&self, design: &SplitDesign<'_>) -> [Vec<f64>; 2] {
        let column = |(slope, c): &(Channel, Vec<f64>)| {
            let block = design.term(slope.term);
            let rows = KeptRow::new(&block, block, 0);
            let entry = |i| {
                let mut z = 0.0;
                rows.slots(i, |at, d| z += d * c[at]);
                if design.weights.weight(i) * z * z > f64::EPSILON {
                    z
                } else {
                    0.0
                }
            };
            (0..design.n_obs()).into_par_iter().map(entry).collect()
        };
        self.sides.each_ref().map(column)
    }
}

/// A slope and the unit vector along its covariate.
type Side = (Channel, Arc<Vec<f64>>);

/// Pairs of slopes of different terms on nearly one covariate, each in term order. Between two terms
/// a slope pairs with its nearest only: powers of a year are all near each other.
pub(super) fn shared_slopes(
    layout: &CoefficientLayout,
    slopes: &[Slopes<'_>],
    weights: &RowWeights,
) -> Vec<[Side; 2]> {
    if slopes.iter().filter(|s| !s.columns.is_empty()).count() < 2 {
        return Vec::new();
    }
    let units: Vec<Side> = (slopes.par_iter().enumerate())
        .flat_map_iter(|(term, slopes)| {
            let t = layout.term(term);
            let channels = layout.channels(term).skip(t.slope_column(0));
            channels.zip(&slopes.columns).map(move |(channel, z)| {
                let unit = unit(z, t.intercept(), weights);
                (channel, Arc::new(unit))
            })
        })
        .collect();
    let mut near = Vec::new();
    for (k, a) in units.iter().enumerate() {
        for b in units[k + 1..].iter().filter(|b| a.0.term != b.0.term) {
            near.push((dot(&a.1, &b.1).powi(2), a, b));
        }
    }
    // False on an overflowed covariate's NaN.
    near.retain(|&(rho2, ..)| rho2 >= NEAR);
    near.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut shared: Vec<[Side; 2]> = Vec::new();
    for (_, a, b) in near {
        let terms = |a: &Side, b: &Side| (a.0.term, b.0.term);
        let taken = |[p, q]: &[Side; 2]| terms(p, q) == terms(a, b) && (p.0 == a.0 || q.0 == b.0);
        if !shared.iter().any(taken) {
            shared.push([a.clone(), b.clone()]);
        }
    }
    shared
}

/// The unit vector along `√w (z − m)`, `m` the mean if `centred`, else 0; zero for a constant.
pub(super) fn unit(z: &[f64], centred: bool, weights: &RowWeights) -> Vec<f64> {
    let mut u = weights.scaled(z).unwrap_or_else(|| z.to_vec());
    let (size, sqrt) = (dot(&u, &u), weights.sqrt());
    let total: f64 = (0..z.len()).map(|i| weights.weight(i)).sum();
    // The second pass takes out the rounding of the first's mean.
    for _ in 0..2 * usize::from(centred) {
        let mean = (0..z.len()).map(|i| sqrt.at(i) * u[i]).sum::<f64>() / total;
        for (i, u) in u.iter_mut().enumerate() {
            *u -= sqrt.at(i) * mean;
        }
    }
    let energy = dot(&u, &u);
    let rounding = f64::EPSILON.powi(2) * z.len() as f64 * size;
    let scale = f64::from(energy > rounding) / energy.sqrt().max(f64::MIN_POSITIVE);
    u.iter_mut().for_each(|u| *u *= scale);
    u
}
