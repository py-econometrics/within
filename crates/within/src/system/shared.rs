//! The covariates two terms share: functions of the row that the slopes of both can fit, or nearly.

use rayon::prelude::*;

use super::blocks::{KeptRow, KeptTerms, RowScale};
use super::weights::RowWeights;
use super::SplitDesign;
use crate::design::Slopes;
use crate::linalg::dot;

/// The least share of a covariate's energy each term fits. The block over it saves iterations from
/// about 0.99 and costs a few up to about 0.9; between, it matters little.
const NEAR: f64 = 1.0 - 1.0 / 32.0;

/// A covariate `z` two terms share, as the unit vector `v` along `√w (z − m)`, `m` its mean if both
/// have an intercept to take it up, else 0.
pub(crate) struct SharedCovariate {
    /// The two terms in order, each with its fit `c` of `v ≈ W^{1/2} D̃_t c`, laid out as its
    /// coefficients.
    pub(crate) sides: [(usize, Vec<f64>); 2],
}

impl SharedCovariate {
    /// Per side and row `D̃_t c`, 0 where its energy is within rounding of the whole: the block's
    /// inverse would answer such a row with a shift too large for the rounding of the others.
    pub(super) fn columns(&self, design: &SplitDesign<'_>) -> [Vec<f64>; 2] {
        let column = |(term, c): &(usize, Vec<f64>)| {
            let block = design.term(*term);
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

/// What two terms with slopes share of their `covariates`, those of each term in `design`. The slopes
/// need not match one to one: a year is a worker's experience up to an intercept.
pub(super) fn shared_covariates(
    design: &SplitDesign<'_>,
    covariates: &[Slopes<'_>],
) -> Vec<SharedCovariate> {
    let mut shared = Vec::new();
    for (s, of_s) in covariates.iter().enumerate() {
        for (t, of_t) in covariates.iter().enumerate().skip(s + 1) {
            if of_s.columns.is_empty() || of_t.columns.is_empty() {
                continue;
            }
            let centred = [s, t].iter().all(|&t| design.layout().term(t).intercept());
            let mut found = Vec::new();
            for z in of_s.columns.iter().chain(&of_t.columns) {
                let v = unit(z, centred, &found, &design.weights);
                let ((c_s, of_s), (c_t, of_t)) =
                    rayon::join(|| fit(design, s, &v), || fit(design, t, &v));
                // False on an overflowed covariate's NaN.
                if of_s >= NEAR && of_t >= NEAR {
                    let sides = [(s, c_s), (t, c_t)];
                    shared.push(SharedCovariate { sides });
                    found.push(v);
                }
            }
        }
    }
    shared
}

/// `term`'s fit `c` of the unit vector `v ≈ W^{1/2} D̃_t c`, and the share of its energy it holds. `D̃_t`'s
/// columns are orthogonal, so each takes its share: `c = Δ_t⁻¹ D̃_tᵀ W^{1/2} v`.
fn fit(design: &SplitDesign<'_>, term: usize, v: &[f64]) -> (Vec<f64>, f64) {
    let block = design.term(term);
    let rows = KeptRow::new(&block, block, 0);
    let mut c = vec![0.0; block.layout().n_dofs()];
    for (i, v) in v.iter().enumerate() {
        let v = design.weights.sqrt().at(i) * v;
        rows.slots(i, |at, d| c[at] += d * v);
    }
    let weights = || design.weights.level_weights(design.incidence.term(term));
    let mut norms = (block.layout().intercept())
        .then(weights)
        .unwrap_or_default();
    // `Δ_t` is 1 on a slope.
    norms.resize(c.len(), 1.0);
    let mut energy = 0.0;
    for (c, norm) in c.iter_mut().zip(norms) {
        let along = *c;
        *c /= if norm > 0.0 { norm } else { 1.0 };
        energy += along * *c;
    }
    (c, energy)
}

/// The unit vector along what `√w (z − m)`, `m` the mean if `centred`, else 0, has beside the
/// orthonormal `found`; zero where that is rounding.
pub(super) fn unit(z: &[f64], centred: bool, found: &[Vec<f64>], weights: &RowWeights) -> Vec<f64> {
    let mut u = weights.scaled(z).unwrap_or_else(|| z.to_vec());
    let (size, sqrt) = (dot(&u, &u), weights.sqrt());
    let total: f64 = (0..z.len()).map(|i| weights.weight(i)).sum();
    // The second pass takes out the rounding of the first.
    for _ in 0..2 {
        if centred {
            let mean = (0..z.len()).map(|i| sqrt.at(i) * u[i]).sum::<f64>() / total;
            for (i, u) in u.iter_mut().enumerate() {
                *u -= sqrt.at(i) * mean;
            }
        }
        for q in found {
            let along = dot(q, &u);
            u.iter_mut().zip(q).for_each(|(u, q)| *u -= along * q);
        }
    }
    let energy = dot(&u, &u);
    let rounding = f64::EPSILON.powi(2) * z.len() as f64 * size;
    let scale = f64::from(energy > rounding) / energy.sqrt().max(f64::MIN_POSITIVE);
    u.iter_mut().for_each(|u| *u *= scale);
    u
}
