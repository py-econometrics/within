//! The covariates two terms share: functions of the row that the slopes of both can fit, or nearly.

use inflight::Interruption;
use rayon::prelude::*;

use super::blocks::{KeptRow, KeptTerms, RowScale};
use super::weights::RowWeights;
use super::{Check, ReducedDesign, SplitDesign};
use crate::design::Slopes;
use crate::linalg::dot;
use crate::BuildError;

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
    pub(crate) fn terms(&self) -> [usize; 2] {
        self.sides.each_ref().map(|side| side.0)
    }

    /// The vertices of its block: the kept levels of its terms.
    pub(crate) fn n_vertices(&self, design: &ReducedDesign<'_>) -> usize {
        let kept = self
            .terms()
            .into_iter()
            .filter(|&t| t != design.eliminated());
        kept.map(|t| design.layout().term(t).n_levels()).sum()
    }

    /// Per side and row `D̃_t c`, 0 where its energy is within rounding of the whole: the block's
    /// inverse would answer such a row with a shift too large for the rounding of the others.
    pub(crate) fn columns(&self, design: &ReducedDesign<'_>) -> [Vec<f64>; 2] {
        let design = &design.split;
        let column = |(term, c): &(usize, Vec<f64>)| {
            let block = design.term(*term);
            let rows = KeptRow::new(&block, block, 0);
            let entry = |i| {
                let mut z = 0.0;
                rows.slots(i, |at, d| z += d * c[at]);
                z * f64::from(design.weights.weight(i) * z * z > f64::EPSILON)
            };
            (0..design.n_obs()).into_par_iter().map(entry).collect()
        };
        self.sides.each_ref().map(column)
    }
}

/// What two terms with slopes share of their `covariates`, those of each term in `design`. The slopes
/// need not match one to one: a year is a worker's experience up to an intercept. Asks `check` before
/// each pass over the rows.
pub(super) fn shared_covariates(
    design: &SplitDesign<'_>,
    covariates: Vec<Slopes<'_>>,
    check: Check,
) -> Result<Vec<SharedCovariate>, BuildError> {
    let sloped = |&t: &usize| !covariates[t].columns.is_empty();
    let terms: Vec<usize> = (0..covariates.len()).filter(sloped).collect();
    let pairs = terms
        .iter()
        .flat_map(|&s| terms.iter().map(move |&t| [s, t]));
    let pairs: Vec<_> = pairs.filter(|[s, t]| s < t).collect();
    let of_pair = |[s, t]: [usize; 2]| -> Result<_, Interruption> {
        let centred = [s, t].iter().all(|&t| design.layout().term(t).intercept());
        let ones = || unit(&vec![1.0; design.n_obs()], &[], &design.weights);
        // Orthonormal: the constant, if both intercepts take it up, then each covariate found.
        let mut found = Vec::from_iter(centred.then(ones));
        let mut shared = Vec::new();
        for (own, other) in [(s, t), (t, s)] {
            for z in &covariates[own].columns {
                check()?;
                let v = unit(z, &found, &design.weights);
                check()?;
                // The other term's first: only that is in doubt.
                let Some(others) = fit(design, other, &v) else {
                    continue;
                };
                check()?;
                if let Some(owns) = fit(design, own, &v) {
                    let mut sides = [others, owns];
                    sides.sort_by_key(|side| side.0);
                    shared.push(SharedCovariate { sides });
                    found.push(v);
                }
            }
        }
        Ok(shared)
    };
    let shared: Result<Vec<_>, _> = pairs.into_par_iter().map(of_pair).collect();
    Ok(shared?.into_iter().flatten().collect())
}

/// `term` with its fit `c` of the unit vector `v ≈ W^{1/2} D̃_t c`, if that holds [`NEAR`] of its energy.
/// `D̃_t`'s columns are orthogonal, so each takes its share: `c = Δ_t⁻¹ D̃_tᵀ W^{1/2} v`.
fn fit(design: &SplitDesign<'_>, term: usize, v: &[f64]) -> Option<(usize, Vec<f64>)> {
    let block = design.term(term);
    let rows = KeptRow::new(&block, block, 0);
    let mut c = vec![0.0; block.layout().n_dofs()];
    for (i, v) in v.iter().enumerate() {
        let v = design.weights.sqrt().at(i) * v;
        rows.slots(i, |at, d| c[at] += d * v);
    }
    let weights = || design.weights.level_weights(design.incidence.term(term));
    let norms = block.layout().intercept().then(weights);
    // `Δ_t` is 1 on a slope.
    let norms = norms.into_iter().flatten().chain(std::iter::repeat(1.0));
    let mut energy = 0.0;
    for (c, norm) in c.iter_mut().zip(norms) {
        let along = *c;
        *c /= if norm > 0.0 { norm } else { 1.0 };
        energy += along * *c;
    }
    // False on an overflowed covariate's NaN.
    (energy >= NEAR).then_some((term, c))
}

/// The unit vector along what `√w z` has beside the orthonormal `found`; zero where that is rounding.
pub(super) fn unit(z: &[f64], found: &[Vec<f64>], weights: &RowWeights) -> Vec<f64> {
    let mut u = weights.scaled(z).unwrap_or_else(|| z.to_vec());
    let rounding = f64::EPSILON.powi(2) * z.len() as f64 * dot(&u, &u);
    // The second pass takes out the rounding of the first.
    for q in found.iter().chain(found) {
        let along = dot(q, &u);
        u.iter_mut().zip(q).for_each(|(u, q)| *u -= along * q);
    }
    let energy = dot(&u, &u);
    let scale = f64::from(energy > rounding) / energy.sqrt().max(f64::MIN_POSITIVE);
    u.iter_mut().for_each(|u| *u *= scale);
    u
}
