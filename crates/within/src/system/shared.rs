//! Which slopes of two terms share a covariate, up to its origin, its units and a little noise.

use std::sync::Arc;

use rayon::prelude::*;

use super::blocks::{KeptRow, KeptTerms};
use super::weights::RowWeights;
use super::{diagonal_blocks, SplitDesign};
use crate::design::{Channel, CoefficientLayout, Slopes};
use crate::linalg::dot;

/// The least `ρ²` of a shared covariate. The block over it saves iterations from about 0.99 and costs
/// a few up to about 0.9; between, it matters little.
const NEAR: f64 = 1.0 - 1.0 / 32.0;

/// Two terms' slopes on nearly one covariate, which each side holds as the unit vector along
/// `√w (z − m)`, `m` its mean if the term has an intercept to take it up, else 0.
pub(crate) struct SharedSlope {
    /// The two slopes, in term order.
    pub(crate) slopes: [Channel; 2],
    /// Each side as `W^{1/2} D̃_t c`: its `c`, laid out as its term's coefficients.
    pub(crate) coefficients: [Vec<f64>; 2],
    /// Both sides are the same vector.
    equal: bool,
}

impl SharedSlope {
    /// `sides` in the columns that replace the caller's: these are orthogonal, so each takes its
    /// share, `c = Δ_t⁻¹ D̃_tᵀ W^{1/2} v`.
    pub(super) fn new(design: &SplitDesign<'_>, (slopes, sides): ([Channel; 2], Sides)) -> Self {
        let fit = |k: usize| {
            let term = slopes[k].term;
            let (block, layout) = (design.term(term), design.layout().term(term));
            let mut c = vec![0.0; layout.n_dofs()];
            let rows = KeptRow::new(&block, block, 0);
            for (i, v) in sides[k].iter().enumerate() {
                let v = design.weights.sqrt().map_or(1.0, |s| s[i]) * v;
                rows.slots(i, |at, d| c[at] += d * v);
            }
            let delta = diagonal_blocks(&design.incidence, &design.slopes, &design.weights, term);
            let (n_levels, width) = (layout.n_levels(), layout.n_columns());
            for (at, c) in c.iter_mut().enumerate() {
                let delta = delta[at % n_levels * width + at / n_levels];
                *c = if delta > 0.0 { *c / delta } else { 0.0 };
            }
            c
        };
        Self {
            slopes,
            coefficients: [fit(0), fit(1)],
            equal: sides[0] == sides[1],
        }
    }

    /// Per row `D̃_t c`, for both sides or, where they are equal, once. A row whose energy is within
    /// rounding of the whole is 0: the block's inverse would answer it with a shift too large for the
    /// rounding of the others.
    pub(super) fn columns(&self, design: &SplitDesign<'_>) -> Vec<Vec<f64>> {
        let column = |k: usize| {
            let (block, c) = (design.term(self.slopes[k].term), &self.coefficients[k]);
            let rows = KeptRow::new(&block, block, 0);
            let entry = |i| {
                let mut z = 0.0;
                rows.slots(i, |at, d| z += d * c[at]);
                let kept = design.weights.weight(i) * z * z > f64::EPSILON;
                if kept {
                    z
                } else {
                    0.0
                }
            };
            (0..design.n_obs()).map(entry).collect()
        };
        (0..2 - usize::from(self.equal)).map(column).collect()
    }
}

/// The two sides of a shared covariate, as unit vectors.
type Sides = [Arc<Vec<f64>>; 2];

/// Every pair of slopes of different terms on nearly one covariate, each in term order.
pub(super) fn shared_slopes(
    layout: &CoefficientLayout,
    slopes: &[Slopes<'_>],
    weights: &RowWeights,
) -> Vec<([Channel; 2], Sides)> {
    if slopes.iter().filter(|s| !s.columns.is_empty()).count() < 2 {
        return Vec::new();
    }
    let columns = (slopes.iter().enumerate()).flat_map(|(term, slopes)| {
        let slope_channels = layout
            .channels(term)
            .skip(layout.term(term).slope_column(0));
        slope_channels.zip(&slopes.columns)
    });
    let columns: Vec<_> = columns.collect();
    let units: Vec<(Channel, Arc<Vec<f64>>)> = (columns.into_par_iter())
        .map(|(channel, z)| {
            let centred = layout.term(channel.term).intercept();
            (channel, Arc::new(unit(z, centred, weights.sqrt())))
        })
        .collect();
    let mut shared = Vec::new();
    for (k, (a, x)) in units.iter().enumerate() {
        for (b, y) in &units[k + 1..] {
            // False on an overflowed covariate's NaN.
            if a.term != b.term && dot(x, y).powi(2) >= NEAR {
                shared.push(([*a, *b], [x.clone(), y.clone()]));
            }
        }
    }
    shared
}

/// The unit vector along `√w (z − m)`, `m` the mean if `centred`, else 0; zero for a constant.
fn unit(z: &[f64], centred: bool, sqrt: Option<&[f64]>) -> Vec<f64> {
    let s = |i: usize| sqrt.map_or(1.0, |s| s[i]);
    // A row without weight may hold anything.
    let weighted = |(i, &z)| if s(i) > 0.0 { s(i) * z } else { 0.0 };
    let mut u: Vec<f64> = z.iter().enumerate().map(weighted).collect();
    let size = dot(&u, &u);
    if centred {
        let total: f64 = (0..z.len()).map(|i| s(i) * s(i)).sum();
        let mean = u.iter().enumerate().map(|(i, u)| s(i) * u).sum::<f64>() / total;
        let centre = |(i, u): (usize, &mut f64)| *u -= s(i) * mean;
        u.iter_mut().enumerate().for_each(centre);
    }
    let energy = dot(&u, &u);
    let rounding = f64::EPSILON.powi(2) * z.len() as f64 * size;
    let scale = if energy > rounding {
        energy.sqrt().recip()
    } else {
        0.0
    };
    u.iter_mut().for_each(|u| *u *= scale);
    u
}
