//! The least-squares system in solve coordinates for one weighting `W`: `D̃ = D·R` with the term the
//! rows are sorted by, `e`, eliminated: `A_r = (I − P_e) W^{1/2} D̃_k` and `S = A_rᵀA_r`, and the
//! change of variables to and from the caller's problem: `b = (I − P_e) W^{1/2} P y` in; `x_e`,
//! `β = R x̂` and `y − D β` out.

mod basis;
mod blocks;
mod gramian;
mod operator;
mod response;
mod term;
#[cfg(test)]
mod tests;
mod weights;

use gramian::SchurDiagonal;
pub(crate) use gramian::{FormedPair, Gramian};
use operator::Absorbed;
pub(crate) use operator::SystemMatrix;
pub(crate) use response::{Fit, Response};
use weights::RowWeights;

use std::sync::Arc;

use rayon::prelude::*;

use crate::design::{Channel, CoefficientPosition};
use crate::design::{CoefficientLayout, Design, Incidence, Unknowns};
use crate::{BuildError, WithinError};
use basis::OrthogonalSlopes;
use term::TermBlock;

/// `D̃ = E • X̃ = D·R` for one weighting `W`, split around `e`: the kept unknowns and `G_ee⁻¹`.
/// `R` orthogonalizes each term's columns within each level, so `D̃_tᵀ W D̃_t` is diagonal. Both
/// `A_r` and `S` are read from it.
struct SplitDesign<'a> {
    /// Shared with the design it came from.
    incidence: Arc<Incidence<'a>>,
    /// `X̃ = X·R` with `R`, per term.
    slopes: Vec<OrthogonalSlopes>,
    weights: RowWeights,
    /// Every term's coefficients but `e`'s: what the system solves for.
    unknowns: Unknowns,
    /// `G_ee⁻¹`, level-major: `1/w_l` on the intercept, 1 on an identified slope, 0 where `W`
    /// erases the level or the slope is dropped.
    eliminated_inverse: Vec<f64>,
}

/// The split `D̃` with what `A_r`'s columns yield: `diag(S)`, and the kept columns `e` absorbs.
pub(crate) struct ReducedDesign<'a> {
    split: SplitDesign<'a>,
    diag_s: SchurDiagonal,
    absorbed: Absorbed,
}

impl<'a> Design<'a> {
    /// `D̃ = D·R` for caller-order `weights` (`None` unweighted) with `e` eliminated: reuses `E`
    /// and orthogonalizes each term's slopes in place.
    pub(crate) fn reduce(self, weights: Option<&[f64]>) -> Result<ReducedDesign<'a>, BuildError> {
        let Design { incidence, slopes } = self;
        let weights = RowWeights::new(&incidence, weights)?;
        let slopes: Vec<OrthogonalSlopes> = slopes
            .into_par_iter()
            .enumerate()
            .map(|(term, slopes)| slopes.orthogonalize(incidence.term(term), &weights))
            .collect();
        let e = incidence.sort_term();
        let unknowns = Unknowns::new(incidence.layout(), e);
        let eliminated_inverse = eliminated_inverse(&incidence, &slopes, &weights);
        let mut split = SplitDesign {
            incidence,
            slopes,
            weights,
            unknowns,
            eliminated_inverse,
        };
        let mut diag_s = SchurDiagonal::of(&split);
        // #668 probe, WITHIN_SCENTRE=1: each kept intercept-and-one-slope term's slope made
        // S-orthogonal to its level's intercept (S's level block diagonal), not G-orthogonal.
        if std::env::var("WITHIN_SCENTRE").is_ok_and(|v| v != "0") {
            let shears = split.s_centres(diag_s.values());
            for (t, kappa) in &shears {
                let term = split.incidence.term(*t);
                let level_weight = split.weights.level_weights(term);
                split.slopes[*t].shear(term.levels(), kappa, &level_weight);
            }
            if !shears.is_empty() {
                diag_s = SchurDiagonal::of(&split);
            }
        }
        Ok(ReducedDesign {
            absorbed: Absorbed::of(diag_s.values()),
            diag_s,
            split,
        })
    }
}

/// `term`'s diagonal blocks `Δ_q = D̃_qᵀ W D̃_q`, level-major, diagonal per level as `R` makes
/// them: `w_l` on the intercept, 1 on each identified slope, 0 where `W` erases the level (an exact
/// zero weight sum) or the rank tolerance drops the slope. Only `e`'s `w_l` are kept normal
/// ([`RowWeights`]), so another term's may be subnormal and overflow a reciprocal.
fn diagonal_blocks(
    incidence: &Incidence<'_>,
    slopes: &[OrthogonalSlopes],
    weights: &RowWeights,
    term: usize,
) -> Vec<f64> {
    let (t, slopes) = (incidence.term(term), &slopes[term]);
    let (layout, width) = (t.layout(), t.layout().n_columns());
    let mut blocks = vec![0.0; layout.n_levels() * width];
    if let Some(column) = layout.intercept_column() {
        for (level, w) in weights.level_weights(t).into_iter().enumerate() {
            blocks[level * width + column] = w;
        }
    }
    for level in 0..layout.n_levels() {
        for j in 0..slopes.rank(level) {
            blocks[level * width + layout.slope_column(j)] = 1.0;
        }
    }
    blocks
}

/// `G_ee⁻¹`, level-major: `e`'s [`diagonal_blocks`]' reciprocal, 0 where they are 0.
fn eliminated_inverse(
    incidence: &Incidence<'_>,
    slopes: &[OrthogonalSlopes],
    weights: &RowWeights,
) -> Vec<f64> {
    let mut inverse = diagonal_blocks(incidence, slopes, weights, incidence.sort_term());
    for g in &mut inverse {
        *g = if *g > 0.0 { 1.0 / *g } else { 0.0 };
    }
    inverse
}

impl<'a> ReducedDesign<'a> {
    #[cfg(test)]
    pub(crate) fn incidence(&self) -> &Incidence<'a> {
        &self.split.incidence
    }

    pub(crate) fn layout(&self) -> &CoefficientLayout {
        self.split.layout()
    }

    pub(crate) fn is_weighted(&self) -> bool {
        self.split.weights.sqrt().is_some()
    }

    pub(crate) fn n_obs(&self) -> usize {
        self.split.n_obs()
    }

    /// The coefficients the system solves for.
    pub(crate) fn unknowns(&self) -> &Unknowns {
        self.split.unknowns()
    }

    /// `b = (I − P_e) W^{1/2} P y`: `y` in the internal observation order, weighted, and with `e`
    /// partialled out twice, the second pass removing what the first left in rounding.
    pub(crate) fn response<'r>(&'r self, y: &'r [f64]) -> Result<Response<'r>, WithinError> {
        Response::new(&self.split, y)
    }

    /// Directions the data cannot identify, ascending in `(term, level, column)`: the intercepts of
    /// levels `W` erases and dropped slopes.
    pub(crate) fn unidentified(&self) -> impl Iterator<Item = CoefficientPosition> + '_ {
        let design = &self.split;
        let terms = design.layout().terms().iter().zip(&design.slopes);
        terms.enumerate().flat_map(move |(term, (layout, slopes))| {
            (0..layout.n_levels()).flat_map(move |level| {
                let intercept = layout
                    .intercept_column()
                    .filter(|_| design.weights.erases_level(term, level));
                let dropped = slopes.dropped(level).map(|j| layout.slope_column(j));
                intercept
                    .into_iter()
                    .chain(dropped)
                    .map(move |column| CoefficientPosition {
                        channel: Channel { term, column },
                        level,
                    })
            })
        })
    }
}

impl SplitDesign<'_> {
    /// #668 probe: per kept term with an intercept and one slope, `κ_l = −S[i, s]/S[i, i]` over
    /// its levels (0 where either channel is dead): the shear that makes `S`'s level block diagonal.
    fn s_centres(&self, diag: &[f64]) -> Vec<(usize, Vec<f64>)> {
        let (terms, n_pairs) = self.level_terms();
        if terms.is_empty() {
            return Vec::new();
        }
        let mut cross = vec![0.0; n_pairs];
        self.dynamic().level_cross(&terms, &mut cross);
        let layout = self.layout();
        let wide = (self.unknowns().blocks()).filter(|&(t, _)| layout.terms()[t].n_columns() > 1);
        let mut out = Vec::new();
        let (mut sheared, mut sum_abs) = (0usize, 0.0);
        for (lt, (t, _)) in terms.iter().zip(wide) {
            let tl = &layout.terms()[t];
            let Some(i) = tl.intercept_column() else {
                continue;
            };
            if lt.width != 2 {
                continue;
            }
            let s = tl.slope_column(0);
            // A level whose block is singular to WITHIN_SCENTRE_TOL keeps its basis: its sheared
            // slope would be a zero column.
            let tol: f64 = std::env::var("WITHIN_SCENTRE_TOL")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1e-6);
            let mut hist = [0usize; 5];
            let kappa: Vec<f64> = (0..lt.n_levels)
                .map(|l| {
                    let (dii, dss) = (diag[lt.unknown(l, i)], diag[lt.unknown(l, s)]);
                    if dii > 0.0 && dss > 0.0 {
                        let x = cross[lt.pair(l, i.min(s), i.max(s))];
                        let left = 1.0 - x * x / (dii * dss);
                        let b = [1e-12, 1e-6, 1e-3, 1e-1]
                            .iter()
                            .filter(|&&c| left >= c)
                            .count();
                        hist[b] += 1;
                        if left > tol {
                            -x / dii
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    }
                })
                .collect();
            eprintln!(
                "SCENTRE term={t} 1-rho2 of the level block: <1e-12:{} <1e-6:{} <1e-3:{} <1e-1:{} >=1e-1:{}",
                hist[0], hist[1], hist[2], hist[3], hist[4]
            );
            sheared += kappa.iter().filter(|&&k| k != 0.0).count();
            sum_abs += kappa.iter().map(|k| k.abs()).sum::<f64>();
            out.push((t, kappa));
        }
        eprintln!(
            "SCENTRE terms={} levels_sheared={sheared} sum_abs_kappa={sum_abs:.3e}",
            out.len()
        );
        out
    }

    /// Term `term`'s block `D̃_t`.
    fn term(&self, term: usize) -> TermBlock<'_> {
        TermBlock::new(self.incidence.term(term), self.slopes[term].columns())
    }

    fn layout(&self) -> &CoefficientLayout {
        self.incidence.layout()
    }

    fn n_obs(&self) -> usize {
        self.incidence.n_obs()
    }

    /// The coefficients the system solves for.
    fn unknowns(&self) -> &Unknowns {
        &self.unknowns
    }

    /// The term the system eliminates: the one the rows are sorted by.
    fn eliminated(&self) -> usize {
        self.incidence.sort_term()
    }
}
