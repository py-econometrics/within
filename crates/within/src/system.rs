//! The least-squares system in solve coordinates for one weighting `W`: `D̃ = D·R` with the term the
//! rows are sorted by, `e`, eliminated: `A_r = (I − P_e) W^{1/2} D̃_k` and `S = A_rᵀA_r`, and the
//! change of variables to and from the caller's problem: `b = (I − P_e) W^{1/2} P y` in; `x_e`,
//! `β = R x̂` and `y − D β` out. The preconditioners read `S` and `G` from it: `diag(S)`, its level
//! blocks ([`LevelBlocks`]), and `D̃`'s channel blocks and `√W`, from which Schwarz forms `G`'s
//! pair factors.

mod basis;
mod blocks;
mod level_blocks;
mod operator;
mod response;
mod shared;
mod term;
#[cfg(test)]
mod tests;
mod weights;

/// Asked at a safe point, as a [`Scope::check`](inflight::Scope::check) is: an error ends the call
/// there, and every later ask gives it again.
pub type Check<'a> = &'a (dyn Fn() -> Result<(), inflight::Interruption> + Sync);

pub(crate) use level_blocks::LevelBlocks;
pub(crate) use operator::SystemMatrix;
pub(crate) use response::Fit;
pub(crate) use shared::SharedCovariate;
use weights::RowWeights;

use std::sync::Arc;

use rayon::prelude::*;

use crate::design::{Channel, CoefficientPosition};
use crate::design::{CoefficientLayout, Design, Incidence, Unknowns};
use crate::BuildError;
use basis::OrthogonalSlopes;
pub(crate) use term::ChannelBlock;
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

/// The reduced problem: the split `D̃` with what `A_r`'s columns yield, `diag(S)`, a floor under
/// `‖A_r‖₂` and the kept columns `e` absorbs. It yields what the readers of `S` and `G` need.
pub(crate) struct ReducedDesign<'a> {
    split: SplitDesign<'a>,
    /// `diag(S)` per unknown, 0 where `e` absorbs the column.
    diagonal: Vec<f64>,
    /// `√max_j` of column `j`'s energy less its summed slack (its rounding slacks over the levels
    /// where its part survives): `≤ ‖A_r e_j‖ ≤ ‖A_r‖₂` while the rounding stays inside the
    /// slack, where a near-absorbed column's own `diag(S)` may not.
    floor: f64,
    /// The columns where `diagonal` is 0.
    absorbed: Vec<usize>,
    /// The covariates two terms' slopes share.
    shared: Vec<SharedCovariate>,
}

impl<'a> Design<'a> {
    /// `D̃ = D·R` for caller-order `weights` (`None` unweighted) with `e` eliminated: reuses `E`
    /// and orthogonalizes each term's slopes in place.
    #[cfg(test)]
    pub(crate) fn reduce(self, weights: Option<&[f64]>) -> Result<ReducedDesign<'a>, BuildError> {
        self.reduce_checked(weights, &|| Ok(()))
    }

    /// As [`reduce`](Self::reduce), asking `check` between its steps and inside its column
    /// energies.
    pub(crate) fn reduce_checked(
        self,
        weights: Option<&[f64]>,
        check: Check,
    ) -> Result<ReducedDesign<'a>, BuildError> {
        let Design {
            incidence, slopes, ..
        } = self;
        let weights = RowWeights::new(&incidence, weights)?;
        check()?;
        let several = slopes.iter().filter(|s| !s.columns.is_empty()).count() > 1;
        let covariates = if several { slopes.clone() } else { Vec::new() };
        let slopes: Vec<Result<OrthogonalSlopes, BuildError>> = slopes
            .into_par_iter()
            .enumerate()
            .map(|(term, slopes)| {
                (slopes.orthogonalize(incidence.term(term), &weights))
                    .map_err(|slope| BuildError::SlopeOverflow { term, slope })
            })
            .collect();
        // In term order, so the error does not depend on the schedule.
        let slopes = slopes.into_iter().collect::<Result<Vec<_>, _>>()?;
        check()?;
        let e = incidence.sort_term();
        let unknowns = Unknowns::new(incidence.layout(), e);
        let eliminated_inverse = eliminated_inverse(&incidence, &slopes, &weights);
        let split = SplitDesign {
            incidence,
            slopes,
            weights,
            unknowns,
            eliminated_inverse,
        };
        let shared = shared::shared_covariates(&split, covariates, check)?;
        // `diag(S)_j = Σ_l (‖a_{j,l}‖² − Σ_c (a_{c,l}ᵀ a_j)² / g_{c,l})` over `e`'s levels `l`, each
        // level's part 0 within its `rounding_slack`; then each column's energy less its summed
        // slack.
        let n = split.unknowns().len();
        check()?;
        let mut energies = vec![0.0; 2 * n];
        split
            .dynamic()
            .column_energies(&mut energies, &|| check().is_err());
        check()?;
        let floor = energies[n..].iter().fold(0.0f64, |m, &d| m.max(d)).sqrt();
        energies.truncate(n);
        energies.shrink_to_fit();
        let diagonal = energies;
        let absorbed = (diagonal.iter().enumerate())
            .filter_map(|(j, &d)| (d == 0.0).then_some(j))
            .collect();
        Ok(ReducedDesign {
            diagonal,
            floor,
            absorbed,
            shared,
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

    /// `diag(S)` over the unknowns: each kept column's norm less its projection onto `e`'s span;
    /// 0 on a column the elimination absorbs.
    pub(crate) fn diagonal(&self) -> &[f64] {
        &self.diagonal
    }

    /// How many columns the elimination absorbs, `diag(S) = 0`.
    pub(crate) fn absorbed(&self) -> usize {
        self.absorbed.len()
    }

    /// The term the system eliminates, `e`.
    pub(crate) fn eliminated(&self) -> usize {
        self.split.eliminated()
    }

    /// Channel `channel`'s block of `D̃`: row `i` holds `z_c(i)`, 1 for the intercept, at its level.
    pub(crate) fn channel_block(&self, channel: Channel) -> ChannelBlock<'_> {
        self.split.term(channel.term).channel(channel.column)
    }

    /// The covariates two terms' slopes share.
    pub(crate) fn shared(&self) -> &[SharedCovariate] {
        &self.shared
    }

    /// `√w` per row, in the rows' order; `None` unweighted.
    pub(crate) fn sqrt_weights(&self) -> Option<&[f64]> {
        self.split.weights.sqrt()
    }

    /// Directions the data cannot identify, ascending in `(term, level, column)`: the intercepts of
    /// levels `W` erases and dropped slopes.
    pub(crate) fn unidentified(&self) -> impl Iterator<Item = CoefficientPosition> + '_ {
        let design = &self.split;
        let terms = design.layout().terms().iter().zip(&design.slopes);
        // A term leaves a direction unidentified only where `W` erases a level of its intercept
        // or a slope drops: the others are skipped whole, not walked level by level.
        let erases = design.weights.erases_rows();
        let terms = terms.enumerate().filter(move |(_, (layout, slopes))| {
            (erases && layout.intercept_column().is_some()) || !slopes.columns().is_empty()
        });
        terms.flat_map(move |(term, (layout, slopes))| {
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
