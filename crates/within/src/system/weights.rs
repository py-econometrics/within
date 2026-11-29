//! `W^{1/2}`: a fit's row weights in the design's internal row order.

use rayon::prelude::*;

use crate::design::{Incidence, TermIncidence};
use crate::linalg::add_compensated;
use crate::BuildError;
use crate::PAR_THRESHOLD;

/// `W^{1/2}` in a design's internal row order; the identity when unweighted.
#[derive(Debug, Clone)]
pub(super) struct RowWeights {
    sqrt: Option<Vec<f64>>,
    /// Per term, whether `W` erases each level: every row of it weighs zero. `None` when no row
    /// weighs zero; otherwise `W^{1/2}` cannot be undone.
    erased_levels: Option<Vec<Vec<bool>>>,
}

/// Per term, whether every row of each level weighs zero under internal-order `sqrt`.
fn erased_levels(incidence: &Incidence<'_>, sqrt: &[f64]) -> Vec<Vec<bool>> {
    (0..incidence.layout().n_terms())
        .into_par_iter()
        .map(|t| {
            let term = incidence.term(t);
            let mut erased = vec![true; term.layout().n_levels()];
            for (&level, &s) in term.levels().iter().zip(sqrt) {
                if s > 0.0 {
                    erased[level as usize] = false;
                }
            }
            erased
        })
        .collect()
}

/// The least power of four that lifts `e`'s least positive level sum of internal-order `weights` to
/// normal while their `max` stays below 2^960; 1 when it is normal.
fn lift(incidence: &Incidence<'_>, weights: &[f64], max: f64) -> f64 {
    // A level sum is subnormal only if each of its weights is.
    if !weights.iter().any(|&w| w > 0.0 && w < f64::MIN_POSITIVE) {
        return 1.0;
    }
    let e = incidence.term(incidence.sort_term());
    let mut sums = vec![0.0; e.layout().n_levels()];
    for (&level, &w) in e.levels().iter().zip(weights) {
        sums[level as usize] += w;
    }
    let least = sums
        .into_iter()
        .filter(|&s| s > 0.0)
        .fold(f64::INFINITY, f64::min);
    if least >= f64::MIN_POSITIVE {
        return 1.0;
    }
    let (needed, room) = (-1022.0 - least.log2(), 960.0 - max.log2());
    4f64.powi((needed / 2.0).ceil().min((room / 2.0).floor()) as i32)
}

impl RowWeights {
    /// Validate caller-order weights, then hold `√w` in `E`'s internal row order.
    pub(super) fn new(
        incidence: &Incidence<'_>,
        weights: Option<&[f64]>,
    ) -> Result<Self, BuildError> {
        let Some(weights) = weights else {
            return Ok(Self {
                sqrt: None,
                erased_levels: None,
            });
        };
        if weights.len() != incidence.n_obs() {
            return Err(BuildError::WeightCountMismatch {
                expected: incidence.n_obs(),
                got: weights.len(),
            });
        }
        // `wi >= 0.0` already rejects NaN; `is_finite` additionally rejects `+∞`.
        if let Some((index, &value)) = weights
            .iter()
            .enumerate()
            .find(|&(_, &wi)| !(wi >= 0.0 && wi.is_finite()))
        {
            return Err(BuildError::InvalidWeight { index, value });
        }
        let weights = incidence.order().permute_in(weights);
        // The fit ignores a common weight scale: a power of four keeps every level's Σw finite and
        // lifts `e`'s least positive level sum, the least it can, to normal, so `G_ee⁻¹` is finite.
        let max = weights.iter().copied().fold(0.0, f64::max);
        let scale = if max > 2f64.powi(960) {
            2f64.powi(-128)
        } else {
            lift(incidence, &weights, max)
        };
        let sqrt: Vec<f64> = weights
            .iter()
            .map(|weight| (scale * weight).sqrt())
            .collect();
        let erased_levels = sqrt.contains(&0.0).then(|| erased_levels(incidence, &sqrt));
        Ok(Self {
            sqrt: Some(sqrt),
            erased_levels,
        })
    }

    /// `√w` per row, for a kernel that picks its loop once; `None` is unweighted.
    pub(super) fn sqrt(&self) -> Option<&[f64]> {
        self.sqrt.as_deref()
    }

    /// The Gram weight `w` of row `obs`: the operator applies `√w`, so its normal matrix carries `w`.
    pub(super) fn weight(&self, obs: usize) -> f64 {
        self.sqrt.as_deref().map_or(1.0, |s| s[obs] * s[obs])
    }

    /// `E_tᵀ w`: each level's weight `w_l`, summed in the pieces the term's reduction fixes.
    pub(super) fn level_weights(&self, term: TermIncidence<'_>) -> Vec<f64> {
        let mut sums = vec![0.0; term.layout().n_levels()];
        match self.sqrt() {
            // A sum of ones is exact in any order.
            None => term.fold(
                0.0,
                &|s: &mut f64, _, _| *s += 1.0,
                &|l: &mut f64, r: &f64| *l += r,
                &mut sums[..],
            ),
            // Neumaier's steps in each leaf and at each merge make a tree, not the one cascade
            // Ogita–Rump–Oishi (SISC 26(6), 2005) prove Prop. 4.5 for; the proof holds for the
            // tree. Each step is error-free (the sum plus every error is exact, 4.2), its error
            // at most u times its computed sum (3.2), a sum of the terms below it. A term lies
            // below at most n − 1 steps, so the errors total at most γₙ₋₁ Σ|w| (4.4), and (4.12)
            // finishes: a level of n rows lands within `u|Σw| + γ²ₙ₋₁ Σ|w|`. approx-chol's `Sum2`
            // makes the same argument for its lanes.
            Some(_) => {
                let mut compensated = vec![(0.0, 0.0); sums.len()];
                term.fold(
                    (0.0, 0.0),
                    &|(s, c): &mut (f64, f64), _, row| add_compensated(s, c, self.weight(row)),
                    &|(s, c): &mut (f64, f64), &(rs, rc): &(f64, f64)| {
                        add_compensated(s, c, rs);
                        *c += rc;
                    },
                    &mut compensated[..],
                );
                for (d, (s, c)) in sums.iter_mut().zip(compensated) {
                    *d = s + c;
                }
            }
        }
        sums
    }

    /// Some row weighs zero, so [`Self::unscale`] cannot recover it.
    pub(super) fn erases_rows(&self) -> bool {
        self.erased_levels.is_some()
    }

    /// Whether `W` erases level `level` of term `term`: every row of it weighs zero.
    pub(super) fn erases_level(&self, term: usize, level: usize) -> bool {
        (self.erased_levels.as_ref()).is_some_and(|erased| erased[term][level])
    }

    /// `W^{1/2} v`; `None` when unweighted, where `v` is its own image.
    pub(super) fn scaled(&self, v: &[f64]) -> Option<Vec<f64>> {
        let s = self.sqrt.as_deref()?;
        Some(v.iter().zip(s).map(|(&vi, &si)| si * vi).collect())
    }

    /// Undo `W^{1/2}` on a weighted row vector.
    pub(super) fn unscale(&self, v: &mut [f64]) {
        if let Some(s) = &self.sqrt {
            debug_assert_eq!(v.len(), s.len());
            v.par_iter_mut()
                .zip(s)
                .with_min_len(PAR_THRESHOLD)
                .for_each(|(d, &si)| *d /= si);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A heavy row and `TINY`s that a plain sum would drop one by one, over enough rows that both a
    /// segment fold and a by-row fold cut each level into several leaves: each level's sum keeps
    /// Prop. 4.5's bound.
    #[test]
    fn level_weights_keep_the_sum2_bound_across_leaves() {
        use crate::design::{by_row_leaf_len, LEVEL_LEAF};
        const LEVELS: usize = 3;
        const ROWS: usize = 600_000;
        const {
            assert!(
                ROWS / LEVELS >= 2 * LEVEL_LEAF,
                "a segment level spans leaves"
            )
        };
        assert!(
            ROWS >= 2 * by_row_leaf_len(ROWS, LEVELS),
            "a by-row fold has leaves"
        );
        // A power of four, normal, below the heaviest weight 1: `√w` squares back exactly and
        // the weights keep scale 1.
        const TINY: f64 = 1.0 / (1u64 << 54) as f64;
        let by_row = (0..ROWS).map(|i| (i % LEVELS) as u32).collect();
        let segments = (0..ROWS).map(|i| (i * LEVELS / ROWS) as u32).collect();
        let design = crate::design::Design::from_levels_for_test(vec![by_row, segments]);
        // Heavy rows at the start of each segment, one per by-row level: every level holds some.
        let heavy = |i: usize| i % (ROWS / LEVELS) < LEVELS;
        let weights: Vec<f64> = (0..ROWS)
            .map(|i| if heavy(i) { 1.0 } else { TINY })
            .collect();
        let weights = RowWeights::new(&design.incidence, Some(&weights)).expect("weights");
        let n_heavy = (0..ROWS).filter(|&i| weights.weight(i) == 1.0).count();
        assert_eq!(n_heavy, LEVELS * LEVELS, "weights kept at scale 1");
        let terms = (0..2).map(|t| design.incidence.term(t));
        assert_eq!(
            terms.clone().filter(|t| t.by_row()).count(),
            1,
            "both folds"
        );
        let u = f64::EPSILON / 2.0;
        for term in terms {
            let mut heavy = [0usize; LEVELS];
            let mut tiny = [0usize; LEVELS];
            for (i, &l) in term.levels().iter().enumerate() {
                match weights.weight(i) == 1.0 {
                    true => heavy[l as usize] += 1,
                    false => tiny[l as usize] += 1,
                }
            }
            for (l, sum) in weights.level_weights(term).into_iter().enumerate() {
                // `sum − heavy` is exact near `heavy` (Sterbenz), `tiny · TINY` a power of two
                // times an integer.
                let n = (heavy[l] + tiny[l]) as f64;
                let gamma = (n - 1.0) * u / (1.0 - (n - 1.0) * u);
                let (heavy, tiny) = (heavy[l] as f64, tiny[l] as f64 * TINY);
                let exact = heavy + tiny;
                let bound = u * exact + gamma * gamma * exact;
                let error = ((sum - heavy) - tiny).abs();
                assert!(
                    error <= bound,
                    "level {l}: error {error:e}, bound {bound:e}"
                );
            }
        }
    }

    #[test]
    fn rejects_invalid_weights_before_permuting_them() {
        let design = crate::design::Design::from_levels_for_test(vec![vec![2, 0, 1, 0]]);

        assert!(RowWeights::new(&design.incidence, None).is_ok());
        assert!(RowWeights::new(&design.incidence, Some(&[1.0, 2.0, 3.0, 4.0])).is_ok());
        // Zero weights are valid (an excluded observation).
        assert!(RowWeights::new(&design.incidence, Some(&[0.0, 1.0, 2.0, 3.0])).is_ok());
        assert!(matches!(
            RowWeights::new(&design.incidence, Some(&[1.0, 2.0])),
            Err(BuildError::WeightCountMismatch {
                expected: 4,
                got: 2
            })
        ));
        assert!(matches!(
            RowWeights::new(&design.incidence, Some(&[1.0, -2.0, 3.0, 4.0])),
            Err(BuildError::InvalidWeight { index: 1, .. })
        ));
        assert!(matches!(
            RowWeights::new(&design.incidence, Some(&[1.0, 2.0, f64::NAN, 4.0])),
            Err(BuildError::InvalidWeight { index: 2, .. })
        ));
        assert!(matches!(
            RowWeights::new(&design.incidence, Some(&[1.0, 2.0, 3.0, f64::INFINITY])),
            Err(BuildError::InvalidWeight { index: 3, .. })
        ));
    }
}
