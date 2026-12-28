//! `D = E • X`: the caller's weight-free design, its incidence `E` and coefficient addressing.

mod channel;
mod effect;
mod incidence;

pub(crate) use channel::CoefficientPosition;
pub use channel::{Channel, ChannelPair, CoefficientAddress};
pub use effect::Effect;
pub use incidence::CoefficientLayout;
#[cfg(test)]
pub(crate) use incidence::{by_row_leaf_len, LEVEL_LEAF};
pub(crate) use incidence::{
    Column, Columns, FittedMap, FittedSum, Group, Incidence, LevelSegments, RowMap, TermIncidence,
    TermLayout, Unknowns, Whole,
};

use crate::system::Check;
use crate::BuildError;
use ndarray::{ArrayView2, Axis};
use std::borrow::Cow;
use std::sync::Arc;

use incidence::FactorEncoding;

/// Fixed-effects design `D = E • X`: per term, row `i` is `X`'s row `[1?, z(i)]` in level `i`'s
/// columns. Clones share `E`.
#[derive(Clone, Debug)]
pub struct Design<'a> {
    pub(crate) incidence: Arc<Incidence<'a>>,
    /// `X`, per term.
    pub(crate) slopes: Vec<Slopes<'a>>,
    /// Each term's name, where the caller gave one.
    pub(crate) names: Arc<[Option<Arc<str>>]>,
}

/// `X_t`: one term's slope columns in internal row order, borrowed or owned per column.
#[derive(Clone, Debug)]
pub(crate) struct Slopes<'a> {
    pub(crate) columns: Vec<Cow<'a, [f64]>>,
}

impl<'a> Design<'a> {
    /// Lower effect terms into a design, laid out term-major (`offset[t] + c · L_t + level`).
    pub fn new(effects: impl IntoIterator<Item = Effect<'a>>) -> Result<Self, BuildError> {
        Self::build(effects.into_iter().collect(), &|| Ok(()))
    }

    /// Build an intercept-only design from an observation-major categories matrix.
    pub fn from_categories(categories: ArrayView2<'a, u32>) -> Result<Self, BuildError> {
        Self::of_categories(categories, &|| Ok(()))
    }

    /// As [`from_categories`](Self::from_categories), under [`build`](Self::build)'s `check`.
    pub(crate) fn of_categories(
        categories: ArrayView2<'a, u32>,
        check: Check,
    ) -> Result<Self, BuildError> {
        // Gather strided (C-order) columns once so every downstream read is contiguous.
        let effects = (0..categories.ncols())
            .map(|factor| {
                check()?;
                let column = categories.index_axis_move(Axis(1), factor);
                let levels = match column.to_slice() {
                    Some(values) => Cow::Borrowed(values),
                    None => Cow::Owned(column.to_vec()),
                };
                Ok(Effect {
                    levels,
                    intercept: true,
                    slopes: Vec::new(),
                    name: None,
                })
            })
            .collect::<Result<_, BuildError>>()?;
        Self::build(effects, check)
    }

    /// The design of `effects`; `check` is asked before each pass over a column.
    pub(crate) fn build(effects: Vec<Effect<'a>>, check: Check) -> Result<Self, BuildError> {
        let n_obs = effects.first().map_or(0, |e| e.levels.len());
        for (column, e) in effects.iter().enumerate() {
            if e.levels.len() != n_obs {
                return Err(BuildError::ObservationCountMismatch {
                    column,
                    expected: n_obs,
                    got: e.levels.len(),
                });
            }
        }
        if n_obs == 0 {
            return Err(BuildError::EmptyObservations);
        }

        let mut layout = Vec::with_capacity(effects.len());
        let mut levels = Vec::with_capacity(effects.len());
        let mut slopes = Vec::with_capacity(effects.len());
        let names = effects.iter().map(|e| e.name.clone()).collect();
        for e in effects {
            check()?;
            let f = FactorEncoding::encode_labels(e.levels);
            let term = TermLayout {
                encoding: f.encoding,
                intercept: e.intercept,
                n_slopes: e.slopes.len(),
            };
            layout.push(term);
            levels.push(f.levels);
            slopes.push(e.slopes);
        }
        let layout = CoefficientLayout {
            terms: layout.into(),
        };
        let n_dofs = layout.n_dofs();
        // Rejected here rather than left to panic in `to_u32`.
        if u32::try_from(n_dofs).is_err() {
            return Err(BuildError::DofSpaceExceedsU32 { n_dofs });
        }

        let incidence = Incidence::new(levels, layout, check)?;
        // Level columns before any slope: interleaving them measured +2–4% here.
        let slopes = slopes
            .into_iter()
            .map(|columns| {
                let ordered = columns.into_iter().map(|z| {
                    check()?;
                    Ok(incidence.order().permute_in(z))
                });
                let columns = ordered.collect::<Result<_, BuildError>>()?;
                Ok(Slopes { columns })
            })
            .collect::<Result<_, BuildError>>()?;
        Ok(Design {
            incidence: Arc::new(incidence),
            slopes,
            names,
        })
    }

    /// Convert every column to owned, dropping ties to caller buffers.
    pub fn into_owned(self) -> Design<'static> {
        Design {
            incidence: Arc::new(Arc::unwrap_or_clone(self.incidence).into_owned()),
            slopes: self
                .slopes
                .into_iter()
                .map(|term| Slopes {
                    columns: term
                        .columns
                        .into_iter()
                        .map(|slope| Cow::Owned(slope.into_owned()))
                        .collect(),
                })
                .collect(),
            names: self.names,
        }
    }

    /// Number of categorical factors in the design.
    #[inline]
    pub fn n_factors(&self) -> usize {
        self.incidence.layout().n_terms()
    }

    /// Number of observations (rows of D).
    #[inline]
    pub fn n_obs(&self) -> usize {
        self.incidence.n_obs()
    }

    /// Total degrees of freedom (columns of D).
    #[inline]
    pub fn n_dofs(&self) -> usize {
        self.incidence.layout().n_dofs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Design<'static> {
        pub(crate) fn from_levels_for_test(columns: Vec<Vec<u32>>) -> Self {
            let effects = columns
                .iter()
                .map(|c| Effect::new(c, true, []).expect("intercept effect"));
            Design::new(effects).expect("valid design").into_owned()
        }
    }

    #[test]
    fn build_compacts_large_integer_label() {
        let design = Design::from_levels_for_test(vec![vec![u32::MAX]]);
        let at = CoefficientAddress {
            channel: Channel { term: 0, column: 0 },
            level: u32::MAX,
        };

        assert_eq!(design.n_dofs(), 1);
        assert_eq!(design.incidence.layout().index(at), Some(0));
        assert_eq!(design.incidence.layout().address(0), Some(at));
    }
}
