//! `S`'s level blocks: per level of a kept term with more than one channel, `S`'s block over the
//! level's live channels, which Schwarz's level subdomain inverts.

use super::blocks::LevelTerm;
use super::ReducedDesign;

/// `S`'s blocks over the channels of each level of the kept terms with more than one channel:
/// the diagonal is `diag(S)`, the entries between two channels are gathered once from the rows. A
/// channel is live where `diag(S)` is positive; a level without one has no block.
pub(crate) struct LevelBlocks<'d> {
    terms: Vec<LevelTerm>,
    /// `S[j, j']` per level and channel pair `c < c'`, at [`LevelTerm::pair`].
    cross: Vec<f64>,
    diagonal: &'d [f64],
}

impl<'d> LevelBlocks<'d> {
    /// The level blocks of `design`'s `S`.
    pub(crate) fn of(design: &'d ReducedDesign<'_>) -> Self {
        let (terms, n_pairs) = design.split.level_terms();
        let mut cross = vec![0.0; n_pairs];
        if !terms.is_empty() {
            design.split.dynamic().level_cross(&terms, &mut cross);
        }
        Self {
            terms,
            cross,
            diagonal: &design.diagonal,
        }
    }

    /// `f(unknowns, s_gg)` per block: its live channels' unknowns, and the block row-major.
    pub(crate) fn for_each(&self, mut f: impl FnMut(&[usize], &[f64])) {
        let (cross, diag) = (&self.cross, self.diagonal);
        let (mut live, mut unknowns, mut block) = (Vec::new(), Vec::new(), Vec::new());
        for t in &self.terms {
            for level in 0..t.n_levels {
                live.clear();
                live.extend((0..t.width).filter(|&c| diag[t.unknown(level, c)] > 0.0));
                if live.is_empty() {
                    continue;
                }
                block.clear();
                for &c in &live {
                    for &c2 in &live {
                        block.push(match c.cmp(&c2) {
                            std::cmp::Ordering::Equal => diag[t.unknown(level, c)],
                            std::cmp::Ordering::Less => cross[t.pair(level, c, c2)],
                            std::cmp::Ordering::Greater => cross[t.pair(level, c2, c)],
                        });
                    }
                }
                unknowns.clear();
                unknowns.extend(live.iter().map(|&c| t.unknown(level, c)));
                f(&unknowns, &block);
            }
        }
    }
}
