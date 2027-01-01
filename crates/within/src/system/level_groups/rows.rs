//! The kept terms' levels, numbered through all terms, and `A`'s rows on each.

use std::ops::Range;

use inflight::{Interrupt, Interruption};

use super::check;
use crate::design::{LevelSegments, RowIndex};
use crate::linalg::dot;
use crate::system::blocks::{DynamicKept, SplitRows};
use crate::system::term::{TermBlock, TermRow};
use crate::system::ReducedDesign;

/// An entry per channel of a term, 0 past its width: an array where one of a few lengths fits, which is
/// faster.
pub(super) trait Entries: Clone + Send + Sync + AsRef<[f64]> + AsMut<[f64]> {
    fn zero(width: usize) -> Self;
}

impl<const C: usize> Entries for [f64; C] {
    #[inline(always)]
    fn zero(_: usize) -> Self {
        [0.0; C]
    }
}

impl Entries for Vec<f64> {
    fn zero(width: usize) -> Self {
        vec![0.0; width]
    }
}

/// `y += a · x`.
#[inline(always)]
pub(super) fn axpy<V: Entries>(y: &mut V, a: f64, x: &V) {
    (y.as_mut().iter_mut().zip(x.as_ref())).for_each(|(y, x)| *y += a * x);
}

/// `x · y`.
#[inline(always)]
pub(super) fn dot_of<V: Entries>(x: &V, y: &V) -> f64 {
    dot(x.as_ref(), y.as_ref())
}

/// A kept term: its levels are numbered from `first` through all terms, its unknowns from `start`.
pub(super) struct Term<'d> {
    pub(super) block: TermBlock<'d>,
    first: usize,
    start: usize,
}

impl Term<'_> {
    /// The level on row `i`, among all terms'.
    #[inline(always)]
    pub(super) fn level(&self, i: usize) -> usize {
        self.first + self.block.levels()[i] as usize
    }

    /// The unknown of channel `c` of level `l` of the term's own.
    #[inline(always)]
    pub(super) fn unknown(&self, l: usize, c: usize) -> usize {
        self.start + c * self.block.layout().n_levels() + l
    }
}

/// The kept terms' levels, numbered through all terms.
pub(super) struct Levels<'d> {
    pub(super) design: &'d ReducedDesign<'d>,
    pub(super) terms: Vec<Term<'d>>,
}

impl<'d> Levels<'d> {
    pub(super) fn new(design: &'d ReducedDesign<'d>) -> Self {
        let mut first = 0;
        let term = |(t, unknowns): (usize, Range<usize>)| {
            let block = design.split.term(t);
            first += block.layout().n_levels();
            Term {
                block,
                first: first - block.layout().n_levels(),
                start: unknowns.start,
            }
        };
        let terms = design.split.unknowns().blocks().map(term).collect();
        Self { design, terms }
    }

    /// How many levels the kept terms have together.
    pub(super) fn len(&self) -> usize {
        let last = self.terms.last();
        last.map_or(0, |t| t.first + t.block.layout().n_levels())
    }

    /// The most channels a term has, `e` included.
    pub(super) fn width(&self) -> usize {
        let widths = self.design.layout().terms().iter().map(|t| t.n_columns());
        widths.max().unwrap_or(0)
    }

    /// The term level `g` is of.
    pub(super) fn term(&self, g: usize) -> &Term<'d> {
        &self.terms[self.terms.partition_point(|t| t.first <= g) - 1]
    }

    /// Level `g`'s live channels, each with its unknown.
    pub(super) fn live(&self, g: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let t = self.term(g);
        let channels = (0..t.block.width()).map(move |c| (c, t.unknown(g - t.first, c)));
        channels.filter(|&(_, j)| self.design.diagonal[j] > 0.0)
    }
}

/// `A`'s rows on each level: those of `e` are in order, the others' are grouped.
pub(super) struct Rows<'d> {
    pub(super) levels: &'d Levels<'d>,
    split: SplitRows<'d, DynamicKept<'d>, TermBlock<'d>>,
    /// `e`'s levels: the rows of each, and the level on each row.
    pub(super) segments: &'d LevelSegments,
    eliminated: &'d [u32],
    /// Per term where the rows of each of its levels start, and the rows, ascending in each.
    grouped: Vec<(Vec<usize>, RowIndex)>,
    /// The length of an [`Entries`].
    pub(super) width: usize,
}

impl<'d> Rows<'d> {
    pub(super) fn new(
        levels: &'d Levels<'d>,
        interrupt: &dyn Interrupt,
    ) -> Result<Self, Interruption> {
        let group = |term: &Term<'_>| {
            check(interrupt)?;
            let n = term.block.layout().n_levels();
            let (starts, rows, _) = RowIndex::argsort(term.block.levels(), n, &[]);
            Ok((starts, rows))
        };
        let design = &levels.design.split;
        Ok(Self {
            levels,
            split: design.dynamic(),
            segments: design.incidence.segments(),
            eliminated: design.term(design.eliminated()).levels(),
            grouped: levels.terms.iter().map(group).collect::<Result<_, _>>()?,
            width: levels.width(),
        })
    }

    /// `f` on each row of the kept level `g`.
    #[inline(always)]
    pub(super) fn of_level(&self, g: usize, f: impl FnMut(usize)) {
        let t = self.levels.terms.partition_point(|t| t.first <= g) - 1;
        let ((starts, rows), l) = (&self.grouped[t], g - self.levels.terms[t].first);
        rows.for_each(starts[l]..starts[l + 1], f);
    }

    /// `e`'s level on row `i`.
    #[inline(always)]
    pub(super) fn eliminated(&self, i: usize) -> usize {
        self.eliminated[i] as usize
    }

    /// `A`'s entries of the kept `term` on row `i`, 0 past its width.
    #[inline(always)]
    pub(super) fn entries<V: Entries>(&self, term: &Term<'_>, i: usize) -> V {
        let (mut out, scale) = (V::zero(self.width), self.split.scale(i));
        let entries = out.as_mut();
        TermRow::row(&term.block, i, |c, d| entries[c] = scale * d);
        out
    }

    /// `A_e`'s entries on row `i`.
    #[inline(always)]
    pub(super) fn eliminated_entries<V: Entries>(&self, i: usize) -> V {
        let mut out = V::zero(self.width);
        let entries = out.as_mut();
        self.split.row(i, |c, a| entries[c] = a);
        out
    }

    /// `x ← G_l⁻¹ x`, which is diagonal.
    #[inline(always)]
    pub(super) fn solve<V: Entries>(&self, l: usize, x: &mut V) {
        let inverse = self.split.inverse(l);
        (x.as_mut().iter_mut().zip(inverse)).for_each(|(x, inverse)| *x *= inverse);
    }
}
