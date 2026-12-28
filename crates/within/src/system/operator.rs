//! `A_r = (I − P_e) A_k`: the system matrix LSMR iterates on. Its two products run hundreds of
//! times a solve, so they read `A`'s rows [split](super::blocks) at fixed widths where fused.

#[cfg(test)]
mod tests;

use schwarz_precond::{MemStack, Operator, Pack, PackMut, StackReq};

use super::blocks::{with_split, KeptSide, KeptTerms, ReducedKernel, RowScale, SplitRows};
use super::term::TermRow;
use super::{Check, ReducedDesign};
use crate::design::RowMap;

/// `A_r = (I − P_e) A_k`: the system matrix LSMR iterates on. A product asks `check` inside its pass
/// over the rows, so on many rows or columns it need not end before a stop does.
pub(crate) struct SystemMatrix<'p> {
    design: &'p ReducedDesign<'p>,
    /// `A_k` at the shapes it runs at.
    kept: KeptSide<'p>,
    check: Check<'p>,
}

impl<'p> SystemMatrix<'p> {
    pub(crate) fn new(design: &'p ReducedDesign<'p>, check: Check<'p>) -> Self {
        let kept = KeptSide::new(&design.split);
        Self {
            design,
            kept,
            check,
        }
    }
}

/// `y ← f(y) + A_r x`: per level, its segment of `A_k x` with `P_l` removed.
/// `f(y) + A_k x` is summed first, for speed, so it has to stay finite: LSMR keeps it far from overflow.
struct Forward<'a> {
    x: Pack<'a>,
    y: PackMut<'a>,
    f: RowMap<'a>,
    stack: &'a mut MemStack,
    stop: &'a (dyn Fn() -> bool + Sync),
}

impl ReducedKernel for Forward<'_> {
    #[inline(always)]
    fn run<const SEVERAL: bool, T: KeptTerms + Copy, R: TermRow, W: RowScale>(
        self,
        rows: &SplitRows<'_, T, R, W>,
    ) {
        rows.map_projected::<SEVERAL>(self.y, self.f, self.stack, self.x, self.stop);
    }
}

/// `x = A_rᵀ v = A_kᵀ (I − P_e) v`, level by level. It projects too: unprojected, rounding drifts
/// `x` out of `range(A_rᵀ)`. Unrescued: LSMR keeps `‖v‖` within `1e±64`, and the check costs 7%.
struct Adjoint<'a> {
    /// The columns `e` absorbs: `x_j = 0` there, so LSMR stays off rounding.
    absorbed: &'a [usize],
    v: Pack<'a>,
    x: PackMut<'a>,
    stack: &'a mut MemStack,
    stop: &'a (dyn Fn() -> bool + Sync),
}

impl ReducedKernel for Adjoint<'_> {
    #[inline(always)]
    fn run<const SEVERAL: bool, T: KeptTerms + Copy, R: TermRow, W: RowScale>(
        mut self,
        rows: &SplitRows<'_, T, R, W>,
    ) {
        rows.sum_projected::<SEVERAL>(self.x.rb_mut(), self.stack, self.v, self.stop);
        let (columns, x) = (self.x.width(), self.x.into_flat());
        for &j in self.absorbed {
            x[j * columns..(j + 1) * columns].fill(0.0);
        }
    }
}

/// `A_rᵀA_r = S`.
impl Operator for SystemMatrix<'_> {
    fn nrows(&self) -> usize {
        self.design.n_obs()
    }

    fn ncols(&self) -> usize {
        self.design.unknowns().len()
    }

    /// Each task's fit, and the adjoint's leaf accumulators, for every column at once.
    fn scratch(&self, width: usize) -> StackReq {
        self.design.split.dynamic().scratch(self.ncols(), width)
    }

    /// In place.
    fn update_scratch(&self, width: usize) -> StackReq {
        self.scratch(width)
    }

    /// The largest column norm less its summed slack, kept since `diag(S)` was built: never above
    /// `‖A_r‖₂` while the rounding stays inside the slack (pinned near `e`'s span by the operator
    /// tests), and within 1.07× of it on the bench designs.
    fn norm_floor(&self) -> Result<f64, schwarz_precond::SolveError> {
        Ok(self.design.floor)
    }

    fn apply_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        // The additive identity: `−0.0 + v` has `v`'s bits.
        self.update_with(x, y, &|y| y.into_flat().fill(-0.0), stack)
    }

    fn update_with(
        &self,
        x: Pack,
        y: PackMut,
        f: RowMap,
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        assert_eq!((x.rows(), y.rows()), (self.ncols(), self.nrows()));
        assert_eq!(x.width(), y.width(), "one width on both sides");
        let forward = Forward {
            x,
            y,
            f,
            stack,
            stop: &|| (self.check)().is_err(),
        };
        with_split(&self.design.split, &self.kept, x.width(), forward);
        Ok((self.check)()?)
    }

    fn apply_adjoint_with(
        &self,
        v: Pack,
        x: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        assert_eq!((v.rows(), x.rows()), (self.nrows(), self.ncols()));
        assert_eq!(v.width(), x.width(), "one width on both sides");
        let adjoint = Adjoint {
            absorbed: &self.design.absorbed,
            v,
            x,
            stack,
            stop: &|| (self.check)().is_err(),
        };
        with_split(&self.design.split, &self.kept, v.width(), adjoint);
        Ok((self.check)()?)
    }
}
