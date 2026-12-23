//! `A_r = (I − P_e) A_k`: the system matrix LSMR iterates on. Its two products run hundreds of
//! times a solve, so they read `A`'s rows [split](super::blocks) at fixed widths where fused.

#[cfg(test)]
mod tests;

use schwarz_precond::{MemStack, Operator, Pack, PackMut, StackReq};

use super::blocks::{with_split, KeptSide, KeptTerms, ReducedKernel, RowScale, SplitRows};
use super::term::TermRow;
use super::ReducedDesign;

/// `A_r = (I − P_e) A_k`: the system matrix LSMR iterates on.
pub(crate) struct SystemMatrix<'p> {
    design: &'p ReducedDesign<'p>,
    /// `A_k` at the shape it runs at.
    kept: KeptSide<'p>,
}

impl<'p> SystemMatrix<'p> {
    pub(crate) fn new(design: &'p ReducedDesign<'p>) -> Self {
        let kept = KeptSide::new(&design.split);
        Self { design, kept }
    }
}

/// `y = A_r x`: per level, its segment of `A_k x` with `P_l` removed.
struct Forward<'a> {
    x: &'a [f64],
    y: &'a mut [f64],
    stack: &'a mut MemStack,
}

impl ReducedKernel for Forward<'_> {
    #[inline(always)]
    fn run<T: KeptTerms + Copy, R: TermRow, W: RowScale>(self, rows: &SplitRows<'_, T, R, W>) {
        rows.map_projected(self.y, self.stack, self.x);
    }
}

/// `x = A_rᵀ v = A_kᵀ (I − P_e) v`, level by level. It projects too: unprojected, rounding drifts
/// `x` out of `range(A_rᵀ)`. Unrescued: LSMR keeps `‖v‖` within `1e±64`, and the check costs 7%.
struct Adjoint<'a> {
    /// The columns `e` absorbs: `x_j = 0` there, so LSMR stays off rounding.
    absorbed: &'a [usize],
    v: &'a [f64],
    x: &'a mut [f64],
    stack: &'a mut MemStack,
}

impl ReducedKernel for Adjoint<'_> {
    #[inline(always)]
    fn run<T: KeptTerms + Copy, R: TermRow, W: RowScale>(self, rows: &SplitRows<'_, T, R, W>) {
        rows.sum_projected(self.x, self.stack, self.v);
        for &j in self.absorbed {
            self.x[j] = 0.0;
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

    /// Each task's fit, and the adjoint's leaf accumulators.
    fn scratch(&self, width: usize) -> StackReq {
        let one = self.design.split.dynamic().scratch(self.ncols());
        Pack::by_column_scratch(width, self.ncols(), self.nrows(), one)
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
        debug_assert_eq!((x.rows(), y.rows()), (self.ncols(), self.nrows()));
        x.by_column(y, stack, |x, y, stack| {
            with_split(&self.design.split, &self.kept, Forward { x, y, stack });
            Ok(())
        })
    }

    fn apply_adjoint_with(
        &self,
        v: Pack,
        x: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        debug_assert_eq!((v.rows(), x.rows()), (self.nrows(), self.ncols()));
        let absorbed = &self.design.absorbed;
        v.by_column(x, stack, |v, x, stack| {
            let adjoint = Adjoint {
                absorbed,
                v,
                x,
                stack,
            };
            with_split(&self.design.split, &self.kept, adjoint);
            Ok(())
        })
    }
}
