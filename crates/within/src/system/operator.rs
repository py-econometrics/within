//! `A_r = (I − P_e) A_k`: the system matrix LSMR iterates on. Its two products run hundreds of
//! times a solve, so they read `A`'s rows [split](super::blocks) at fixed widths where fused.

#[cfg(test)]
mod tests;

use schwarz_precond::{MemStack, Operator, OperatorKernel, SolveError, StackReq};

use super::blocks::{
    with_any_shape, with_split, KeptSide, KeptTerms, ReducedKernel, RowScale, SplitRows,
};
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
struct Forward<'a, const K: usize> {
    x: &'a [[f64; K]],
    y: &'a mut [[f64; K]],
    stack: &'a mut MemStack,
}

impl<const K: usize> ReducedKernel for Forward<'_, K> {
    #[inline(always)]
    fn run<T: KeptTerms + Copy, R: TermRow, W: RowScale>(self, rows: &SplitRows<'_, T, R, W>) {
        rows.map_projected(self.y, self.stack, self.x);
    }
}

/// `x = A_rᵀ v = A_kᵀ (I − P_e) v`, level by level. It projects too: unprojected, rounding drifts
/// `x` out of `range(A_rᵀ)`. Unrescued: LSMR keeps `‖v‖` within `1e±64`, and the check costs 7%.
struct Adjoint<'a, const K: usize> {
    /// The columns `e` absorbs: `x_j = 0` there, so LSMR stays off rounding.
    absorbed: &'a [usize],
    v: &'a [[f64; K]],
    x: &'a mut [[f64; K]],
    stack: &'a mut MemStack,
}

impl<const K: usize> ReducedKernel for Adjoint<'_, K> {
    #[inline(always)]
    fn run<T: KeptTerms + Copy, R: TermRow, W: RowScale>(self, rows: &SplitRows<'_, T, R, W>) {
        rows.sum_projected(self.x, self.stack, self.v);
        for &j in self.absorbed {
            self.x[j] = [0.0; K];
        }
    }
}

impl SystemMatrix<'_> {
    /// Runs `product`, of `K` columns, over the rows. One column reads them at the fused shapes;
    /// more read them at any shape, so that a width costs one copy of the product, not one per
    /// fused shape.
    fn run<const K: usize>(&self, product: impl ReducedKernel) {
        if const { K == 1 } {
            with_split(&self.design.split, &self.kept, product);
        } else {
            with_any_shape(&self.design.split, &self.kept, product);
        }
    }
}

/// `A_rᵀA_r = S`.
impl OperatorKernel for SystemMatrix<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.design.n_obs(), self.design.unknowns().len())
    }

    /// Each task's fit and the adjoint's leaf accumulators.
    fn scratch_columns<const K: usize>(&self) -> StackReq {
        self.design.split.dynamic().scratch::<K>(self.ncols())
    }

    fn apply_columns<const K: usize>(
        &self,
        x: &[[f64; K]],
        y: &mut [[f64; K]],
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.run::<K>(Forward { x, y, stack });
        Ok(())
    }

    fn apply_adjoint_columns<const K: usize>(
        &self,
        v: &[[f64; K]],
        x: &mut [[f64; K]],
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let absorbed = &self.design.absorbed;
        self.run::<K>(Adjoint {
            absorbed,
            v,
            x,
            stack,
        });
        Ok(())
    }

    /// The largest column norm less its summed slack, kept since `diag(S)` was built: never above
    /// `‖A_r‖₂` while the rounding stays inside the slack (pinned near `e`'s span by the operator
    /// tests), and within 1.07× of it on the bench designs.
    fn known_norm_floor(&self) -> Option<f64> {
        Some(self.design.floor)
    }
}
