//! `A_r = (I − P_e) A_k`: the system matrix LSMR iterates on. Its two products run hundreds of
//! times a solve, so they read `A`'s rows [split](super::blocks) at fixed widths where fused.

#[cfg(test)]
mod tests;

use schwarz_precond::{MemStack, Operator, StackReq};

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
    /// `y = A_r x`, its rows at the fused shapes.
    fn forward(&self, x: &[f64], y: &mut [f64], stack: &mut MemStack) {
        debug_assert_eq!((x.len(), y.len()), (self.ncols(), self.nrows()));
        let (x, y): (&[[f64; 1]], &mut [[f64; 1]]) = (x.as_chunks().0, y.as_chunks_mut().0);
        with_split(&self.design.split, &self.kept, Forward { x, y, stack });
    }

    /// `x = A_rᵀ v`, its rows at the fused shapes.
    fn adjoint(&self, v: &[f64], x: &mut [f64], stack: &mut MemStack) {
        debug_assert_eq!((v.len(), x.len()), (self.nrows(), self.ncols()));
        let (v, x): (&[[f64; 1]], &mut [[f64; 1]]) = (v.as_chunks().0, x.as_chunks_mut().0);
        let absorbed = &self.design.absorbed;
        with_split(
            &self.design.split,
            &self.kept,
            Adjoint {
                absorbed,
                v,
                x,
                stack,
            },
        );
    }

    /// `y = A_r x` on `K` row-major columns, each as alone. The rows are read at any shape, so a
    /// width costs one copy of the product, not one per fused shape.
    fn forward_block<const K: usize>(
        &self,
        x: &[[f64; K]],
        y: &mut [[f64; K]],
        stack: &mut MemStack,
    ) {
        debug_assert_eq!((x.len(), y.len()), (self.ncols(), self.nrows()));
        with_any_shape(&self.design.split, &self.kept, Forward { x, y, stack });
    }

    /// `x = A_rᵀ v` on `K` row-major columns, each as alone, read as
    /// [`forward_block`](Self::forward_block) reads them.
    fn adjoint_block<const K: usize>(
        &self,
        v: &[[f64; K]],
        x: &mut [[f64; K]],
        stack: &mut MemStack,
    ) {
        debug_assert_eq!((v.len(), x.len()), (self.nrows(), self.ncols()));
        let absorbed = &self.design.absorbed;
        with_any_shape(
            &self.design.split,
            &self.kept,
            Adjoint {
                absorbed,
                v,
                x,
                stack,
            },
        );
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
    fn scratch(&self) -> StackReq {
        self.design.split.dynamic().scratch(self.ncols())
    }

    /// The largest column norm less its summed slack, kept since `diag(S)` was built: never above
    /// `‖A_r‖₂` while the rounding stays inside the slack (pinned near `e`'s span by the operator
    /// tests), and within 1.07× of it on the bench designs.
    fn norm_floor(&self) -> Result<f64, schwarz_precond::SolveError> {
        Ok(self.design.floor)
    }

    fn apply_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        self.forward(x, y, stack);
        Ok(())
    }

    fn apply_adjoint_with(
        &self,
        v: &[f64],
        x: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        self.adjoint(v, x, stack);
        Ok(())
    }

    fn block_scratch(&self, k: usize) -> StackReq {
        let rows = self.design.split.dynamic();
        schwarz_precond::with_width!(k, K => rows.block_scratch::<K>(self.ncols()),
            else => panic!("block width {k} unsupported"))
    }

    fn apply_block_with(
        &self,
        k: usize,
        x: &[f64],
        y: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        schwarz_precond::with_width!(k, K => self.forward_block::<K>(x.as_chunks().0, y.as_chunks_mut().0, stack),
            else => panic!("block width {k} unsupported"));
        Ok(())
    }

    fn apply_adjoint_block_with(
        &self,
        k: usize,
        v: &[f64],
        x: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        schwarz_precond::with_width!(k, K => self.adjoint_block::<K>(v.as_chunks().0, x.as_chunks_mut().0, stack),
            else => panic!("block width {k} unsupported"));
        Ok(())
    }
}
