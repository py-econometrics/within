//! [`Operator`]: what a solve applies.

use dyn_stack::{MemBuffer, MemStack, StackReq};

use crate::error::SolveError;
use crate::lsmr::power_floor;
use crate::{Pack, PackMut};

/// A linear operator with its adjoint, applied to a [`Pack`] of one or more columns; both applies
/// are fallible for one uniform `?` path.
///
/// An apply takes `x` of [`ncols`](Self::ncols) rows (`nrows` for the adjoint) and `y` of the
/// other side's, both of one width, and writes every entry of `y`. Each column gets the bits it
/// would get alone. An operator with a kernel for one column runs it on each through
/// [`Pack::by_column`]; one with a kernel for `K` at once reads the rows as `[[f64; K]]` through
/// [`with_width`](crate::with_width). An apply's working memory comes from the `stack` its caller lends; the thread
/// limit is the rayon pool it runs in.
pub trait Operator: Send + Sync {
    /// Number of rows in the operator.
    fn nrows(&self) -> usize;
    /// Number of columns in the operator.
    fn ncols(&self) -> usize;
    /// What one apply of `width` columns, either side, takes from its stack. The default is what
    /// [`Pack::by_column`] stages, for a kernel that takes nothing; an operator that applies
    /// another on its stack must include the other's, or the inner apply panics on a stack too
    /// small.
    fn scratch(&self, width: usize) -> StackReq {
        Pack::by_column_scratch(width, self.ncols(), self.nrows(), StackReq::EMPTY)
    }
    /// Computes `Y = A X`; `stack` holds at least [`scratch`](Self::scratch) of `x`'s width,
    /// aligned as it states, which [`MemBuffer::new`] gives.
    fn apply_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError>;
    /// Computes `Y = Aᵀ X`; symmetric operators should delegate to `apply_with`.
    fn apply_adjoint_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), SolveError>;
    /// [`apply_with`](Self::apply_with) on one column, on a stack allocated for this call.
    fn apply(&self, x: &[f64], y: &mut [f64]) -> Result<(), SolveError> {
        let mut buffer = MemBuffer::new(self.scratch(1));
        self.apply_with(x.into(), y.into(), MemStack::new(&mut buffer))
    }
    /// [`apply_adjoint_with`](Self::apply_adjoint_with) on one column, on a stack allocated for
    /// this call.
    fn apply_adjoint(&self, x: &[f64], y: &mut [f64]) -> Result<(), SolveError> {
        let mut buffer = MemBuffer::new(self.scratch(1));
        self.apply_adjoint_with(x.into(), y.into(), MemStack::new(&mut buffer))
    }
    /// A floor `ν ≤ ‖A‖₂`, which [`mlsmr`](crate::mlsmr) certifies a stop against.
    ///
    /// The default runs a few steps of power iteration on `AᵀA` from a fixed start, costing that
    /// many applies of each side. Override it when something cheaper or tighter is known, such as
    /// the largest column norm. A loose floor only makes certification stricter; one above `‖A‖₂`
    /// would certify unsolved stops.
    fn norm_floor(&self) -> Result<f64, SolveError> {
        power_floor(self)
    }
}
