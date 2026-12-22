//! Schwarz domain decomposition preconditioner library.
//!
//! Provides a one-level additive Schwarz preconditioner generic over local
//! solvers, plus a Modified LSMR iterative solver for rectangular
//! least-squares problems. The preconditioner approximates `(AᵀA)^{-1}` by
//! solving overlapping subproblems and stitching them together with a
//! partition-of-unity weighting; each local solve runs in parallel.
//!
//! See `examples/` for runnable usage. Reference: Toselli & Widlund (2005).
//! *Domain Decomposition Methods — Algorithms and Theory*. Springer.
//!
//! [`mlsmr`] solves `min ‖b − A x‖₂` for any [`Operator`]; [`IdentityOp`] runs it
//! unpreconditioned:
//!
//! ```
//! use schwarz_precond::{mlsmr, IdentityOp, Pack, PackMut, MemStack, MlsmrOptions, Operator, SolveError};
//!
//! struct Diag(Vec<f64>);
//! impl Operator for Diag {
//!     fn nrows(&self) -> usize {
//!         self.0.len()
//!     }
//!     fn ncols(&self) -> usize {
//!         self.0.len()
//!     }
//!     fn apply_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
//!         x.by_column(y, stack, |x, y, _| {
//!             for i in 0..self.0.len() {
//!                 y[i] = self.0[i] * x[i];
//!             }
//!             Ok(())
//!         })
//!     }
//!     fn apply_adjoint_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
//!         self.apply_with(x, y, stack)
//!     }
//! }
//!
//! let a = Diag(vec![2.0, 3.0]);
//! let none = IdentityOp { n: 2 };
//! let r = mlsmr(&a, &[4.0, 9.0], &none, 1e-10, 50, None, MlsmrOptions::default()).unwrap();
//! assert!(r.converged());
//! assert!((r.x[0] - 2.0).abs() < 1e-6);
//! assert!((r.x[1] - 3.0).abs() < 1e-6);
//! ```

#![deny(missing_docs)]
#![warn(clippy::all)]

/// A linear operator with its adjoint, applied to a [`Pack`] of one or more columns; both applies
/// are fallible for one uniform `?` path.
///
/// An apply takes `x` of [`ncols`](Self::ncols) rows (`nrows` for the adjoint) and `y` of the
/// other side's, both of one width, and writes every entry of `y`. Each column gets the bits it
/// would get alone. An operator with a kernel for one column runs it on each through
/// [`Pack::by_column`]; one with a kernel for `K` at once reads the rows as `[[f64; K]]` through
/// [`with_width`]. An apply's working memory comes from the `stack` its caller lends; the thread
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
    fn apply_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), error::SolveError>;
    /// Computes `Y = Aᵀ X`; symmetric operators should delegate to `apply_with`.
    fn apply_adjoint_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), error::SolveError>;
    /// [`apply_with`](Self::apply_with) on one column, on a stack allocated for this call.
    fn apply(&self, x: &[f64], y: &mut [f64]) -> Result<(), error::SolveError> {
        let mut buffer = MemBuffer::new(self.scratch(1));
        self.apply_with(x.into(), y.into(), MemStack::new(&mut buffer))
    }
    /// [`apply_adjoint_with`](Self::apply_adjoint_with) on one column, on a stack allocated for
    /// this call.
    fn apply_adjoint(&self, x: &[f64], y: &mut [f64]) -> Result<(), error::SolveError> {
        let mut buffer = MemBuffer::new(self.scratch(1));
        self.apply_adjoint_with(x.into(), y.into(), MemStack::new(&mut buffer))
    }
    /// A floor `ν ≤ ‖A‖₂`, which [`mlsmr`] certifies a stop against.
    ///
    /// The default runs a few steps of power iteration on `AᵀA` from a fixed start, costing that
    /// many applies of each side. Override it when something cheaper or tighter is known, such as
    /// the largest column norm. A loose floor only makes certification stricter; one above `‖A‖₂`
    /// would certify unsolved stops.
    fn norm_floor(&self) -> Result<f64, error::SolveError> {
        lsmr::power_floor(self)
    }
}

/// Test aid: panics unless `op`'s applies of `k` columns, both sides, give each column the bits
/// of its own apply. Behind the `testing` feature.
#[cfg(feature = "testing")]
pub fn assert_columns_alone(op: &dyn Operator, k: usize) {
    let (n, m) = (op.ncols(), op.nrows());
    use inflight::pack::assert_columns_alone as alone;
    alone(k, n, m, |w| op.scratch(w), |x, y, s| op.apply_with(x, y, s));
    alone(
        k,
        m,
        n,
        |w| op.scratch(w),
        |x, y, s| op.apply_adjoint_with(x, y, s),
    );
}

// Compiles the README usage example as a doctest so it cannot drift from the public API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

/// Domain decomposition primitives: subdomain cores and partition weights.
pub mod domain;
/// Typed errors for build and runtime failures.
pub mod error;
mod local_solve;
mod lsmr;
mod prolongation;
mod schwarz;

pub use domain::{PartitionWeights, SubdomainCore};
pub use dyn_stack::{MemBuffer, MemStack, StackReq};
pub use error::{BuildError, LocalSolveError, SolveError};
/// inflight's [`Pack`](inflight::pack::Pack) of `f64`: the columns an [`Operator`] applies to.
pub type Pack<'a> = inflight::pack::Pack<'a, f64>;
/// inflight's [`PackMut`](inflight::pack::PackMut) of `f64`: the columns an apply writes.
pub type PackMut<'a> = inflight::pack::PackMut<'a, f64>;
/// The widest [`Pack`] an [`Operator`] or [`LocalSolver`] is handed: [`block_mlsmr`] splits more
/// columns, and applies dispatch through [`with_width`]'s default widths.
pub const MAX_PACK_WIDTH: usize = inflight::pack::DEFAULT_MAX_WIDTH;
pub use inflight::parallel::Threads;
pub use inflight::with_width;
pub use local_solve::{LocalSolver, SubdomainEntry};
pub use lsmr::block::{block_mlsmr, BlockOptions, BLOCK_WIDTH};
pub use lsmr::{
    mlsmr, EscalationHandler, EscalationPolicy, IdentityOp, LsmrResult, LsmrStopReason,
    MlsmrOptions, Progress, Staleness, StalenessError,
};
pub use schwarz::SchwarzPreconditioner;
