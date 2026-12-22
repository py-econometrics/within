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
//! use schwarz_precond::{
//!     mlsmr, IdentityOp, MemStack, MlsmrOptions, Operator, Pack, PackMut, SolveError, StackReq,
//! };
//!
//! struct Diag(Vec<f64>);
//! impl Operator for Diag {
//!     fn nrows(&self) -> usize {
//!         self.0.len()
//!     }
//!     fn ncols(&self) -> usize {
//!         self.0.len()
//!     }
//!     fn scratch(&self, width: usize) -> StackReq {
//!         Pack::by_column_scratch(width, self.ncols(), self.nrows(), StackReq::EMPTY)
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
mod operator;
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
pub use operator::Operator;
pub use schwarz::SchwarzPreconditioner;
