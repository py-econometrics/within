//! Schwarz domain decomposition preconditioner library.
//!
//! Provides a one-level additive Schwarz preconditioner generic over local
//! solvers, plus a Modified LSMR iterative solver for rectangular
//! least-squares problems. The preconditioner approximates `(AᵀA)^{-1}` by
//! solving overlapping subproblems and adding up their solutions, each with a weight
//! that evens out the overlap; each local solve runs in parallel.
//!
//! See `examples/` for runnable usage. Reference: Toselli & Widlund (2005).
//! *Domain Decomposition Methods — Algorithms and Theory*. Springer.
//!
//! [`mlsmr`] solves `min ‖b − A x‖₂` for any [`Operator`] and any number of `b`; [`IdentityOp`]
//! runs it unpreconditioned:
//!
//! ```
//! use schwarz_precond::{
//!     mlsmr, Control, IdentityOp, MemStack, MlsmrOptions, Operator, Pack, PackMut, RightHandSide,
//!     SolveError,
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
//! let rhs = vec![RightHandSide::new(&[4.0, 9.0])];
//! let options = MlsmrOptions::new(1e-10, 50);
//! let r = &mlsmr(&a, rhs, &none, options, Control::default()).unwrap()[0];
//! assert!(r.converged());
//! assert!((r.x[0] - 2.0).abs() < 1e-6);
//! assert!((r.x[1] - 3.0).abs() < 1e-6);
//! ```

#![deny(missing_docs)]
#![warn(clippy::all)]

/// A linear operator with its adjoint; both applies are fallible for one uniform `?` path.
///
/// An apply takes any number of columns, interleaved in a [`Pack`], and gives each the bits it gets
/// alone; [`Pack::by_column`] runs code for one column on each. `x` has [`ncols`](Self::ncols) rows
/// ([`nrows`](Self::nrows) for the adjoint) and `y` the other side's, both of one width: two
/// widths panic. An apply that succeeds has written every entry of `y`, which comes in holding
/// anything. Its working memory comes from the `stack` its caller lends; the thread limit is the
/// rayon pool it runs in.
pub trait Operator: Send + Sync {
    /// Number of rows in the operator.
    fn nrows(&self) -> usize;
    /// Number of columns in the operator.
    fn ncols(&self) -> usize;
    /// What one apply of `width` columns, of either side, takes from its stack; unless stated, only
    /// what [`Pack::by_column`] does. An operator that applies another on its stack must include
    /// the other's: the default leaves it out, and the inner apply then panics on a stack too small.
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
    /// Computes `Y ← f(Y) + A X` for an `f` that maps each row by itself: it is called on disjoint
    /// runs of rows that together are `Y`, in any order and at once, each before `A X` is added
    /// there. After an error `Y` holds anything. `stack` holds at least
    /// [`update_scratch`](Self::update_scratch) of `x`'s width.
    ///
    /// The default takes `A X` from the stack: an operator that works in place saves [`mlsmr`]
    /// a vector of `nrows` a column.
    fn update_with(
        &self,
        x: Pack,
        y: PackMut,
        f: &(dyn Fn(PackMut) + Sync),
        stack: &mut MemStack,
    ) -> Result<(), error::SolveError> {
        let (n, width) = (y.rows(), y.width());
        let (mut ax, stack) = stack.make_with(n * width, |_| 0.0);
        self.apply_with(x, PackMut::new(&mut ax, width), stack)?;
        lsmr::map_add(y, f, &mut ax);
        Ok(())
    }
    /// What one [`update_with`](Self::update_with) of `width` columns takes from its stack; to be
    /// stated with it.
    fn update_scratch(&self, width: usize) -> StackReq {
        StackReq::new::<f64>(self.nrows() * width).and(self.scratch(width))
    }
    /// [`apply_with`](Self::apply_with) on one column, with a stack allocated for this call.
    fn apply(&self, x: &[f64], y: &mut [f64]) -> Result<(), error::SolveError> {
        let mut buffer = MemBuffer::new(self.scratch(1));
        self.apply_with(x.into(), y.into(), MemStack::new(&mut buffer))
    }
    /// [`apply_adjoint_with`](Self::apply_adjoint_with) on one column, with a stack allocated for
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

// Compiles the README usage example as a doctest so it cannot drift from the public API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

/// Typed errors for build and runtime failures.
pub mod error;
mod local_solve;
mod lsmr;
mod overlap;
mod schwarz;

pub use dyn_stack::{MemBuffer, MemStack, StackReq};
pub use error::{BuildError, LocalSolveError, SolveError};
/// Interleaved columns an [`Operator`] applies to.
pub type Pack<'a> = inflight::pack::Pack<'a, f64>;
/// Interleaved columns an [`Operator`] writes.
pub type PackMut<'a> = inflight::pack::PackMut<'a, f64>;
pub use inflight::{parallel::Threads, Control, Deadline, Flag, Interrupt, Interruption};
pub use local_solve::{LocalSolver, Subdomain};
pub use lsmr::{
    mlsmr, EscalationHandler, EscalationPolicy, IdentityOp, Iteration, LsmrResult, LsmrScope,
    LsmrStopReason, MlsmrOptions, Progress, RightHandSide, Staleness, StalenessError, StopRule,
};
pub use schwarz::SchwarzPreconditioner;
