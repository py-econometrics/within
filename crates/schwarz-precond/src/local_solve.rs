//! [`LocalSolver`], the `Aᵢ⁻¹` of a subdomain, and [`Subdomain`], which pairs one with its DOFs.

use dyn_stack::{MemStack, StackReq};

use crate::error::LocalSolveError;
use crate::PackMut;
use inflight::parallel::Threads;

/// The `Aᵢ⁻¹` operator: solves the restricted system `Aᵢ = Rᵢ A Rᵢᵀ`, exactly or approximately.
pub trait LocalSolver: Send + Sync {
    /// Number of DOFs in the subdomain.
    fn n_local(&self) -> usize;

    /// What `solve_local` can use from its stack for `width` columns at `threads`; at
    /// `Threads::ONE`, all it needs: the same in every pool, and within what any `threads` asks.
    /// Every apply asks, so keep it cheap: sum at build what takes a walk.
    fn scratch(&self, width: usize, threads: Threads) -> StackReq;

    /// Solves in place: `x` has `n_local()` rows, rhs in, solution out, in any number of columns,
    /// each with the bits it gets alone, whatever `threads` and `stack`; [`PackMut::by_column`] runs
    /// code for one column on each.
    ///
    /// `stack` holds at least `scratch(width, Threads::ONE)`, with stale contents; less than
    /// `scratch(width, threads)` only runs fewer tasks at once.
    fn solve_local(
        &self,
        x: PackMut,
        threads: Threads,
        stack: &mut MemStack,
    ) -> Result<(), LocalSolveError>;

    /// Estimated local work that can benefit from more than one thread; zero when there is none.
    fn inner_parallelism_work_estimate(&self) -> usize {
        0
    }
}

/// A subdomain's part of its Schwarz term `Rᵢᵀ D̃ᵢ Aᵢ⁻¹ D̃ᵢ Rᵢ`: the DOFs `Rᵢ` picks, and `Aᵢ⁻¹`.
/// The weights `D̃ᵢ` depend on every subdomain, so the preconditioner holds them.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Subdomain<S> {
    /// Global DOF of each local one, none listed twice.
    pub dofs: Vec<u32>,
    /// The local solver, on `dofs.len()` unknowns.
    pub solver: S,
}
