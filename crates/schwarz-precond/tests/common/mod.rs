//! Shared test fixtures for schwarz-precond integration tests.

use schwarz_precond::{
    LocalSolveError, LocalSolver, MemStack, PackMut, StackReq, Subdomain, Threads,
};

// ---------------------------------------------------------------------------
// Local solvers
// ---------------------------------------------------------------------------

/// Diagonal local solver: y = rhs / diag_val (uniform diagonal).
pub struct UniformDiagLocalSolver {
    pub n_local: usize,
    pub inv_diag: f64,
}

impl UniformDiagLocalSolver {
    pub fn new(n_local: usize, diag_val: f64) -> Self {
        Self {
            n_local,
            inv_diag: 1.0 / diag_val,
        }
    }
}

impl LocalSolver for UniformDiagLocalSolver {
    fn n_local(&self) -> usize {
        self.n_local
    }
    fn scratch(&self, _: usize, _: Threads) -> StackReq {
        StackReq::EMPTY
    }
    fn solve_local(
        &self,
        x: PackMut,
        _threads: Threads,
        _stack: &mut MemStack,
    ) -> Result<(), LocalSolveError> {
        assert_eq!(x.rows(), self.n_local);
        for v in x.into_flat() {
            *v *= self.inv_diag;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Non-overlapping subdomains of 2 DOFs, the last of 1 for an odd `n`, that divide by `diag_val`.
pub fn make_subdomains(n: usize, diag_val: f64) -> Vec<Subdomain<UniformDiagLocalSolver>> {
    let dofs: Vec<u32> = (0..n as u32).collect();
    let subdomain = |dofs: &[u32]| Subdomain {
        dofs: dofs.to_vec(),
        solver: UniformDiagLocalSolver::new(dofs.len(), diag_val),
    };
    dofs.chunks(2).map(subdomain).collect()
}

/// Local solver that always fails with `BackendFailed`.
pub struct FailingLocalSolver {
    pub n_local: usize,
}

impl LocalSolver for FailingLocalSolver {
    fn n_local(&self) -> usize {
        self.n_local
    }
    fn scratch(&self, _: usize, _: Threads) -> StackReq {
        StackReq::EMPTY
    }
    fn solve_local(
        &self,
        _x: PackMut,
        _threads: Threads,
        _stack: &mut MemStack,
    ) -> Result<(), LocalSolveError> {
        Err(LocalSolveError::BackendFailed {
            context: "test.failing_local_solver",
            message: format!("deliberate failure for n={}", self.n_local),
        })
    }
}
