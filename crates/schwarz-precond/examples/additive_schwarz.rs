//! Additive Schwarz preconditioned MLSMR on a tridiagonal system.
//!
//! Demonstrates the simplest use of `SchwarzPreconditioner` with hand-built
//! subdomains and diagonal local solvers.

use schwarz_precond::{
    mlsmr, Control, IdentityOp, LocalSolveError, LocalSolver, MemStack, MlsmrOptions, Operator,
    Pack, PackMut, RightHandSide, SchwarzPreconditioner, SolveError, StackReq, Subdomain, Threads,
};

// ---------------------------------------------------------------------------
// Tridiagonal operator: diag=3, off-diag=-1
// ---------------------------------------------------------------------------

struct TridiagOperator {
    n: usize,
}

impl Operator for TridiagOperator {
    fn nrows(&self) -> usize {
        self.n
    }
    fn ncols(&self) -> usize {
        self.n
    }
    fn apply_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        x.by_column(y, stack, |x, y, _| {
            for i in 0..self.n {
                y[i] = 3.0 * x[i];
                if i > 0 {
                    y[i] -= x[i - 1];
                }
                if i + 1 < self.n {
                    y[i] -= x[i + 1];
                }
            }
            Ok(())
        })
    }
    fn apply_adjoint_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_with(x, y, stack) // symmetric
    }
}
// ---------------------------------------------------------------------------
// Diagonal local solver: y = rhs / diag_val
// ---------------------------------------------------------------------------

struct DiagLocalSolver {
    n_local: usize,
    diag_val: f64,
}

impl LocalSolver for DiagLocalSolver {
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
        for v in x.into_flat() {
            *v /= self.diag_val;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Build ~n/2 subdomains of size 2 covering [0..n)
// ---------------------------------------------------------------------------

fn build_subdomains(n: usize) -> Vec<Subdomain<DiagLocalSolver>> {
    let dofs: Vec<u32> = (0..n as u32).collect();
    // The last chunk of an odd `n` is one DOF.
    dofs.chunks(2)
        .map(|dofs| Subdomain {
            dofs: dofs.to_vec(),
            solver: DiagLocalSolver {
                n_local: dofs.len(),
                diag_val: 3.0,
            },
        })
        .collect()
}

fn main() {
    let n = 20;
    let rhs = vec![1.0; n];
    let a = TridiagOperator { n };

    // --- Unpreconditioned LSMR ---
    let options = MlsmrOptions::new(1e-10, 200);
    let none = IdentityOp { n: a.ncols() };
    let result_plain = &mlsmr(
        &a,
        vec![RightHandSide::new(&rhs)],
        &none,
        options,
        Control::default(),
    )
    .expect("unpreconditioned lsmr")[0];
    println!(
        "Unpreconditioned LSMR : converged={}, iterations={:>3}, residual={:.3e}",
        result_plain.converged(),
        result_plain.iterations,
        result_plain.residual_norm,
    );

    // --- Additive Schwarz preconditioned LSMR ---
    let precond = SchwarzPreconditioner::new(build_subdomains(n), n).expect("valid subdomains");
    let result_schwarz = &mlsmr(
        &a,
        vec![RightHandSide::new(&rhs)],
        &precond,
        options,
        Control::default(),
    )
    .expect("preconditioned lsmr")[0];
    println!(
        "Additive Schwarz LSMR : converged={}, iterations={:>3}, residual={:.3e}",
        result_schwarz.converged(),
        result_schwarz.iterations,
        result_schwarz.residual_norm,
    );
}
