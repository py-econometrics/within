//! Custom local solver using faer dense Cholesky on local submatrices.
//!
//! Shows how to implement the `LocalSolver` trait with a dense factorization
//! of the local submatrix extracted from the global operator.

use faer::{MatRef, Side};
use schwarz_precond::{Pack, PackMut};

use schwarz_precond::{
    mlsmr, LocalSolveError, LocalSolver, MemStack, MlsmrOptions, Operator, SchwarzPreconditioner,
    SolveError, StackReq, SubdomainCore, SubdomainEntry, Threads,
};
// ---------------------------------------------------------------------------
// Tridiagonal operator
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
    fn scratch(&self, width: usize) -> StackReq {
        Pack::by_column_scratch(width, self.ncols(), self.nrows(), StackReq::EMPTY)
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
        self.apply_with(x, y, stack)
    }
}

// ---------------------------------------------------------------------------
// Dense Cholesky local solver (via faer)
// ---------------------------------------------------------------------------

struct DenseCholeskyLocalSolver {
    /// Row-major dense L factor from Cholesky
    l_row_major: Vec<f64>,
    n_local: usize,
}

impl DenseCholeskyLocalSolver {
    /// Build from a dense, row-major `m` x `m` local submatrix.
    fn from_dense(dense: &[f64], m: usize) -> Self {
        // Factor with faer: Cholesky L L^T
        let mat_ref = MatRef::from_row_major_slice(dense, m, m);
        let llt = mat_ref
            .llt(Side::Lower)
            .expect("Cholesky factorization failed (matrix not SPD)");

        // Store L back as row-major
        let l_mat = llt.L();
        let mut l_row_major = vec![0.0; m * m];
        for r in 0..m {
            for c in 0..m {
                l_row_major[r * m + c] = l_mat[(r, c)];
            }
        }

        Self {
            l_row_major,
            n_local: m,
        }
    }
}

impl LocalSolver for DenseCholeskyLocalSolver {
    fn n_local(&self) -> usize {
        self.n_local
    }
    fn scratch<const K: usize>(&self, _: Threads) -> StackReq {
        PackMut::by_column_scratch(K, self.n_local(), StackReq::EMPTY)
    }
    fn solve_local<const K: usize>(
        &self,
        x: &mut [[f64; K]],
        _threads: Threads,
        stack: &mut MemStack,
    ) -> Result<(), LocalSolveError> {
        // A solve for one column, run on each.
        PackMut::from(x).by_column(stack, |x, _| {
            let m = self.n_local;

            // Forward solve: L z = b, z overwriting b
            for i in 0..m {
                let mut s = x[i];
                for (j, &zj) in x[..i].iter().enumerate() {
                    s -= self.l_row_major[i * m + j] * zj;
                }
                x[i] = s / self.l_row_major[i * m + i];
            }

            // Backward solve: L^T x = z
            for i in (0..m).rev() {
                let mut s = x[i];
                for (j, &xj) in x.iter().enumerate().skip(i + 1) {
                    s -= self.l_row_major[j * m + i] * xj;
                }
                x[i] = s / self.l_row_major[i * m + i];
            }
            Ok(())
        })
    }
}

// ---------------------------------------------------------------------------
// Build subdomains with dense Cholesky solvers from local submatrices
// ---------------------------------------------------------------------------

/// Dense, row-major submatrix of the tridiagonal operator over `indices`.
///
/// The operator has `3` on the diagonal and `-1` between adjacent DOFs, so the
/// local block follows directly from the global index pattern — no sparse
/// container needed to carve it out.
fn tridiag_block(indices: &[usize]) -> Vec<f64> {
    let m = indices.len();
    let mut dense = vec![0.0; m * m];
    for (r, &global_r) in indices.iter().enumerate() {
        for (c, &global_c) in indices.iter().enumerate() {
            dense[r * m + c] = if global_r == global_c {
                3.0
            } else if global_r.abs_diff(global_c) == 1 {
                -1.0
            } else {
                0.0
            };
        }
    }
    dense
}

fn build_entries(n: usize) -> Vec<SubdomainEntry<DenseCholeskyLocalSolver>> {
    let mut entries = Vec::new();
    let mut i = 0;
    while i + 1 < n {
        let indices = vec![i, i + 1];
        let solver = DenseCholeskyLocalSolver::from_dense(&tridiag_block(&indices), indices.len());
        let global_indices = indices.iter().map(|&x| x as u32).collect();
        entries.push(
            SubdomainEntry::try_new(SubdomainCore::uniform(global_indices), solver)
                .expect("valid 2-DOF subdomain entry"),
        );
        i += 2;
    }
    if i < n {
        let indices = vec![i];
        let solver = DenseCholeskyLocalSolver::from_dense(&tridiag_block(&indices), indices.len());
        entries.push(
            SubdomainEntry::try_new(SubdomainCore::uniform(vec![i as u32]), solver)
                .expect("valid 1-DOF subdomain entry"),
        );
    }
    entries
}

fn main() {
    let n = 30;
    let rhs = vec![1.0; n];
    let a = TridiagOperator { n };

    let precond = SchwarzPreconditioner::new(build_entries(n));
    let options = MlsmrOptions::default();
    let result = mlsmr(&a, &rhs, &precond, 1e-10, 200, None, options).expect("preconditioned lsmr");
    println!(
        "Dense Cholesky Schwarz LSMR: converged={}, iterations={:>3}, residual={:.3e}",
        result.converged(),
        result.iterations,
        result.residual_norm,
    );
}
