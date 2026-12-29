# schwarz-precond

Generic domain decomposition library providing a one-level additive Schwarz
preconditioner with pluggable local solvers, plus a Modified LSMR iterative
solver for rectangular least-squares problems. Suitable for symmetric
positive (semi-)definite systems arising in finite elements, graph
Laplacians, and fixed-effects models.

## Install

```toml
[dependencies]
schwarz-precond = "0.1"
```

Or with Cargo:

```console
cargo add schwarz-precond
```

## Example

```rust
use schwarz_precond::{
    mlsmr, Control, LocalSolver, MemStack, MlsmrOptions, Operator, Pack, PackMut, RightHandSide,
    SchwarzPreconditioner, SolveError, StackReq, Subdomain, Threads,
};

// --- Tridiagonal SPD operator: A = tridiag(-1, 3, -1) ---
struct TridiagOp(usize);

impl Operator for TridiagOp {
    fn nrows(&self) -> usize { self.0 }
    fn ncols(&self) -> usize { self.0 }
    fn apply_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        x.by_column(y, stack, |x, y, _| {
            for i in 0..self.0 {
                y[i] = 3.0 * x[i];
                if i > 0          { y[i] -= x[i - 1]; }
                if i + 1 < self.0 { y[i] -= x[i + 1]; }
            }
            Ok(())
        })
    }
    fn apply_adjoint_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        self.apply_with(x, y, stack)
    }
}

// --- Diagonal local solver: x ← x / diag ---
struct DiagSolver(usize, f64);

impl LocalSolver for DiagSolver {
    fn n_local(&self) -> usize { self.0 }
    fn scratch(&self, _: usize, _: Threads) -> StackReq { StackReq::EMPTY }
    fn solve_local(
        &self,
        x: PackMut,
        _threads: Threads,
        _stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::LocalSolveError> {
        for v in x.into_flat() { *v /= self.1; }
        Ok(())
    }
}

fn main() {
    let n = 100;
    let a = TridiagOp(n);
    let b = vec![1.0; n];

    // Non-overlapping 2-DOF subdomains; where every DOF is in `c` of them, each gets the weight 1/c
    let subdomains: Vec<_> = (0..n)
        .step_by(2)
        .map(|i| {
            let dofs: Vec<u32> = (i..n.min(i + 2)).map(|j| j as u32).collect();
            let solver = DiagSolver(dofs.len(), 3.0);
            Subdomain { dofs, solver }
        })
        .collect();

    let precond = SchwarzPreconditioner::new(subdomains, n).expect("valid subdomains");
    // One result per right-hand side
    let rhs = vec![RightHandSide::new(&b)];
    let options = MlsmrOptions::new(1e-10, 500);
    let results = mlsmr(&a, rhs, &precond, options, Control::default()).expect("valid input");
    let result = &results[0];

    println!("converged={} iters={} res={:.3e}",
        result.converged(), result.iterations, result.residual_norm);
}
```

For a full runnable example, see [`examples/additive_schwarz.rs`](examples/additive_schwarz.rs).

## License

MIT

## References

- Toselli & Widlund (2005). *Domain Decomposition Methods — Algorithms and Theory*. Springer.
- Smith, Bjørstad & Gropp (1996). *Domain Decomposition: Parallel Multilevel Methods for Elliptic PDEs*. Cambridge University Press.
- Nicolaides (1987). *Deflation of Conjugate Gradients with Applications to Boundary Value Problems*. SIAM J. Numer. Anal. 24(2).
