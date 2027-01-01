//! Operators and helpers shared by the LSMR test modules.

use super::*;
use crate::{Operator, SolveError};

/// The slices of a pack of one column, all these test operators take.
pub(crate) fn one_column<'a>(x: Pack<'a>, y: PackMut<'a>) -> (&'a [f64], &'a mut [f64]) {
    assert_eq!((x.width(), y.width()), (1, 1));
    (x.as_flat(), y.into_flat())
}

/// [`mlsmr`] on one right-hand side.
pub(crate) fn single(
    op: &dyn Operator,
    b: &[f64],
    preconditioner: &dyn Operator,
    start: Option<&[f64]>,
    options: MlsmrOptions<'_>,
) -> Result<LsmrResult<'static>, SolveError> {
    let mut rhs = RightHandSide::new(b.to_vec());
    if let Some(start) = start {
        rhs = rhs.with_start(start.to_vec());
    }
    let mut results = mlsmr(op, vec![rhs], preconditioner, options)?;
    assert_eq!(results.len(), 1);
    Ok(results.remove(0))
}

/// [`super::mlsmr`] in the widest blocks, which on a test's few rows it would not take.
pub(crate) fn mlsmr<'a>(
    op: &dyn Operator,
    rhs: Vec<RightHandSide<'a>>,
    preconditioner: &dyn Operator,
    options: MlsmrOptions<'_>,
) -> Result<Vec<LsmrResult<'a>>, SolveError> {
    validate(op, preconditioner, options.tol)?;
    let plan = Plan {
        packing: inflight::pack::Packing::even(),
        at_once: Threads::All,
    };
    in_scope(|scope| solve(op, rhs, preconditioner, options, plan, scope))
}

/// `body` in a call's scope.
pub(crate) fn in_scope<R>(
    body: impl FnOnce(&Scope<'_, LsmrScope>) -> Result<R, SolveError>,
) -> Result<R, SolveError> {
    inflight::try_run(Control::default(), LsmrScope, body)
}

/// Unpreconditioned LSMR: [`mlsmr`] with [`IdentityOp`].
pub(crate) fn lsmr(
    op: &dyn Operator,
    b: &[f64],
    tol: f64,
    maxiter: usize,
    local_size: Option<usize>,
) -> Result<LsmrResult<'static>, SolveError> {
    let options = MlsmrOptions {
        local_size,
        ..MlsmrOptions::new(tol, maxiter)
    };
    single(op, b, &IdentityOp { n: op.ncols() }, None, options)
}

/// Simple 4×3 overdetermined system.
/// A = [1 0 0; 0 1 0; 0 0 1; 1 1 0]
pub(crate) struct OverdeterminedOp;

impl Operator for OverdeterminedOp {
    fn nrows(&self) -> usize {
        4
    }
    fn ncols(&self) -> usize {
        3
    }
    fn apply_with(&self, x: Pack, y: PackMut, _: &mut MemStack) -> Result<(), SolveError> {
        let (x, y) = one_column(x, y);
        y[0] = x[0];
        y[1] = x[1];
        y[2] = x[2];
        y[3] = x[0] + x[1];
        Ok(())
    }
    fn apply_adjoint_with(&self, u: Pack, x: PackMut, _: &mut MemStack) -> Result<(), SolveError> {
        let (u, x) = one_column(u, x);
        x[0] = u[0] + u[3];
        x[1] = u[1] + u[3];
        x[2] = u[2];
        Ok(())
    }
}

/// `b − A x`.
pub(crate) fn residual<O: Operator + ?Sized>(op: &O, x: &[f64], b: &[f64]) -> Vec<f64> {
    let mut ax = vec![0.0; op.nrows()];
    op.apply(x, &mut ax).expect("apply succeeds");
    b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect()
}

/// `‖Aᵀ (b - A x)‖₂` — normal-equation residual, the scale-invariant
/// "did we actually solve the least-squares problem?" check.
pub(crate) fn normal_equation_residual<O: Operator + ?Sized>(op: &O, x: &[f64], b: &[f64]) -> f64 {
    let resid = residual(op, x, b);
    let mut atr = vec![0.0; op.ncols()];
    op.apply_adjoint(&resid, &mut atr)
        .expect("apply_adjoint succeeds");
    vec_norm(&atr)
}

/// Diagonal operator, used as a stand-in preconditioner `M⁻¹`.
pub(crate) struct DiagOp(pub(crate) Vec<f64>);

impl Operator for DiagOp {
    fn nrows(&self) -> usize {
        self.0.len()
    }
    fn ncols(&self) -> usize {
        self.0.len()
    }
    fn apply_with(&self, x: Pack, y: PackMut, _: &mut MemStack) -> Result<(), SolveError> {
        let width = x.width();
        let rows = (y.into_flat().chunks_mut(width)).zip(x.as_flat().chunks(width));
        for ((y, x), d) in rows.zip(&self.0) {
            y.iter_mut().zip(x).for_each(|(y, x)| *y = d * x);
        }
        Ok(())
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

/// `M⁻¹ ≈ diag(AᵀA)⁻¹`.
pub(crate) fn jacobi(op: &DenseOp) -> DiagOp {
    let mut diag_inv = vec![0.0; op.cols];
    for (j, di) in diag_inv.iter_mut().enumerate() {
        let s: f64 = op
            .data
            .chunks_exact(op.cols)
            .map(|row| row[j] * row[j])
            .sum();
        *di = if s > 0.0 { 1.0 / s } else { 1.0 };
    }
    DiagOp(diag_inv)
}

/// Dense row-major test operator. Used by the local-reorth tests to build
/// ill-conditioned least-squares problems (Vandermonde-flavored) that
/// stress the v-orthogonality of the bidiagonalization.
pub(crate) struct DenseOp {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: Vec<f64>,
}

impl DenseOp {
    /// Vandermonde-like matrix `A[i,j] = (i / (rows-1))^j`.
    ///
    /// `rows = 30`, `cols = 12` gives `cond(A) ≈ 1e8` — well past where
    /// the `v` short-recurrence drifts in floating point and convergence
    /// stalls without reorthogonalization.
    pub(crate) fn vandermonde(rows: usize, cols: usize) -> Self {
        let mut data = vec![0.0; rows * cols];
        for i in 0..rows {
            let x = i as f64 / (rows - 1).max(1) as f64;
            let mut p = 1.0;
            for j in 0..cols {
                data[i * cols + j] = p;
                p *= x;
            }
        }
        Self { rows, cols, data }
    }
}

impl Operator for DenseOp {
    fn nrows(&self) -> usize {
        self.rows
    }
    fn ncols(&self) -> usize {
        self.cols
    }
    fn apply_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        x.by_column(y, stack, |x, y, _| {
            for (yi, row) in y.iter_mut().zip(self.data.chunks_exact(self.cols)) {
                *yi = row.iter().zip(x).map(|(a, b)| a * b).sum();
            }
            Ok(())
        })
    }
    fn apply_adjoint_with(
        &self,
        u: Pack,
        x: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        u.by_column(x, stack, |u, x, _| {
            for (j, xj) in x.iter_mut().enumerate() {
                let mut s = 0.0;
                for (ui, row) in u.iter().zip(self.data.chunks_exact(self.cols)) {
                    s += row[j] * ui;
                }
                *xj = s;
            }
            Ok(())
        })
    }
}

/// `b = A x`, a consistent right-hand side.
pub(crate) fn consistent_rhs(op: &DenseOp, x: &[f64]) -> Vec<f64> {
    let mut b = vec![0.0; op.rows];
    op.apply(x, &mut b).expect("apply");
    b
}

/// The ill-conditioned least-squares problem the ladder tests run on, with a smooth RHS.
pub(crate) fn vandermonde_ls() -> (DenseOp, Vec<f64>) {
    let op = DenseOp::vandermonde(30, 12);
    let b = (0..op.rows)
        .map(|i| (1.0 + i as f64 / (op.rows - 1) as f64).ln())
        .collect();
    (op, b)
}

#[derive(Clone, Copy)]
pub(crate) struct FixedIterations(pub(crate) usize);

impl EscalationPolicy for FixedIterations {
    fn handler(&self) -> Box<dyn EscalationHandler> {
        Box::new(*self)
    }
}

impl EscalationHandler for FixedIterations {
    fn should_escalate(&mut self, progress: Progress) -> bool {
        progress.iteration >= self.0
    }
}

/// Pseudo-random in `[-1, 1)`, different for every `seed`.
pub(crate) fn noise(seed: usize) -> impl Fn(usize) -> f64 {
    move |i| crate::lsmr::splitmix64_unit((seed as u64) << 32 | i as u64)
}

/// Noise in columns whose scales fall by `decay` each.
pub(crate) fn scaled(rows: usize, cols: usize, decay: f64, seed: usize) -> DenseOp {
    let entry = noise(seed);
    let data = (0..rows * cols).map(|i| entry(i) * decay.powi((i % cols) as i32));
    let data = data.collect();
    DenseOp { rows, cols, data }
}

/// Rows of [`noise`].
pub(crate) fn noise_rows<const K: usize>(rows: usize, seed: usize) -> Vec<[f64; K]> {
    let entry = noise(seed);
    let row = |i: usize| std::array::from_fn(|j| entry(i * K + j));
    (0..rows).map(row).collect()
}

pub(crate) fn assert_close<const K: usize>(x: &[[f64; K]], y: &[[f64; K]], bound: f64) {
    let entries = x.as_flattened().iter().zip(y.as_flattened());
    entries.for_each(|(x, y)| assert!((x - y).abs() <= bound, "{x:e} against {y:e}"));
}

/// Asserts the pattern of a result's stop reason, which a failure prints.
macro_rules! assert_stop {
    ($result:expr, $stop:pat) => {
        assert!(
            matches!($result.stop_reason, $stop),
            "{:?}",
            $result.stop_reason
        )
    };
}
pub(crate) use assert_stop;
