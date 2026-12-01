//! PROTOTYPE(#660, ported from #612 d99a7328): `PROBE_RECYCLE=k` solves a batch's first column
//! alone with its Krylov basis recorded, then the rest on the rung it ended on, their map deflated
//! by its `k` Ritz vectors of least Ritz value. The deflation is dense: `Z` (n × k), `SZ`, and
//! `E = ZᵀSZ` by LU.

use std::time::Instant;

use faer::linalg::solvers::Solve;
use faer::{Col, Mat};
use rayon::prelude::*;
use schwarz_precond::{
    mlsmr, IdentityOp, LsmrResult, MemBuffer, MemStack, MlsmrOptions, Operator, SolveError,
    StackReq,
};

use super::{RhsSolution, Seconds, Solver};
use crate::config::LsmrOptions;
use crate::precond::{Current, RungInput};
use crate::system::SystemMatrix;
use crate::WithinError;

/// `PROBE_RECYCLE=k`, `k > 0`.
pub(super) fn count() -> Option<usize> {
    std::env::var("PROBE_RECYCLE")
        .ok()?
        .parse()
        .ok()
        .filter(|&k| k > 0)
}

fn trace() -> bool {
    std::env::var_os("PROBE_TRACE").is_some()
}

impl Solver<'_> {
    pub(super) fn solve_recycled(
        &self,
        input: RungInput<'_>,
        start: Current<'_>,
        ys: &[&[f64]],
        lsmr: &LsmrOptions,
        k: usize,
    ) -> Result<Vec<RhsSolution>, WithinError> {
        schwarz_precond::recycle::arm();
        let first = self.climb(input, start, ys[0], lsmr);
        let passes = schwarz_precond::recycle::take();
        let first = first?;
        let started = Instant::now();
        let top = self.ladder.current()?;
        let a = SystemMatrix::new(&self.design);
        let n = a.ncols();
        let w = ritz_vectors(passes, k, n);
        let mut buf = MemBuffer::new(a.scratch());
        let mut obs = vec![0.0; a.nrows()];
        let mut sw = Mat::<f64>::zeros(n, w.ncols());
        for j in 0..w.ncols() {
            let col = w.col(j).try_as_col_major().expect("contiguous").as_slice();
            let out = sw.col_mut(j).try_as_col_major_mut().expect("contiguous").as_slice_mut();
            a.apply_with(col, &mut obs, MemStack::new(&mut buf))?;
            a.apply_adjoint_with(&obs, out, MemStack::new(&mut buf))?;
        }
        drop((buf, obs));
        let coarse = Dense::new(w, sw);
        let build = started.elapsed().as_secs_f64();
        if trace() {
            eprintln!(
                "[probe-recycle] k={} built={} secs={build:.3}",
                coarse.as_ref().map_or(0, |c| c.z.ncols()),
                coarse.is_some()
            );
        }
        let Some(coarse) = coarse else {
            let rest: Result<Vec<RhsSolution>, WithinError> = (ys[1..].par_iter())
                .map(|&y| self.climb(input, start, y, lsmr))
                .collect();
            return Ok(std::iter::once(first).chain(rest?).collect());
        };
        let identity = IdentityOp { n };
        let inner: &dyn Operator = match top.map() {
            Some(map) => map,
            None => &identity,
        };
        let deflated = Deflated {
            inner,
            coarse: &coarse,
        };
        let rest: Result<Vec<RhsSolution>, WithinError> = (ys[1..].par_iter())
            .map(|&y| {
                let started = Instant::now();
                let rhs = self.design.response(y)?;
                let prepare = started.elapsed().as_secs_f64();
                let started = Instant::now();
                let options = MlsmrOptions {
                    escalation: None,
                    local_size: lsmr.local_size,
                };
                let result =
                    mlsmr(&a, rhs.rhs(), &deflated, lsmr.tol, lsmr.maxiter, None, options)?;
                let converged = result.converged();
                let iterations = result.iterations;
                let LsmrResult {
                    x,
                    true_residual,
                    normal_eq_residual,
                    ..
                } = result;
                Ok(RhsSolution {
                    fit: rhs.fit(x, true_residual),
                    converged,
                    iterations,
                    residual: normal_eq_residual,
                    seconds: Seconds {
                        prepare,
                        build: build / (ys.len() - 1) as f64,
                        lsmr: started.elapsed().as_secs_f64(),
                    },
                })
            })
            .collect();
        Ok(std::iter::once(first).chain(rest?).collect())
    }
}

/// The `k` Ritz vectors of least Ritz value from the longest recorded pass: `V_K q` for the right
/// singular vectors `q` of its `(K+1) × K` lower bidiagonal `B_K`, as columns of `Z`.
fn ritz_vectors(passes: Vec<schwarz_precond::recycle::Pass>, k: usize, n: usize) -> Mat<f64> {
    let Some(pass) = passes.into_iter().max_by_key(|p| p.alphas.len()) else {
        return Mat::zeros(n, 0);
    };
    let steps = pass.alphas.len() - 1;
    if steps < 2 {
        return Mat::zeros(n, 0);
    }
    let b = Mat::from_fn(steps + 1, steps, |i, j| {
        if i == j {
            pass.alphas[j]
        } else if i == j + 1 {
            pass.betas[j + 1]
        } else {
            0.0
        }
    });
    let Ok(svd) = b.thin_svd() else {
        return Mat::zeros(n, 0);
    };
    let s = svd.S().column_vector();
    let v = svd.V();
    let mut order: Vec<usize> = (0..steps).collect();
    order.sort_by(|&a, &b| s[a].total_cmp(&s[b]));
    if trace() {
        let least: Vec<String> = (order.iter().take(k))
            .map(|&i| format!("{:.2e}", s[i] * s[i]))
            .collect();
        eprintln!("[probe-recycle] steps={steps} least ritz={}", least.join(","));
    }
    let picked: Vec<usize> = order.into_iter().take(k.min(steps)).collect();
    let mut z = Mat::<f64>::zeros(n, picked.len());
    for (c, &i) in picked.iter().enumerate() {
        let out = z.col_mut(c).try_as_col_major_mut().expect("contiguous").as_slice_mut();
        for (j, vj) in pass.vs.iter().take(steps).enumerate() {
            let q = v[(j, i)];
            out.iter_mut().zip(vj).for_each(|(w, x)| *w += q * x);
        }
    }
    z
}

/// `Z`, `SZ` and the LU of `E = ZᵀSZ`.
struct Dense {
    z: Mat<f64>,
    sz: Mat<f64>,
    lu: faer::linalg::solvers::PartialPivLu<f64>,
}

impl Dense {
    /// Declines without columns or with a non-finite `E⁻¹`.
    fn new(z: Mat<f64>, sz: Mat<f64>) -> Option<Self> {
        if z.ncols() == 0 {
            return None;
        }
        let e = z.transpose() * &sz;
        let e = Mat::from_fn(e.nrows(), e.ncols(), |i, j| 0.5 * (e[(i, j)] + e[(j, i)]));
        let lu = e.partial_piv_lu();
        let probe = lu.solve(Col::<f64>::from_fn(e.nrows(), |_| 1.0));
        let finite = probe.iter().all(|v| v.is_finite());
        finite.then_some(Self { z, sz, lu })
    }

    fn solve(&self, c: Col<f64>) -> Col<f64> {
        self.lu.solve(c)
    }
}

/// `PᵀMP + Q`, `Q = Z E⁻¹ Zᵀ`, `P = I − SZ E⁻¹ Zᵀ`: `inner` deflated by `Z`.
struct Deflated<'a> {
    inner: &'a dyn Operator,
    coarse: &'a Dense,
}

impl Operator for Deflated<'_> {
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    fn scratch(&self) -> StackReq {
        self.inner.scratch()
    }

    fn apply_with(&self, x: &[f64], y: &mut [f64], stack: &mut MemStack) -> Result<(), SolveError> {
        let d = self.coarse;
        let xr = faer::ColRef::from_slice(x);
        let mut c = d.solve(d.z.transpose() * xr);
        let t = xr - &d.sz * &c;
        let t = t.try_as_col_major().expect("contiguous").as_slice();
        self.inner.apply_with(t, y, stack)?;
        let e = d.solve(d.sz.transpose() * faer::ColRef::from_slice(y));
        c -= e;
        let add = &d.z * &c;
        y.iter_mut().zip(add.iter()).for_each(|(y, a)| *y += a);
        Ok(())
    }

    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_with(x, y, stack)
    }
}

impl Solver<'_> {
    /// PROTOTYPE(#660 Q2): `PROBE_BLOCK=start|top`: the columns with a nonzero rhs in one block LSMR
    /// on the call's start rung, or on the ladder's top rung (built first, without a solve); the
    /// rest climb alone.
    pub(super) fn solve_block(
        &self,
        input: RungInput<'_>,
        start: Current<'_>,
        ys: &[&[f64]],
        lsmr: &LsmrOptions,
        top: bool,
    ) -> Result<Vec<RhsSolution>, WithinError> {
        let started = Instant::now();
        let mut rung = start;
        if top {
            loop {
                let (above, _) = self.ladder.above(input, &rung)?;
                if above.at() == rung.at() {
                    break;
                }
                rung = above;
            }
        }
        let build = started.elapsed().as_secs_f64();
        let a = SystemMatrix::new(&self.design);
        let n = a.ncols();
        let identity = IdentityOp { n };
        let map: &dyn Operator = match rung.map() {
            Some(map) => map,
            None => &identity,
        };
        let started = Instant::now();
        let rhs: Vec<_> = ys
            .iter()
            .map(|&y| self.design.response(y))
            .collect::<Result<_, _>>()?;
        let prepare = started.elapsed().as_secs_f64() / ys.len() as f64;
        let picked: Vec<usize> = (0..ys.len())
            .filter(|&j| rhs[j].rhs().iter().any(|&v| v != 0.0))
            .collect();
        let bs: Vec<&[f64]> = picked.iter().map(|&j| rhs[j].rhs()).collect();
        if trace() {
            eprintln!(
                "[probe-block] rung {:?}, {} of {} columns, build {build:.3}s",
                rung.at(),
                bs.len(),
                ys.len()
            );
        }
        let many = bs.len() > 1;
        let mut solved = if many {
            super::block::solve(&a, map, None, &bs, lsmr.tol, lsmr.maxiter).into_iter()
        } else {
            Vec::new().into_iter()
        };
        drop(bs);
        let mut out = Vec::with_capacity(ys.len());
        for (j, rhs) in rhs.into_iter().enumerate() {
            if many && picked.contains(&j) {
                let (result, wall) = solved.next().expect("one result per picked column");
                let converged = result.converged();
                out.push(RhsSolution {
                    converged,
                    iterations: result.iterations,
                    residual: result.normal_eq_residual,
                    fit: rhs.fit(result.x, None),
                    seconds: Seconds {
                        prepare,
                        build: build / ys.len() as f64,
                        lsmr: wall / picked.len() as f64,
                    },
                });
            } else {
                drop(rhs);
                out.push(self.climb(input, start, ys[j], lsmr)?);
            }
        }
        Ok(out)
    }
}
