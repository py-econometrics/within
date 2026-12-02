//! Spike: the Dirichlet-window patch coarse space (sparse7.py frozen config, HARM=0) in Rust,
//! around within's own one-level Schwarz (public API), to measure build time and peak memory.
//!
//! patch-spike <panel dir>   env THETA (0.5) TAU (1e-2) CAP (64) TMAXIT (40) MAXIT (3000)
//! NULLPIV (1e-11) ZNULL (1e-13) ONELEVEL (0: also run one-level LSMR when 1)
//!
//! Design specifics kept from the harness: e = workers (intercept + one slope), kept = firms
//! (intercept + one slope) and years (intercept); Schwarz multiplicities 3 per firm channel, 4 per
//! year.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::time::Instant;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, CholeskySymbolicParams, LdltRef, SymbolicCholesky,
    SymmetricOrdering,
};
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use faer::{Conj, Mat, MatMut, Par, Side};
use rayon::prelude::*;
use within::{Design, Effect, PreconditionerConfig, Schwarz, Solver};

fn env_f(k: &str, d: f64) -> f64 {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}
fn env_u(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn maxrss_gb() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    ru.ru_maxrss as f64 / 1e9 // bytes on macOS
}

struct Clock(Instant);
impl Clock {
    fn lap(&mut self, what: &str) -> f64 {
        let t = self.0.elapsed().as_secs_f64();
        eprintln!("  [{t:7.3}s, peak {:5.2} GB] {what}", maxrss_gb());
        self.0 = Instant::now();
        t
    }
}

fn read_u32(p: &str) -> Vec<u32> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn read_f64(p: &str) -> Vec<f64> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Per level: centred, unit-norm slope (0 where unidentified), the level mean and norm.
fn orth(codes: &[u32], z: &[f64], nl: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mut cnt, mut sum) = (vec![0.0; nl], vec![0.0; nl]);
    for (&c, &v) in codes.iter().zip(z) {
        cnt[c as usize] += 1.0;
        sum[c as usize] += v;
    }
    let mean: Vec<f64> = sum.iter().zip(&cnt).map(|(s, c)| s / c).collect();
    let mut ss = vec![0.0; nl];
    for (&c, &v) in codes.iter().zip(z) {
        let x = v - mean[c as usize];
        ss[c as usize] += x * x;
    }
    let norm: Vec<f64> = (0..nl)
        .map(|l| {
            let n = ss[l].sqrt();
            if n > 1e-12 * mean[l].abs().max(1.0) {
                n
            } else {
                0.0
            }
        })
        .collect();
    let u = codes
        .iter()
        .zip(z)
        .map(|(&c, &v)| {
            let l = c as usize;
            if norm[l] > 0.0 {
                (v - mean[l]) / norm[l]
            } else {
                0.0
            }
        })
        .collect();
    (u, mean, norm)
}

/// Start offsets of keys, from per-key counts.
fn offsets_of(counts: impl Iterator<Item = usize>, n: usize) -> Vec<usize> {
    let mut p = Vec::with_capacity(n + 1);
    p.push(0);
    let mut s = 0;
    for c in counts {
        s += c;
        p.push(s);
    }
    p
}

/// The reduced system S = A_rᵀA_r, A_r = (I − P_e) D_k, from the panel; observations by worker.
struct Sys {
    nw: usize,
    nf: usize,
    ny: usize,
    n: usize,
    nobs: usize,
    wptr: Vec<usize>,
    /// Worker ranges whose observations make a parallel chunk.
    chunks: Vec<(usize, usize)>,
    f: Vec<u32>,
    y: Vec<u32>,
    uf: Vec<f64>,
    uw: Vec<f64>,
    dinv: Vec<[f64; 2]>,
    fptr: Vec<usize>,
    fobs: Vec<u32>,
    /// Per (firm, worker): [Σ1, Σuf, Σuw, Σuw·uf] over their shared observations.
    fw_ptr: Vec<usize>,
    fw_w: Vec<u32>,
    fw_m: Vec<[f64; 4]>,
    wf_ptr: Vec<usize>,
    wf_f: Vec<u32>,
    wf_m: Vec<[f64; 4]>,
    /// Per firm G_kk block: [Σ1, Σuf, Σuf²].
    g: Vec<[f64; 3]>,
    fmean: Vec<f64>,
    fnorm: Vec<f64>,
    d: Vec<f64>,
    s_is: Vec<f64>,
    live: Vec<bool>,
}

impl Sys {
    fn new(w: &[u32], f: &[u32], y: &[u32], wz: &[f64], fz: &[f64]) -> Self {
        let nobs = w.len();
        let nw = *w.iter().max().unwrap() as usize + 1;
        let nf = *f.iter().max().unwrap() as usize + 1;
        let ny = *y.iter().max().unwrap() as usize + 1;
        let n = 2 * nf + ny;
        let (uw_c, _, _) = orth(w, wz, nw);
        let (uf_c, fmean, fnorm) = orth(f, fz, nf);
        let mut cw = vec![0usize; nw];
        w.iter().for_each(|&x| cw[x as usize] += 1);
        let wptr = offsets_of(cw.into_iter(), nw);
        let mut next = wptr.clone();
        let mut perm = vec![0u32; nobs];
        for i in 0..nobs {
            let k = w[i] as usize;
            perm[next[k]] = i as u32;
            next[k] += 1;
        }
        drop(next);
        let fs: Vec<u32> = perm.iter().map(|&i| f[i as usize]).collect();
        let ys: Vec<u32> = perm.iter().map(|&i| y[i as usize]).collect();
        let uf: Vec<f64> = perm.iter().map(|&i| uf_c[i as usize]).collect();
        let uw: Vec<f64> = perm.iter().map(|&i| uw_c[i as usize]).collect();
        drop((uf_c, uw_c, perm));
        let mut chunks = Vec::new();
        let mut start = 0;
        for k in 0..nw {
            if wptr[k + 1] - wptr[start] >= 1 << 14 {
                chunks.push((start, k + 1));
                start = k + 1;
            }
        }
        if start < nw {
            chunks.push((start, nw));
        }
        let dinv: Vec<[f64; 2]> = (0..nw)
            .into_par_iter()
            .map(|k| {
                let r = wptr[k]..wptr[k + 1];
                let c = r.len() as f64;
                let s: f64 = uw[r].iter().map(|u| u * u).sum();
                [
                    if c > 1e-12 { 1.0 / c } else { 0.0 },
                    if s > 1e-12 { 1.0 / s } else { 0.0 },
                ]
            })
            .collect();
        // worker → firms with moments
        let per_worker: Vec<Vec<(u32, [f64; 4])>> = (0..nw)
            .into_par_iter()
            .map(|k| {
                let mut v: Vec<(u32, [f64; 4])> = Vec::new();
                for i in wptr[k]..wptr[k + 1] {
                    let m = [1.0, uf[i], uw[i], uw[i] * uf[i]];
                    match v.iter_mut().find(|e| e.0 == fs[i]) {
                        Some(e) => (0..4).for_each(|j| e.1[j] += m[j]),
                        None => v.push((fs[i], m)),
                    }
                }
                v.sort_by_key(|e| e.0);
                v
            })
            .collect();
        let wf_ptr = offsets_of(per_worker.iter().map(Vec::len), nw);
        let (mut wf_f, mut wf_m) = (
            Vec::with_capacity(wf_ptr[nw]),
            Vec::with_capacity(wf_ptr[nw]),
        );
        for v in per_worker {
            for (g, m) in v {
                wf_f.push(g);
                wf_m.push(m);
            }
        }
        let mut cf = vec![0usize; nf];
        wf_f.iter().for_each(|&g| cf[g as usize] += 1);
        let fw_ptr = offsets_of(cf.into_iter(), nf);
        let mut next = fw_ptr.clone();
        let (mut fw_w, mut fw_m) = (vec![0u32; wf_f.len()], vec![[0.0; 4]; wf_f.len()]);
        for k in 0..nw {
            for e in wf_ptr[k]..wf_ptr[k + 1] {
                let g = wf_f[e] as usize;
                fw_w[next[g]] = k as u32;
                fw_m[next[g]] = wf_m[e];
                next[g] += 1;
            }
        }
        let mut cf = vec![0usize; nf];
        fs.iter().for_each(|&g| cf[g as usize] += 1);
        let fptr = offsets_of(cf.into_iter(), nf);
        let mut next = fptr.clone();
        let mut fobs = vec![0u32; nobs];
        for i in 0..nobs {
            let g = fs[i] as usize;
            fobs[next[g]] = i as u32;
            next[g] += 1;
        }
        drop(next);
        let g: Vec<[f64; 3]> = (0..nf)
            .into_par_iter()
            .map(|h| {
                let mut a = [0.0; 3];
                for &i in &fobs[fptr[h]..fptr[h + 1]] {
                    let u = uf[i as usize];
                    a[0] += 1.0;
                    a[1] += u;
                    a[2] += u * u;
                }
                a
            })
            .collect();
        let firm_diag: Vec<[f64; 3]> = (0..nf)
            .into_par_iter()
            .map(|h| {
                let (mut di, mut ds, mut dis) = (g[h][0], g[h][2], g[h][1]);
                for e in fw_ptr[h]..fw_ptr[h + 1] {
                    let (m, dv) = (fw_m[e], dinv[fw_w[e] as usize]);
                    di -= m[0] * m[0] * dv[0] + m[2] * m[2] * dv[1];
                    ds -= m[1] * m[1] * dv[0] + m[3] * m[3] * dv[1];
                    dis -= m[0] * m[1] * dv[0] + m[2] * m[3] * dv[1];
                }
                [di, ds, dis]
            })
            .collect();
        let year_diag = chunks
            .par_iter()
            .map(|&(w0, w1)| {
                let mut acc = vec![0.0; ny];
                let (mut c, mut u) = (vec![0.0; ny], vec![0.0; ny]);
                for k in w0..w1 {
                    for i in wptr[k]..wptr[k + 1] {
                        let t = ys[i] as usize;
                        acc[t] += 1.0;
                        c[t] += 1.0;
                        u[t] += uw[i];
                    }
                    for t in 0..ny {
                        if c[t] != 0.0 || u[t] != 0.0 {
                            acc[t] -= c[t] * c[t] * dinv[k][0] + u[t] * u[t] * dinv[k][1];
                            c[t] = 0.0;
                            u[t] = 0.0;
                        }
                    }
                }
                acc
            })
            .reduce(
                || vec![0.0; ny],
                |a, b| a.iter().zip(&b).map(|(x, y)| x + y).collect(),
            );
        let mut d = vec![0.0; n];
        let mut s_is = vec![0.0; nf];
        for h in 0..nf {
            d[h] = firm_diag[h][0];
            d[nf + h] = firm_diag[h][1];
            s_is[h] = firm_diag[h][2];
        }
        d[2 * nf..].copy_from_slice(&year_diag);
        let dmax = d.iter().cloned().fold(0.0, f64::max);
        let live = d.iter().map(|&x| x > 1e-12 * dmax).collect();
        Sys {
            nw,
            nf,
            ny,
            n,
            nobs,
            wptr,
            chunks,
            f: fs,
            y: ys,
            uf,
            uw,
            dinv,
            fptr,
            fobs,
            fw_ptr,
            fw_w,
            fw_m,
            wf_ptr,
            wf_f,
            wf_m,
            g,
            fmean,
            fnorm,
            d,
            s_is,
            live,
        }
    }

    /// Mutable observation slices, one per worker chunk.
    fn split<'a>(&self, u: &'a mut [f64]) -> Vec<&'a mut [f64]> {
        let mut out = Vec::with_capacity(self.chunks.len());
        let mut rest = u;
        for &(w0, w1) in &self.chunks {
            let (a, b) = rest.split_at_mut(self.wptr[w1] - self.wptr[w0]);
            out.push(a);
            rest = b;
        }
        out
    }

    /// u = A_r x (observations by worker).
    fn a_mul(&self, x: &[f64], u: &mut [f64]) {
        let nf = self.nf;
        let parts = self.split(u);
        parts
            .into_par_iter()
            .zip(&self.chunks)
            .for_each(|(part, &(w0, w1))| {
                let base = self.wptr[w0];
                for k in w0..w1 {
                    let (lo, hi) = (self.wptr[k], self.wptr[k + 1]);
                    let (mut s0, mut s1) = (0.0, 0.0);
                    for i in lo..hi {
                        let g = self.f[i] as usize;
                        let v = x[g] + self.uf[i] * x[nf + g] + x[2 * nf + self.y[i] as usize];
                        part[i - base] = v;
                        s0 += v;
                        s1 += self.uw[i] * v;
                    }
                    let (a, b) = (s0 * self.dinv[k][0], s1 * self.dinv[k][1]);
                    for i in lo..hi {
                        part[i - base] -= a + self.uw[i] * b;
                    }
                }
            });
    }

    /// u ← (I − P_e) u.
    fn proj(&self, u: &mut [f64]) {
        let parts = self.split(u);
        parts
            .into_par_iter()
            .zip(&self.chunks)
            .for_each(|(part, &(w0, w1))| {
                let base = self.wptr[w0];
                for k in w0..w1 {
                    let (lo, hi) = (self.wptr[k], self.wptr[k + 1]);
                    let (mut s0, mut s1) = (0.0, 0.0);
                    for i in lo..hi {
                        s0 += part[i - base];
                        s1 += self.uw[i] * part[i - base];
                    }
                    let (a, b) = (s0 * self.dinv[k][0], s1 * self.dinv[k][1]);
                    for i in lo..hi {
                        part[i - base] -= a + self.uw[i] * b;
                    }
                }
            });
    }

    /// out = mask(D_kᵀ p) for p already in range(I − P_e).
    fn dt_mul(&self, p: &[f64], out: &mut [f64]) {
        let nf = self.nf;
        let firm: Vec<(f64, f64)> = (0..nf)
            .into_par_iter()
            .map(|h| {
                let (mut a, mut b) = (0.0, 0.0);
                for &i in &self.fobs[self.fptr[h]..self.fptr[h + 1]] {
                    a += p[i as usize];
                    b += self.uf[i as usize] * p[i as usize];
                }
                (a, b)
            })
            .collect();
        let years = self
            .chunks
            .par_iter()
            .map(|&(w0, w1)| {
                let mut acc = vec![0.0; self.ny];
                for i in self.wptr[w0]..self.wptr[w1] {
                    acc[self.y[i] as usize] += p[i];
                }
                acc
            })
            .reduce(
                || vec![0.0; self.ny],
                |a, b| a.iter().zip(&b).map(|(x, y)| x + y).collect(),
            );
        for h in 0..nf {
            out[h] = firm[h].0;
            out[nf + h] = firm[h].1;
        }
        out[2 * nf..].copy_from_slice(&years);
        for (o, &l) in out.iter_mut().zip(&self.live) {
            if !l {
                *o = 0.0;
            }
        }
    }

    /// out = mask(A_rᵀ u).
    fn at_mul(&self, u: &[f64], out: &mut [f64]) {
        let mut p = u.to_vec();
        self.proj(&mut p);
        self.dt_mul(&p, out);
    }

    fn s_mul(&self, x: &[f64], out: &mut [f64]) {
        let mut u = vec![0.0; self.nobs];
        self.a_mul(x, &mut u);
        self.dt_mul(&u, out);
    }
}

/// Thread scratch for local products S z.
struct Scratch {
    zd: Vec<f64>,
    acc: Vec<f64>,
    mark: Vec<bool>,
    touched: Vec<u32>,
    wstamp: Vec<u32>,
    stamp: u32,
    workers: Vec<u32>,
}

impl Scratch {
    fn new(s: &Sys) -> Self {
        Scratch {
            zd: vec![0.0; s.n],
            acc: vec![0.0; s.n],
            mark: vec![false; s.n],
            touched: Vec::new(),
            wstamp: vec![0; s.nw],
            stamp: 0,
            workers: Vec::new(),
        }
    }
}

/// (S z) on live rows, z supported on firm dofs only: through the workers that touch it.
fn s_local(s: &Sys, rows: &[u32], vals: &[f64], sc: &mut Scratch) -> Vec<(u32, f64)> {
    let nf = s.nf;
    sc.stamp += 1;
    sc.workers.clear();
    for (&r, &v) in rows.iter().zip(vals) {
        debug_assert!((r as usize) < 2 * nf);
        sc.zd[r as usize] = v;
        let g = r as usize % nf;
        for e in s.fw_ptr[g]..s.fw_ptr[g + 1] {
            let w = s.fw_w[e];
            if sc.wstamp[w as usize] != sc.stamp {
                sc.wstamp[w as usize] = sc.stamp;
                sc.workers.push(w);
            }
        }
    }
    let mut buf: Vec<f64> = Vec::new();
    for wi in 0..sc.workers.len() {
        let k = sc.workers[wi] as usize;
        let (lo, hi) = (s.wptr[k], s.wptr[k + 1]);
        buf.clear();
        let (mut s0, mut s1) = (0.0, 0.0);
        for i in lo..hi {
            let g = s.f[i] as usize;
            let v = sc.zd[g] + s.uf[i] * sc.zd[nf + g];
            buf.push(v);
            s0 += v;
            s1 += s.uw[i] * v;
        }
        let (a, b) = (s0 * s.dinv[k][0], s1 * s.dinv[k][1]);
        for i in lo..hi {
            let p = buf[i - lo] - a - s.uw[i] * b;
            let g = s.f[i] as usize;
            for (r, val) in [(g, p), (nf + g, s.uf[i] * p), (2 * nf + s.y[i] as usize, p)] {
                if !sc.mark[r] {
                    sc.mark[r] = true;
                    sc.touched.push(r as u32);
                }
                sc.acc[r] += val;
            }
        }
    }
    sc.touched.sort_unstable();
    let mut out = Vec::with_capacity(sc.touched.len());
    for &r in &sc.touched {
        let r = r as usize;
        if s.live[r] && sc.acc[r] != 0.0 {
            out.push((r as u32, sc.acc[r]));
        }
        sc.acc[r] = 0.0;
        sc.mark[r] = false;
    }
    sc.touched.clear();
    for &r in rows {
        sc.zd[r as usize] = 0.0;
    }
    out
}

fn eigh(a: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    let n = a.nrows();
    let sym = Mat::from_fn(n, n, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]));
    let e = sym.self_adjoint_eigen(Side::Lower).expect("eigh");
    let s = e.S().column_vector();
    ((0..n).map(|i| s[i]).collect(), e.U().to_owned())
}

/// Pseudo-inverse of a symmetric matrix, |λ| ≤ rcond·max|λ| dropped (numpy pinv, hermitian).
fn pinv_sym(a: &Mat<f64>, rcond: f64) -> Mat<f64> {
    let n = a.nrows();
    if n == 0 {
        return Mat::zeros(0, 0);
    }
    let (s, u) = eigh(a);
    let smax = s.iter().fold(0.0f64, |m, &x| m.max(x.abs()));
    let keep: Vec<usize> = (0..n).filter(|&k| s[k].abs() > rcond * smax).collect();
    Mat::from_fn(n, n, |i, j| {
        keep.iter().map(|&k| u[(i, k)] * u[(j, k)] / s[k]).sum()
    })
}

/// 2×2 symmetric pseudo-inverse with the harness's cut (λ > 1e-13·λmax).
fn pinv2(a: f64, b: f64, c: f64) -> [[f64; 2]; 2] {
    let (m, h) = (0.5 * (a + c), (0.25 * (a - c) * (a - c) + b * b).sqrt());
    let (l1, l2) = (m + h, m - h); // l1 ≥ l2
    let cut = 1e-13 * l1.max(1e-300);
    if l1 <= cut {
        return [[0.0; 2]; 2];
    }
    if l2 > cut {
        let det = a * c - b * b;
        return [[c / det, -b / det], [-b / det, a / det]];
    }
    // eigenvector of l1
    let (mut vx, mut vy) = if b.abs() > 0.0 {
        (b, l1 - a)
    } else if a >= c {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let nv = (vx * vx + vy * vy).sqrt();
    vx /= nv;
    vy /= nv;
    [[vx * vx / l1, vx * vy / l1], [vx * vy / l1, vy * vy / l1]]
}

struct Columns {
    rows: Vec<Vec<u32>>,
    vals: Vec<Vec<f64>>,
    /// Whether S z needs the full product (years or component-wide support).
    dense: Vec<bool>,
}

impl Columns {
    fn push(&mut self, r: Vec<u32>, v: Vec<f64>, dense: bool) {
        self.rows.push(r);
        self.vals.push(v);
        self.dense.push(dense);
    }
}

/// Union-find with path halving.
fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        p[x as usize] = p[p[x as usize] as usize];
        x = p[x as usize];
    }
    x
}

/// Component label per firm (label = smallest firm index) from an adjacency.
fn components(adj: &[Vec<(u32, f64)>], keep: impl Fn(f64) -> bool) -> Vec<u32> {
    let nf = adj.len();
    let mut p: Vec<u32> = (0..nf as u32).collect();
    for g in 0..nf {
        for &(h, st) in &adj[g] {
            if keep(st) {
                let (a, b) = (find(&mut p, g as u32), find(&mut p, h));
                if a != b {
                    let (lo, hi) = (a.min(b), a.max(b));
                    p[hi as usize] = lo;
                }
            }
        }
    }
    (0..nf as u32).map(|g| find(&mut p, g)).collect()
}

struct Sparse {
    m: usize,
    cptr: Vec<usize>,
    crow: Vec<u32>,
    cval: Vec<f64>,
    rows: Vec<u32>,
    rptr: Vec<usize>,
    rcol: Vec<u32>,
    rval: Vec<f64>,
}

impl Sparse {
    fn from_cols(n: usize, cols: Vec<Vec<(u32, f64)>>) -> Self {
        let m = cols.len();
        let cptr = offsets_of(cols.iter().map(Vec::len), m);
        let nnz = cptr[m];
        let (mut crow, mut cval) = (Vec::with_capacity(nnz), Vec::with_capacity(nnz));
        for c in cols {
            for (r, v) in c {
                crow.push(r);
                cval.push(v);
            }
        }
        let mut cnt = vec![0usize; n];
        crow.iter().for_each(|&r| cnt[r as usize] += 1);
        let full = offsets_of(cnt.into_iter(), n);
        let mut next = full.clone();
        let (mut rcol, mut rval) = (vec![0u32; nnz], vec![0.0; nnz]);
        for j in 0..m {
            for k in cptr[j]..cptr[j + 1] {
                let r = crow[k] as usize;
                rcol[next[r]] = j as u32;
                rval[next[r]] = cval[k];
                next[r] += 1;
            }
        }
        let rows: Vec<u32> = (0..n as u32)
            .filter(|&r| full[r as usize + 1] > full[r as usize])
            .collect();
        let rptr = rows
            .iter()
            .map(|&r| full[r as usize])
            .chain([nnz])
            .collect();
        Sparse {
            m,
            cptr,
            crow,
            cval,
            rows,
            rptr,
            rcol,
            rval,
        }
    }
    fn nnz(&self) -> usize {
        self.crow.len()
    }
    fn t_mul(&self, x: &[f64], out: &mut [f64]) {
        out.par_iter_mut()
            .enumerate()
            .with_min_len(512)
            .for_each(|(j, o)| {
                *o = (self.cptr[j]..self.cptr[j + 1])
                    .map(|k| self.cval[k] * x[self.crow[k] as usize])
                    .sum();
            });
    }
    /// out += alpha M c, rows in parallel (row lists are disjoint).
    fn mul_add(&self, c: &[f64], alpha: f64, out: &mut [f64]) {
        let vals: Vec<f64> = (0..self.rows.len())
            .into_par_iter()
            .with_min_len(1024)
            .map(|i| {
                (self.rptr[i]..self.rptr[i + 1])
                    .map(|k| self.rval[k] * c[self.rcol[k] as usize])
                    .sum()
            })
            .collect();
        for (i, &r) in self.rows.iter().enumerate() {
            out[r as usize] += alpha * vals[i];
        }
    }
    /// Row r's (column, value) pairs.
    fn row(&self, r: u32) -> (&[u32], &[f64]) {
        match self.rows.binary_search(&r) {
            Ok(i) => (
                &self.rcol[self.rptr[i]..self.rptr[i + 1]],
                &self.rval[self.rptr[i]..self.rptr[i + 1]],
            ),
            Err(_) => (&[], &[]),
        }
    }
}

/// Sparse LDLᵀ of S₀ at unit diagonal, AMD, null pivots regularized away (within's CoarseFactor).
struct Factor {
    symbolic: SymbolicCholesky<u32>,
    l: Vec<f64>,
    scale: Vec<f64>,
}

impl Factor {
    fn new(dim: usize, mut lower: Vec<(u32, u32, f64)>, null_pivot: f64) -> Self {
        lower.par_sort_unstable_by_key(|e| (e.0, e.1));
        let mut diag = vec![0.0; dim];
        for &(c, r, v) in &lower {
            if c == r {
                diag[c as usize] = v;
            }
        }
        let scale: Vec<f64> = diag
            .iter()
            .map(|&d| if d > 0.0 { d.sqrt().recip() } else { 1.0 })
            .collect();
        let mut dmax = 0.0f64;
        let mut cnt = vec![0usize; dim];
        let (mut ri, mut vals) = (
            Vec::with_capacity(lower.len()),
            Vec::with_capacity(lower.len()),
        );
        for (c, r, v) in lower {
            let v = v * scale[c as usize] * scale[r as usize];
            if c == r {
                dmax = dmax.max(v);
            }
            cnt[c as usize] += 1;
            ri.push(r);
            vals.push(v);
        }
        let cp: Vec<u32> = offsets_of(cnt.into_iter(), dim)
            .into_iter()
            .map(|k| k as u32)
            .collect();
        let pattern = SymbolicSparseColMat::new_checked(dim, dim, cp, None, ri);
        let matrix = SparseColMat::new(pattern, vals);
        let symbolic = factorize_symbolic_cholesky(
            matrix.symbolic(),
            Side::Lower,
            SymmetricOrdering::Amd,
            CholeskySymbolicParams::default(),
        )
        .expect("symbolic");
        let signs = vec![1i8; dim];
        let reg = LdltRegularization {
            dynamic_regularization_signs: Some(&signs),
            dynamic_regularization_delta: dmax / f64::EPSILON,
            dynamic_regularization_epsilon: null_pivot * dmax,
        };
        let mut l = vec![0.0; symbolic.len_val()];
        let mut mem = MemBuffer::new(
            symbolic.factorize_numeric_ldlt_scratch::<f64>(Par::Seq, Default::default()),
        );
        symbolic
            .factorize_numeric_ldlt(
                &mut l,
                matrix.as_ref(),
                Side::Lower,
                reg,
                Par::Seq,
                MemStack::new(&mut mem),
                Default::default(),
            )
            .expect("numeric");
        assert!(l.iter().all(|v| v.is_finite()), "factor overflow");
        Factor { symbolic, l, scale }
    }
    fn solve(&self, v: &mut [f64]) {
        let dim = self.scale.len();
        let mut x: Vec<f64> = v.iter().zip(&self.scale).map(|(a, s)| a * s).collect();
        let mut mem = MemBuffer::new(self.symbolic.solve_in_place_scratch::<f64>(1, Par::Seq));
        LdltRef::new(&self.symbolic, &self.l).solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut x, dim, 1),
            Par::Seq,
            MemStack::new(&mut mem),
        );
        for ((v, x), s) in v.iter_mut().zip(&x).zip(&self.scale) {
            *v = x * s;
        }
    }
}

/// One-level map M1 = sc B sc + wl L wl on the live dofs.
struct OneLevel<'a> {
    s: &'a Sys,
    /// within's Schwarz; `None`: the level blocks alone (block Jacobi).
    b: Option<&'a within::Preconditioner>,
    sc: Vec<f64>,
    wl: Vec<f64>,
    lb: Vec<[[f64; 2]; 2]>,
    yb: Vec<f64>,
}

impl OneLevel<'_> {
    fn apply(&self, x: &[f64], out: &mut [f64]) {
        let (s, nf) = (self.s, self.s.nf);
        match self.b {
            Some(b) => {
                let xs: Vec<f64> = (0..s.n)
                    .map(|i| if s.live[i] { self.sc[i] * x[i] } else { 0.0 })
                    .collect();
                b.apply(&xs, out).expect("schwarz apply");
                for i in 0..s.n {
                    out[i] *= self.sc[i];
                }
            }
            None => out.iter_mut().for_each(|o| *o = 0.0),
        }
        for h in 0..nf {
            let (xi, xl) = (
                if s.live[h] { self.wl[h] * x[h] } else { 0.0 },
                if s.live[nf + h] {
                    self.wl[nf + h] * x[nf + h]
                } else {
                    0.0
                },
            );
            let l = &self.lb[h];
            out[h] += self.wl[h] * (l[0][0] * xi + l[0][1] * xl);
            out[nf + h] += self.wl[nf + h] * (l[1][0] * xi + l[1][1] * xl);
        }
        for t in 0..s.ny {
            let i = 2 * nf + t;
            out[i] += self.wl[i] * self.yb[t] * self.wl[i] * x[i];
        }
        for i in 0..s.n {
            if !s.live[i] {
                out[i] = 0.0;
            }
        }
    }
}

/// SZ: sparse local columns, plus the global columns (years, component gauges) held dense.
struct SzStore {
    sparse: Sparse,
    /// (coarse column, S z over all n rows).
    dense: Vec<(usize, Vec<f64>)>,
}

impl SzStore {
    fn mul_add(&self, c: &[f64], alpha: f64, out: &mut [f64]) {
        self.sparse.mul_add(c, alpha, out);
        for (j, col) in &self.dense {
            let a = alpha * c[*j];
            out.par_iter_mut()
                .zip(col.par_iter())
                .for_each(|(o, v)| *o += a * v);
        }
    }
    fn t_mul(&self, y: &[f64], out: &mut [f64]) {
        self.sparse.t_mul(y, out);
        for (j, col) in &self.dense {
            out[*j] = col.par_iter().zip(y.par_iter()).map(|(v, y)| v * y).sum();
        }
    }
}

struct TwoLevel<'a> {
    one: &'a OneLevel<'a>,
    z: Sparse,
    /// `None`: additive correction M1 + Q, SZ dropped after S₀.
    sz: Option<SzStore>,
    factor: Factor,
}

impl TwoLevel<'_> {
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        let m = self.z.m;
        let mut c = vec![0.0; m];
        self.z.t_mul(x, &mut c);
        self.factor.solve(&mut c);
        let Some(sz) = &self.sz else {
            self.one.apply(x, y);
            self.z.mul_add(&c, 1.0, y);
            return;
        };
        let mut t = x.to_vec();
        sz.mul_add(&c, -1.0, &mut t);
        self.one.apply(&t, y);
        let mut d = vec![0.0; m];
        sz.t_mul(y, &mut d);
        self.factor.solve(&mut d);
        for (c, d) in c.iter_mut().zip(&d) {
            *c -= d;
        }
        self.z.mul_add(&c, 1.0, y);
    }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Preconditioned LSMR on A_r (the harness's), stopping on ‖A_rᵀ(b − A_r x)‖/‖A_rᵀ b‖.
fn lsmr(s: &Sys, yv: &[f64], m: &dyn Fn(&[f64], &mut [f64]), maxit: usize) -> String {
    let n = s.n;
    let mut u0 = yv.to_vec();
    s.proj(&mut u0);
    let mut b = vec![0.0; n];
    s.dt_mul(&u0, &mut b);
    let nb = norm(&b);
    let beta0 = norm(&u0);
    let mut u: Vec<f64> = u0.iter().map(|x| x / beta0).collect();
    let mut pv = vec![0.0; n];
    s.at_mul(&u, &mut pv);
    let mut vt = vec![0.0; n];
    m(&pv, &mut vt);
    let mut alpha = dot(&pv, &vt).sqrt();
    let mut v: Vec<f64> = vt.iter().map(|x| x / alpha).collect();
    let mut q: Vec<f64> = pv.iter().map(|x| x / alpha).collect();
    let (mut zetabar, mut alphabar, mut rho, mut rhobar, mut cbar, mut sbar) =
        (alpha * beta0, alpha, 1.0f64, 1.0f64, 1.0f64, 0.0f64);
    let (mut h, mut hbar, mut x) = (v.clone(), vec![0.0; n], vec![0.0; n]);
    let (mut hits, mut best) = ([0usize; 4], (1.0f64, 0usize));
    let tols = [1e-5, 1e-6, 1e-7, 1e-8];
    let mut av = vec![0.0; s.nobs];
    let mut r = vec![0.0; s.nobs];
    let mut ar = vec![0.0; n];
    for it in 1..=maxit {
        s.a_mul(&v, &mut av);
        let mut beta = 0.0;
        for i in 0..s.nobs {
            u[i] = av[i] - alpha * u[i];
            beta += u[i] * u[i];
        }
        beta = beta.sqrt();
        u.iter_mut().for_each(|x| *x /= beta);
        s.at_mul(&u, &mut pv);
        for i in 0..n {
            pv[i] -= beta * q[i];
        }
        m(&pv, &mut vt);
        alpha = dot(&pv, &vt).max(0.0).sqrt();
        if alpha == 0.0 {
            break;
        }
        for i in 0..n {
            v[i] = vt[i] / alpha;
            q[i] = pv[i] / alpha;
        }
        let rhoold = rho;
        rho = alphabar.hypot(beta);
        let (c_, s_) = (alphabar / rho, beta / rho);
        let thetanew = s_ * alpha;
        alphabar = c_ * alpha;
        let rhobarold = rhobar;
        let thetabar = sbar * rho;
        let rhotemp = cbar * rho;
        rhobar = rhotemp.hypot(thetanew);
        cbar = rhotemp / rhobar;
        sbar = thetanew / rhobar;
        let zeta = cbar * zetabar;
        zetabar = -sbar * zetabar;
        let f1 = thetabar * rho / (rhoold * rhobarold);
        let f2 = zeta / (rho * rhobar);
        let f3 = thetanew / rho;
        for i in 0..n {
            hbar[i] = h[i] - f1 * hbar[i];
            x[i] += f2 * hbar[i];
            h[i] = v[i] - f3 * h[i];
        }
        s.a_mul(&x, &mut r);
        for i in 0..s.nobs {
            r[i] = u0[i] - r[i];
        }
        s.at_mul(&r, &mut ar);
        let rel = norm(&ar) / nb;
        if rel < best.0 {
            best = (rel, it);
        }
        for (k, &t) in tols.iter().enumerate() {
            if rel <= t && hits[k] == 0 {
                hits[k] = it;
            }
        }
        if rel <= 1e-8 {
            break;
        }
    }
    let fmt: Vec<String> = hits
        .iter()
        .map(|&h| {
            if h > 0 {
                h.to_string()
            } else {
                format!(">{maxit}")
            }
        })
        .collect();
    format!(
        "{}  [min rel {:.1e} at {}]",
        fmt.join(" / "),
        best.0,
        best.1
    )
}

fn main() {
    let dir = std::env::args().nth(1).expect("panel dir");
    let (theta, tau, cap) = (env_f("THETA", 0.5), env_f("TAU", 1e-2), env_u("CAP", 64));
    let (null_piv, znull) = (env_f("NULLPIV", 1e-11), env_f("ZNULL", 1e-13));
    let maxit = env_u("MAXIT", 3000);
    let mut clock = Clock(Instant::now());
    let t_all = Instant::now();
    let w = read_u32(&format!("{dir}/w.u32"));
    let f = read_u32(&format!("{dir}/f.u32"));
    let y = read_u32(&format!("{dir}/y.u32"));
    let wz = read_f64(&format!("{dir}/wz.f64"));
    let fz = read_f64(&format!("{dir}/fz.f64"));
    let resp = read_f64(&format!("{dir}/resp.f64"));
    clock.lap("read panel");

    let levels_only = std::env::var("ONE").is_ok_and(|v| v == "levels");
    let additive = std::env::var("MODE").is_ok_and(|v| v == "additive");
    let dense_sz = std::env::var("DENSESZ").is_ok_and(|v| v == "1");
    let solver = (!levels_only).then(|| {
        let design = Design::new([
            Effect::new(&w, true, [&wz[..]]).unwrap(),
            Effect::new(&f, true, [&fz[..]]).unwrap(),
            Effect::new(&y, true, std::iter::empty::<&[f64]>()).unwrap(),
        ])
        .unwrap();
        Solver::new(
            design,
            None,
            &PreconditionerConfig::Schwarz(Schwarz::default()),
        )
        .expect("solver")
    });
    let t_schwarz = clock.lap("within Schwarz solver build (baseline)");
    let pre = solver
        .as_ref()
        .map(|s| s.preconditioner().expect("schwarz map"));

    let s = Sys::new(&w, &f, &y, &wz, &fz);
    let (nf, n) = (s.nf, s.n);
    if let Some(pre) = pre {
        assert_eq!(
            pre.nrows(),
            n,
            "within's kept unknowns are [firm int, firm slope, years]"
        );
    }
    let mut yv = vec![0.0; s.nobs];
    {
        let mut next = s.wptr.clone();
        for i in 0..s.nobs {
            let k = w[i] as usize;
            yv[next[k]] = resp[i];
            next[k] += 1;
        }
    }
    drop(resp); // the solver borrows the rest
    let nlive = s.live.iter().filter(|&&l| l).count();
    eprintln!(
        "  N {} workers {} firms {} years {} unknowns {} live {} (firm-worker pairs {})",
        s.nobs,
        s.nw,
        nf,
        s.ny,
        n,
        nlive,
        s.fw_w.len()
    );
    let t_sys = clock.lap("spike system (harness side: sorted panel, moments, diag S)");

    // one-level map
    let mut sc = vec![(3.0f64 / 4.0).sqrt(); n];
    let mut wl = vec![0.5f64; n];
    for i in 2 * nf..n {
        sc[i] = (4.0f64 / 5.0).sqrt();
        wl[i] = 1.0 / 5.0f64.sqrt();
    }
    if levels_only {
        sc.iter_mut().for_each(|v| *v = 0.0);
        wl.iter_mut().for_each(|v| *v = 1.0);
    }
    let lb: Vec<[[f64; 2]; 2]> = (0..nf)
        .map(|h| {
            let (li, ls) = (s.live[h] as u8 as f64, s.live[nf + h] as u8 as f64);
            pinv2(s.d[h] * li, s.s_is[h] * li * ls, s.d[nf + h] * ls)
        })
        .collect();
    let yb: Vec<f64> = (0..s.ny)
        .map(|t| {
            if s.live[2 * nf + t] {
                1.0 / s.d[2 * nf + t]
            } else {
                0.0
            }
        })
        .collect();
    let one = OneLevel {
        s: &s,
        b: pre,
        sc,
        wl,
        lb,
        yb,
    };

    let t_build = Instant::now();
    // θmax(M1 S) by power iteration
    let lanczos = std::env::var("TMAXMODE").map_or(true, |v| v != "power");
    let tmaxit = env_u("TMAXIT", if lanczos { 12 } else { 40 });
    let mut v: Vec<f64> = (0..n)
        .map(|i| {
            if s.live[i] {
                ((i as f64 * 0.618_033_988_7).fract() - 0.5) * 2.0
            } else {
                0.0
            }
        })
        .collect();
    let mut tmax = 1.5;
    let (mut sv, mut mv) = (vec![0.0; n], vec![0.0; n]);
    if let Ok(t) = std::env::var("TMAX") {
        tmax = t.parse().unwrap();
    } else if lanczos {
        // Lanczos on M1 S, self-adjoint in ⟨x, y⟩_S: one S and one M1 apply per step
        s.s_mul(&v, &mut sv);
        let nv = dot(&v, &sv).sqrt();
        v.iter_mut().for_each(|x| *x /= nv);
        sv.iter_mut().for_each(|x| *x /= nv);
        let (mut al, mut be) = (Vec::new(), Vec::new());
        let mut vprev = vec![0.0; n];
        let mut bprev = 0.0;
        for _ in 0..tmaxit {
            one.apply(&sv, &mut mv); // u = M1 S v
            let a = dot(&mv, &sv);
            for i in 0..n {
                mv[i] -= a * v[i] + bprev * vprev[i];
            }
            al.push(a);
            let mut su = vec![0.0; n];
            s.s_mul(&mv, &mut su);
            let b = dot(&mv, &su).max(0.0).sqrt();
            if !(b > 1e-14 * a.abs()) {
                break;
            }
            be.push(b);
            vprev = std::mem::replace(&mut v, mv.iter().map(|x| x / b).collect());
            sv = su.iter().map(|x| x / b).collect();
            bprev = b;
        }
        let k = al.len();
        let t = Mat::from_fn(k, k, |i, j| {
            if i == j {
                al[i]
            } else if i + 1 == j || j + 1 == i {
                be[i.min(j)]
            } else {
                0.0
            }
        });
        tmax = eigh(&t).0[k - 1];
    } else {
        for _ in 0..tmaxit {
            s.s_mul(&v, &mut sv);
            one.apply(&sv, &mut mv);
            tmax = norm(&mv) / norm(&v);
            let nm = norm(&mv);
            v.iter_mut().zip(&mv).for_each(|(a, b)| *a = b / nm);
        }
    }
    drop((v, sv, mv));
    let t_tmax = clock.lap(&format!(
        "θmax(M1 S) ≈ {tmax:.3} ({tmaxit} {} steps)",
        if lanczos { "Lanczos" } else { "power" }
    ));

    // strength graph: s_gh = Σ over live channel pairs |S| / √(d d)
    let adj: Vec<Vec<(u32, f64)>> = (0..nf)
        .into_par_iter()
        .with_min_len(256)
        .map_init(
            || (vec![[0.0f64; 4]; nf], vec![false; nf], Vec::<u32>::new()),
            |(acc, mark, touched), g| {
                for e in s.fw_ptr[g]..s.fw_ptr[g + 1] {
                    let (wk, mg) = (s.fw_w[e] as usize, s.fw_m[e]);
                    let dv = s.dinv[wk];
                    for e2 in s.wf_ptr[wk]..s.wf_ptr[wk + 1] {
                        let h = s.wf_f[e2] as usize;
                        if h == g {
                            continue;
                        }
                        let mh = s.wf_m[e2];
                        if !mark[h] {
                            mark[h] = true;
                            touched.push(h as u32);
                        }
                        for c in 0..2 {
                            for c2 in 0..2 {
                                acc[h][2 * c + c2] +=
                                    dv[0] * mg[c] * mh[c2] + dv[1] * mg[2 + c] * mh[2 + c2];
                            }
                        }
                    }
                }
                touched.sort_unstable();
                let mut out = Vec::with_capacity(touched.len());
                for &h in touched.iter() {
                    let h = h as usize;
                    let mut st = 0.0;
                    for c in 0..2 {
                        for c2 in 0..2 {
                            let (i, j) = (c * nf + g, c2 * nf + h);
                            if s.live[i] && s.live[j] {
                                st += acc[h][2 * c + c2].abs() / (s.d[i] * s.d[j]).sqrt();
                            }
                        }
                    }
                    if st > 0.0 {
                        out.push((h as u32, st));
                    }
                    acc[h] = [0.0; 4];
                    mark[h] = false;
                }
                touched.clear();
                out
            },
        )
        .collect();
    let n_edges: usize = adj.iter().map(Vec::len).sum();
    let cc = components(&adj, |_| true);
    let mut csize = vec![0usize; nf];
    cc.iter().for_each(|&c| csize[c as usize] += 1);
    let small = |g: usize| csize[cc[g] as usize] <= cap;
    let strong: Vec<Vec<u32>> = adj
        .iter()
        .map(|a| a.iter().filter(|e| e.1 > theta).map(|e| e.0).collect())
        .collect();
    drop(adj);
    let strong_adj: Vec<Vec<(u32, f64)>> = strong
        .iter()
        .map(|a| a.iter().map(|&h| (h, 1.0)).collect())
        .collect();
    let scc = components(&strong_adj, |_| true);
    drop(strong_adj);
    let mut ssize = vec![0usize; nf];
    scc.iter().for_each(|&c| ssize[c as usize] += 1);
    let t_graph = clock.lap(&format!(
        "strength graph: {n_edges} directed edges; components {}, largest {}",
        csize.iter().filter(|&&c| c > 0).count(),
        csize.iter().max().unwrap()
    ));

    // strong windows: BFS chunks of strong components, CAP firms, plus their strong ring
    let mut order: Vec<u32> = (0..nf as u32).collect();
    order.sort_by_key(|&g| (scc[g as usize], g)); // label = smallest firm index: scipy's order
    let mut assigned = vec![false; nf];
    let mut windows: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    for &g in &order {
        let g = g as usize;
        if assigned[g] || ssize[scc[g] as usize] < 2 || small(g) {
            continue;
        }
        let (mut core, mut frontier) = (vec![g as u32], vec![g as u32]);
        assigned[g] = true;
        while !frontier.is_empty() && core.len() < cap {
            let mut nxt = Vec::new();
            for &x in &frontier {
                for &z in &strong[x as usize] {
                    if !assigned[z as usize] && core.len() < cap {
                        assigned[z as usize] = true;
                        core.push(z);
                        nxt.push(z);
                    }
                }
            }
            frontier = nxt;
        }
        let mut firms: Vec<u32> = core
            .iter()
            .flat_map(|&x| strong[x as usize].iter().copied())
            .chain(core.iter().copied())
            .collect();
        firms.sort_unstable();
        firms.dedup();
        windows.push((core, firms));
    }
    drop((order, assigned));
    let wmax = windows.iter().map(|w| w.1.len()).max().unwrap_or(0);
    let wmean =
        windows.iter().map(|w| w.1.len()).sum::<usize>() as f64 / windows.len().max(1) as f64;
    let t_windows = clock.lap(&format!(
        "windows: {} (firms mean {wmean:.1} max {wmax})",
        windows.len()
    ));

    // local spectral test against the window surrogate of M1
    let thr = tau * tmax;
    let local: Vec<Vec<(Vec<u32>, Vec<f64>)>> = windows
        .par_iter()
        .with_min_len(16)
        .map_init(
            || vec![u32::MAX; nf],
            |pos, (core, firms)| {
                let nw_ = firms.len();
                for (k, &g) in firms.iter().enumerate() {
                    pos[g as usize] = k as u32;
                }
                let mut is_core = vec![false; nw_];
                for &g in core {
                    is_core[pos[g as usize] as usize] = true;
                }
                // local dofs: live ints, then live slopes; per channel positions
                let mut li = vec![[usize::MAX; 2]; nw_];
                let mut cp = vec![[usize::MAX; 2]; nw_];
                let mut ix: Vec<u32> = Vec::new();
                let mut nch = [0usize; 2];
                for c in 0..2 {
                    for (k, &g) in firms.iter().enumerate() {
                        let dof = c * nf + g as usize;
                        if s.live[dof] {
                            li[k][c] = ix.len();
                            cp[k][c] = nch[c];
                            nch[c] += 1;
                            ix.push(dof as u32);
                        }
                    }
                }
                let m = ix.len();
                let mut out = Vec::new();
                if m == 0 {
                    for &g in firms {
                        pos[g as usize] = u32::MAX;
                    }
                    return out;
                }
                let mut sww = Mat::<f64>::zeros(m, m);
                let mut pair: [[Mat<f64>; 2]; 2] = [
                    [Mat::zeros(nch[0], nch[0]), Mat::zeros(nch[0], nch[0])],
                    [Mat::zeros(nch[1], nch[1]), Mat::zeros(nch[1], nch[1])],
                ];
                let mut gdiag = [vec![0.0; nch[0]], vec![0.0; nch[1]]];
                let mut ent: Vec<(u32, u32, [f64; 4])> = Vec::new();
                for (k, &g) in firms.iter().enumerate() {
                    let gg = s.g[g as usize];
                    let gb = [[gg[0], gg[1]], [gg[1], gg[2]]];
                    for c in 0..2 {
                        for c2 in 0..2 {
                            if li[k][c] != usize::MAX && li[k][c2] != usize::MAX {
                                sww[(li[k][c], li[k][c2])] += gb[c][c2];
                            }
                        }
                        if cp[k][c] != usize::MAX {
                            gdiag[c][cp[k][c]] = gb[c][c];
                            for e in 0..2 {
                                pair[c][e][(cp[k][c], cp[k][c])] += gb[c][c];
                            }
                        }
                    }
                    for e in s.fw_ptr[g as usize]..s.fw_ptr[g as usize + 1] {
                        ent.push((s.fw_w[e], k as u32, s.fw_m[e]));
                    }
                }
                ent.sort_unstable_by_key(|e| (e.0, e.1));
                for grp in ent.chunk_by(|a, b| a.0 == b.0) {
                    let dv = s.dinv[grp[0].0 as usize];
                    for e in 0..2 {
                        if dv[e] == 0.0 {
                            continue;
                        }
                        for a in grp {
                            let ka = a.1 as usize;
                            for b in grp {
                                let kb = b.1 as usize;
                                for c in 0..2 {
                                    for c2 in 0..2 {
                                        if li[ka][c] != usize::MAX && li[kb][c2] != usize::MAX {
                                            sww[(li[ka][c], li[kb][c2])] -=
                                                dv[e] * a.2[2 * e + c] * b.2[2 * e + c2];
                                        }
                                    }
                                    if cp[ka][c] != usize::MAX && cp[kb][c] != usize::MAX {
                                        pair[c][e][(cp[ka][c], cp[kb][c])] -=
                                            dv[e] * a.2[2 * e + c] * b.2[2 * e + c];
                                    }
                                }
                            }
                        }
                    }
                }
                // surrogate Mw = ¼ (Σ pair pseudo-inverses + level blocks)
                let mut mw = Mat::<f64>::zeros(m, m);
                for c in (0..2).filter(|_| !levels_only) {
                    let at: Vec<usize> = (0..nw_)
                        .filter(|&k| cp[k][c] != usize::MAX)
                        .map(|k| li[k][c])
                        .collect();
                    let gmax = gdiag[c].iter().fold(0.0f64, |a, &b| a.max(b.abs()));
                    for (q, &i) in at.iter().enumerate() {
                        if gdiag[c][q].abs() > 1e-12 * gmax {
                            mw[(i, i)] += 1.0 / gdiag[c][q];
                        }
                    }
                    for e in 0..2 {
                        let pi = pinv_sym(&pair[c][e], 1e-12);
                        for (q1, &i) in at.iter().enumerate() {
                            for (q2, &j) in at.iter().enumerate() {
                                mw[(i, j)] += pi[(q1, q2)];
                            }
                        }
                    }
                }
                for (k, &g) in firms.iter().enumerate() {
                    let l = one.lb[g as usize];
                    for c in 0..2 {
                        for c2 in 0..2 {
                            if li[k][c] != usize::MAX && li[k][c2] != usize::MAX {
                                mw[(li[k][c], li[k][c2])] += l[c][c2];
                            }
                        }
                    }
                }
                let scale = if levels_only { 1.0 } else { 0.25 };
                for i in 0..m {
                    for j in 0..m {
                        mw[(i, j)] *= scale;
                    }
                }
                let (lam, qm) = eigh(&mw);
                let r = Mat::from_fn(m, m, |i, j| qm[(i, j)] * lam[j].max(0.0).sqrt());
                let t = r.transpose() * &sww * &r;
                let (th, yv) = eigh(&t);
                let vv = &r * &yv;
                for k in 0..m {
                    if th[k] >= thr {
                        continue;
                    }
                    let mut v: Vec<f64> = (0..m).map(|i| vv[(i, k)]).collect();
                    let nv = norm(&v);
                    if !(nv > 0.0) {
                        continue;
                    }
                    v.iter_mut().for_each(|x| *x /= nv);
                    let mut vsv = 0.0;
                    let mut vdv = 0.0;
                    for i in 0..m {
                        vdv += v[i] * v[i] * sww[(i, i)];
                        for j in 0..m {
                            vsv += v[i] * sww[(i, j)] * v[j];
                        }
                    }
                    if vsv <= 1e-12 * vdv {
                        continue;
                    }
                    let mut best = (0usize, -1.0f64);
                    for kk in 0..nw_ {
                        let mass: f64 = (0..2)
                            .filter(|&c| li[kk][c] != usize::MAX)
                            .map(|c| v[li[kk][c]] * v[li[kk][c]])
                            .sum();
                        if mass > best.1 {
                            best = (kk, mass);
                        }
                    }
                    if is_core[best.0] {
                        out.push((ix.clone(), v));
                    }
                }
                for &g in firms {
                    pos[g as usize] = u32::MAX;
                }
                out
            },
        )
        .collect();
    drop(windows);
    let mut cols = Columns {
        rows: Vec::new(),
        vals: Vec::new(),
        dense: Vec::new(),
    };
    for wcols in local {
        for (r, v) in wcols {
            cols.push(r, v, false);
        }
    }
    let n_local = cols.rows.len();
    let t_local = clock.lap(&format!("local spectral test: {n_local} columns"));

    // global columns: years, the slope gauge of each component > CAP, condensed small components
    for t in 0..s.ny {
        cols.push(vec![(2 * nf + t) as u32], vec![1.0], true);
    }
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); nf];
    for g in 0..nf {
        members[cc[g] as usize].push(g as u32);
    }
    let (mut n_gauge, mut n_cond, mut n_comp_small) = (0, 0, 0);
    for comp in members.iter().filter(|m| !m.is_empty()) {
        if comp.len() > cap {
            let (mut r, mut v) = (Vec::new(), Vec::new());
            for &g in comp {
                let g = g as usize;
                if s.live[g] {
                    r.push(g as u32);
                    v.push(s.fmean[g]);
                }
            }
            for &g in comp {
                let g = g as usize;
                if s.live[nf + g] {
                    r.push((nf + g) as u32);
                    v.push(s.fnorm[g]);
                }
            }
            cols.push(r, v, true);
            n_gauge += 1;
        } else {
            n_comp_small += 1;
            let mut dofs: Vec<u32> = Vec::new();
            for c in 0..2 {
                for &g in comp {
                    let dof = c * nf + g as usize;
                    if s.live[dof] {
                        dofs.push(dof as u32);
                    }
                }
            }
            let md = dofs.len();
            let ni = dofs.iter().filter(|&&d| (d as usize) < nf).count();
            if ni == 0 {
                for (j, &d) in dofs.iter().enumerate() {
                    let _ = j;
                    cols.push(vec![d], vec![1.0], false);
                    n_cond += 1;
                }
                continue;
            }
            // Householder H = I − 2vvᵀ/vᵀv with H g ∝ e₀; columns 1.. of H span g's complement
            let gn = 1.0 / (ni as f64).sqrt();
            let mut hv: Vec<f64> = (0..md).map(|i| if i < ni { gn } else { 0.0 }).collect();
            hv[0] += 1.0; // ‖g‖ = 1, g₀ > 0
            let vtv: f64 = hv.iter().map(|x| x * x).sum();
            for j in 1..md {
                let vals: Vec<f64> = (0..md)
                    .map(|i| (if i == j { 1.0 } else { 0.0 }) - 2.0 * hv[i] * hv[j] / vtv)
                    .collect();
                cols.push(dofs.clone(), vals, false);
                n_cond += 1;
            }
        }
    }
    drop(members);
    let t_global = clock.lap(&format!(
        "global columns: years {}, component gauges {n_gauge}, condensed {n_cond} from {n_comp_small} small components",
        s.ny
    ));

    // S z per column; drop exact nulls of S
    let sz_cols: Vec<Vec<(u32, f64)>> = (0..cols.rows.len())
        .into_par_iter()
        .with_min_len(64)
        .map_init(
            || Scratch::new(&s),
            |scr, j| {
                if cols.dense[j] {
                    let mut z = vec![0.0; n];
                    for (&r, &v) in cols.rows[j].iter().zip(&cols.vals[j]) {
                        z[r as usize] = v;
                    }
                    let mut out = vec![0.0; n];
                    s.s_mul(&z, &mut out);
                    out.iter()
                        .enumerate()
                        .filter(|(_, &v)| v != 0.0)
                        .map(|(i, &v)| (i as u32, v))
                        .collect()
                } else {
                    s_local(&s, &cols.rows[j], &cols.vals[j], scr)
                }
            },
        )
        .collect();
    let mut keep = Vec::new();
    for j in 0..cols.rows.len() {
        let (rows, vals) = (&cols.rows[j], &cols.vals[j]);
        let ezd: f64 = rows
            .iter()
            .zip(vals)
            .map(|(&r, &v)| v * v * s.d[r as usize])
            .sum();
        let mut ezs = 0.0;
        let szj = &sz_cols[j];
        let mut p = 0;
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by_key(|&k| rows[k]);
        for k in order {
            while p < szj.len() && szj[p].0 < rows[k] {
                p += 1;
            }
            if p < szj.len() && szj[p].0 == rows[k] {
                ezs += vals[k] * szj[p].1;
            }
        }
        if ezs > znull * ezd {
            keep.push(j);
        }
    }
    let m = keep.len();
    let dropped_null = cols.rows.len() - m;
    let mut zc: Vec<Vec<(u32, f64)>> = Vec::with_capacity(m);
    let mut szc: Vec<Vec<(u32, f64)>> = Vec::with_capacity(m);
    let mut sz_cols: Vec<Option<Vec<(u32, f64)>>> = sz_cols.into_iter().map(Some).collect();
    for &j in &keep {
        let mut zj: Vec<(u32, f64)> = cols.rows[j]
            .iter()
            .copied()
            .zip(cols.vals[j].iter().copied())
            .collect();
        zj.sort_by_key(|e| e.0);
        zc.push(zj);
        szc.push(sz_cols[j].take().unwrap());
    }
    let kdense: Vec<bool> = keep.iter().map(|&j| cols.dense[j]).collect();
    drop((cols, sz_cols));
    let z = Sparse::from_cols(n, zc);
    let nnz_sz: usize = szc.iter().map(Vec::len).sum();
    let nnz_dense: usize = szc
        .iter()
        .zip(&kdense)
        .filter(|(_, &d)| d)
        .map(|(c, _)| c.len())
        .sum();
    let t_sz = clock.lap(&format!(
        "Z, SZ: {m} columns ({dropped_null} null dropped), nnz(Z) {}, nnz(SZ) {nnz_sz} ({nnz_dense} in the {} global columns)",
        z.nnz(),
        kdense.iter().filter(|&&d| d).count()
    ));

    // S₀ = ZᵀSZ, lower triangle
    let lower: Vec<(u32, u32, f64)> = (0..m)
        .into_par_iter()
        .with_min_len(64)
        .map_init(
            || (vec![0.0f64; m], vec![false; m], Vec::<u32>::new()),
            |(acc, mark, touched), j| {
                for &(r, sv) in &szc[j] {
                    let (zc, zv) = z.row(r);
                    for (&c, &v) in zc.iter().zip(zv) {
                        let c = c as usize;
                        if c >= j {
                            if !mark[c] {
                                mark[c] = true;
                                touched.push(c as u32);
                            }
                            acc[c] += v * sv;
                        }
                    }
                }
                let out: Vec<(u32, u32, f64)> = touched
                    .iter()
                    .map(|&c| (j as u32, c, acc[c as usize]))
                    .collect();
                for &c in touched.iter() {
                    acc[c as usize] = 0.0;
                    mark[c as usize] = false;
                }
                touched.clear();
                out
            },
        )
        .flatten()
        .collect();
    let nnz_s0 = lower.len();
    let sz = (!additive).then(|| {
        let mut dense = Vec::new();
        let cols: Vec<Vec<(u32, f64)>> = szc
            .into_iter()
            .zip(&kdense)
            .enumerate()
            .map(|(j, (c, &d))| {
                if dense_sz && d {
                    let mut v = vec![0.0; n];
                    c.iter().for_each(|&(r, x)| v[r as usize] = x);
                    dense.push((j, v));
                    Vec::new()
                } else {
                    c
                }
            })
            .collect();
        SzStore {
            sparse: Sparse::from_cols(n, cols),
            dense,
        }
    });
    let t_s0 = clock.lap(&format!(
        "S₀ = ZᵀSZ: {nnz_s0} lower nonzeros ({:.1}/column); SZ stored: {}",
        nnz_s0 as f64 / m as f64,
        match &sz {
            None => "none (additive)".to_string(),
            Some(sz) => format!(
                "sparse nnz {}, dense columns {}",
                sz.sparse.nnz(),
                sz.dense.len()
            ),
        }
    ));
    let factor = Factor::new(m, lower, null_piv);
    let fill = factor.l.len();
    let t_factor = clock.lap(&format!(
        "sparse LDLᵀ of S₀ (AMD): factor values {fill} ({:.1}/column)",
        fill as f64 / m as f64
    ));
    let build = t_build.elapsed().as_secs_f64();
    let two = TwoLevel {
        one: &one,
        z,
        sz,
        factor,
    };

    eprintln!(
        "BUILD coarse total {build:.2}s = θmax {t_tmax:.2} + graph {t_graph:.2} + windows {t_windows:.2} + local {t_local:.2} + global {t_global:.2} + SZ {t_sz:.2} + S₀ {t_s0:.2} + factor {t_factor:.2};  within Schwarz {t_schwarz:.2}s, spike system {t_sys:.2}s; peak so far {:.2} GB",
        maxrss_gb()
    );

    let t = Instant::now();
    let its = lsmr(&s, &yv, &|x, y| two.apply(x, y), maxit);
    eprintln!(
        "RESULT θ={theta} τ={tau:.0e} coarse {m}  LSMR 1e-5/6/7/8: {its}  (solve {:.1}s)  total {:.1}s  peak {:.2} GB",
        t.elapsed().as_secs_f64(),
        t_all.elapsed().as_secs_f64(),
        maxrss_gb()
    );
}
