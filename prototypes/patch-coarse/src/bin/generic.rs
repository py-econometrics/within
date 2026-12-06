//! Generic spike: the patch coarse space on any design (terms with an intercept and at most one
//! slope), with block Jacobi on the levels as the one-level map; baselines through the same LSMR.
//!
//! generic <panel dir>   env ONE = levels (default) | schwarz | coarse (within's rigid Coarse map)
//!   COARSE = patch (default) | none     THETA 0.5  TAU 1e-2  CAP 64  RINGCAP 64  HUBF 8  MAXHUB 256
//!   TMAXIT 12  NULLPIV 1e-11  ZNULL 1e-13  RCUT 1e-12  MAXIT 2000
//!   LIVEREL <r> (off): a dof is live when its Schur diagonal exceeds r × its column's squared norm,
//!     in place of the global 1e-12·dmax rule.   WCHECK: print the eliminated projection's
//!     idempotency error.   An optional `weights.f64` in the panel dir weights the observations.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use std::time::Instant;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, CholeskySymbolicParams, LdltRef, SymbolicCholesky,
    SymmetricOrdering,
};
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use faer::perm::PermRef;
use faer::{Conj, Mat, MatMut, Par, Side};
use rayon::prelude::*;
use within::{Design, Effect, LocalSolverConfig, PreconditionerConfig, Schwarz, Solver};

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
fn env_s(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}
// HEAP (scratch probe, #668 Q2): a counting allocator over every heap byte of the process, within's
// included. Each lap prints the bytes live after its phase and the peak reached during it.
struct Counting;
static HEAP_NOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static HEAP_PHASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static HEAP_MAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        let p = std::alloc::System.alloc(l);
        if !p.is_null() {
            heap_add(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        let p = std::alloc::System.alloc_zeroed(l);
        if !p.is_null() {
            heap_add(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        std::alloc::System.dealloc(p, l);
        HEAP_NOW.fetch_sub(l.size(), std::sync::atomic::Ordering::Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, new: usize) -> *mut u8 {
        let q = std::alloc::System.realloc(p, l, new);
        if !q.is_null() {
            HEAP_NOW.fetch_sub(l.size(), std::sync::atomic::Ordering::Relaxed);
            heap_add(new);
        }
        q
    }
}
fn heap_add(n: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let now = HEAP_NOW.fetch_add(n, Relaxed) + n;
    HEAP_PHASE.fetch_max(now, Relaxed);
    HEAP_MAX.fetch_max(now, Relaxed);
}
#[global_allocator]
static GLOBAL: Counting = Counting;
/// "HEAP <label>: live <MB> after, phase peak <MB>", then the phase peak restarts from what is live.
fn heap_mark(label: &str) {
    use std::sync::atomic::Ordering::Relaxed;
    let now = HEAP_NOW.load(Relaxed);
    let phase = HEAP_PHASE.swap(now, Relaxed);
    eprintln!(
        "HEAP {label}: live {:.1} MB after, phase peak {:.1} MB, process peak {:.1} MB",
        now as f64 / 1e6,
        phase as f64 / 1e6,
        HEAP_MAX.load(Relaxed) as f64 / 1e6
    );
}
fn maxrss_gb() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    ru.ru_maxrss as f64 / 1e9
}
struct Clock(Instant);
impl Clock {
    fn lap(&mut self, what: &str) -> f64 {
        let t = self.0.elapsed().as_secs_f64();
        eprintln!("  [{t:7.3}s, peak {:5.2} GB] {what}", maxrss_gb());
        heap_mark(what);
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
fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Per level: the slope centred (with an intercept) and scaled to unit norm, 0 where unidentified;
/// the level mean (0 without an intercept) and norm.
fn orth(
    codes: &[u32],
    z: &[f64],
    nl: usize,
    centre: bool,
    w: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let wt = |i: usize| w.map_or(1.0, |w| w[i]);
    let (mut cnt, mut sum) = (vec![0.0; nl], vec![0.0; nl]);
    for (i, (&c, &v)) in codes.iter().zip(z).enumerate() {
        cnt[c as usize] += wt(i);
        sum[c as usize] += wt(i) * v;
    }
    let mean: Vec<f64> = (0..nl)
        .map(|l| if centre { sum[l] / cnt[l] } else { 0.0 })
        .collect();
    let mut ss = vec![0.0; nl];
    for (i, (&c, &v)) in codes.iter().zip(z).enumerate() {
        let x = v - mean[c as usize];
        ss[c as usize] += wt(i) * x * x;
    }
    let normv: Vec<f64> = (0..nl)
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
            if normv[l] > 0.0 {
                (v - mean[l]) / normv[l]
            } else {
                0.0
            }
        })
        .collect();
    (u, mean, normv)
}

/// A kept term, observations in the eliminated term's order.
struct Kept {
    nl: usize,
    width: usize,
    intercept: bool,
    start: usize,
    node_off: usize,
    lev: Vec<u32>,
    u: Vec<f64>,
    mean: Vec<f64>,
    normv: Vec<f64>,
    optr: Vec<usize>,
    obs: Vec<u32>,
    /// sqrt of the row weights in the eliminated term's order; empty when unweighted.
    sw: std::sync::Arc<Vec<f64>>,
}

impl Kept {
    #[inline]
    fn r(&self, c: usize, i: usize) -> f64 {
        let v = if self.intercept && c == 0 {
            1.0
        } else {
            self.u[i]
        };
        if self.sw.is_empty() {
            v
        } else {
            v * self.sw[i]
        }
    }
    #[inline]
    fn dof(&self, c: usize, l: usize) -> usize {
        self.start + c * self.nl + l
    }
}

struct Sys {
    nobs: usize,
    n: usize,
    wptr: Vec<usize>,
    wo: Vec<u32>,
    chunks: Vec<(usize, usize)>,
    e_int: bool,
    e_ue: Vec<f64>,
    ne: usize,
    dinv: Vec<[f64; 2]>,
    kept: Vec<Kept>,
    nnodes: usize,
    d: Vec<f64>,
    live: Vec<bool>,
    sw: std::sync::Arc<Vec<f64>>,
}

impl Sys {
    #[inline]
    fn de(&self, c: usize, i: usize) -> f64 {
        let v = if self.e_int && c == 0 {
            1.0
        } else {
            self.e_ue[i]
        };
        if self.sw.is_empty() {
            v
        } else {
            v * self.sw[i]
        }
    }
    fn node(&self, g: usize) -> (usize, usize) {
        let kk = self.kept.partition_point(|k| k.node_off <= g) - 1;
        (kk, g - self.kept[kk].node_off)
    }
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
    /// v_i = (D_k x)_i.
    #[inline]
    fn dk_row(&self, x: &[f64], i: usize) -> f64 {
        let mut v = 0.0;
        for k in &self.kept {
            let l = k.lev[i] as usize;
            for c in 0..k.width {
                v += x[k.dof(c, l)] * k.r(c, i);
            }
        }
        v
    }
    fn project_worker(&self, w: usize, lo: usize, part: &mut [f64], base: usize) {
        let hi = self.wptr[w + 1];
        let mut s = [0.0; 2];
        for i in lo..hi {
            for c in 0..self.ne {
                s[c] += self.de(c, i) * part[i - base];
            }
        }
        for i in lo..hi {
            let mut q = 0.0;
            for c in 0..self.ne {
                q += s[c] * self.dinv[w][c] * self.de(c, i);
            }
            part[i - base] -= q;
        }
    }
    fn a_mul(&self, x: &[f64], u: &mut [f64]) {
        let parts = self.split(u);
        parts
            .into_par_iter()
            .zip(&self.chunks)
            .for_each(|(part, &(w0, w1))| {
                let base = self.wptr[w0];
                for w in w0..w1 {
                    for i in self.wptr[w]..self.wptr[w + 1] {
                        part[i - base] = self.dk_row(x, i);
                    }
                    self.project_worker(w, self.wptr[w], part, base);
                }
            });
    }
    fn proj(&self, u: &mut [f64]) {
        let parts = self.split(u);
        parts
            .into_par_iter()
            .zip(&self.chunks)
            .for_each(|(part, &(w0, w1))| {
                let base = self.wptr[w0];
                for w in w0..w1 {
                    self.project_worker(w, self.wptr[w], part, base);
                }
            });
    }
    /// out = mask(D_kᵀ p).
    fn dt_mul(&self, p: &[f64], out: &mut [f64]) {
        let vals: Vec<[f64; 2]> = (0..self.nnodes)
            .into_par_iter()
            .with_min_len(256)
            .map(|g| {
                let (kk, l) = self.node(g);
                let k = &self.kept[kk];
                let mut a = [0.0; 2];
                for &i in &k.obs[k.optr[l]..k.optr[l + 1]] {
                    for c in 0..k.width {
                        a[c] += k.r(c, i as usize) * p[i as usize];
                    }
                }
                a
            })
            .collect();
        for g in 0..self.nnodes {
            let (kk, l) = self.node(g);
            let k = &self.kept[kk];
            for c in 0..k.width {
                let dof = k.dof(c, l);
                out[dof] = if self.live[dof] { vals[g][c] } else { 0.0 };
            }
        }
    }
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

fn load(
    dir: &str,
) -> (
    Vec<(Vec<u32>, bool, Option<Vec<f64>>)>,
    Vec<f64>,
    Option<Vec<f64>>,
) {
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).unwrap();
    let mut lines = meta.lines();
    let k: usize = lines.next().unwrap().trim().parse().unwrap();
    let terms = (0..k)
        .map(|t| {
            let f: Vec<usize> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect();
            let codes = read_u32(&format!("{dir}/t{t}.u32"));
            let slope = (f[1] == 1).then(|| read_f64(&format!("{dir}/t{t}.slope.f64")));
            (codes, f[0] == 1, slope)
        })
        .collect();
    let weights = std::path::Path::new(&format!("{dir}/weights.f64"))
        .exists()
        .then(|| read_f64(&format!("{dir}/weights.f64")));
    (terms, read_f64(&format!("{dir}/resp.f64")), weights)
}

/// The system with the term of most coefficients (ties to the last, as within) eliminated.
fn build_sys(
    terms: &[(Vec<u32>, bool, Option<Vec<f64>>)],
    weights: Option<&[f64]>,
) -> (Sys, usize) {
    let nobs = terms[0].0.len();
    let nls: Vec<usize> = terms
        .iter()
        .map(|t| *t.0.iter().max().unwrap() as usize + 1)
        .collect();
    let widths: Vec<usize> = terms
        .iter()
        .map(|t| t.1 as usize + t.2.is_some() as usize)
        .collect();
    let e = (0..terms.len())
        .max_by_key(|&t| nls[t] * widths[t])
        .unwrap();
    let nw = nls[e];
    let we = &terms[e].0;
    let mut cw = vec![0usize; nw];
    we.iter().for_each(|&x| cw[x as usize] += 1);
    let wptr = offsets_of(cw.into_iter(), nw);
    let mut next = wptr.clone();
    let mut perm = vec![0u32; nobs];
    for i in 0..nobs {
        let k = we[i] as usize;
        perm[next[k]] = i as u32;
        next[k] += 1;
    }
    let mut wo = vec![0u32; nobs];
    for w in 0..nw {
        wo[wptr[w]..wptr[w + 1]]
            .iter_mut()
            .for_each(|x| *x = w as u32);
    }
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
    let sw: std::sync::Arc<Vec<f64>> = std::sync::Arc::new(match weights {
        Some(w) => perm.iter().map(|&i| w[i as usize].sqrt()).collect(),
        None => Vec::new(),
    });
    let (e_int, ne) = (terms[e].1, widths[e]);
    let e_ue: Vec<f64> = match &terms[e].2 {
        Some(z) => {
            let (u, _, _) = orth(we, z, nw, e_int, weights);
            perm.iter().map(|&i| u[i as usize]).collect()
        }
        None => Vec::new(),
    };
    let de = |c: usize, i: usize| {
        let v = if e_int && c == 0 { 1.0 } else { e_ue[i] };
        if sw.is_empty() {
            v
        } else {
            v * sw[i]
        }
    };
    let dinv: Vec<[f64; 2]> = (0..nw)
        .into_par_iter()
        .map(|w| {
            let mut s = [0.0; 2];
            for i in wptr[w]..wptr[w + 1] {
                for c in 0..ne {
                    s[c] += de(c, i) * de(c, i);
                }
            }
            s.map(|x| if x > 1e-12 { 1.0 / x } else { 0.0 })
        })
        .collect();
    let mut kept = Vec::new();
    let (mut start, mut node_off) = (0, 0);
    for t in (0..terms.len()).filter(|&t| t != e) {
        let (codes, intercept, slope) = &terms[t];
        let nl = nls[t];
        let lev: Vec<u32> = perm.iter().map(|&i| codes[i as usize]).collect();
        let (u, mean, normv) = match slope {
            Some(z) => {
                let (u, m, nv) = orth(codes, z, nl, *intercept, weights);
                (perm.iter().map(|&i| u[i as usize]).collect(), m, nv)
            }
            None => (Vec::new(), vec![0.0; nl], vec![0.0; nl]),
        };
        let mut cf = vec![0usize; nl];
        lev.iter().for_each(|&g| cf[g as usize] += 1);
        let optr = offsets_of(cf.into_iter(), nl);
        let mut nx = optr.clone();
        let mut obs = vec![0u32; nobs];
        for i in 0..nobs {
            let g = lev[i] as usize;
            obs[nx[g]] = i as u32;
            nx[g] += 1;
        }
        let width = widths[t];
        kept.push(Kept {
            nl,
            width,
            intercept: *intercept,
            start,
            node_off,
            lev,
            u,
            mean,
            normv,
            optr,
            obs,
            sw: sw.clone(),
        });
        start += nl * width;
        node_off += nl;
    }
    let n = start;
    let sys = Sys {
        nobs,
        n,
        wptr,
        wo,
        chunks,
        e_int,
        e_ue,
        ne,
        dinv,
        kept,
        nnodes: node_off,
        d: vec![0.0; n],
        live: vec![true; n],
        sw,
    };
    (sys, e)
}

/// Each node's block of S over its channels (width ≤ 2), from its observations by worker.
fn node_blocks(s: &Sys) -> Vec<[f64; 4]> {
    (0..s.nnodes)
        .into_par_iter()
        .with_min_len(64)
        .map(|g| {
            let (kk, l) = s.node(g);
            let k = &s.kept[kk];
            let obs = &k.obs[k.optr[l]..k.optr[l + 1]];
            let mut b = [0.0; 4];
            let mut p = 0;
            while p < obs.len() {
                let w = s.wo[obs[p] as usize];
                let mut a = [[0.0; 2]; 2]; // [e channel][kept channel]
                while p < obs.len() && s.wo[obs[p] as usize] == w {
                    let i = obs[p] as usize;
                    for c in 0..k.width {
                        let r = k.r(c, i);
                        for c2 in 0..k.width {
                            b[2 * c + c2] += r * k.r(c2, i);
                        }
                        for ce in 0..s.ne {
                            a[ce][c] += s.de(ce, i) * r;
                        }
                    }
                    p += 1;
                }
                for ce in 0..s.ne {
                    let dv = s.dinv[w as usize][ce];
                    for c in 0..k.width {
                        for c2 in 0..k.width {
                            b[2 * c + c2] -= dv * a[ce][c] * a[ce][c2];
                        }
                    }
                }
            }
            b
        })
        .collect()
}

/// S restricted to `dofs` (global, live), dense, from the observations of `nodes`.
fn local_block(s: &Sys, nodes: &[u32], dofs: &[u32], pos: &mut [u32]) -> Mat<f64> {
    let (g, p) = local_parts(s, nodes, dofs, pos);
    let m = dofs.len();
    Mat::from_fn(m, m, |i, j| g[(i, j)] - p[0][(i, j)] - p[1][(i, j)])
}

/// `G` restricted to `dofs` and, per channel `c` of `e`, its Schur share `Σ_l g_{c,l}⁻¹ a aᵀ`:
/// `S = G − P₀ − P₁` there.
fn local_parts(s: &Sys, nodes: &[u32], dofs: &[u32], pos: &mut [u32]) -> (Mat<f64>, [Mat<f64>; 2]) {
    let mut obs: Vec<u32> = Vec::new();
    for &g in nodes {
        let (kk, l) = s.node(g as usize);
        let k = &s.kept[kk];
        obs.extend_from_slice(&k.obs[k.optr[l]..k.optr[l + 1]]);
    }
    obs.sort_unstable();
    obs.dedup();
    SCANNED.fetch_add(obs.len(), std::sync::atomic::Ordering::Relaxed);
    local_parts_obs(s, &obs, dofs, pos)
}

/// `local_parts` over the given observations (sorted, so a worker's are contiguous); with every
/// observation of a set of workers, `G − P₀ − P₁` is those workers' exact share of `S`.
fn local_parts_obs(s: &Sys, obs: &[u32], dofs: &[u32], pos: &mut [u32]) -> (Mat<f64>, [Mat<f64>; 2]) {
    let m = dofs.len();
    let mut pe = [Mat::<f64>::zeros(m, m), Mat::<f64>::zeros(m, m)];
    for (q, &d) in dofs.iter().enumerate() {
        pos[d as usize] = q as u32;
    }
    let mut out = Mat::<f64>::zeros(m, m);
    let mut mom = [vec![0.0; m], vec![0.0; m]];
    let mut touched: Vec<usize> = Vec::new();
    let mut mark = vec![false; m];
    let mut xs: Vec<(usize, f64)> = Vec::new();
    let mut p = 0;
    while p < obs.len() {
        let w = s.wo[obs[p] as usize] as usize;
        while p < obs.len() && s.wo[obs[p] as usize] as usize == w {
            let i = obs[p] as usize;
            xs.clear();
            for k in &s.kept {
                let l = k.lev[i] as usize;
                for c in 0..k.width {
                    let q = pos[k.dof(c, l)];
                    if q != u32::MAX {
                        xs.push((q as usize, k.r(c, i)));
                    }
                }
            }
            for &(a, va) in &xs {
                for &(b, vb) in &xs {
                    out[(a, b)] += va * vb;
                }
                if !mark[a] {
                    mark[a] = true;
                    touched.push(a);
                }
                for ce in 0..s.ne {
                    mom[ce][a] += s.de(ce, i) * va;
                }
            }
            p += 1;
        }
        for ce in 0..s.ne {
            let dv = s.dinv[w][ce];
            if dv != 0.0 {
                for &a in &touched {
                    for &b in &touched {
                        pe[ce][(a, b)] += dv * mom[ce][a] * mom[ce][b];
                    }
                }
            }
        }
        for &a in &touched {
            mark[a] = false;
            mom[0][a] = 0.0;
            mom[1][a] = 0.0;
        }
        touched.clear();
    }
    for &d in dofs {
        pos[d as usize] = u32::MAX;
    }
    (out, pe)
}

/// S z per column class (local, hub, rigid, condensed): count, nanoseconds, observations, rows.
static CLS: [std::sync::atomic::AtomicUsize; 16] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 16];

/// Observations `local_parts` gathered (windows, then small components).
static SCANNED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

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

fn eigh(a: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    let n = a.nrows();
    let sym = Mat::from_fn(n, n, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]));
    let e = sym.self_adjoint_eigen(Side::Lower).expect("eigh");
    let s = e.S().column_vector();
    ((0..n).map(|i| s[i]).collect(), e.U().to_owned())
}

/// Symmetric 2×2 pseudo-inverse, λ ≤ 1e-13 λmax dropped.
fn pinv2(a: f64, b: f64, c: f64) -> [f64; 4] {
    let (m, h) = (0.5 * (a + c), (0.25 * (a - c) * (a - c) + b * b).sqrt());
    let (l1, l2) = (m + h, m - h);
    let cut = 1e-13 * l1.max(1e-300);
    if l1 <= cut {
        return [0.0; 4];
    }
    if l2 > cut {
        let det = a * c - b * b;
        return [c / det, -b / det, -b / det, a / det];
    }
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
    [vx * vx / l1, vx * vy / l1, vx * vy / l1, vy * vy / l1]
}

struct Scratch {
    zd: Vec<f64>,
    acc: Vec<f64>,
    mark: Vec<bool>,
    touched: Vec<u32>,
    wstamp: Vec<u32>,
    stamp: u32,
    workers: Vec<u32>,
    scanned: usize,
}

/// (S z) on live rows for z on non-hub nodes: through the workers their observations touch.
fn s_local(s: &Sys, rows: &[u32], vals: &[f64], sc: &mut Scratch) -> Vec<(u32, f64)> {
    sc.stamp += 1;
    sc.workers.clear();
    for (&r, &v) in rows.iter().zip(vals) {
        sc.zd[r as usize] = v;
    }
    let mut seen_nodes: Vec<usize> = Vec::new();
    for &r in rows {
        // the node of dof r
        let kk = s.kept.partition_point(|k| k.start <= r as usize) - 1;
        let k = &s.kept[kk];
        let l = (r as usize - k.start) % k.nl;
        seen_nodes.push(k.node_off + l);
    }
    seen_nodes.sort_unstable();
    seen_nodes.dedup();
    for &g in &seen_nodes {
        let (kk, l) = s.node(g);
        let k = &s.kept[kk];
        for &i in &k.obs[k.optr[l]..k.optr[l + 1]] {
            let w = s.wo[i as usize];
            if sc.wstamp[w as usize] != sc.stamp {
                sc.wstamp[w as usize] = sc.stamp;
                sc.workers.push(w);
            }
        }
    }
    let mut buf: Vec<f64> = Vec::new();
    for wi in 0..sc.workers.len() {
        let w = sc.workers[wi] as usize;
        let (lo, hi) = (s.wptr[w], s.wptr[w + 1]);
        sc.scanned += hi - lo;
        buf.clear();
        let mut sm = [0.0; 2];
        for i in lo..hi {
            let v = s.dk_row(&sc.zd, i);
            buf.push(v);
            for c in 0..s.ne {
                sm[c] += s.de(c, i) * v;
            }
        }
        for i in lo..hi {
            let mut p = buf[i - lo];
            for c in 0..s.ne {
                p -= sm[c] * s.dinv[w][c] * s.de(c, i);
            }
            for k in &s.kept {
                let l = k.lev[i] as usize;
                for c in 0..k.width {
                    let r = k.dof(c, l);
                    if !sc.mark[r] {
                        sc.mark[r] = true;
                        sc.touched.push(r as u32);
                    }
                    sc.acc[r] += k.r(c, i) * p;
                }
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

fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        p[x as usize] = p[p[x as usize] as usize];
        x = p[x as usize];
    }
    x
}
fn components(
    n: usize,
    adj: &[Vec<(u32, f64)>],
    keep: impl Fn(f64) -> bool,
    active: &[bool],
) -> Vec<u32> {
    let mut p: Vec<u32> = (0..n as u32).collect();
    for g in 0..n {
        if !active[g] {
            continue;
        }
        for &(h, st) in &adj[g] {
            if keep(st) {
                let (a, b) = (find(&mut p, g as u32), find(&mut p, h));
                if a != b {
                    p[a.max(b) as usize] = a.min(b);
                }
            }
        }
    }
    (0..n as u32).map(|g| find(&mut p, g)).collect()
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

struct SzStore {
    sparse: Sparse,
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

/// Values in the LDLᵀ factor of a `dim`-square symmetric pattern (lower triangle, (col, row)
/// pairs with row ≥ col), AMD-ordered.
fn symbolic_fill(dim: usize, mut pat: Vec<(u32, u32)>) -> usize {
    if dim == 0 {
        return 0;
    }
    pat.par_sort_unstable();
    pat.dedup();
    let mut cnt = vec![0usize; dim];
    for &(c, _) in &pat {
        cnt[c as usize] += 1;
    }
    let cp: Vec<u32> = offsets_of(cnt.into_iter(), dim)
        .into_iter()
        .map(|k| k as u32)
        .collect();
    let ri: Vec<u32> = pat.iter().map(|e| e.1).collect();
    let m = SymbolicSparseColMat::new_checked(dim, dim, cp, None, ri);
    factorize_symbolic_cholesky(
        m.as_ref(),
        Side::Lower,
        SymmetricOrdering::Amd,
        CholeskySymbolicParams::default(),
    )
    .expect("symbolic")
    .len_val()
}

struct Factor {
    symbolic: SymbolicCholesky<u32>,
    l: Vec<f64>,
    scale: Vec<f64>,
}
impl Factor {
    fn new(dim: usize, mut lower: Vec<(u32, u32, f64)>, null_pivot: f64, last: Option<&[bool]>) -> Self {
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
        // BORDERLAST=1: AMD on the columns not marked last, then the marked (global) columns
        let custom: Option<(Vec<u32>, Vec<u32>)> = last
            .filter(|_| std::env::var("BORDERLAST").is_ok_and(|v| v == "1"))
            .map(|last| {
                let mut map = vec![u32::MAX; dim];
                let mut loc = Vec::new();
                for j in 0..dim {
                    if !last[j] {
                        map[j] = loc.len() as u32;
                        loc.push(j as u32);
                    }
                }
                let ml = loc.len();
                let mut lcnt = vec![0usize; ml];
                let mut lri = Vec::new();
                for c in 0..dim {
                    if last[c] {
                        continue;
                    }
                    for k in cp[c] as usize..cp[c + 1] as usize {
                        let r = ri[k] as usize;
                        if !last[r] {
                            lcnt[map[c] as usize] += 1;
                            lri.push(map[r]);
                        }
                    }
                }
                let lcp: Vec<u32> = offsets_of(lcnt.into_iter(), ml)
                    .into_iter()
                    .map(|k| k as u32)
                    .collect();
                let lpat = SymbolicSparseColMat::new_checked(ml, ml, lcp, None, lri);
                let sym = factorize_symbolic_cholesky(
                    lpat.as_ref(),
                    Side::Lower,
                    SymmetricOrdering::Amd,
                    CholeskySymbolicParams::default(),
                )
                .expect("local symbolic");
                let mut fwd: Vec<u32> = match sym.perm() {
                    Some(p) => p.arrays().0.iter().map(|&i| loc[i as usize]).collect(),
                    None => loc.clone(),
                };
                fwd.extend((0..dim as u32).filter(|&j| last[j as usize]));
                let mut inv = vec![0u32; dim];
                for (i, &p) in fwd.iter().enumerate() {
                    inv[p as usize] = i as u32;
                }
                (fwd, inv)
            });
        let ordering = match &custom {
            Some((f, i)) => SymmetricOrdering::Custom(PermRef::new_checked(f, i, dim)),
            None => SymmetricOrdering::Amd,
        };
        let matrix = SparseColMat::new(
            SymbolicSparseColMat::new_checked(dim, dim, cp, None, ri),
            vals,
        );
        let symbolic = factorize_symbolic_cholesky(
            matrix.symbolic(),
            Side::Lower,
            ordering,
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

/// One-level map: within's map (Schwarz or its Coarse rung) or block Jacobi on the levels.
struct OneLevel<'a> {
    s: &'a Sys,
    within: Option<&'a within::Preconditioner>,
    lb: Vec<[f64; 4]>,
    /// With `within` and a coarse space: within's map and the level blocks as one partition of
    /// unity, `sc B sc + wl L wl`, sc = √(c/(c+1)), wl = 1/√(c+1), c the dof's subdomain count.
    pou: Option<(Vec<f64>, Vec<f64>)>,
}
impl OneLevel<'_> {
    fn levels(&self, x: &[f64], out: &mut [f64]) {
        let s = self.s;
        for g in 0..s.nnodes {
            let (kk, l) = s.node(g);
            let k = &s.kept[kk];
            let b = &self.lb[g];
            if k.width == 1 {
                let i = k.dof(0, l);
                out[i] = b[0] * x[i];
            } else {
                let (i, j) = (k.dof(0, l), k.dof(1, l));
                let (xi, xj) = (x[i], x[j]);
                out[i] = b[0] * xi + b[1] * xj;
                out[j] = b[2] * xi + b[3] * xj;
            }
        }
    }
    fn apply(&self, x: &[f64], out: &mut [f64]) {
        let s = self.s;
        if let (Some(p), Some((sc, wl))) = (self.within, &self.pou) {
            let xs: Vec<f64> = (0..s.n)
                .map(|i| if s.live[i] { sc[i] * x[i] } else { 0.0 })
                .collect();
            p.apply(&xs, out).expect("within apply");
            let xw: Vec<f64> = (0..s.n)
                .map(|i| if s.live[i] { wl[i] * x[i] } else { 0.0 })
                .collect();
            let mut lv = vec![0.0; s.n];
            self.levels(&xw, &mut lv);
            for i in 0..s.n {
                out[i] = sc[i] * out[i] + wl[i] * lv[i];
            }
        } else if let Some(p) = self.within {
            let xs: Vec<f64> = (0..s.n)
                .map(|i| if s.live[i] { x[i] } else { 0.0 })
                .collect();
            p.apply(&xs, out).expect("within apply");
        } else if true {
            self.levels(x, out);
        } else {
            for g in 0..s.nnodes {
                let (kk, l) = s.node(g);
                let k = &s.kept[kk];
                let b = &self.lb[g];
                if k.width == 1 {
                    let i = k.dof(0, l);
                    out[i] = b[0] * x[i];
                } else {
                    let (i, j) = (k.dof(0, l), k.dof(1, l));
                    let (xi, xj) = (x[i], x[j]);
                    out[i] = b[0] * xi + b[1] * xj;
                    out[j] = b[2] * xi + b[3] * xj;
                }
            }
        }
        for i in 0..s.n {
            if !s.live[i] {
                out[i] = 0.0;
            }
        }
    }
}

struct TwoLevel<'a> {
    one: &'a OneLevel<'a>,
    z: Sparse,
    sz: SzStore,
    factor: Factor,
}
impl TwoLevel<'_> {
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        let m = self.z.m;
        let mut c = vec![0.0; m];
        self.z.t_mul(x, &mut c);
        self.factor.solve(&mut c);
        let mut t = x.to_vec();
        self.sz.mul_add(&c, -1.0, &mut t);
        self.one.apply(&t, y);
        let mut d = vec![0.0; m];
        self.sz.t_mul(y, &mut d);
        self.factor.solve(&mut d);
        for (c, d) in c.iter_mut().zip(&d) {
            *c -= d;
        }
        self.z.mul_add(&c, 1.0, y);
    }
}

/// Ritz values of `M S` (its nonzero spectrum, via `A M Aᵀ` in observation space with the
/// Euclidean inner product: stable where the S inner product is not), ascending, after `steps`
/// Lanczos steps with full reorthogonalization. Extreme values converge first.
fn ritz(s: &Sys, m: &dyn Fn(&[f64], &mut [f64]), steps: usize) -> Vec<f64> {
    let (n, no) = (s.n, s.nobs);
    let r: Vec<f64> = (0..n)
        .map(|i| {
            if s.live[i] {
                ((i as f64 * 0.754_877_666_2).fract() - 0.5) * 2.0
            } else {
                0.0
            }
        })
        .collect();
    let mut u = vec![0.0; no];
    s.a_mul(&r, &mut u);
    let nu = norm(&u);
    u.iter_mut().for_each(|x| *x /= nu);
    let (mut al, mut be) = (Vec::new(), Vec::new());
    let mut basis: Vec<Vec<f64>> = vec![u.clone()];
    let (mut g, mut mg, mut w) = (vec![0.0; n], vec![0.0; n], vec![0.0; no]);
    for _ in 0..steps {
        s.at_mul(&u, &mut g);
        m(&g, &mut mg);
        s.a_mul(&mg, &mut w);
        al.push(dot(&w, &u));
        // full reorthogonalization (twice) against the basis
        for _ in 0..2 {
            for q in &basis {
                let c = dot(&w, q);
                w.iter_mut().zip(q).for_each(|(x, y)| *x -= c * y);
            }
        }
        let b = norm(&w);
        if !(b > 1e-12 * al.last().unwrap().abs()) {
            break;
        }
        be.push(b);
        u = w.iter().map(|x| x / b).collect();
        basis.push(u.clone());
    }
    let k = al.len();
    let tri = Mat::from_fn(k, k, |i, j| {
        if i == j {
            al[i]
        } else if i + 1 == j || j + 1 == i {
            be[i.min(j)]
        } else {
            0.0
        }
    });
    eigh(&tri).0
}

/// Symmetry and positivity of `m` on S's range: x = S a, y = S b for pseudo-random a, b.
fn symtest(s: &Sys, what: &str, m: &dyn Fn(&[f64], &mut [f64])) {
    let n = s.n;
    let mut worst_asym = 0.0f64;
    let mut min_ray = f64::INFINITY;
    for t in 0..6 {
        let ra: Vec<f64> = (0..n)
            .map(|i| {
                if s.live[i] {
                    ((i as f64 * (0.618_033_988_7 + 0.1 * t as f64)).fract() - 0.5)
                } else {
                    0.0
                }
            })
            .collect();
        let rb: Vec<f64> = (0..n)
            .map(|i| {
                if s.live[i] {
                    ((i as f64 * (0.414_213_562 + 0.07 * t as f64)).fract() - 0.5)
                } else {
                    0.0
                }
            })
            .collect();
        let (mut x, mut y) = (vec![0.0; n], vec![0.0; n]);
        s.s_mul(&ra, &mut x);
        s.s_mul(&rb, &mut y);
        let (mut mx, mut my) = (vec![0.0; n], vec![0.0; n]);
        m(&x, &mut mx);
        m(&y, &mut my);
        let (xmy, ymx) = (dot(&x, &my), dot(&y, &mx));
        let scale = (dot(&x, &mx).abs() * dot(&y, &my).abs()).sqrt().max(1e-300);
        worst_asym = worst_asym.max((xmy - ymx).abs() / scale);
        min_ray = min_ray.min(dot(&x, &mx) / dot(&x, &x));
        min_ray = min_ray.min(dot(&y, &my) / dot(&y, &y));
    }
    eprintln!(
        "SYM {what}: max |xMy − yMx| / √(xMx·yMy) = {worst_asym:.2e}; min xMx/xx = {min_ray:.3e}"
    );
}

fn report_ritz(what: &str, th: &[f64]) {
    let k = th.len();
    let lo: Vec<String> = th.iter().take(6).map(|x| format!("{x:.3e}")).collect();
    eprintln!(
        "KAPPA {what}: {k} steps, θmax {:.4}, θmin {:.3e}, κ {:.1}; lowest {}; below 1e-2·θmax: {}",
        th[k - 1],
        th[0],
        th[k - 1] / th[0],
        lo.join(" "),
        th.iter().filter(|&&x| x < 1e-2 * th[k - 1]).count()
    );
}

/// WLSMR=1 (scratch probe): within's own LSMR (`schwarz_precond::mlsmr`, its calibrated trigger and
/// certified stop, tol 1e-8, no reorthogonalization) on the spike's A_r and map, in place of `lsmr`.
struct AOp<'a>(&'a Sys);
impl schwarz_precond::Operator for AOp<'_> {
    fn nrows(&self) -> usize {
        self.0.nobs
    }
    fn ncols(&self) -> usize {
        self.0.n
    }
    fn apply_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        _: &mut schwarz_precond::MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        self.0.a_mul(x, y);
        Ok(())
    }
    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        _: &mut schwarz_precond::MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        self.0.at_mul(x, y);
        Ok(())
    }
    /// The largest live column norm, sqrt(max diag S): the floor within's SystemMatrix uses.
    fn norm_floor(&self) -> Result<f64, schwarz_precond::SolveError> {
        let s = self.0;
        Ok((0..s.n)
            .filter(|&j| s.live[j])
            .map(|j| s.d[j])
            .fold(0.0, f64::max)
            .sqrt())
    }
}
struct MOp<'a>(usize, &'a (dyn Fn(&[f64], &mut [f64]) + Sync));
impl schwarz_precond::Operator for MOp<'_> {
    fn nrows(&self) -> usize {
        self.0
    }
    fn ncols(&self) -> usize {
        self.0
    }
    fn apply_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        _: &mut schwarz_precond::MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        (self.1)(x, y);
        Ok(())
    }
    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        _: &mut schwarz_precond::MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        (self.1)(x, y);
        Ok(())
    }
}
/// Q4: records every iteration's (iteration, relative normal-equation residual, seconds) and
/// never fires.
struct Record(std::sync::Arc<std::sync::Mutex<Vec<(usize, f64, f64)>>>, Instant);
struct RecordRun(std::sync::Arc<std::sync::Mutex<Vec<(usize, f64, f64)>>>, Instant);
impl schwarz_precond::EscalationPolicy for Record {
    fn handler(&self) -> Box<dyn schwarz_precond::EscalationHandler> {
        Box::new(RecordRun(self.0.clone(), self.1))
    }
}
impl schwarz_precond::EscalationHandler for RecordRun {
    fn should_escalate(&mut self, p: schwarz_precond::Progress) -> bool {
        self.0
            .lock()
            .unwrap()
            .push((p.iteration, p.normal_eq_residual, self.1.elapsed().as_secs_f64()));
        false
    }
}

/// Q4 rule C: after `w` iterations, the remaining iterations projected from the last `w`
/// iterations' rate; climbs when they exceed `limit` (θ·B).
#[derive(Clone, Copy)]
struct Remainder {
    w: usize,
    limit: f64,
    tol: f64,
}
struct RemainderRun(Remainder, Vec<f64>);
impl schwarz_precond::EscalationPolicy for Remainder {
    fn handler(&self) -> Box<dyn schwarz_precond::EscalationHandler> {
        Box::new(RemainderRun(*self, Vec::new()))
    }
}
impl schwarz_precond::EscalationHandler for RemainderRun {
    fn should_escalate(&mut self, p: schwarz_precond::Progress) -> bool {
        let r = p.normal_eq_residual.max(f64::MIN_POSITIVE).log10();
        self.1.push(r);
        let (w, k) = (self.0.w, self.1.len());
        if k <= w {
            return false;
        }
        let rate = (self.1[k - 1 - w] - r) / w as f64;
        let left = r - self.0.tol.log10();
        left > 0.0 && (rate <= 0.0 || left / rate > self.0.limit)
    }
}

/// `HANDOFF` rule: `stale:<window>:<threshold>` (main's Staleness) or `rem:<w>:<θ·B>`.
fn handoff_rule(spec: &str) -> Box<dyn schwarz_precond::EscalationPolicy> {
    let f: Vec<&str> = spec.split(':').collect();
    match f[0] {
        "stale" => Box::new(
            schwarz_precond::Staleness::try_new(f[1].parse().unwrap(), f[2].parse().unwrap())
                .unwrap(),
        ),
        "rem" => Box::new(Remainder {
            w: f[1].parse().unwrap(),
            limit: f[2].parse().unwrap(),
            tol: 1e-8,
        }),
        k => panic!("HANDOFF={k}"),
    }
}

fn wl_run(
    s: &Sys,
    b: &[f64],
    m: &(dyn Fn(&[f64], &mut [f64]) + Sync),
    maxit: usize,
    start: Option<&[f64]>,
    escalation: Option<&dyn schwarz_precond::EscalationPolicy>,
) -> Result<schwarz_precond::LsmrResult, schwarz_precond::SolveError> {
    let opts = schwarz_precond::MlsmrOptions {
        escalation,
        local_size: None,
    };
    schwarz_precond::mlsmr(&AOp(s), b, &MOp(s.n, m), 1e-8, maxit, start, opts)
}

fn wl_report(s: &Sys, b: &[f64], r: &schwarz_precond::LsmrResult, its: usize) -> String {
    // the spike's yardstick on within's answer: ‖A_rᵀ(b − A_r x)‖ / ‖A_rᵀ b‖
    let (mut ax, mut g, mut g0) = (vec![0.0; s.nobs], vec![0.0; s.n], vec![0.0; s.n]);
    s.a_mul(&r.x, &mut ax);
    ax.iter_mut().zip(b).for_each(|(a, bi)| *a = bi - *a);
    s.at_mul(&ax, &mut g);
    s.at_mul(b, &mut g0);
    format!(
        "within-lsmr {} its, stop {:?}, M-metric rel {:.1e}, true rel {:.1e}",
        its,
        r.stop_reason,
        r.normal_eq_residual,
        norm(&g) / norm(&g0)
    )
}

/// `HIST=<path>`: writes the run's history to `<path>.<tag>`.
fn within_lsmr(
    s: &Sys,
    yv: &[f64],
    m: &(dyn Fn(&[f64], &mut [f64]) + Sync),
    maxit: usize,
    tag: &str,
) -> String {
    let mut b = yv.to_vec();
    s.proj(&mut b);
    let hist = std::env::var("HIST").ok();
    let rec = Record(Default::default(), Instant::now());
    let esc = hist
        .as_ref()
        .map(|_| &rec as &dyn schwarz_precond::EscalationPolicy);
    let out = match wl_run(s, &b, m, maxit, None, esc) {
        Ok(r) => wl_report(s, &b, &r, r.iterations),
        Err(e) => format!("within-lsmr error {e}"),
    };
    if let Some(h) = hist {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{h}.{tag}")).unwrap());
        for (k, r, t) in rec.0.lock().unwrap().iter() {
            writeln!(f, "{k} {r:.6e} {t:.6}").unwrap();
        }
    }
    out
}

/// `HANDOFF=<rule>`: Schwarz with the rule; on its firing, the coarse map from the iterate, as
/// main's ladder resumes a solve. The coarse space is built before either run, so its build
/// counts in the total only when the run climbed.
fn within_handoff(
    s: &Sys,
    yv: &[f64],
    one: &(dyn Fn(&[f64], &mut [f64]) + Sync),
    two: &(dyn Fn(&[f64], &mut [f64]) + Sync),
    maxit: usize,
    rule: &str,
    coarse_build: f64,
) -> String {
    let mut b = yv.to_vec();
    s.proj(&mut b);
    let policy = handoff_rule(rule);
    let t = Instant::now();
    let r1 = match wl_run(s, &b, one, maxit, None, Some(policy.as_ref())) {
        Ok(r) => r,
        Err(e) => return format!("handoff error {e}"),
    };
    let t1 = t.elapsed().as_secs_f64();
    if r1.stop_reason != schwarz_precond::LsmrStopReason::Escalated {
        return format!(
            "HANDOFF {rule}: no climb; schwarz {} its {t1:.3}s; model total solve {t1:.3}s; {}",
            r1.iterations,
            wl_report(s, &b, &r1, r1.iterations)
        );
    }
    let t = Instant::now();
    let r2 = match wl_run(s, &b, two, maxit - r1.iterations, Some(&r1.x), None) {
        Ok(r) => r,
        Err(e) => return format!("handoff error after climb {e}"),
    };
    let t2 = t.elapsed().as_secs_f64();
    format!(
        "HANDOFF {rule}: climbed at {}; coarse {} its {t2:.3}s; schwarz {t1:.3}s; model total solve {:.3}s (with coarse build {coarse_build:.3}s); {}",
        r1.iterations,
        r2.iterations,
        t1 + coarse_build + t2,
        wl_report(s, &b, &r2, r1.iterations + r2.iterations)
    )
}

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
    let (mut av, mut r, mut ar) = (vec![0.0; s.nobs], vec![0.0; s.nobs], vec![0.0; n]);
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
        let (f1, f2, f3) = (
            thetabar * rho / (rhoold * rhobarold),
            zeta / (rho * rhobar),
            thetanew / rho,
        );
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
    let one_kind = env_s("ONE", "levels");
    let coarse_kind = env_s(
        "COARSE",
        if one_kind == "levels" {
            "patch"
        } else {
            "none"
        },
    );
    let (theta, tau, cap, ringcap) = (
        env_f("THETA", 0.5),
        env_f("TAU", 1e-2),
        env_u("CAP", 64),
        env_u("RINGCAP", 64),
    );
    // Q9. HUBSEARCH=winfirst|hubsfirst: the hub cut found inside one run (needs FILLBUDGET). Every
    // candidate over HUBF × mean is a hub level (no MAXHUB), the islands, rigid columns and windows
    // are built with all of them removed, and the budget's symbolic search runs over one order:
    // forced columns, then windows by score and hub units in reach order (winfirst), or the reverse
    // (hubsfirst). Replaces the outer doubling over MAXHUB, which rebuilt the construction per prefix.
    let hubsearch = env_s("HUBSEARCH", "");
    let (hubf, maxhub) = (
        env_f("HUBF", 8.0),
        if hubsearch.is_empty() { env_u("MAXHUB", 256) } else { usize::MAX },
    );
    let (null_piv, znull, rcut) = (
        env_f("NULLPIV", 1e-11),
        env_f("ZNULL", 1e-13),
        env_f("RCUT", 1e-12),
    );
    let maxit = env_u("MAXIT", 2000);
    let mut clock = Clock(Instant::now());
    let t_all = Instant::now();
    let (terms, resp, weights) = load(&dir);
    if weights.is_some() {
        eprintln!("  observation weights read");
    }
    clock.lap("read");

    let solver = (one_kind != "levels").then(|| {
        let effects: Vec<Effect> = terms
            .iter()
            .map(|(c, i, z)| match z {
                Some(z) => Effect::new(c, *i, [&z[..]]).unwrap(),
                None => Effect::new(c, *i, std::iter::empty::<&[f64]>()).unwrap(),
            })
            .collect();
        let design = Design::new(effects).unwrap();
        let config = match one_kind.as_str() {
            "schwarz" => {
                // local solver knobs: SCHUR=exact, SPLIT=<split/merge count, 0 = none>, DENSE=<threshold>
                let mut ls = LocalSolverConfig::default();
                if env_s("SCHUR", "approx") == "exact" {
                    ls.schur = within::SchurMode::Exact;
                }
                if let Ok(v) = std::env::var("SPLIT") {
                    let k: u32 = v.parse().unwrap();
                    ls.approx_chol.split_merge = (k > 0).then_some(k);
                }
                if let Ok(v) = std::env::var("DENSE") {
                    ls.dense_threshold = v.parse().unwrap();
                }
                eprintln!("  local solver {ls:?}");
                PreconditionerConfig::Schwarz(Schwarz { local_solver: ls })
            }
            k => panic!("ONE={k}"),
        };
        let solver = Solver::new(design, weights.as_deref(), &config).expect("solver");
        eprintln!(
            "  within warnings {:?}",
            solver.warnings()
        );
        solver
    });
    let t_within = clock.lap(&format!("within {one_kind} build"));
    let pre = solver.as_ref().map(|s| s.preconditioner().expect("map"));

    let (mut s, e) = build_sys(&terms, weights.as_deref());
    let n = s.n;
    if let Some(p) = pre {
        assert_eq!(p.nrows(), n, "within's kept layout");
    }
    let mut yv = vec![0.0; s.nobs];
    {
        let we = &terms[e].0;
        let mut next = s.wptr.clone();
        for i in 0..s.nobs {
            let k = we[i] as usize;
            yv[next[k]] = resp[i] * weights.as_ref().map_or(1.0, |w| w[i].sqrt());
            next[k] += 1;
        }
    }
    drop(resp);
    if std::env::var("WCHECK").is_ok() {
        // the eliminated term's projection must be idempotent (weighted orthogonality of its columns)
        let mut u: Vec<f64> = (0..s.nobs)
            .map(|i| ((i * 7919 % 1009) as f64) - 504.0)
            .collect();
        s.proj(&mut u);
        let mut v = u.clone();
        s.proj(&mut v);
        let d: f64 = u
            .iter()
            .zip(&v)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        eprintln!("  WCHECK |P(Pu) - Pu| / |Pu| = {:.2e}", d / norm(&u));
    }
    let blocks = node_blocks(&s);
    for g in 0..s.nnodes {
        let (kk, l) = s.node(g);
        let k = &s.kept[kk];
        for c in 0..k.width {
            s.d[k.dof(c, l)] = blocks[g][3 * c];
        }
    }
    let dmax = s.d.iter().cloned().fold(0.0, f64::max);
    s.live = s.d.iter().map(|&x| x > 1e-12 * dmax).collect();
    // LIVEREL=<r>: a dof is live when its Schur diagonal exceeds r times its own column's squared
    // norm, instead of 1e-12 of the largest diagonal anywhere (probe for the convergence contract).
    let liverel = env_f("LIVEREL", -1.0);
    if liverel >= 0.0 {
        let mut col = vec![0.0; s.n];
        for k in &s.kept {
            for l in 0..k.nl {
                for c in 0..k.width {
                    col[k.dof(c, l)] = k.obs[k.optr[l]..k.optr[l + 1]]
                        .iter()
                        .map(|&i| k.r(c, i as usize).powi(2))
                        .sum();
                }
            }
        }
        let old = s.live.iter().filter(|&&l| l).count();
        s.live = (0..s.n)
            .map(|j| col[j] > 0.0 && s.d[j] > liverel * col[j])
            .collect();
        let new = s.live.iter().filter(|&&l| l).count();
        eprintln!("  LIVEREL {liverel:e}: live {new} (global rule {old})");
    }
    let s = s;
    let lb: Vec<[f64; 4]> = (0..s.nnodes)
        .map(|g| {
            let (kk, l) = s.node(g);
            let k = &s.kept[kk];
            let b = blocks[g];
            if k.width == 1 {
                [
                    if s.live[k.dof(0, l)] { 1.0 / b[0] } else { 0.0 },
                    0.0,
                    0.0,
                    0.0,
                ]
            } else {
                let (li, ls) = (
                    s.live[k.dof(0, l)] as u8 as f64,
                    s.live[k.dof(1, l)] as u8 as f64,
                );
                pinv2(b[0] * li, b[1] * li * ls, b[3] * ls)
            }
        })
        .collect();
    drop(blocks);
    let nlive = s.live.iter().filter(|&&l| l).count();
    let desc: Vec<String> = s
        .kept
        .iter()
        .map(|k| format!("{}×{}", k.nl, k.width))
        .collect();
    eprintln!(
        "  N {} eliminated term {e} ({} levels, {} channels); kept {}; unknowns {n}, live {nlive}",
        s.nobs,
        s.wptr.len() - 1,
        s.ne,
        desc.join(" + ")
    );
    let t_sys = clock.lap("spike system, level blocks");
    // each kept channel's subdomain count: the other kept terms' channels plus e's
    let total_w: usize = s.kept.iter().map(|k| k.width).sum();
    let mut cnt = vec![0.0f64; n];
    for k in &s.kept {
        let c = (total_w - k.width + s.ne) as f64;
        cnt[k.start..k.start + k.nl * k.width]
            .iter_mut()
            .for_each(|x| *x = c);
    }
    // MIX=0: no Schwarz + levels mix; the local test then runs against plain Schwarz (unit weights)
    let mix = env_u("MIX", 1) == 1;
    let pou = (pre.is_some() && coarse_kind != "none" && mix).then(|| {
        (
            cnt.iter()
                .map(|&c| (c / (c + 1.0)).sqrt())
                .collect::<Vec<f64>>(),
            cnt.iter()
                .map(|&c| 1.0 / (c + 1.0).sqrt())
                .collect::<Vec<f64>>(),
        )
    });
    // LOCALMIX=1 (scratch probe): the local test's M_w is main's Schwarz cut to the window (level
    // blocks + pairs at 1/sqrt(c+1)), while the global one-level map stays within's own.
    let wl_local: Option<Vec<f64>> =
        (env_u("LOCALMIX", 0) == 1).then(|| cnt.iter().map(|&c| 1.0 / (c + 1.0).sqrt()).collect());
    let one = OneLevel {
        s: &s,
        within: pre,
        lb,
        pou,
    };

    let kappa = env_u("KAPPA", 0);
    if coarse_kind == "none" {
        if kappa > 0 {
            symtest(&s, &format!("{one_kind} alone"), &|x, y| one.apply(x, y));
            report_ritz(
                &format!("{one_kind} alone"),
                &ritz(&s, &|x, y| one.apply(x, y), kappa),
            );
        }
        let t = Instant::now();
        let its = if env_u("WLSMR", 0) == 1 {
            within_lsmr(&s, &yv, &|x: &[f64], y: &mut [f64]| one.apply(x, y), maxit, "schwarz")
        } else {
            lsmr(&s, &yv, &|x, y| one.apply(x, y), maxit)
        };
        heap_mark("solve");
        eprintln!(
            "RESULT {one_kind} alone  LSMR 1e-5/6/7/8: {its}  (solve {:.3}s)  build {t_within:.3}s  total {:.3}s  peak {:.2} GB",
            t.elapsed().as_secs_f64(),
            t_all.elapsed().as_secs_f64(),
            maxrss_gb()
        );
        return;
    }
    assert!(
        one_kind != "coarse",
        "the patch runs on Schwarz or the level blocks"
    );
    let t_build = Instant::now();

    // θmax(M1 S) by Lanczos in the S inner product
    let tmaxit = env_u("TMAXIT", 12);
    let mut v: Vec<f64> = (0..n)
        .map(|i| {
            if s.live[i] {
                ((i as f64 * 0.618_033_988_7).fract() - 0.5) * 2.0
            } else {
                0.0
            }
        })
        .collect();
    let (mut sv, mut mv) = (vec![0.0; n], vec![0.0; n]);
    s.s_mul(&v, &mut sv);
    let nv = dot(&v, &sv).sqrt();
    v.iter_mut().for_each(|x| *x /= nv);
    sv.iter_mut().for_each(|x| *x /= nv);
    let (mut al, mut be) = (Vec::new(), Vec::new());
    let (mut vprev, mut bprev) = (vec![0.0; n], 0.0);
    // TMAXFIX set: no Lanczos steps (θmax is not used)
    let tmaxit = if env_f("TMAXFIX", -1.0) > 0.0 { 0 } else { tmaxit };
    for _ in 0..tmaxit {
        one.apply(&sv, &mut mv);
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
    let tri = Mat::from_fn(k, k, |i, j| {
        if i == j {
            al[i]
        } else if i + 1 == j || j + 1 == i {
            be[i.min(j)]
        } else {
            0.0
        }
    });
    let tmax = if k == 0 { f64::NAN } else { eigh(&tri).0[k - 1] };
    drop((v, sv, mv, vprev));
    let t_tmax = clock.lap(&format!("θmax(M1 S) ≈ {tmax:.3} ({k} Lanczos steps)"));
    // Q7. TMAXFIX=<θ> (scratch probe): use a fixed θmax in place of the Lanczos estimate (logged above).
    let tmax = {
        let f = env_f("TMAXFIX", -1.0);
        if f > 0.0 { f } else { tmax }
    };

    // hubs: levels touching many more eliminated levels than the mean
    let nwork: Vec<usize> = (0..s.nnodes)
        .into_par_iter()
        .map(|g| {
            let (kk, l) = s.node(g);
            let k = &s.kept[kk];
            let obs = &k.obs[k.optr[l]..k.optr[l + 1]];
            obs.windows(2)
                .filter(|p| s.wo[p[0] as usize] != s.wo[p[1] as usize])
                .count()
                + (!obs.is_empty()) as usize
        })
        .collect();
    let meanw = nwork.iter().sum::<usize>() as f64 / s.nnodes as f64;
    let mut cand: Vec<usize> = (0..s.nnodes)
        .filter(|&g| nwork[g] as f64 > hubf * meanw)
        .collect();
    cand.sort_by_key(|&g| std::cmp::Reverse(nwork[g]));
    let n_cand = cand.len();
    cand.truncate(maxhub);
    let mut hub = vec![false; s.nnodes];
    cand.iter().for_each(|&g| hub[g] = true);
    let n_hub = cand.len();

    // components of S's pattern, in one union-find pass over the eliminated levels: every live
    // non-hub kept level a level touches joins it (direct coupling shares the level too). Without
    // coupling through w (dinv 0), only the levels at one observation join.
    let nn = s.nnodes;
    let nw = s.wptr.len() - 1;
    let node_live: Vec<bool> = (0..nn)
        .map(|g| {
            let (kk, l) = s.node(g);
            let k = &s.kept[kk];
            (0..k.width).any(|c| s.live[k.dof(c, l)])
        })
        .collect();
    let mut uf: Vec<u32> = (0..nn as u32).collect();
    for w in 0..nw {
        let through = s.dinv[w].iter().any(|&x| x != 0.0);
        let mut root: Option<u32> = None;
        for i in s.wptr[w]..s.wptr[w + 1] {
            if !through {
                root = None;
            }
            for k in &s.kept {
                let g = k.node_off + k.lev[i] as usize;
                if hub[g] || !node_live[g] {
                    continue;
                }
                let a = find(&mut uf, g as u32);
                match root {
                    None => root = Some(a),
                    Some(r) if r != a => {
                        let m = a.min(r);
                        uf[a.max(r) as usize] = m;
                        root = Some(m);
                    }
                    _ => {}
                }
            }
        }
    }
    let cc: Vec<u32> = (0..nn as u32).map(|g| find(&mut uf, g)).collect();
    drop(uf);
    // HUBSEARCH: per component root, the largest reach rank among the hub levels it touches
    // (u32::MAX: none). A component cut off by hubs is an island only while all of them are kept,
    // so its columns enter the search right after its last hub.
    let hub_adj: Vec<u32> = if hubsearch.is_empty() {
        Vec::new()
    } else {
        let mut rank = vec![u32::MAX; nn];
        cand.iter().enumerate().for_each(|(i, &g)| rank[g] = i as u32);
        let mut adj = vec![u32::MAX; nn];
        let mut roots: Vec<u32> = Vec::new();
        let mut flush = |roots: &mut Vec<u32>, top: u32, adj: &mut Vec<u32>| {
            if top != u32::MAX {
                for &r in roots.iter() {
                    let a = &mut adj[r as usize];
                    *a = if *a == u32::MAX { top } else { (*a).max(top) };
                }
            }
            roots.clear();
        };
        for w in 0..nw {
            let through = s.dinv[w].iter().any(|&x| x != 0.0);
            let mut top = u32::MAX;
            for i in s.wptr[w]..s.wptr[w + 1] {
                if !through {
                    flush(&mut roots, top, &mut adj);
                    top = u32::MAX;
                }
                for k in &s.kept {
                    let g = k.node_off + k.lev[i] as usize;
                    if !node_live[g] {
                        continue;
                    }
                    if hub[g] {
                        top = if top == u32::MAX { rank[g] } else { top.max(rank[g]) };
                    } else {
                        roots.push(cc[g]);
                    }
                }
            }
            flush(&mut roots, top, &mut adj);
        }
        adj
    };
    let t_cc = clock.lap("components (union-find over the eliminated levels)");

    // per eliminated level w: its members (kept non-hub levels) with their moments a_gw and shares
    // σ_gw = √(Σ dinv_w a_gw² / d_g); the coupling w adds between g and h is at most σ_gw σ_hw in
    // the strength measure. Stored, sorted by id, when w has more than HCAP members (then only its
    // top HCAP by share, ties to the lower id) or when the list is at most half its observations.
    // A pair through a stored w enters the strength only when both are on the list.
    let hcap = env_u("HCAP", 64);
    let sigma = |a: &[[f64; 2]; 2], g: usize, w: usize| -> f64 {
        let (kk, l) = s.node(g);
        let k = &s.kept[kk];
        let mut t = 0.0;
        for c in 0..k.width {
            let d = k.dof(c, l);
            if s.live[d] {
                for ce in 0..s.ne {
                    t += s.dinv[w][ce] * a[ce][c] * a[ce][c] / s.d[d];
                }
            }
        }
        t.sqrt()
    };
    let lists: Vec<Option<Vec<(u32, [[f64; 2]; 2])>>> = (0..nw)
        .into_par_iter()
        .with_min_len(256)
        .map(|w| {
            let nobs_w = s.wptr[w + 1] - s.wptr[w];
            if nobs_w * s.kept.len() <= 2 {
                return None;
            }
            let mut mem: Vec<(u32, u32)> = (s.wptr[w]..s.wptr[w + 1])
                .flat_map(|i| {
                    s.kept
                        .iter()
                        .map(move |k| ((k.node_off + k.lev[i] as usize) as u32, i as u32))
                })
                .filter(|&(g, _)| !hub[g as usize])
                .collect();
            mem.sort_unstable();
            let mut list: Vec<(u32, [[f64; 2]; 2])> = Vec::new();
            let mut p = 0;
            while p < mem.len() {
                let g = mem[p].0;
                let k = &s.kept[s.node(g as usize).0];
                let mut a = [[0.0; 2]; 2];
                while p < mem.len() && mem[p].0 == g {
                    let i = mem[p].1 as usize;
                    for ce in 0..s.ne {
                        for c in 0..k.width {
                            a[ce][c] += s.de(ce, i) * k.r(c, i);
                        }
                    }
                    p += 1;
                }
                list.push((g, a));
            }
            if list.len() > hcap {
                let mut keyed: Vec<(f64, u32, [[f64; 2]; 2])> = list
                    .into_iter()
                    .map(|(g, a)| (sigma(&a, g as usize, w), g, a))
                    .collect();
                keyed.select_nth_unstable_by(hcap - 1, |x, y| {
                    y.0.total_cmp(&x.0).then(x.1.cmp(&y.1))
                });
                keyed.truncate(hcap);
                let mut top: Vec<(u32, [[f64; 2]; 2])> =
                    keyed.into_iter().map(|(_, g, a)| (g, a)).collect();
                top.sort_unstable_by_key(|e| e.0);
                // in-place collect keeps the source's capacity
                top.shrink_to_fit();
                Some(top)
            } else if 2 * list.len() <= nobs_w * s.kept.len() {
                list.shrink_to_fit();
                Some(list)
            } else {
                None
            }
        })
        .collect();
    let n_stored = lists.iter().filter(|l| l.is_some()).count();
    let n_capped = (0..nw)
        .filter(|&w| {
            lists[w].as_ref().is_some_and(|l| {
                l.len() == hcap && (s.wptr[w + 1] - s.wptr[w]) * s.kept.len() > hcap
            })
        })
        .count();
    let stored_entries: usize = lists.iter().flatten().map(Vec::len).sum();
    let t_tau = clock.lap(&format!("member lists: {n_stored} eliminated levels stored ({stored_entries} entries), ≤ {n_capped} capped at {hcap}"));

    // strength graph over non-hub nodes: one dense accumulator per thread, only strong edges kept
    let ndof = |g: usize, c: usize| {
        let (kk, l) = s.node(g);
        s.kept[kk].dof(c, l)
    };
    struct GraphScratch {
        acc: Vec<[f64; 4]>,
        mark: Vec<bool>,
        touched: Vec<u32>,
        pairs: usize,
        scanned: usize,
    }
    let slots: Vec<std::sync::Mutex<Option<GraphScratch>>> = (0..rayon::current_num_threads())
        .map(|_| std::sync::Mutex::new(None))
        .collect();
    let strong: Vec<Vec<(u32, f64)>> = (0..nn)
        .into_par_iter()
        .with_min_len(256)
        .map(|g| {
            if hub[g] {
                return Vec::new();
            }
            let mut slot = slots[rayon::current_thread_index().unwrap_or(0)]
                .lock()
                .unwrap();
            let sc = slot.get_or_insert_with(|| GraphScratch {
                acc: vec![[0.0; 4]; nn],
                mark: vec![false; nn],
                touched: Vec::new(),
                pairs: 0,
                scanned: 0,
            });
            let GraphScratch {
                acc,
                mark,
                touched,
                pairs,
                scanned,
            } = sc;
            let (kg, lg) = s.node(g);
            let k = &s.kept[kg];
            let obs = &k.obs[k.optr[lg]..k.optr[lg + 1]];
            let mut add = |h: usize, idx: usize, v: f64, acc: &mut Vec<[f64; 4]>| {
                if !mark[h] {
                    mark[h] = true;
                    touched.push(h as u32);
                }
                acc[h][idx] += v;
            };
            // direct: other kept terms at the same observations
            for &i in obs {
                let i = i as usize;
                for (kh, k2) in s.kept.iter().enumerate() {
                    if kh == kg {
                        continue;
                    }
                    let h = k2.node_off + k2.lev[i] as usize;
                    if hub[h] {
                        continue;
                    }
                    for c in 0..k.width {
                        for c2 in 0..k2.width {
                            add(h, 2 * c + c2, k.r(c, i) * k2.r(c2, i), acc);
                        }
                    }
                }
            }
            // through the eliminated term: g's moments at w, then w's members (top HCAP if capped)
            let mut p = 0;
            while p < obs.len() {
                let w = s.wo[obs[p] as usize] as usize;
                let mut a = [[0.0; 2]; 2];
                while p < obs.len() && s.wo[obs[p] as usize] as usize == w {
                    let i = obs[p] as usize;
                    for ce in 0..s.ne {
                        for c in 0..k.width {
                            a[ce][c] += s.de(ce, i) * k.r(c, i);
                        }
                    }
                    p += 1;
                }
                if let Some(list) = &lists[w] {
                    // a stored level: the pairs on its list, g only if it is on it
                    if list.binary_search_by_key(&(g as u32), |e| e.0).is_err() {
                        continue;
                    }
                    *scanned += list.len();
                    for &(h, ref ah) in list {
                        let h = h as usize;
                        if h == g {
                            continue;
                        }
                        let w2 = s.kept[s.node(h).0].width;
                        for c in 0..k.width {
                            for c2 in 0..w2 {
                                let mut v = 0.0;
                                for ce in 0..s.ne {
                                    v += s.dinv[w][ce] * a[ce][c] * ah[ce][c2];
                                }
                                add(h, 2 * c + c2, -v, acc);
                            }
                        }
                    }
                } else {
                    *scanned += s.wptr[w + 1] - s.wptr[w];
                    for j in s.wptr[w]..s.wptr[w + 1] {
                        for k2 in &s.kept {
                            let h = k2.node_off + k2.lev[j] as usize;
                            if h == g || hub[h] {
                                continue;
                            }
                            for c in 0..k.width {
                                for c2 in 0..k2.width {
                                    let mut v = 0.0;
                                    for ce in 0..s.ne {
                                        v += s.dinv[w][ce] * a[ce][c] * s.de(ce, j) * k2.r(c2, j);
                                    }
                                    add(h, 2 * c + c2, -v, acc);
                                }
                            }
                        }
                    }
                }
            }
            touched.sort_unstable();
            // no preallocation: the collected lists keep their capacity
            let mut out = Vec::new();
            for &h in touched.iter() {
                let h = h as usize;
                let (kh, _) = s.node(h);
                let mut st = 0.0;
                for c in 0..k.width {
                    for c2 in 0..s.kept[kh].width {
                        let (i, j) = (ndof(g, c), ndof(h, c2));
                        if s.live[i] && s.live[j] {
                            st += acc[h][2 * c + c2].abs() / (s.d[i] * s.d[j]).sqrt();
                        }
                    }
                }
                if st > 1e-14 {
                    *pairs += 1;
                    if st > theta {
                        out.push((h as u32, st));
                    }
                }
                acc[h] = [0.0; 4];
                mark[h] = false;
            }
            touched.clear();
            out
        })
        .collect();
    let (mut n_edges, mut n_scanned) = (0, 0);
    for slot in slots {
        if let Some(sc) = slot.into_inner().unwrap() {
            n_edges += sc.pairs;
            n_scanned += sc.scanned;
        }
    }
    let n_strong: usize = strong.iter().map(Vec::len).sum();
    let active: Vec<bool> = (0..nn).map(|g| !hub[g]).collect();
    let mut csize = vec![0usize; nn];
    (0..nn)
        .filter(|&g| !hub[g])
        .for_each(|g| csize[cc[g] as usize] += 1);
    let small = |g: usize| csize[cc[g] as usize] <= cap;
    let scc = components(nn, &strong, |_| true, &active);
    let mut ssize = vec![0usize; nn];
    (0..nn)
        .filter(|&g| !hub[g])
        .for_each(|g| ssize[scc[g] as usize] += 1);
    let t_graph = t_cc + t_tau + clock.lap(&format!(
        "hubs {n_hub} (of {n_cand} candidates, > {hubf}× mean {meanw:.1} eliminated levels); strength graph {n_edges} pairs, {n_strong} strong, {:.2} entries scanned per obs; components {}, largest {}",
        n_scanned as f64 / s.nobs as f64,
        csize.iter().filter(|&&c| c > 0).count(),
        csize.iter().max().unwrap()
    ));

    // strong windows
    let mut order: Vec<u32> = (0..nn as u32).filter(|&g| !hub[g as usize]).collect();
    order.sort_by_key(|&g| (scc[g as usize], g));
    let mut assigned = vec![false; nn];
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
                for &(z, _) in &strong[x as usize] {
                    if !assigned[z as usize] && core.len() < cap {
                        assigned[z as usize] = true;
                        core.push(z);
                        nxt.push(z);
                    }
                }
            }
            frontier = nxt;
        }
        let mut ring: Vec<(u32, f64)> = Vec::new();
        for &x in &core {
            ring.extend(strong[x as usize].iter().copied());
        }
        ring.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        ring.dedup_by_key(|e| e.0);
        let coreset: std::collections::HashSet<u32> = core.iter().copied().collect();
        ring.retain(|e| !coreset.contains(&e.0));
        ring.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        ring.truncate(ringcap);
        let mut nodes: Vec<u32> = core
            .iter()
            .copied()
            .chain(ring.iter().map(|e| e.0))
            .collect();
        nodes.sort_unstable();
        windows.push((core, nodes));
    }
    drop((order, assigned));
    let wmax = windows.iter().map(|w| w.1.len()).max().unwrap_or(0);
    let wmean =
        windows.iter().map(|w| w.1.len()).sum::<usize>() as f64 / windows.len().max(1) as f64;
    let t_windows = clock.lap(&format!(
        "windows: {} (levels mean {wmean:.1} max {wmax})",
        windows.len()
    ));

    let live_dofs = |nodes: &[u32]| -> Vec<u32> {
        let mut d = Vec::new();
        for &g in nodes {
            let (kk, l) = s.node(g as usize);
            let k = &s.kept[kk];
            for c in 0..k.width {
                let dof = k.dof(c, l);
                if s.live[dof] {
                    d.push(dof as u32);
                }
            }
        }
        d
    };
    // local spectral test against block Jacobi on the window
    // CONDTAU=<τ> (scratch probe): islands keep only the eigenvectors below τ·θmax, by the same test
    // as the windows, in place of their whole range. Negative (default): the whole range.
    let condtau = env_f("CONDTAU", -1.0);
    let thr = tau * tmax;
    let unit = vec![1.0; n];
    // The local spectral test on one support: windows (core + ring) and, under CONDTAU, islands
    // (core = nodes = the small group). Keeps eigenvectors of S_ww v = λ M_w v below `thr`.
    // Q7. PENCILM=levels (scratch probe): the windows' M_w is the level blocks' pseudo-inverses alone
    // (block Jacobi on the levels, from S's own diagonal blocks), not within's Schwarz cut to the window.
    let pencil_levels = env_s("PENCILM", "schwarz") == "levels";
    // PENCILM=dlevels: the level blocks at within's partition weights, D L⁺ D, without the pair
    // subdomains. Within's Schwarz cut to the window is D (L⁺ + Σ P⁺) D ⪰ D L⁺ D, so this test keeps
    // every mode the Schwarz test keeps at the same τ (the (c+1) per dof is in D), plus false positives.
    let pencil_dlevels = env_s("PENCILM", "schwarz") == "dlevels";
    let spectral = |pos: &mut Vec<u32>, core: &[u32], nodes: &[u32], thr: f64| -> Vec<(Vec<u32>, Vec<f64>, f64)> {
                let ix = live_dofs(nodes);
                let m = ix.len();
                if m == 0 {
                    return Vec::new();
                }
                let (gw, pw) = local_parts(&s, nodes, &ix, pos);
                let sww = Mat::from_fn(m, m, |i, j| gw[(i, j)] - pw[0][(i, j)] - pw[1][(i, j)]);
                // the dof's node and channel, and Mw = the level blocks' pseudo-inverses
                let mut chan = vec![(0usize, 0usize); m];
                for (q, &d) in ix.iter().enumerate() {
                    let kk = s.kept.partition_point(|k| k.start <= d as usize) - 1;
                    chan[q] = (kk, (d as usize - s.kept[kk].start) / s.kept[kk].nl);
                }
                let mut owner = vec![0usize; m];
                let mut mw = Mat::<f64>::zeros(m, m);
                let mut q = 0;
                for (a, &g) in nodes.iter().enumerate() {
                    let (kk, l) = s.node(g as usize);
                    let k = &s.kept[kk];
                    let b = one.lb[g as usize];
                    let first = q;
                    let mut chans = Vec::new();
                    for c in 0..k.width {
                        if s.live[k.dof(c, l)] {
                            owner[q] = a;
                            chans.push((q, c));
                            q += 1;
                        }
                    }
                    let _ = first;
                    for &(qa, ca) in &chans {
                        for &(qb, cb) in &chans {
                            mw[(qa, qb)] = b[2 * ca + cb];
                        }
                    }
                }
                let sur: Option<(&Vec<f64>, bool)> = if pencil_levels { None } else { match (&wl_local, &one.pou) {
                    (Some(w), _) => Some((w, true)),
                    (None, Some((_, wl))) => Some((wl, true)),
                    (None, None) if one.within.is_some() => Some((&unit, false)),
                    (None, None) => None,
                } };
                if let Some((wl, with_levels)) = sur {
                    // within's Schwarz cut to the window: every pair subdomain's operator restricted
                    // (Dirichlet), pseudo-inverted, at the same partition weights wl as the levels
                    let wq: Vec<f64> = ix.iter().map(|&d| wl[d as usize]).collect();
                    let mut acc = Mat::<f64>::zeros(m, m);
                    if with_levels {
                        for i in 0..m {
                            for j in 0..m {
                                acc[(i, j)] = mw[(i, j)];
                            }
                        }
                    }
                    let channels: Vec<(usize, usize)> = if pencil_dlevels { Vec::new() } else { s
                        .kept
                        .iter()
                        .enumerate()
                        .flat_map(|(kk, k)| (0..k.width).map(move |c| (kk, c)))
                        .collect() };
                    let mut add = |idx: &[usize], sub: &Mat<f64>, acc: &mut Mat<f64>| {
                        let pi = pinv_sym(sub, 1e-12);
                        for (a, &i) in idx.iter().enumerate() {
                            for (b, &j) in idx.iter().enumerate() {
                                acc[(i, j)] += pi[(a, b)];
                            }
                        }
                    };
                    for (ai, &a) in channels.iter().enumerate() {
                        let ia: Vec<usize> = (0..m).filter(|&q| chan[q] == a).collect();
                        for &b in &channels[ai + 1..] {
                            if b.0 == a.0 {
                                continue;
                            }
                            let idx: Vec<usize> =
                                (0..m).filter(|&q| chan[q] == a || chan[q] == b).collect();
                            if !idx.is_empty() {
                                let sub =
                                    Mat::from_fn(idx.len(), idx.len(), |x, y| gw[(idx[x], idx[y])]);
                                add(&idx, &sub, &mut acc);
                            }
                        }
                        if !ia.is_empty() {
                            for ce in 0..s.ne {
                                let sub = Mat::from_fn(ia.len(), ia.len(), |x, y| {
                                    gw[(ia[x], ia[y])] - pw[ce][(ia[x], ia[y])]
                                });
                                add(&ia, &sub, &mut acc);
                            }
                        }
                    }
                    for i in 0..m {
                        for j in 0..m {
                            mw[(i, j)] = wq[i] * acc[(i, j)] * wq[j];
                        }
                    }
                }
                let iscore: std::collections::HashSet<u32> = core.iter().copied().collect();
                let (lam, qm) = eigh(&mw);
                let r = Mat::from_fn(m, m, |i, j| qm[(i, j)] * lam[j].max(0.0).sqrt());
                let t = r.transpose() * &sww * &r;
                let (th, yv) = eigh(&t);
                let vv = &r * &yv;
                let mut out = Vec::new();
                for kx in 0..m {
                    if th[kx] >= thr {
                        continue;
                    }
                    let mut v: Vec<f64> = (0..m).map(|i| vv[(i, kx)]).collect();
                    let nv = norm(&v);
                    if !(nv > 0.0) {
                        continue;
                    }
                    v.iter_mut().for_each(|x| *x /= nv);
                    let (mut vsv, mut vdv) = (0.0, 0.0);
                    for i in 0..m {
                        vdv += v[i] * v[i] * sww[(i, i)];
                        for j in 0..m {
                            vsv += v[i] * sww[(i, j)] * v[j];
                        }
                    }
                    if vsv <= 1e-12 * vdv {
                        continue;
                    }
                    let mut mass = vec![0.0; nodes.len()];
                    for i in 0..m {
                        mass[owner[i]] += v[i] * v[i];
                    }
                    let heavy =
                        (0..nodes.len()).fold(0, |b, a| if mass[a] > mass[b] { a } else { b });
                    if iscore.contains(&nodes[heavy]) {
                        out.push((ix.clone(), v, th[kx] / tmax));
                    }
                }
                out
    };
    // Q6. PENCIL=geneo: the GenEO / Al Daas–Jolivet–Scott pencil on each window's core. Ξ = the
    // workers with an observation on a core level, Ω = core ∪ Γ with Γ every other dof their
    // observations touch, C̃ = Ξ's exact share of S on Ω (an SPSD splitting: C̃ ≤ S), D = 1 on the
    // core and 0 on Γ. D S D v = λ C̃ v reduces to Sch(C̃) v_I = μ C̃_II v_I with μ = 1/λ ∈ [0, 1]:
    // μ small = a core mode that is cheap once the boundary floats. Score μ; the column is D v.
    // Selection: score < TAU (PENCIL=ours: θ/θmax; geneo: μ), or BUDGET=<window columns per
    // observation>: all windows' candidates below LOOSE ranked together, the lowest taken.
    let pencil = env_s("PENCIL", "ours");
    let budget = env_f("BUDGET", -1.0);
    let loose = env_f("LOOSE", if pencil == "geneo" { 0.5 } else { 0.3 });
    let gamma_sum = std::sync::atomic::AtomicUsize::new(0);
    let gamma_max = std::sync::atomic::AtomicUsize::new(0);
    let geneo = |pos: &mut Vec<u32>, core: &[u32], thr: f64| -> Vec<(Vec<u32>, Vec<f64>, f64)> {
        let core_dofs = live_dofs(core);
        let mi = core_dofs.len();
        if mi == 0 {
            return Vec::new();
        }
        let mut obs: Vec<u32> = Vec::new();
        for &g in core {
            let (kk, l) = s.node(g as usize);
            let k = &s.kept[kk];
            obs.extend_from_slice(&k.obs[k.optr[l]..k.optr[l + 1]]);
        }
        let mut ws: Vec<usize> = obs.iter().map(|&i| s.wo[i as usize] as usize).collect();
        ws.sort_unstable();
        ws.dedup();
        let mut all: Vec<u32> = Vec::new();
        for &w in &ws {
            all.extend((s.wptr[w]..s.wptr[w + 1]).map(|i| i as u32));
        }
        // Ω: the core's dofs first, then Γ
        let mut omega = core_dofs.clone();
        for &d in &core_dofs {
            pos[d as usize] = 0;
        }
        for &i in &all {
            for k in &s.kept {
                let l = k.lev[i as usize] as usize;
                for c in 0..k.width {
                    let d = k.dof(c, l);
                    if s.live[d] && pos[d] == u32::MAX {
                        pos[d] = 0;
                        omega.push(d as u32);
                    }
                }
            }
        }
        for &d in &omega {
            pos[d as usize] = u32::MAX;
        }
        let m = omega.len();
        let mg = m - mi;
        gamma_sum.fetch_add(mg, std::sync::atomic::Ordering::Relaxed);
        gamma_max.fetch_max(mg, std::sync::atomic::Ordering::Relaxed);
        SCANNED.fetch_add(all.len(), std::sync::atomic::Ordering::Relaxed);
        let (gw, pw) = local_parts_obs(&s, &all, &omega, pos);
        let ct = Mat::from_fn(m, m, |i, j| gw[(i, j)] - pw[0][(i, j)] - pw[1][(i, j)]);
        let cii = Mat::from_fn(mi, mi, |i, j| ct[(i, j)]);
        let sch = if mg > 0 {
            let cgg = Mat::from_fn(mg, mg, |i, j| ct[(mi + i, mi + j)]);
            let cig = Mat::from_fn(mi, mg, |i, j| ct[(i, mi + j)]);
            let pg = pinv_sym(&cgg, 1e-12);
            &cii - &cig * &pg * cig.transpose()
        } else {
            cii.clone()
        };
        let (lam, q) = eigh(&cii);
        let lmax = lam.iter().cloned().fold(0.0, f64::max);
        let keep: Vec<usize> = (0..mi).filter(|&j| lam[j] > 1e-12 * lmax).collect();
        let r = Mat::from_fn(mi, keep.len(), |i, j| q[(i, keep[j])] / lam[keep[j]].sqrt());
        let t = r.transpose() * &sch * &r;
        let (mu, y) = eigh(&t);
        let vv = &r * &y;
        let mut out = Vec::new();
        for kx in 0..keep.len() {
            if mu[kx] >= thr {
                continue;
            }
            let mut v: Vec<f64> = (0..mi).map(|i| vv[(i, kx)]).collect();
            let nv = norm(&v);
            if !(nv > 0.0) {
                continue;
            }
            v.iter_mut().for_each(|x| *x /= nv);
            out.push((core_dofs.clone(), v, mu[kx].max(0.0)));
        }
        out
    };
    let pre = if budget > 0.0 { loose } else if pencil == "geneo" { tau } else { thr };
    let mut local: Vec<Vec<(Vec<u32>, Vec<f64>, f64)>> = windows
        .par_iter()
        .with_min_len(8)
        .map_init(
            || vec![u32::MAX; n],
            |pos, (core, nodes)| {
                if pencil == "geneo" {
                    geneo(pos, core, pre)
                } else {
                    spectral(pos, core, nodes, if budget > 0.0 { loose * tmax } else { pre })
                }
            },
        )
        .collect();
    if pencil == "geneo" {
        eprintln!(
            "  GENEO Γ dofs per window: mean {:.1}, max {}",
            gamma_sum.load(std::sync::atomic::Ordering::Relaxed) as f64 / windows.len().max(1) as f64,
            gamma_max.load(std::sync::atomic::Ordering::Relaxed)
        );
    }
    let n_cand: usize = local.iter().map(Vec::len).sum();
    let mut tau_star = f64::NAN;
    if budget > 0.0 {
        let k = (budget * s.nobs as f64).ceil() as usize;
        let mut idx: Vec<(f64, usize, usize)> = local
            .iter()
            .enumerate()
            .flat_map(|(w, cs)| cs.iter().enumerate().map(move |(i, c)| (c.2, w, i)))
            .collect();
        idx.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if k < idx.len() {
            tau_star = idx[k.saturating_sub(1)].0;
            let keep: std::collections::HashSet<(usize, usize)> =
                idx[..k].iter().map(|e| (e.1, e.2)).collect();
            for (w, cs) in local.iter_mut().enumerate() {
                let mut i = 0;
                cs.retain(|_| {
                    let r = keep.contains(&(w, i));
                    i += 1;
                    r
                });
            }
        } else {
            tau_star = loose;
        }
    }
    let score_max = local.iter().flatten().map(|c| c.2).fold(0.0, f64::max);
    eprintln!(
        "  SELECT pencil {pencil}, budget {budget}, candidates {n_cand}, kept {}, τ* {tau_star:.3e}, largest kept score {score_max:.3e}",
        local.iter().map(Vec::len).sum::<usize>()
    );
    let win_scores: Vec<f64> = local.iter().flatten().map(|c| c.2).collect();
    let local: Vec<Vec<(Vec<u32>, Vec<f64>)>> = local
        .into_iter()
        .map(|w| w.into_iter().map(|(r, v, _)| (r, v)).collect())
        .collect();
    drop(windows);
    // DROP=hub,rigid,condensed,patch (scratch probe): leave those column families out of Z.
    let drop_kinds = env_s("DROP", "");
    let dropk = |k: &str| drop_kinds.split(',').any(|d| d == k);
    let mut cols: Vec<(Vec<u32>, Vec<f64>, bool)> = local
        .into_iter()
        .filter(|_| !dropk("patch"))
        .flatten()
        .map(|(r, v)| (r, v, false))
        .collect();
    let n_local = cols.len();
    let win_obs = SCANNED.swap(0, std::sync::atomic::Ordering::Relaxed);
    let t_local = clock.lap(&format!(
        "local spectral test: {n_local} columns; windows gathered {:.2} obs per obs",
        win_obs as f64 / s.nobs as f64
    ));

    // global columns: hub units; per large component, per kept term, per channel: its rigid mode;
    // small components condensed through the range of their block of S
    let mut hub_nodes: Vec<usize> = Vec::new();
    for &g in cand.iter().filter(|_| !dropk("hub")) {
        let (kk, l) = s.node(g);
        let k = &s.kept[kk];
        for c in 0..k.width {
            cols.push((vec![k.dof(c, l) as u32], vec![1.0], true));
            hub_nodes.push(g);
        }
    }
    let n_hubend = cols.len();
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); nn];
    (0..nn)
        .filter(|&g| !hub[g])
        .for_each(|g| members[cc[g] as usize].push(g as u32));
    let (mut n_rigid, mut n_cond) = (0, 0);
    let mut small_comps: Vec<Vec<u32>> = Vec::new();
    for comp in members.into_iter().filter(|m| !m.is_empty()) {
        if comp.len() > cap {
            for (kk, k) in s.kept.iter().enumerate() {
                let lv: Vec<usize> = comp
                    .iter()
                    .map(|&g| g as usize)
                    .filter(|&g| s.node(g).0 == kk)
                    .map(|g| g - k.node_off)
                    .collect();
                if lv.is_empty() {
                    continue;
                }
                for c in 0..k.width {
                    let (mut r, mut v) = (Vec::new(), Vec::new());
                    let slope_col = !(k.intercept && c == 0);
                    for &l in &lv {
                        // caller coordinates: coefficient 1 on this column for every level
                        let vals: Vec<(usize, f64)> = if !slope_col {
                            vec![(0, 1.0)]
                        } else if k.intercept {
                            vec![(0, k.mean[l]), (1, k.normv[l])]
                        } else {
                            vec![(0, k.normv[l])]
                        };
                        for (cc_, x) in vals {
                            let dof = k.dof(cc_, l);
                            if s.live[dof] && x != 0.0 {
                                r.push(dof as u32);
                                v.push(x);
                            }
                        }
                    }
                    if !r.is_empty() && !dropk("rigid") {
                        cols.push((r, v, true));
                        n_rigid += 1;
                    }
                }
            }
        } else {
            small_comps.push(comp);
        }
    }
    let n_small = small_comps.len();
    // islands: with CONDTAU ≥ 0 the island's own local test (modes below CONDTAU·θmax, score θ/θmax
    // kept for ISLANDSCORE), else its whole range (score −1: forced)
    let cond: Vec<Vec<(Vec<u32>, Vec<f64>, f64)>> = small_comps
        .par_iter()
        .with_min_len(64)
        .map_init(
            || vec![u32::MAX; n],
            |pos, comp| {
                let dofs = live_dofs(comp);
                if dofs.is_empty() {
                    return Vec::new();
                }
                if condtau >= 0.0 {
                    return spectral(pos, comp, comp, condtau * tmax);
                }
                let scc_ = local_block(&s, comp, &dofs, pos);
                let (lam, u) = eigh(&scc_);
                let lmax = lam.iter().cloned().fold(0.0, f64::max);
                (0..dofs.len())
                    .filter(|&k| lam[k] > rcut * lmax)
                    .map(|k| (dofs.clone(), (0..dofs.len()).map(|i| u[(i, k)]).collect(), -1.0))
                    .collect()
            },
        )
        .collect();
    // HUBSEARCH: per column after the hub units, the reach rank that unlocks it (u32::MAX: forced)
    let mut tail_rank: Vec<u32> = vec![u32::MAX; cols.len() - n_hubend];
    // ISLANDSCORE=1: island columns enter the fill budget's order by their θ/θmax, as windows do
    // (needs CONDTAU ≥ 0); rigid columns stay forced
    let islandscore = env_u("ISLANDSCORE", 0) == 1;
    let mut tail_score: Vec<f64> = vec![-1.0; cols.len() - n_hubend];
    for (ci, cs) in cond.into_iter().enumerate() {
        let r = if hub_adj.is_empty() { u32::MAX } else { hub_adj[cc[small_comps[ci][0] as usize] as usize] };
        for c in cs.into_iter().filter(|_| !dropk("condensed")) {
            cols.push((c.0, c.1, false));
            tail_rank.push(r);
            tail_score.push(if islandscore { c.2 } else { -1.0 });
            n_cond += 1;
        }
    }
    let t_global = clock.lap(&format!(
        "global columns: hub units {}, rigid {n_rigid}, condensed {n_cond} from {n_small} small components",
        cand.iter().map(|&g| s.kept[s.node(g).0].width).sum::<usize>()
    ));

    // S z per column, nulls dropped: from the column's own support (a rigid column's is its
    // component, a hub unit's its level); a support above n/BIGF runs the parallel full product,
    // one column at a time, instead of one sequential local pass
    let bigf = env_u("BIGF", 16);
    let is_big = |j: usize| cols[j].0.len() * bigf > n;
    // costs differ by orders of magnitude (hub units scan all their workers), so cap the leaf
    // length: adaptive splitting would leave the contiguous hub columns on one thread
    let mut sz_cols: Vec<Vec<(u32, f64)>> = (0..cols.len())
        .into_par_iter()
        .with_min_len(8)
        .with_max_len(64)
        .map_init(
            || Scratch {
                zd: vec![0.0; n],
                acc: vec![0.0; n],
                mark: vec![false; n],
                touched: Vec::new(),
                wstamp: vec![0; s.wptr.len()],
                stamp: 0,
                workers: Vec::new(),
                scanned: 0,
            },
            |scr, j| {
                if is_big(j) {
                    return Vec::new();
                }
                let (rows, vals, global) = &cols[j];
                let class = if j < n_local {
                    0
                } else if *global && rows.len() == 1 {
                    1
                } else if *global {
                    2
                } else {
                    3
                };
                let (t, b) = (Instant::now(), scr.scanned);
                let out = s_local(&s, rows, vals, scr);
                CLS[class].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                CLS[4 + class].fetch_add(
                    t.elapsed().as_nanos() as usize,
                    std::sync::atomic::Ordering::Relaxed,
                );
                CLS[8 + class].fetch_add(scr.scanned - b, std::sync::atomic::Ordering::Relaxed);
                CLS[12 + class].fetch_add(rows.len(), std::sync::atomic::Ordering::Relaxed);
                out
            },
        )
        .collect();
    let mut n_big = 0;
    for j in (0..cols.len()).filter(|&j| is_big(j)) {
        let (rows, vals, _) = &cols[j];
        let mut z = vec![0.0; n];
        rows.iter().zip(vals).for_each(|(&r, &v)| z[r as usize] = v);
        let mut out = vec![0.0; n];
        s.s_mul(&z, &mut out);
        sz_cols[j] = out
            .iter()
            .enumerate()
            .filter(|(_, &v)| v != 0.0)
            .map(|(i, &v)| (i as u32, v))
            .collect();
        n_big += 1;
    }
    eprintln!("  S z: {n_big} columns by the full product");
    for (c, name) in ["local", "hub", "rigid", "condensed"].iter().enumerate() {
        let g = |i: usize| CLS[i].load(std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "    {name:9} {:7} columns, {:7.2} thread-s, {:6.2} obs scanned per obs, support {:5.1} rows/col",
            g(c),
            g(4 + c) as f64 * 1e-9,
            g(8 + c) as f64 / s.nobs as f64,
            g(12 + c) as f64 / g(c).max(1) as f64
        );
    }
    // Q6. FILLBUDGET=<values per observation>: one budget for the coarse factor's fill. Every column
    // gets a score: a window column its θ/θmax; a hub unit the lowest θ/θmax of the window test on
    // the hub (core = the hub, ring = its RINGCAP strongest couplings in S), ∞ if no mode peaks on
    // it below LOOSE; islands and rigid columns −1 (always kept). The columns are taken in score
    // order while the symbolic fill of S₀'s factor stays within the budget.
    let fill_budget = env_f("FILLBUDGET", -1.0);
    let col_score: Vec<f64> = if fill_budget > 0.0 {
        let node_of = |r: usize| -> u32 {
            let kk = s.kept.partition_point(|k| k.start <= r) - 1;
            let k = &s.kept[kk];
            (k.node_off + (r - k.start) % k.nl) as u32
        };
        // HUBRULE=sep|sepb: a hub unit is scored by its structural role instead: a separator (its
        // non-hub neighbours in S lie in ≥ 2 components of the graph with the hubs removed) gets
        // −1 under sep (forced, like islands) or −1/(1+components) under sepb (ranked ahead of the
        // windows, inside the budget); any other hub ∞ (dropped).
        let hubrule = env_s("HUBRULE", "local");
        // HUBTIE=0 (with HUBSEARCH): islands keep their own scores instead of entering right after
        // their last hub: the cut is all candidates, the hubs alone are ranked (decoupled).
        let hubtie = env_u("HUBTIE", 1) == 1;
        // HUBSEARCH: the score of a column unlocked at hub reach rank r (u32::MAX: forced, −1)
        let nh = cand.len() as f64 + 1.0;
        let hs_score = |r: u32| -> f64 {
            if r == u32::MAX {
                return -1.0;
            }
            let x = (r as f64 + 1.0) / nh;
            match hubsearch.as_str() {
                // after every window (window scores are θ/θmax < τ < 1)
                "winfirst" => 1.0 + x,
                // after the forced columns (≤ −1), before every window (≥ 0)
                "hubsfirst" => -1.0 + 0.999 * x,
                h => panic!("HUBSEARCH={h}"),
            }
        };
        // Q8. HUBRULE=forced: every hub unit kept (the hub prefix is chosen outside, by MAXHUB), so the
        // budget's search runs over the windows alone, in score order.
        let hub_sc: Vec<f64> = if !hubsearch.is_empty() {
            let mut rank = vec![0usize; s.nnodes];
            cand.iter().enumerate().for_each(|(i, &g)| rank[g] = i);
            (n_local..n_hubend)
                .map(|j| hs_score(rank[hub_nodes[j - n_local]] as u32))
                .collect()
        } else if hubrule == "forced" {
            vec![-1.0; n_hubend - n_local]
        } else if hubrule == "sep" || hubrule == "sepb" {
            let sc: Vec<f64> = (n_local..n_hubend)
                .into_par_iter()
                .map(|j| {
                    let mut comps: Vec<u32> = sz_cols[j]
                        .iter()
                        .map(|&(r, _)| node_of(r as usize) as usize)
                        .filter(|&g| !hub[g])
                        .map(|g| cc[g])
                        .collect();
                    comps.sort_unstable();
                    comps.dedup();
                    let nc = comps.len();
                    if nc < 2 {
                        f64::INFINITY
                    } else if hubrule == "sep" {
                        -1.0
                    } else {
                        -1.0 / (1.0 + nc as f64)
                    }
                })
                .collect();
            eprintln!(
                "  HUBRULE {hubrule}: {} of {} hub units are separators",
                sc.iter().filter(|x| x.is_finite()).count(),
                sc.len()
            );
            sc
        } else { (n_local..n_hubend)
            .into_par_iter()
            .map_init(
                || vec![u32::MAX; n],
                |pos, j| {
                    let g = hub_nodes[j - n_local] as u32;
                    let mut nb: Vec<(u32, f64)> = sz_cols[j]
                        .iter()
                        .map(|&(r, v)| (node_of(r as usize), v.abs()))
                        .filter(|e| e.0 != g)
                        .collect();
                    nb.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
                    nb.dedup_by_key(|e| e.0);
                    nb.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    nb.truncate(ringcap);
                    let mut nodes: Vec<u32> = nb.iter().map(|e| e.0).chain([g]).collect();
                    nodes.sort_unstable();
                    spectral(pos, &[g], &nodes, loose * tmax)
                        .iter()
                        .map(|c| c.2)
                        .fold(f64::INFINITY, f64::min)
                },
            )
            .collect() };
        (0..cols.len())
            .map(|j| {
                if j < n_local {
                    win_scores.get(j).copied().unwrap_or(0.0)
                } else if j < n_hubend {
                    hub_sc[j - n_local]
                } else if !hubsearch.is_empty() && hubtie {
                    hs_score(tail_rank[j - n_hubend])
                } else {
                    tail_score[j - n_hubend]
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut kscore = Vec::new();
    let mut kfam = Vec::new();
    let mut zc = Vec::new();
    let mut szc = Vec::new();
    let mut kglobal = Vec::new();
    let mut khub: Vec<u32> = Vec::new();
    for (j, szj) in sz_cols.into_iter().enumerate() {
        let (rows, vals, global) = &cols[j];
        let ezd: f64 = rows
            .iter()
            .zip(vals)
            .map(|(&r, &v)| v * v * s.d[r as usize])
            .sum();
        let mut zj: Vec<(u32, f64)> = rows.iter().copied().zip(vals.iter().copied()).collect();
        zj.sort_by_key(|e| e.0);
        let (mut ezs, mut p) = (0.0, 0);
        for &(r, v) in &zj {
            while p < szj.len() && szj[p].0 < r {
                p += 1;
            }
            if p < szj.len() && szj[p].0 == r {
                ezs += v * szj[p].1;
            }
        }
        if ezs > znull * ezd {
            zc.push(zj);
            szc.push(szj);
            kglobal.push(*global);
            khub.push(if j >= n_local && j < n_hubend { hub_nodes[j - n_local] as u32 } else { u32::MAX });
            if fill_budget > 0.0 {
                kscore.push(col_score[j]);
                kfam.push(if j < n_local { 0u8 } else if j < n_hubend { 1 } else { 2 });
            }
        }
    }
    let m = zc.len();
    // the Schwarz + levels mix serves the local and condensed columns (found against it); with
    // only global (rigid, hub) columns or none, the one-level map is plain Schwarz
    let mixed = one.pou.is_some() && kglobal.iter().any(|&d| !d);
    let kglobal_f = kglobal.clone();
    let one = if mixed || one.pou.is_none() {
        one
    } else {
        eprintln!("  no local or condensed columns: plain one-level map");
        OneLevel { pou: None, ..one }
    };
    let dropped = cols.len() - m;
    drop(cols);
    let zc_keep = if fill_budget > 0.0 { Some(zc.clone()) } else { None };
    let z = Sparse::from_cols(n, zc);
    let nnz_sz: usize = szc.iter().map(Vec::len).sum();
    let t_sz = clock.lap(&format!(
        "Z, SZ: {m} columns ({dropped} null dropped), nnz(Z) {}, nnz(SZ) {nnz_sz}",
        z.nnz()
    ));

    let lower: Vec<(u32, u32, f64)> = (0..m)
        .into_par_iter()
        .with_min_len(32)
        .map_init(
            || (vec![0.0f64; m], vec![false; m], Vec::<u32>::new()),
            |(acc, mark, touched), j| {
                for &(r, sv) in &szc[j] {
                    let (zc_, zv) = z.row(r);
                    for (&c, &v) in zc_.iter().zip(zv) {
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
    // Q6d. HUBDEG=<file> (scratch probe): each hub level's degree in S₀ (off-diagonal couplings of its
    // columns), cumulated over the hub candidates in reach order: line "k cumdeg" = the first k hub
    // levels' total. A second run with MAXHUB=k caps the hubs by this border-fill estimate.
    let hubdeg = env_s("HUBDEG", "");
    if !hubdeg.is_empty() {
        let mut deg = vec![0usize; m];
        for &(a, b, _) in &lower {
            if a != b {
                deg[a as usize] += 1;
                deg[b as usize] += 1;
            }
        }
        let mut per: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        for j in 0..m {
            if khub[j] != u32::MAX {
                *per.entry(khub[j]).or_default() += deg[j];
            }
        }
        let mut out = String::new();
        let mut cum = 0usize;
        for (i, &g) in cand.iter().enumerate() {
            cum += per.get(&(g as u32)).copied().unwrap_or(0);
            out += &format!("{} {}\n", i + 1, cum);
        }
        std::fs::write(&hubdeg, out).unwrap();
        eprintln!("  HUBDEG {} hub levels, S₀ degree total {cum} ({:.4}/obs)", cand.len(), cum as f64 / s.nobs as f64);
    }
    let (z, szc, kglobal_f, lower, m) = if fill_budget > 0.0 {
        let target = (fill_budget * s.nobs as f64) as usize;
        let t_fb = Instant::now();
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| kscore[a].partial_cmp(&kscore[b]).unwrap().then(a.cmp(&b)));
        let forced = kscore.iter().filter(|&&x| x <= -1.0).count();
        let candidates = kscore.iter().filter(|x| x.is_finite()).count();
        let fill_of = |k: usize| -> usize {
            let mut rank = vec![u32::MAX; m];
            for (i, &j) in order[..k].iter().enumerate() {
                rank[j] = i as u32;
            }
            let pat: Vec<(u32, u32)> = lower
                .iter()
                .filter_map(|&(c, r, _)| {
                    let (a, b) = (rank[c as usize], rank[r as usize]);
                    (a != u32::MAX && b != u32::MAX).then(|| (a.min(b), a.max(b)))
                })
                .collect();
            symbolic_fill(k, pat)
        };
        // FILLCURVE=b1,b2,... (scratch probe): the kept count and symbolic fill at each budget, from the
        // same ranking, plus the forced columns' own fill; no effect on the build.
        if let Ok(list) = std::env::var("FILLCURVE") {
            let ff = fill_of(forced);
            eprintln!("FILLCURVE forced {forced} fill {:.5}/obs; candidates {candidates} fill {:.5}/obs", ff as f64 / s.nobs as f64, fill_of(candidates) as f64 / s.nobs as f64);
            for b in list.split(',').filter_map(|x| x.parse::<f64>().ok()) {
                let t = (b * s.nobs as f64) as usize;
                let (mut lo, mut hi) = (forced, candidates);
                let k = if ff > t {
                    lo
                } else if fill_of(hi) <= t {
                    hi
                } else {
                    while lo < hi {
                        let mid = (lo + hi + 1) / 2;
                        if fill_of(mid) <= t { lo = mid } else { hi = mid - 1 }
                    }
                    lo
                };
                let wk = order[..k].iter().filter(|&&j| kfam[j] == 0).count();
                let hk = order[..k].iter().filter(|&&j| kfam[j] == 1).count();
                eprintln!("FILLCURVE budget {b} kept {k} windows {wk} hubs {hk} fill {:.5}/obs", fill_of(k) as f64 / s.nobs as f64);
            }
        }
        let (mut lo, mut hi) = (forced, candidates);
        let k = if fill_of(lo) > target {
            lo
        } else if fill_of(hi) <= target {
            hi
        } else {
            while lo < hi {
                let mid = (lo + hi + 1) / 2;
                if fill_of(mid) <= target {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            lo
        };
        // The budget search's own cost (ranking + bisection over symbolic fills), part of setup; it
        // includes FILLCURVE when that probe is on.
        eprintln!("FILLSEARCH {:.3}s (candidates {candidates}, forced {forced}, kept {k})", t_fb.elapsed().as_secs_f64());
        let mut keep: Vec<usize> = order[..k].to_vec();
        keep.sort_unstable();
        let fam = |f: u8| (keep.iter().filter(|&&j| kfam[j] == f).count(), kfam.iter().filter(|&&x| x == f).count());
        let top = |f: u8| keep.iter().filter(|&&j| kfam[j] == f).map(|&j| kscore[j]).fold(f64::NAN, f64::max);
        eprintln!(
            "  FILLBUDGET target {target} ({fill_budget}/obs): kept {k} of {m}; windows {:?}, hubs {:?}, forced {:?}; largest kept score windows {:.3e}, hubs {:.3e}; symbolic fill {}",
            fam(0), fam(1), fam(2), top(0), top(1), fill_of(k)
        );
        if !hubsearch.is_empty() {
            let mut lv: Vec<u32> = keep.iter().map(|&j| khub[j]).filter(|&g| g != u32::MAX).collect();
            lv.sort_unstable();
            lv.dedup();
            let tied = (0..m).filter(|&j| kfam[j] == 2 && kscore[j] > -1.0).count();
            let tied_kept = keep.iter().filter(|&&j| kfam[j] == 2 && kscore[j] > -1.0).count();
            eprintln!("  HUBSEARCH {hubsearch}: hub levels kept {} of {}; hub-tied island columns kept {tied_kept} of {tied}; search {:.2}s", lv.len(), cand.len(), t_fb.elapsed().as_secs_f64());
        }
        let mut newidx = vec![u32::MAX; m];
        for (i, &j) in keep.iter().enumerate() {
            newidx[j] = i as u32;
        }
        let zc_all = zc_keep.unwrap();
        let z2 = Sparse::from_cols(n, keep.iter().map(|&j| zc_all[j].clone()).collect());
        let mut szc = szc;
        let szc2: Vec<Vec<(u32, f64)>> = keep.iter().map(|&j| std::mem::take(&mut szc[j])).collect();
        let kg2: Vec<bool> = keep.iter().map(|&j| kglobal_f[j]).collect();
        let lower2: Vec<(u32, u32, f64)> = lower
            .iter()
            .filter_map(|&(c, r, v)| {
                let (a, b) = (newidx[c as usize], newidx[r as usize]);
                (a != u32::MAX && b != u32::MAX).then(|| (a.min(b), a.max(b), v))
            })
            .collect();
        (z2, szc2, kg2, lower2, keep.len())
    } else {
        (z, szc, kglobal_f, lower, m)
    };
    let nnz_s0 = lower.len();
    let mut dense = Vec::new();
    let sparse_cols: Vec<Vec<(u32, f64)>> = szc
        .into_iter()
        .enumerate()
        .map(|(j, c)| {
            // dense storage where it is smaller: 8 bytes a row against 12 an entry
            if 3 * c.len() > 2 * n {
                let mut v = vec![0.0; n];
                c.iter().for_each(|&(r, x)| v[r as usize] = x);
                dense.push((j, v));
                Vec::new()
            } else {
                c
            }
        })
        .collect();
    let sz = SzStore {
        sparse: Sparse::from_cols(n, sparse_cols),
        dense,
    };
    let t_s0 = clock.lap(&format!(
        "S₀: {nnz_s0} lower nonzeros ({:.1}/column)",
        nnz_s0 as f64 / m.max(1) as f64
    ));
    if env_u("FILLSPLIT", 0) == 1 {
        // S₀ without the global columns: its fill, and the border's size
        let mut map = vec![u32::MAX; m];
        let mut ml = 0;
        for j in 0..m {
            if !kglobal_f[j] {
                map[j] = ml as u32;
                ml += 1;
            }
        }
        let sub: Vec<(u32, u32, f64)> = lower
            .iter()
            .filter(|e| map[e.0 as usize] != u32::MAX && map[e.1 as usize] != u32::MAX)
            .map(|e| (map[e.0 as usize], map[e.1 as usize], e.2))
            .collect();
        let nnz_sub = sub.len();
        let t = Instant::now();
        let f = Factor::new(ml, sub, null_piv, None);
        eprintln!(
            "  FILLSPLIT local block {ml} columns: S₀ {nnz_sub} lower ({:.1}/col), LDLᵀ {} values ({:.1}/col) in {:.2}s; border {} columns, border nnz of S₀ {}",
            nnz_sub as f64 / ml.max(1) as f64,
            f.l.len(),
            f.l.len() as f64 / ml.max(1) as f64,
            t.elapsed().as_secs_f64(),
            m - ml,
            lower.len() - nnz_sub
        );
    }
    let factor = Factor::new(m, lower, null_piv, Some(&kglobal_f));
    let fill = factor.l.len();
    let t_factor = clock.lap(&format!(
        "LDLᵀ of S₀: {fill} values ({:.1}/column)",
        fill as f64 / m.max(1) as f64
    ));
    // Q6d. The factor's fill per observation, and STOPAFTERS0=1 (scratch probe): stop here, for the
    // outer search over hub prefixes.
    eprintln!("S0FILLOBS {:.5}", fill as f64 / s.nobs as f64);
    if env_u("STOPAFTERS0", 0) == 1 {
        std::process::exit(0);
    }
    let build = t_build.elapsed().as_secs_f64();
    eprintln!(
        "BUILD total {:.2}s = system+blocks {t_sys:.2} + θmax {t_tmax:.2} + graph {t_graph:.2} + windows {t_windows:.2} + local {t_local:.2} + global {t_global:.2} + SZ {t_sz:.2} + S₀ {t_s0:.2} + factor {t_factor:.2}; peak {:.2} GB",
        build + t_sys,
        maxrss_gb()
    );
    let two = TwoLevel {
        one: &one,
        z,
        sz,
        factor,
    };
    if kappa > 0 {
        symtest(
            &s,
            &format!("{one_kind} one-level map inside the patch"),
            &|x, y| two.one.apply(x, y),
        );
        symtest(&s, &format!("{one_kind}+patch"), &|x, y| two.apply(x, y));
        report_ritz(
            &format!("{one_kind}+patch"),
            &ritz(&s, &|x, y| two.apply(x, y), kappa),
        );
    }
    if let Ok(rules) = std::env::var("HANDOFF") {
        // one Schwarz-alone run for the record, then each rule
        eprintln!(
            "RESULT schwarz alone: {}",
            within_lsmr(&s, &yv, &|x: &[f64], y: &mut [f64]| two.one.apply(x, y), maxit, "schwarz")
        );
        for rule in rules.split(',').filter(|r| *r != "none") {
            eprintln!(
                "{}",
                within_handoff(
                    &s,
                    &yv,
                    &|x: &[f64], y: &mut [f64]| two.one.apply(x, y),
                    &|x: &[f64], y: &mut [f64]| two.apply(x, y),
                    maxit,
                    rule,
                    build + t_sys,
                )
            );
        }
    }
    let t = Instant::now();
    let its = if env_u("WLSMR", 0) == 1 {
        within_lsmr(&s, &yv, &|x: &[f64], y: &mut [f64]| two.apply(x, y), maxit, "coarse")
    } else {
        lsmr(&s, &yv, &|x, y| two.apply(x, y), maxit)
    };
    heap_mark("solve");
    eprintln!(
        "RESULT {one_kind}+patch coarse {m}  LSMR 1e-5/6/7/8: {its}  (solve {:.3}s)  build {:.3}s  total {:.3}s  peak {:.2} GB",
        t.elapsed().as_secs_f64(),
        build + t_sys,
        t_all.elapsed().as_secs_f64(),
        maxrss_gb()
    );
}
