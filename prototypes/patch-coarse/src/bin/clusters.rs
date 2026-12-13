//! #668 step 4: non-overlapping cluster windows around within's Schwarz, sparse, in within's LSMR.
//!
//! clusters <panel dir>
//!   ARMS  schwarz,clusters   runs, interleaved REPS times (also: within = within's own Solver::solve;
//!         additive = M + θW, the windows as block Jacobi, THETA 1 or `auto` = 1/λmax(WS))
//!   SEEDMIX k   cluster seeds in a pseudo-random order      DIAG=1   window sizes, the maps'
//!         Lanczos spectra and the slowest modes' supports (DIAG_DENSE=1: dense check, small panels)
//!   PART 16   levels per cluster      WCUT 1e-10   pseudo-inverse cut of a window block
//!   ARMS coarse: the clusters map between two coarse corrections, I − BS = (I − CS)(I − B_cl S)(I − CS),
//!         C = P S₁⁺ Pᵀ. P holds per window at most CM (2) vectors: the lowest eigenvectors of
//!         N_a v = μ S_aa v with μ ≤ CTAU (1), N_a the sum of the terms of the eliminated levels
//!         (workers) whose window unknowns all lie in window a, their other unknowns (years)
//!         eliminated jointly; and one unit vector per unknown outside the windows. S₁ = PᵀSP is
//!         factored exactly (sparse LDLᵀ, NULLPIV 1e-9; 1e-11 overflows on h30 at 4M).
//!         CDEG k > 0: no factor; S₁⁺ is replaced by k Chebyshev steps on S₁ scaled by its diagonal,
//!         on [λmax/CRATIO (30), 1.1 λmax].
//!         CHIER=1: no factor; S₁⁺ is replaced by one cycle through S₁, S₂, …: each matrix groups
//!         the one above's aggregates into aggregates of at most ACAP (32) unknowns, sweeps them
//!         by symmetric block Gauss–Seidel, and passes the same eigenvectors (CTAU, the workers
//!         at home in the aggregate) to the next; the last (at most NDENSE 1500 unknowns, or
//!         after CLEVELS 8) is pseudo-inverted densely. CSTALL 0.8: stop when a matrix keeps more
//!         than that share of its unknowns.
//!   MAXIT 40000   REPS 1   LIVEREL 1e-12   TOL 1e-8   CHECK=1 (S against A_rᵀA_r, the map's symmetry)
//!
//! The map B: every window an exact S-orthogonal correction, colour by colour (forward), then
//! within's Schwarz M on the residual, then the windows in reverse:
//! I − BS = (I − W_b S)(I − M S)(I − W_f S). Windows of one colour share no entry of S, so a
//! colour runs in parallel.
//!
//! Storage: S on the live unknowns as CSR in sweep order (a window's rows contiguous, then the
//! unknowns outside every window), u32 columns; each window's pseudo-inverse packed (lower
//! triangle); two u32 per row for the splits the sweeps read. S is assembled in two passes over
//! the observations (count, then fill in place), so nothing is held twice.
//!
//! Work per apply, in entries of S: the forward sweep reads each window row's entries before its
//! own window, the residual the rest of S[P,P] and S[Q,P], the backward sweep S[P,·]:
//! nnz(S) − nnz(S[Q,Q]) + nnz(S[P,P]) in all (P the window unknowns, Q the others).

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, CholeskySymbolicParams, LdltRef, SymbolicCholesky,
    SymmetricOrdering,
};
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use faer::{Conj, Mat, MatMut, Par, Side};
use rayon::prelude::*;
use schwarz_precond::{MemBuffer, MemStack};
use within::{
    Design, Effect, LocalSolverConfig, LsmrOptions, PreconditionerConfig, Schwarz, Solver,
};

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

// Every heap byte of the process, within's included.
struct Counting;
static HEAP_NOW: AtomicUsize = AtomicUsize::new(0);
static HEAP_PHASE: AtomicUsize = AtomicUsize::new(0);
static HEAP_MAX: AtomicUsize = AtomicUsize::new(0);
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
        HEAP_NOW.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, new: usize) -> *mut u8 {
        let q = std::alloc::System.realloc(p, l, new);
        if !q.is_null() {
            HEAP_NOW.fetch_sub(l.size(), Relaxed);
            heap_add(new);
        }
        q
    }
}
fn heap_add(n: usize) {
    let now = HEAP_NOW.fetch_add(n, Relaxed) + n;
    HEAP_PHASE.fetch_max(now, Relaxed);
    HEAP_MAX.fetch_max(now, Relaxed);
}
#[global_allocator]
static GLOBAL: Counting = Counting;
/// (bytes live now, peak since the last call); the phase peak restarts from what is live.
fn heap_lap() -> (usize, usize) {
    let now = HEAP_NOW.load(Relaxed);
    (now, HEAP_PHASE.swap(now, Relaxed))
}
fn maxrss_mb() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    ru.ru_maxrss as f64 / 1e6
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

/// Per level: the slope centred (with an intercept) and scaled to unit norm, 0 where unidentified.
fn orth(codes: &[u32], z: &[f64], nl: usize, centre: bool, w: Option<&[f64]>) -> Vec<f64> {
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
    codes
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
        .collect()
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
    optr: Vec<usize>,
    obs: Vec<u32>,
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

/// `A_r = (I − P_e) A_k` in the orthogonal basis, as the patch spike holds it.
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
    scratch: Mutex<Vec<f64>>,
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
    fn project_worker(&self, w: usize, part: &mut [f64], base: usize) {
        let (lo, hi) = (self.wptr[w], self.wptr[w + 1]);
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
        self.split(u)
            .into_par_iter()
            .zip(&self.chunks)
            .for_each(|(part, &(w0, w1))| {
                let base = self.wptr[w0];
                for w in w0..w1 {
                    for i in self.wptr[w]..self.wptr[w + 1] {
                        part[i - base] = self.dk_row(x, i);
                    }
                    self.project_worker(w, part, base);
                }
            });
    }
    fn proj(&self, u: &mut [f64]) {
        self.split(u)
            .into_par_iter()
            .zip(&self.chunks)
            .for_each(|(part, &(w0, w1))| {
                let base = self.wptr[w0];
                for w in w0..w1 {
                    self.project_worker(w, part, base);
                }
            });
    }
    /// out = mask(D_kᵀ p).
    fn dt_mul(&self, p: &[f64], out: &mut [f64]) {
        for k in &self.kept {
            let (lo, hi) = (k.start, k.start + k.nl * k.width);
            let (a, b) = out[lo..hi].split_at_mut(k.nl);
            let b = if k.width == 2 { Some(b) } else { None };
            let fill = |l: usize| {
                let mut acc = [0.0; 2];
                for &i in &k.obs[k.optr[l]..k.optr[l + 1]] {
                    for c in 0..k.width {
                        acc[c] += k.r(c, i as usize) * p[i as usize];
                    }
                }
                acc
            };
            match b {
                Some(b) => a
                    .par_iter_mut()
                    .zip(b.par_iter_mut())
                    .enumerate()
                    .with_min_len(256)
                    .for_each(|(l, (x0, x1))| {
                        let acc = fill(l);
                        *x0 = if self.live[k.dof(0, l)] { acc[0] } else { 0.0 };
                        *x1 = if self.live[k.dof(1, l)] { acc[1] } else { 0.0 };
                    }),
                None => a
                    .par_iter_mut()
                    .enumerate()
                    .with_min_len(256)
                    .for_each(|(l, x0)| {
                        *x0 = if self.live[k.dof(0, l)] {
                            fill(l)[0]
                        } else {
                            0.0
                        };
                    }),
            }
        }
    }
    fn at_mul(&self, u: &[f64], out: &mut [f64]) {
        let mut p = self.scratch.lock().unwrap();
        p.copy_from_slice(u);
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
            let u = orth(we, z, nw, e_int, weights);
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
        let u = match slope {
            Some(z) => {
                let u = orth(codes, z, nl, *intercept, weights);
                perm.iter().map(|&i| u[i as usize]).collect()
            }
            None => Vec::new(),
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
        scratch: Mutex::new(vec![0.0; nobs]),
    };
    (sys, e)
}

/// diag(S) and each column's squared norm.
fn diagonals(s: &Sys) -> (Vec<f64>, Vec<f64>) {
    let per: Vec<([f64; 2], [f64; 2])> = (0..s.nnodes)
        .into_par_iter()
        .with_min_len(64)
        .map(|g| {
            let (kk, l) = s.node(g);
            let k = &s.kept[kk];
            let obs = &k.obs[k.optr[l]..k.optr[l + 1]];
            let (mut b, mut cn) = ([0.0; 2], [0.0; 2]);
            let mut p = 0;
            while p < obs.len() {
                let w = s.wo[obs[p] as usize];
                let mut a = [[0.0; 2]; 2];
                while p < obs.len() && s.wo[obs[p] as usize] == w {
                    let i = obs[p] as usize;
                    for c in 0..k.width {
                        let r = k.r(c, i);
                        b[c] += r * r;
                        cn[c] += r * r;
                        for ce in 0..s.ne {
                            a[ce][c] += s.de(ce, i) * r;
                        }
                    }
                    p += 1;
                }
                for ce in 0..s.ne {
                    let dv = s.dinv[w as usize][ce];
                    for c in 0..k.width {
                        b[c] -= dv * a[ce][c] * a[ce][c];
                    }
                }
            }
            (b, cn)
        })
        .collect();
    let (mut d, mut col) = (vec![0.0; s.n], vec![0.0; s.n]);
    for g in 0..s.nnodes {
        let (kk, l) = s.node(g);
        let k = &s.kept[kk];
        for c in 0..k.width {
            d[k.dof(c, l)] = per[g].0[c];
            col[k.dof(c, l)] = per[g].1[c];
        }
    }
    (d, col)
}

fn eigh(a: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    let n = a.nrows();
    let sym = Mat::from_fn(n, n, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]));
    let e = sym.self_adjoint_eigen(Side::Lower).expect("eigh");
    let s = e.S().column_vector();
    ((0..n).map(|i| s[i]).collect(), e.U().to_owned())
}

static CUT_MODES: AtomicUsize = AtomicUsize::new(0);
/// CPU nanoseconds in the sweep build: S rows in pass 1, S rows in pass 2, window inverses.
static SW_NS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
/// The pseudo-inverse of a symmetric block, eigenvalues ≤ cut·λmax dropped, lower triangle by rows.
fn pinv_packed(a: &Mat<f64>, cut: f64, out: &mut [f64]) {
    let m = a.nrows();
    if m == 1 {
        out[0] = if a[(0, 0)] > 0.0 {
            1.0 / a[(0, 0)]
        } else {
            0.0
        };
        CUT_MODES.fetch_add((a[(0, 0)] <= 0.0) as usize, Relaxed);
        return;
    }
    let (lam, u) = eigh(a);
    let lmax = lam.iter().cloned().fold(0.0, f64::max).max(1e-300);
    let keep: Vec<usize> = (0..m).filter(|&e| lam[e] > cut * lmax).collect();
    CUT_MODES.fetch_add(m - keep.len(), Relaxed);
    let mut k = 0;
    for i in 0..m {
        for j in 0..=i {
            out[k] = keep.iter().map(|&e| u[(i, e)] * u[(j, e)] / lam[e]).sum();
            k += 1;
        }
    }
}

/// y = B t, B symmetric, its lower triangle by rows.
#[inline]
fn sym_packed_mul(b: &[f64], t: &[f64], y: &mut [f64]) {
    let mut k = 0;
    for i in 0..t.len() {
        let (ti, mut s) = (t[i], 0.0);
        for j in 0..i {
            let a = b[k + j];
            s += a * t[j];
            y[j] += a * ti;
        }
        k += i;
        y[i] = s + b[k] * ti;
        k += 1;
    }
}

/// Columns of S for one node's channels, sparse accumulators over the kept unknowns.
struct Spa {
    acc: [Vec<f64>; 2],
    mark: Vec<bool>,
    touched: Vec<u32>,
}
impl Spa {
    fn new(n: usize) -> Self {
        Spa {
            acc: [vec![0.0; n], vec![0.0; n]],
            mark: vec![false; n],
            touched: Vec::new(),
        }
    }
    fn clear(&mut self) {
        for &r in &self.touched {
            let r = r as usize;
            self.acc[0][r] = 0.0;
            self.acc[1][r] = 0.0;
            self.mark[r] = false;
        }
        self.touched.clear();
    }
}

/// `S e_j = A_kᵀ (I − P_e) a_j` for the channels j of node g, through the eliminated levels its
/// observations touch: `acc[c][r] = S[r, dof(c)]` on the touched rows.
fn node_columns(s: &Sys, g: usize, sp: &mut Spa) {
    let (kk, l) = s.node(g);
    let k = &s.kept[kk];
    let obs = &k.obs[k.optr[l]..k.optr[l + 1]];
    let Spa { acc, mark, touched } = sp;
    let (acc0, acc1) = acc.split_at_mut(1);
    let (acc0, acc1) = (&mut acc0[0], &mut acc1[0]);
    let mut p = 0;
    while p < obs.len() {
        let w = s.wo[obs[p] as usize] as usize;
        let mut m = [[0.0f64; 2]; 2]; // [e channel][kept channel]
        while p < obs.len() && s.wo[obs[p] as usize] as usize == w {
            let i = obs[p] as usize;
            for c in 0..k.width {
                let r = k.r(c, i);
                for ce in 0..s.ne {
                    m[ce][c] += s.de(ce, i) * r;
                }
            }
            p += 1;
        }
        for ce in 0..s.ne {
            for c in 0..k.width {
                m[ce][c] *= s.dinv[w][ce];
            }
        }
        for i in s.wptr[w]..s.wptr[w + 1] {
            let own = k.lev[i] as usize == l;
            let mut base = [0.0f64; 2];
            for c in 0..k.width {
                let mut b = if own { k.r(c, i) } else { 0.0 };
                for ce in 0..s.ne {
                    b -= s.de(ce, i) * m[ce][c];
                }
                base[c] = b;
            }
            for k2 in &s.kept {
                let l2 = k2.lev[i] as usize;
                for c2 in 0..k2.width {
                    let r = k2.dof(c2, l2);
                    if !mark[r] {
                        mark[r] = true;
                        touched.push(r as u32);
                    }
                    let v = k2.r(c2, i);
                    acc0[r] += v * base[0];
                    acc1[r] += v * base[1];
                }
            }
        }
    }
}

/// Node ranges of about `target` observations each.
fn node_chunks(s: &Sys, nodes: &[u32], target: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let (mut lo, mut acc) = (0, 0);
    for (q, &g) in nodes.iter().enumerate() {
        let (kk, l) = s.node(g as usize);
        acc += s.kept[kk].optr[l + 1] - s.kept[kk].optr[l];
        if acc >= target {
            out.push((lo, q + 1));
            lo = q + 1;
            acc = 0;
        }
    }
    if lo < nodes.len() {
        out.push((lo, nodes.len()));
    }
    out
}

#[derive(Clone, Copy)]
struct Ptr(*mut f64);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}
impl Ptr {
    #[inline]
    unsafe fn at(self, i: usize) -> *mut f64 {
        self.0.add(i)
    }
}

struct SweepScratch {
    rp: Vec<f64>,
    xp: Vec<f64>,
    t: Vec<f64>,
    y: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
}

struct Counts {
    slope_nodes: usize,
    windows: usize,
    max_dofs: usize,
    colours: usize,
    largest_colour: usize,
    nnz: usize,
    nnz_pp: usize,
    nnz_qq: usize,
    work: usize,
    inv_values: usize,
    bytes: usize,
    t_graph: f64,
    t_cluster: f64,
    t_fill: f64,
    /// Colours too small to run in parallel, and their share of the window rows' entries.
    serial_colours: usize,
    serial_share: f64,
}

/// S in sweep order with the windows' pseudo-inverses.
struct Sweep {
    n: usize,
    p: usize,
    nw: usize,
    orig: Vec<u32>,
    ptr: Vec<usize>,
    idx: Vec<u32>,
    val: Vec<f64>,
    /// Per row: entries before the row's own window; entries inside the window unknowns.
    lend: Vec<u32>,
    pend: Vec<u32>,
    wstart: Vec<u32>,
    boff: Vec<usize>,
    binv: Vec<f64>,
    colptr: Vec<u32>,
    colpar: Vec<bool>,
    scratch: Mutex<SweepScratch>,
    counts: Counts,
}

/// Entries of S a colour (or the residual) must read before its windows run in parallel.
const PAR_WORK: usize = 1 << 17;

impl Sweep {
    fn build(s: &Sys, part: usize, wcut: f64) -> Sweep {
        let t0 = Instant::now();
        let n = s.n;
        let mut dof_node = vec![0u32; n];
        let mut slope = vec![false; s.nnodes];
        for k in &s.kept {
            for l in 0..k.nl {
                for c in 0..k.width {
                    dof_node[k.dof(c, l)] = (k.node_off + l) as u32;
                }
                slope[k.node_off + l] = k.width > 1;
            }
        }
        let isd: Vec<f64> = (0..n)
            .map(|j| {
                if s.live[j] && s.d[j] > 0.0 {
                    1.0 / s.d[j].sqrt()
                } else {
                    0.0
                }
            })
            .collect();

        // Pass 1: each live row's length, and the slope levels' graph: |S| scaled by the diagonal,
        // summed over the channel pairs of two levels, strongest first.
        let all: Vec<u32> = (0..s.nnodes as u32).collect();
        let chunks = node_chunks(s, &all, 1 << 14);
        struct P1 {
            cnt: Vec<u32>,
            nl: Vec<u32>,
            nb: Vec<(u32, f32)>,
        }
        let p1: Vec<P1> = chunks
            .par_iter()
            .map_init(
                || {
                    (
                        Spa::new(n),
                        vec![0.0f64; s.nnodes],
                        vec![false; s.nnodes],
                        Vec::<u32>::new(),
                    )
                },
                |(sp, str_, seen, hs), &(lo, hi)| {
                    let mut out = P1 {
                        cnt: Vec::with_capacity(hi - lo),
                        nl: Vec::with_capacity(hi - lo),
                        nb: Vec::new(),
                    };
                    for g in lo..hi {
                        let tn = Instant::now();
                        node_columns(s, g, sp);
                        SW_NS[0].fetch_add(tn.elapsed().as_nanos() as u64, Relaxed);
                        let (kk, l) = s.node(g);
                        let k = &s.kept[kk];
                        let mut cnt = 0u32;
                        for &r in &sp.touched {
                            let r = r as usize;
                            if !s.live[r] {
                                continue;
                            }
                            cnt += 1;
                            let h = dof_node[r] as usize;
                            if slope[g] && slope[h] && h != g {
                                if !seen[h] {
                                    seen[h] = true;
                                    hs.push(h as u32);
                                }
                                for c in 0..k.width {
                                    str_[h] += sp.acc[c][r].abs() * isd[r] * isd[k.dof(c, l)];
                                }
                            }
                        }
                        let first = out.nb.len();
                        for &h in hs.iter() {
                            out.nb.push((h, str_[h as usize] as f32));
                            str_[h as usize] = 0.0;
                            seen[h as usize] = false;
                        }
                        hs.clear();
                        out.nb[first..].sort_unstable_by(|a, b| {
                            b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0))
                        });
                        out.nl.push((out.nb.len() - first) as u32);
                        out.cnt.push(cnt);
                        sp.clear();
                    }
                    out
                },
            )
            .collect();
        let mut cnt = vec![0u32; s.nnodes];
        let mut aptr = Vec::with_capacity(s.nnodes + 1);
        aptr.push(0usize);
        let mut anb: Vec<u32> = Vec::with_capacity(p1.iter().map(|c| c.nb.len()).sum());
        let mut g = 0;
        for c in p1 {
            for (q, &x) in c.cnt.iter().enumerate() {
                cnt[g + q] = x;
                aptr.push(aptr[g + q] + c.nl[q] as usize);
            }
            anb.extend(c.nb.iter().map(|x| x.0));
            g += c.cnt.len();
        }
        let t_graph = t0.elapsed().as_secs_f64();

        // Clusters: seed the first unassigned level, grow breadth first along the strongest
        // couplings among unassigned levels, at most `part` levels.
        let t1 = Instant::now();
        let mut cl = vec![u32::MAX; s.nnodes];
        let (mut wnodes, mut wnptr): (Vec<u32>, Vec<usize>) = (Vec::new(), vec![0]);
        // SEEDMIX k > 0: the seeds in a pseudo-random order (k the stream), else in level order.
        let mix = env_u("SEEDMIX", 0) as u64;
        let mut seeds: Vec<u32> = (0..s.nnodes as u32).collect();
        if mix > 0 {
            seeds.sort_by_cached_key(|&g| {
                let mut z = (g as u64 ^ (mix << 40)).wrapping_add(0x9e3779b97f4a7c15);
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^ (z >> 31)
            });
        }
        for seed in seeds {
            let seed = seed as usize;
            if !slope[seed] || cl[seed] != u32::MAX {
                continue;
            }
            let id = (wnptr.len() - 1) as u32;
            let first = wnodes.len();
            cl[seed] = id;
            wnodes.push(seed as u32);
            let (mut flo, mut fhi) = (first, wnodes.len());
            while flo < fhi && wnodes.len() - first < part {
                for q in flo..fhi {
                    let u = wnodes[q] as usize;
                    for &h in &anb[aptr[u]..aptr[u + 1]] {
                        if cl[h as usize] == u32::MAX && wnodes.len() - first < part {
                            cl[h as usize] = id;
                            wnodes.push(h);
                        }
                    }
                }
                flo = fhi;
                fhi = wnodes.len();
            }
            wnptr.push(wnodes.len());
        }
        let nwin0 = wnptr.len() - 1;
        // Colours: windows adjacent when S couples them; largest degree first, smallest free colour.
        let mut stamp = vec![u32::MAX; nwin0];
        let mut deg = vec![0u32; nwin0];
        for v in 0..nwin0 {
            for &g in &wnodes[wnptr[v]..wnptr[v + 1]] {
                for &h in &anb[aptr[g as usize]..aptr[g as usize + 1]] {
                    let u = cl[h as usize] as usize;
                    if u != v && stamp[u] != v as u32 {
                        stamp[u] = v as u32;
                        deg[v] += 1;
                    }
                }
            }
        }
        let mut by_deg: Vec<u32> = (0..nwin0 as u32).collect();
        by_deg.sort_by_key(|&v| std::cmp::Reverse(deg[v as usize]));
        let mut colour = vec![u32::MAX; nwin0];
        let mut used: Vec<u32> = Vec::new();
        let mut ncol = 0usize;
        for &v in &by_deg {
            let v = v as usize;
            for &g in &wnodes[wnptr[v]..wnptr[v + 1]] {
                for &h in &anb[aptr[g as usize]..aptr[g as usize + 1]] {
                    let c = colour[cl[h as usize] as usize];
                    if c != u32::MAX && cl[h as usize] as usize != v {
                        if used.len() <= c as usize {
                            used.resize(c as usize + 1, u32::MAX);
                        }
                        used[c as usize] = v as u32;
                    }
                }
            }
            let c = (0..)
                .find(|&c| c >= used.len() || used[c] != v as u32)
                .unwrap();
            colour[v] = c as u32;
            ncol = ncol.max(c + 1);
        }
        drop((anb, aptr, stamp, deg, by_deg, used));

        // Sweep order: windows by colour, each window's live unknowns together; then the rest.
        let mut order: Vec<u32> = (0..nwin0 as u32).collect();
        order.sort_by_key(|&v| colour[v as usize]);
        let mut pos = vec![u32::MAX; n];
        let mut orig: Vec<u32> = Vec::new();
        let (mut wstart, mut colptr, mut units): (Vec<u32>, Vec<u32>, Vec<(usize, usize)>) =
            (vec![0], vec![0], Vec::new());
        let mut unodes: Vec<u32> = Vec::new();
        let mut cur = 0u32;
        for &v in &order {
            let v = v as usize;
            let first = orig.len();
            for &g in &wnodes[wnptr[v]..wnptr[v + 1]] {
                let (kk, l) = s.node(g as usize);
                let k = &s.kept[kk];
                for c in 0..k.width {
                    let d = k.dof(c, l);
                    if s.live[d] {
                        pos[d] = orig.len() as u32;
                        orig.push(d as u32);
                    }
                }
            }
            if orig.len() == first {
                continue;
            }
            while cur < colour[v] {
                colptr.push((wstart.len() - 1) as u32);
                cur += 1;
            }
            let a = unodes.len();
            unodes.extend_from_slice(&wnodes[wnptr[v]..wnptr[v + 1]]);
            units.push((a, unodes.len()));
            wstart.push(orig.len() as u32);
        }
        let nwin = wstart.len() - 1;
        colptr.push(nwin as u32);
        let nw = orig.len();
        for g in 0..s.nnodes {
            if slope[g] {
                continue;
            }
            let (kk, l) = s.node(g);
            let d = s.kept[kk].dof(0, l);
            if s.live[d] {
                pos[d] = orig.len() as u32;
                orig.push(d as u32);
                unodes.push(g as u32);
                units.push((unodes.len() - 1, unodes.len()));
            }
        }
        let p = orig.len();
        drop((wnodes, wnptr, cl, colour, order));
        let t_cluster = t1.elapsed().as_secs_f64();

        // Pass 2: S's rows in sweep order, written in place; each window's block inverted.
        let t2 = Instant::now();
        let mut ptr = Vec::with_capacity(p + 1);
        ptr.push(0usize);
        for q in 0..p {
            ptr.push(ptr[q] + cnt[dof_node[orig[q] as usize] as usize] as usize);
        }
        drop(cnt);
        let nnz = ptr[p];
        let mut boff = Vec::with_capacity(nwin + 1);
        boff.push(0usize);
        for w in 0..nwin {
            let m = (wstart[w + 1] - wstart[w]) as usize;
            boff.push(boff[w] + m * (m + 1) / 2);
        }
        let (mut idx, mut val) = (vec![0u32; nnz], vec![0.0f64; nnz]);
        let (mut lend, mut pend) = (vec![0u32; p], vec![0u32; p]);
        let mut binv = vec![0.0f64; boff[nwin]];
        // a unit's rows: a window's, or one unknown outside the windows
        let rows_of = |u: usize| -> (usize, usize) {
            if u < nwin {
                (wstart[u] as usize, wstart[u + 1] as usize)
            } else {
                (nw + (u - nwin), nw + (u - nwin) + 1)
            }
        };
        struct Job<'a> {
            units: (usize, usize),
            idx: &'a mut [u32],
            val: &'a mut [f64],
            lend: &'a mut [u32],
            pend: &'a mut [u32],
            binv: &'a mut [f64],
        }
        let mut jobs: Vec<Job> = Vec::new();
        {
            let target = (nnz / (rayon::current_num_threads() * 16)).max(1 << 12);
            let (mut ri, mut rv, mut rl, mut rp, mut rb) = (
                &mut idx[..],
                &mut val[..],
                &mut lend[..],
                &mut pend[..],
                &mut binv[..],
            );
            let mut lo = 0;
            while lo < units.len() {
                let mut hi = lo;
                let row0 = rows_of(lo).0;
                while hi < units.len() && (hi == lo || ptr[rows_of(hi).0] - ptr[row0] < target) {
                    hi += 1;
                }
                let row1 = rows_of(hi - 1).1;
                let nb = boff[hi.min(nwin)] - boff[lo.min(nwin)];
                let (a, b) = std::mem::take(&mut ri).split_at_mut(ptr[row1] - ptr[row0]);
                ri = b;
                let (c, d) = std::mem::take(&mut rv).split_at_mut(ptr[row1] - ptr[row0]);
                rv = d;
                let (e, f) = std::mem::take(&mut rl).split_at_mut(row1 - row0);
                rl = f;
                let (g, h) = std::mem::take(&mut rp).split_at_mut(row1 - row0);
                rp = h;
                let (i, j) = std::mem::take(&mut rb).split_at_mut(nb);
                rb = j;
                jobs.push(Job {
                    units: (lo, hi),
                    idx: a,
                    val: c,
                    lend: e,
                    pend: g,
                    binv: i,
                });
                lo = hi;
            }
        }
        jobs.into_par_iter().for_each_init(
            || (Spa::new(n), Vec::<(u32, f64)>::new()),
            |(sp, row), job| {
                let row0 = rows_of(job.units.0).0;
                let (e0, b0) = (ptr[row0], boff[job.units.0.min(nwin)]);
                for u in job.units.0..job.units.1 {
                    let (ws, we) = rows_of(u);
                    for &g in &unodes[units[u].0..units[u].1] {
                        let tn = Instant::now();
                        node_columns(s, g as usize, sp);
                        SW_NS[1].fetch_add(tn.elapsed().as_nanos() as u64, Relaxed);
                        let (kk, l) = s.node(g as usize);
                        let k = &s.kept[kk];
                        for c in 0..k.width {
                            let q = pos[k.dof(c, l)];
                            if q == u32::MAX {
                                continue;
                            }
                            let q = q as usize;
                            row.clear();
                            for &r in &sp.touched {
                                if s.live[r as usize] {
                                    row.push((pos[r as usize], sp.acc[c][r as usize]));
                                }
                            }
                            row.sort_unstable_by_key(|x| x.0);
                            let (a, b) = (ptr[q] - e0, ptr[q + 1] - e0);
                            assert_eq!(row.len(), b - a, "row length");
                            for (o, &(j, v)) in row.iter().enumerate() {
                                job.idx[a + o] = j;
                                job.val[a + o] = v;
                            }
                            job.lend[q - row0] =
                                row.partition_point(|x| (x.0 as usize) < ws) as u32;
                            job.pend[q - row0] =
                                row.partition_point(|x| (x.0 as usize) < nw) as u32;
                        }
                        sp.clear();
                    }
                    if u < nwin {
                        let m = we - ws;
                        let mut blk = Mat::<f64>::zeros(m, m);
                        for q in ws..we {
                            let (a, b) = (ptr[q] - e0, ptr[q + 1] - e0);
                            for o in a + job.lend[q - row0] as usize..b {
                                let j = job.idx[o] as usize;
                                if j >= we {
                                    break;
                                }
                                blk[(q - ws, j - ws)] = job.val[o];
                            }
                        }
                        let tn = Instant::now();
                        pinv_packed(&blk, wcut, &mut job.binv[boff[u] - b0..boff[u + 1] - b0]);
                        SW_NS[2].fetch_add(tn.elapsed().as_nanos() as u64, Relaxed);
                    }
                }
            },
        );
        drop((unodes, units, pos, dof_node));
        let t_fill = t2.elapsed().as_secs_f64();
        println!(
            "SWEEPT cpu_s rows_pass1={:.3} rows_pass2={:.3} window_inverses={:.3} wall graph={t_graph:.3} fill={t_fill:.3} threads={}",
            SW_NS[0].load(Relaxed) as f64 * 1e-9,
            SW_NS[1].load(Relaxed) as f64 * 1e-9,
            SW_NS[2].load(Relaxed) as f64 * 1e-9,
            rayon::current_num_threads()
        );

        let (mut nnz_pp, mut nnz_qq, mut work) = (0usize, 0usize, 0usize);
        for q in 0..p {
            let len = ptr[q + 1] - ptr[q];
            if q < nw {
                nnz_pp += pend[q] as usize;
                // forward lend, residual pend − lend, backward the whole row
                work += pend[q] as usize + len;
            } else {
                nnz_qq += len - pend[q] as usize;
                work += pend[q] as usize;
            }
        }
        let max_dofs = (0..nwin)
            .map(|w| (wstart[w + 1] - wstart[w]) as usize)
            .max()
            .unwrap_or(0);
        let largest_colour = colptr
            .windows(2)
            .map(|c| (c[1] - c[0]) as usize)
            .max()
            .unwrap_or(0);
        let bytes = idx.len() * 4
            + val.len() * 8
            + ptr.len() * 8
            + (lend.len() + pend.len() + orig.len() + wstart.len() + colptr.len()) * 4
            + binv.len() * 8
            + boff.len() * 8
            + (4 * p + 2 * n) * 8;
        let colwork =
            |c: &[u32]| ptr[wstart[c[1] as usize] as usize] - ptr[wstart[c[0] as usize] as usize];
        let colpar: Vec<bool> = colptr.windows(2).map(|c| colwork(c) >= PAR_WORK).collect();
        let serial_work: usize = colptr
            .windows(2)
            .filter(|c| colwork(c) < PAR_WORK)
            .map(colwork)
            .sum();
        let counts = Counts {
            serial_colours: colpar.iter().filter(|&&x| !x).count(),
            serial_share: serial_work as f64 / ptr[nw].max(1) as f64,
            slope_nodes: slope.iter().filter(|&&x| x).count(),
            windows: nwin,
            max_dofs,
            colours: colptr.len() - 1,
            largest_colour,
            nnz,
            nnz_pp,
            nnz_qq,
            work,
            inv_values: binv.len(),
            bytes,
            t_graph,
            t_cluster,
            t_fill,
        };
        let _ = ncol;
        Sweep {
            n,
            p,
            nw,
            orig,
            ptr,
            idx,
            val,
            lend,
            pend,
            wstart,
            boff,
            binv,
            colptr,
            colpar,
            scratch: Mutex::new(SweepScratch {
                rp: vec![0.0; p],
                xp: vec![0.0; p],
                t: vec![0.0; p],
                y: vec![0.0; p],
                a: vec![0.0; n],
                b: vec![0.0; n],
            }),
            counts,
        }
    }

    /// Window w from zero: `x_w = S_ww⁺ (r_w − S[w, before] x)`; t keeps the bracket.
    #[inline]
    unsafe fn forward(&self, w: usize, rp: &[f64], xp: Ptr, t: Ptr) {
        let (ws, we) = (self.wstart[w] as usize, self.wstart[w + 1] as usize);
        for q in ws..we {
            let a = self.ptr[q];
            let b = a + *self.lend.get_unchecked(q) as usize;
            let mut s = *rp.get_unchecked(q);
            for (v, &j) in self
                .val
                .get_unchecked(a..b)
                .iter()
                .zip(self.idx.get_unchecked(a..b))
            {
                s -= v * *xp.at(j as usize);
            }
            *t.at(q) = s;
        }
        sym_packed_mul(
            &self.binv[self.boff[w]..self.boff[w + 1]],
            std::slice::from_raw_parts(t.at(ws), we - ws),
            std::slice::from_raw_parts_mut(xp.at(ws), we - ws),
        );
    }

    /// Window w on the current iterate: `x_w += S_ww⁺ (r_w − S[w, ·] x)`.
    #[inline]
    unsafe fn backward(&self, w: usize, rp: &[f64], xp: Ptr, t: Ptr, y: Ptr) {
        let (ws, we) = (self.wstart[w] as usize, self.wstart[w + 1] as usize);
        for q in ws..we {
            let (a, b) = (self.ptr[q], self.ptr[q + 1]);
            let mut s = *rp.get_unchecked(q);
            for (v, &j) in self
                .val
                .get_unchecked(a..b)
                .iter()
                .zip(self.idx.get_unchecked(a..b))
            {
                s -= v * *xp.at(j as usize);
            }
            *t.at(q) = s;
        }
        let yw = std::slice::from_raw_parts_mut(y.at(ws), we - ws);
        sym_packed_mul(
            &self.binv[self.boff[w]..self.boff[w + 1]],
            std::slice::from_raw_parts(t.at(ws), we - ws),
            yw,
        );
        for (o, v) in yw.iter().enumerate() {
            *xp.at(ws + o) += v;
        }
    }

    /// out = B x, with `m` the map between the sweeps (in the kept layout).
    fn apply(&self, m: &(dyn Fn(&[f64], &mut [f64]) + Sync), x: &[f64], out: &mut [f64]) {
        let mut guard = self.scratch.lock().unwrap();
        let SweepScratch { rp, xp, t, y, a, b } = &mut *guard;
        for (q, &d) in self.orig.iter().enumerate() {
            rp[q] = x[d as usize];
        }
        xp.fill(0.0);
        let (xpp, tp) = (Ptr(xp.as_mut_ptr()), Ptr(t.as_mut_ptr()));
        let ncol = self.colptr.len() - 1;
        let rpr: &[f64] = rp;
        for c in 0..ncol {
            let (lo, hi) = (self.colptr[c] as usize, self.colptr[c + 1] as usize);
            if self.colpar[c] {
                (lo..hi)
                    .into_par_iter()
                    .with_min_len(16)
                    .for_each(|w| unsafe { self.forward(w, rpr, xpp, tp) });
            } else {
                (lo..hi).for_each(|w| unsafe { self.forward(w, rpr, xpp, tp) });
            }
        }
        // the residual: window rows continue from t over their own window and later ones
        {
            let xr: &[f64] = xp;
            let nw = self.nw;
            let row = |q: usize, tq: &mut f64| {
                let a0 = self.ptr[q];
                let (lo, hi, mut s) = if q < nw {
                    (a0 + self.lend[q] as usize, a0 + self.pend[q] as usize, *tq)
                } else {
                    (a0, a0 + self.pend[q] as usize, rpr[q])
                };
                for (v, &j) in self.val[lo..hi].iter().zip(&self.idx[lo..hi]) {
                    s -= v * xr[j as usize];
                }
                *tq = s;
            };
            if self.val.len() >= PAR_WORK {
                t.par_chunks_mut(1024).enumerate().for_each(|(ci, tc)| {
                    tc.iter_mut()
                        .enumerate()
                        .for_each(|(o, tq)| row(ci * 1024 + o, tq));
                });
            } else {
                t.iter_mut().enumerate().for_each(|(q, tq)| row(q, tq));
            }
        }
        for (q, &d) in self.orig.iter().enumerate() {
            a[d as usize] = t[q];
        }
        m(a, b);
        for (q, &d) in self.orig.iter().enumerate() {
            xp[q] += b[d as usize];
        }
        let (xpp, tp, yp) = (
            Ptr(xp.as_mut_ptr()),
            Ptr(t.as_mut_ptr()),
            Ptr(y.as_mut_ptr()),
        );
        for c in (0..ncol).rev() {
            let (lo, hi) = (self.colptr[c] as usize, self.colptr[c + 1] as usize);
            if self.colpar[c] {
                (lo..hi)
                    .into_par_iter()
                    .with_min_len(16)
                    .for_each(|w| unsafe { self.backward(w, rpr, xpp, tp, yp) });
            } else {
                (lo..hi)
                    .rev()
                    .for_each(|w| unsafe { self.backward(w, rpr, xpp, tp, yp) });
            }
        }
        out.fill(0.0);
        for (q, &d) in self.orig.iter().enumerate() {
            out[d as usize] = xp[q];
        }
    }

    /// out = S x in the sweep's layout.
    fn s_mul_sweep(&self, x: &[f64], out: &mut [f64]) {
        out.par_chunks_mut(1024).enumerate().for_each(|(ci, oc)| {
            for (o, v) in oc.iter_mut().enumerate() {
                let q = ci * 1024 + o;
                let (a, b) = (self.ptr[q], self.ptr[q + 1]);
                *v = self.val[a..b]
                    .iter()
                    .zip(&self.idx[a..b])
                    .map(|(v, &j)| v * x[j as usize])
                    .sum();
            }
        });
    }

    /// out = S x in the kept layout (checks only).
    fn s_mul(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for q in 0..self.p {
            let mut s = 0.0;
            for o in self.ptr[q]..self.ptr[q + 1] {
                s += self.val[o] * x[self.orig[self.idx[o] as usize] as usize];
            }
            out[self.orig[q] as usize] = s;
        }
    }

    /// out += θ · Σ_w R_wᵀ S_ww⁺ R_w x: the windows as block Jacobi (the additive arm).
    fn add_windows(&self, theta: f64, x: &[f64], out: &mut [f64]) {
        let mut guard = self.scratch.lock().unwrap();
        let SweepScratch { rp, xp, .. } = &mut *guard;
        for q in 0..self.nw {
            rp[q] = x[self.orig[q] as usize];
        }
        let (rpr, xpp): (&[f64], Ptr) = (rp, Ptr(xp.as_mut_ptr()));
        (0..self.wstart.len() - 1)
            .into_par_iter()
            .with_min_len(64)
            .for_each(|w| unsafe {
                let (ws, we) = (self.wstart[w] as usize, self.wstart[w + 1] as usize);
                sym_packed_mul(
                    &self.binv[self.boff[w]..self.boff[w + 1]],
                    &rpr[ws..we],
                    std::slice::from_raw_parts_mut(xpp.at(ws), we - ws),
                );
            });
        for q in 0..self.nw {
            out[self.orig[q] as usize] += theta * xp[q];
        }
    }

    /// DIAG: the windows' sizes, the scaled coupling the windows cut, and the rows' lengths.
    fn window_stats(&self) -> String {
        let nwin = self.wstart.len() - 1;
        let edges = [1usize, 2, 4, 8, 16, 31, usize::MAX];
        let (mut cnt, mut unk) = ([0usize; 7], [0usize; 7]);
        for w in 0..nwin {
            let m = (self.wstart[w + 1] - self.wstart[w]) as usize;
            let b = edges.iter().position(|&e| m <= e).unwrap();
            cnt[b] += 1;
            unk[b] += m;
        }
        let mut d = vec![0.0; self.p];
        for q in 0..self.p {
            for o in self.ptr[q]..self.ptr[q + 1] {
                if self.idx[o] as usize == q {
                    d[q] = self.val[o];
                }
            }
        }
        let (mut tot, mut cross, mut to_other, mut maxrow) = (0.0, 0.0, 0.0, 0usize);
        let mut w = 0;
        for q in 0..self.p {
            let (ws, we) = if q < self.nw {
                while self.wstart[w + 1] as usize <= q {
                    w += 1;
                }
                (self.wstart[w] as usize, self.wstart[w + 1] as usize)
            } else {
                (q, q + 1)
            };
            maxrow = maxrow.max(self.ptr[q + 1] - self.ptr[q]);
            for o in self.ptr[q]..self.ptr[q + 1] {
                let j = self.idx[o] as usize;
                if j == q || d[q] <= 0.0 || d[j] <= 0.0 {
                    continue;
                }
                let v = self.val[o].abs() / (d[q] * d[j]).sqrt();
                tot += v;
                if j < ws || j >= we {
                    if q >= self.nw || j >= self.nw {
                        to_other += v;
                    } else {
                        cross += v;
                    }
                }
            }
        }
        let names = ["1", "2", "3-4", "5-8", "9-16", "17-31", "32"];
        let hist: Vec<String> = (0..7)
            .map(|b| {
                format!(
                    "{}:{:.3}/{:.3}",
                    names[b],
                    cnt[b] as f64 / nwin.max(1) as f64,
                    unk[b] as f64 / self.nw.max(1) as f64
                )
            })
            .collect();
        format!(
            "dofs:windows/unknowns {} cut_weight={:.3} year_weight={:.3} row_max={} row_mean={:.1}",
            hist.join(" "),
            cross / tot,
            to_other / tot,
            maxrow,
            self.val.len() as f64 / self.p as f64
        )
    }

    /// DIAG: where a vector lives. Mass is diag(S)·x²; `win_rq` is the block-Jacobi Rayleigh
    /// quotient xᵀSx / Σ_w x_wᵀS_ww x_w of the windows alone, `jac_rq` the same against diag(S).
    fn mode_stats(&self, x: &[f64]) -> String {
        let xq: Vec<f64> = self.orig.iter().map(|&d| x[d as usize]).collect();
        let nwin = self.wstart.len() - 1;
        let mut mass = vec![0.0; nwin];
        let (mut e, mut e_in, mut e_d, mut other) = (0.0, 0.0, 0.0, 0.0);
        let mut w = 0;
        for q in 0..self.p {
            let (ws, we) = if q < self.nw {
                while self.wstart[w + 1] as usize <= q {
                    w += 1;
                }
                (self.wstart[w] as usize, self.wstart[w + 1] as usize)
            } else {
                (q, q + 1)
            };
            for o in self.ptr[q]..self.ptr[q + 1] {
                let j = self.idx[o] as usize;
                let t = self.val[o] * xq[q] * xq[j];
                e += t;
                if j >= ws && j < we {
                    e_in += t;
                }
                if j == q {
                    e_d += t;
                    if q < self.nw {
                        mass[w] += t;
                    } else {
                        other += t;
                    }
                }
            }
        }
        let wm: f64 = mass.iter().sum();
        let (mut small, mut full, mut dofs) = (0.0, 0.0, 0.0);
        for v in 0..nwin {
            let m = (self.wstart[v + 1] - self.wstart[v]) as usize;
            if m <= 2 {
                small += mass[v];
            }
            if m >= 24 {
                full += mass[v];
            }
            dofs += mass[v] * m as f64;
        }
        let pr = wm * wm / mass.iter().map(|m| m * m).sum::<f64>().max(1e-300);
        mass.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap());
        let (mut cum, mut n90) = (0.0, 0);
        for m in &mass {
            if cum >= 0.9 * wm {
                break;
            }
            cum += m;
            n90 += 1;
        }
        format!(
            "win_rq={:.2e} jac_rq={:.2e} n90={} pr={:.0} of {} top_window={:.3} year_mass={:.3} mass_dofs<=2={:.3} mass_dofs>=24={:.3} mean_dofs={:.1}",
            e / e_in,
            e / e_d,
            n90,
            pr,
            nwin,
            mass.first().copied().unwrap_or(0.0) / wm,
            other / (wm + other),
            small / wm,
            full / wm,
            dofs / wm
        )
    }
}

/// Sparse LDLᵀ of a symmetric positive semidefinite matrix from its lower triangle (column, row,
/// value), scaled to a unit diagonal, null pivots regularised away (the patch spike's `Factor`).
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
        let matrix = SparseColMat::new(
            SymbolicSparseColMat::new_checked(dim, dim, cp, None, ri),
            vals,
        );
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
        let mut mem = faer::dyn_stack::MemBuffer::new(
            symbolic.factorize_numeric_ldlt_scratch::<f64>(Par::Seq, Default::default()),
        );
        symbolic
            .factorize_numeric_ldlt(
                &mut l,
                matrix.as_ref(),
                Side::Lower,
                reg,
                Par::Seq,
                faer::dyn_stack::MemStack::new(&mut mem),
                Default::default(),
            )
            .expect("numeric");
        assert!(l.iter().all(|v| v.is_finite()), "factor overflow");
        Factor { symbolic, l, scale }
    }
    fn solve(&self, v: &mut [f64]) {
        let dim = self.scale.len();
        let mut x: Vec<f64> = v.iter().zip(&self.scale).map(|(a, s)| a * s).collect();
        let mut mem = faer::dyn_stack::MemBuffer::new(
            self.symbolic.solve_in_place_scratch::<f64>(1, Par::Seq),
        );
        LdltRef::new(&self.symbolic, &self.l).solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut x, dim, 1),
            Par::Seq,
            faer::dyn_stack::MemStack::new(&mut mem),
        );
        for ((v, x), s) in v.iter_mut().zip(&x).zip(&self.scale) {
            *v = x * s;
        }
    }
}

/// A matrix of the hierarchy: the aggregates' unknowns contiguous (`astart`), then, from `na`,
/// the unknowns outside every aggregate.
struct MatView<'a> {
    n: usize,
    na: usize,
    ptr: &'a [usize],
    idx: &'a [u32],
    val: &'a [f64],
    astart: &'a [u32],
}

/// Where S's window unknowns (sweep positions below nw) sit in a matrix of the hierarchy: in
/// aggregate `agg` (u32::MAX: nowhere), with the weights `w[off[q]..off[q + 1]]` on the
/// aggregate's unknowns from local offset `loc`.
struct FineMap {
    agg: Vec<u32>,
    loc: Vec<u32>,
    off: Vec<usize>,
    w: Vec<f64>,
}

struct AggOut {
    phi: Vec<f64>,
    mu: Vec<f64>,
    rank: usize,
    // CDIAG: unknowns, home workers, home workers that change level in a slope term (movers),
    // the trace on the aggregate's unknowns of the non-movers' and the movers' terms, of S_aa
    diag: (usize, u32, u32, f64, f64, f64),
}

struct HomeStats {
    obs_in: usize,
    obs_straddle: usize,
    no_home: usize,
}

/// Per aggregate a, the eigenvectors of N_a v = μ M_aa v with the lowest μ ≤ ctau, at most mcap,
/// M_aa-orthonormal. N_a sums the terms of the eliminated levels (workers) whose window unknowns
/// all lie in a (their home), compressed to the matrix's unknowns, with the outside unknowns they
/// touch eliminated jointly. 0 ≤ μ ≤ 1, and Σ_a N_a ≤ M.
fn agg_vectors(
    s: &Sys,
    pos: &[u32],
    nw: usize,
    fm: &FineMap,
    m: &MatView,
    mcap: usize,
    ctau: f64,
    wcut: f64,
) -> (Vec<AggOut>, HomeStats) {
    let nagg = m.astart.len() - 1;
    let nq = m.n - m.na;
    const STRADDLE: u32 = u32::MAX - 1;
    let nwk = s.wptr.len() - 1;
    let home: Vec<u32> = (0..nwk)
        .into_par_iter()
        .with_min_len(1024)
        .map(|w| {
            let mut h = u32::MAX;
            for i in s.wptr[w]..s.wptr[w + 1] {
                for k in &s.kept {
                    let l = k.lev[i] as usize;
                    for c in 0..k.width {
                        let q = pos[k.dof(c, l)];
                        if q == u32::MAX || q as usize >= nw {
                            continue;
                        }
                        let v = fm.agg[q as usize];
                        if v == u32::MAX {
                            continue;
                        }
                        if h == u32::MAX {
                            h = v;
                        } else if h != v {
                            return STRADDLE;
                        }
                    }
                }
            }
            h
        })
        .collect();
    let mut cnt = vec![0usize; nagg];
    let mut st = HomeStats {
        obs_in: 0,
        obs_straddle: 0,
        no_home: 0,
    };
    for (w, &h) in home.iter().enumerate() {
        if (h as usize) < nagg {
            cnt[h as usize] += 1;
            st.obs_in += s.wptr[w + 1] - s.wptr[w];
        } else if h == STRADDLE {
            st.obs_straddle += s.wptr[w + 1] - s.wptr[w];
        }
    }
    let is_mover = |w: usize| {
        let (lo, hi) = (s.wptr[w], s.wptr[w + 1]);
        s.kept
            .iter()
            .any(|k| k.width > 1 && (lo..hi).any(|i| k.lev[i] != k.lev[lo]))
    };
    let cdiag = std::env::var("CDIAG").is_ok();
    if cdiag {
        let (mut mv, mut mv_home, mut mv_str, mut wk_home, mut wk_str) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for (w, &h) in home.iter().enumerate() {
            let m = is_mover(w);
            mv += m as usize;
            if (h as usize) < nagg {
                wk_home += 1;
                mv_home += m as usize;
            } else if h == STRADDLE {
                wk_str += 1;
                mv_str += m as usize;
            }
        }
        println!(
            "CDIAG workers={nwk} home={wk_home} straddle={wk_str} movers={mv} movers_home={mv_home} movers_straddle={mv_str}"
        );
    }
    let hptr = offsets_of(cnt.into_iter(), nagg);
    let mut next = hptr.clone();
    let mut hw = vec![0u32; hptr[nagg]];
    for (w, &h) in home.iter().enumerate() {
        if (h as usize) < nagg {
            hw[next[h as usize]] = w as u32;
            next[h as usize] += 1;
        }
    }
    st.no_home = (0..nagg).filter(|&a| hptr[a + 1] == hptr[a]).count();
    drop((home, next));

    let outs: Vec<AggOut> = (0..nagg)
        .into_par_iter()
        .with_min_len(8)
        .map_init(
            || (vec![u32::MAX; nq], Vec::<u32>::new()),
            |(qmap, qlist), a| {
                let (ws, we) = (m.astart[a] as usize, m.astart[a + 1] as usize);
                let msz = we - ws;
                let wk = &hw[hptr[a]..hptr[a + 1]];
                for &w in wk {
                    let w = w as usize;
                    for i in s.wptr[w]..s.wptr[w + 1] {
                        for k in &s.kept {
                            let l = k.lev[i] as usize;
                            for c in 0..k.width {
                                let q = pos[k.dof(c, l)];
                                if q != u32::MAX && q as usize >= nw {
                                    let j = q as usize - nw;
                                    if qmap[j] == u32::MAX {
                                        qmap[j] = qlist.len() as u32;
                                        qlist.push(j as u32);
                                    }
                                }
                            }
                        }
                    }
                }
                let ny = qlist.len();
                let dim = msz + ny;
                // E: the home levels' terms on the aggregate's unknowns and the outside ones they touch
                let mut e = Mat::<f64>::zeros(dim, dim);
                let mut t = [vec![0.0; dim], vec![0.0; dim]];
                let mut tm = vec![false; dim];
                let mut tl: Vec<usize> = Vec::new();
                let mut row: Vec<(usize, f64)> = Vec::with_capacity(16);
                let mut sq = vec![0.0; dim];
                let (mut nmov, mut tr_stay, mut tr_move) = (0u32, 0.0, 0.0);
                for &w in wk {
                    let w = w as usize;
                    for i in s.wptr[w]..s.wptr[w + 1] {
                        row.clear();
                        for k in &s.kept {
                            let l = k.lev[i] as usize;
                            for c in 0..k.width {
                                let q = pos[k.dof(c, l)];
                                if q == u32::MAX {
                                    continue;
                                }
                                let (q, v) = (q as usize, k.r(c, i));
                                if q >= nw {
                                    row.push((msz + qmap[q - nw] as usize, v));
                                } else if fm.agg[q] == a as u32 {
                                    let base = fm.loc[q] as usize;
                                    for (j, &wv) in
                                        fm.w[fm.off[q]..fm.off[q + 1]].iter().enumerate()
                                    {
                                        if wv != 0.0 {
                                            row.push((base + j, v * wv));
                                        }
                                    }
                                }
                            }
                        }
                        for &(ia, va) in &row {
                            sq[ia] += va * va;
                            for &(ib, vb) in &row {
                                e[(ia, ib)] += va * vb;
                            }
                            for ce in 0..s.ne {
                                t[ce][ia] += s.de(ce, i) * va;
                            }
                            if !tm[ia] {
                                tm[ia] = true;
                                tl.push(ia);
                            }
                        }
                    }
                    for ce in 0..s.ne {
                        let dv = s.dinv[w][ce];
                        for &ia in &tl {
                            let ta = t[ce][ia] * dv;
                            for &ib in &tl {
                                e[(ia, ib)] -= ta * t[ce][ib];
                            }
                        }
                    }
                    if cdiag {
                        let mut tr = 0.0;
                        for &ia in &tl {
                            if ia < msz {
                                tr += sq[ia];
                                for ce in 0..s.ne {
                                    tr -= s.dinv[w][ce] * t[ce][ia] * t[ce][ia];
                                }
                            }
                        }
                        if is_mover(w) {
                            nmov += 1;
                            tr_move += tr;
                        } else {
                            tr_stay += tr;
                        }
                    }
                    for &ia in &tl {
                        t[0][ia] = 0.0;
                        t[1][ia] = 0.0;
                        tm[ia] = false;
                        sq[ia] = 0.0;
                    }
                    tl.clear();
                }
                for &j in qlist.iter() {
                    qmap[j as usize] = u32::MAX;
                }
                qlist.clear();
                // N: E with the outside unknowns eliminated
                let mut nmat = Mat::from_fn(msz, msz, |i, j| e[(i, j)]);
                if ny > 0 {
                    let (lam, u) = eigh(&Mat::from_fn(ny, ny, |i, j| e[(msz + i, msz + j)]));
                    let lmax = lam.iter().cloned().fold(0.0, f64::max).max(1e-300);
                    for ei in 0..ny {
                        if lam[ei] <= 1e-10 * lmax {
                            continue;
                        }
                        let g: Vec<f64> = (0..msz)
                            .map(|i| {
                                (0..ny).map(|j| e[(i, msz + j)] * u[(j, ei)]).sum::<f64>()
                                    / lam[ei].sqrt()
                            })
                            .collect();
                        for i in 0..msz {
                            for j in 0..msz {
                                nmat[(i, j)] -= g[i] * g[j];
                            }
                        }
                    }
                }
                let mut saa = Mat::<f64>::zeros(msz, msz);
                for q in ws..we {
                    for o in m.ptr[q]..m.ptr[q + 1] {
                        let j = m.idx[o] as usize;
                        if j >= ws && j < we {
                            saa[(q - ws, j - ws)] = m.val[o];
                        }
                    }
                }
                let (lam, u) = eigh(&saa);
                let lmax = lam.iter().cloned().fold(0.0, f64::max).max(1e-300);
                let keep: Vec<usize> = (0..msz).filter(|&e| lam[e] > wcut * lmax).collect();
                let r = keep.len();
                let diag = (
                    msz,
                    wk.len() as u32,
                    nmov,
                    tr_stay,
                    tr_move,
                    (0..msz).map(|i| saa[(i, i)]).sum::<f64>(),
                );
                if r == 0 {
                    return AggOut {
                        phi: Vec::new(),
                        mu: Vec::new(),
                        rank: 0,
                        diag,
                    };
                }
                let tmat = Mat::from_fn(msz, r, |i, j| u[(i, keep[j])] / lam[keep[j]].sqrt());
                let nt = &nmat * &tmat;
                let cm = Mat::from_fn(r, r, |i, j| {
                    (0..msz).map(|k| tmat[(k, i)] * nt[(k, j)]).sum()
                });
                let (mu, z) = eigh(&cm);
                let mut ord: Vec<usize> = (0..r).collect();
                ord.sort_by(|&a, &b| mu[a].partial_cmp(&mu[b]).unwrap());
                let sel: Vec<usize> = ord
                    .iter()
                    .cloned()
                    .take(mcap)
                    .filter(|&e| mu[e] <= ctau)
                    .collect();
                let mut phi = Vec::with_capacity(msz * sel.len());
                for &e in &sel {
                    for i in 0..msz {
                        phi.push((0..r).map(|k| tmat[(i, k)] * z[(k, e)]).sum());
                    }
                }
                AggOut {
                    phi,
                    mu: sel.iter().map(|&e| mu[e]).collect(),
                    rank: r,
                    diag,
                }
            },
        )
        .collect();
    if cdiag {
        // windows by what their home workers can tell: none at home; only non-movers; movers
        let mut cls = [[0usize; 4]; 3];
        let mut bkt = [[0usize; 4]; 6];
        let (mut ts, mut tm_, mut tsaa) = (0.0, 0.0, 0.0);
        for o in &outs {
            let (msz, nh, nm, a, b, c) = o.diag;
            let ci = if nh == 0 {
                0
            } else if nm == 0 {
                1
            } else {
                2
            };
            let bi = match msz {
                0..=2 => 0,
                3..=4 => 1,
                5..=8 => 2,
                9..=16 => 3,
                17..=32 => 4,
                _ => 5,
            };
            for row in [&mut cls[ci], &mut bkt[bi]] {
                row[0] += 1;
                row[1] += msz;
                row[2] += o.rank;
                row[3] += o.mu.len();
            }
            ts += a;
            tm_ += b;
            tsaa += c;
        }
        for (nm, r) in ["no_home_worker", "home_non_movers_only", "home_movers"]
            .iter()
            .zip(cls)
        {
            println!(
                "CDIAG class={nm} windows={} unknowns={} rank={} kept={}",
                r[0], r[1], r[2], r[3]
            );
        }
        for (nm, r) in ["1-2", "3-4", "5-8", "9-16", "17-32", "33+"]
            .iter()
            .zip(bkt)
        {
            println!(
                "CDIAG size={nm} windows={} unknowns={} rank={} kept={}",
                r[0], r[1], r[2], r[3]
            );
        }
        println!(
            "CDIAG trace_on_window_unknowns non_movers={ts:.4e} movers={tm_:.4e} S_aa={tsaa:.4e}"
        );
    }
    (outs, st)
}

/// The aggregates' vectors as P's column ranges and values, and how many have μ below each cut.
fn pack_vectors(outs: &[AggOut]) -> (Vec<u32>, Vec<usize>, Vec<f64>, String, usize) {
    let (mut cstart, mut poff) = (vec![0u32], vec![0usize]);
    let mut phi: Vec<f64> = Vec::new();
    let cuts = [1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 0.5, f64::INFINITY];
    let names = ["1e-8", "1e-6", "1e-4", "1e-2", "1e-1", "0.5", "1"];
    let mut hist = [0usize; 7];
    let mut whole = 0usize;
    for (a, o) in outs.iter().enumerate() {
        cstart.push(cstart[a] + o.mu.len() as u32);
        poff.push(poff[a] + o.phi.len());
        phi.extend_from_slice(&o.phi);
        for &m in &o.mu {
            hist[cuts.iter().position(|&c| m <= c).unwrap()] += 1;
        }
        whole += (o.mu.len() == o.rank) as usize;
    }
    let h = (0..7)
        .map(|b| format!("{}:{}", names[b], hist[b]))
        .collect::<Vec<_>>()
        .join(" ");
    (cstart, poff, phi, h, whole)
}

/// Pᵀ M P as its lower triangle (column, row, value) with every diagonal entry; P is block
/// diagonal over the aggregates (columns `cstart`) and the identity on the outside unknowns.
fn galerkin(m: &MatView, cstart: &[u32], poff: &[usize], phi: &[f64]) -> Vec<(u32, u32, f64)> {
    let nagg = m.astart.len() - 1;
    let nq = m.n - m.na;
    let cq0 = cstart[nagg] as usize;
    let nc = cq0 + nq;
    let mmax = (0..nagg)
        .map(|a| (cstart[a + 1] - cstart[a]) as usize)
        .max()
        .unwrap_or(1)
        .max(1);
    let mut agg_of = vec![0u32; m.na];
    for a in 0..nagg {
        for q in m.astart[a]..m.astart[a + 1] {
            agg_of[q as usize] = a as u32;
        }
    }
    (0..nagg + nq)
        .into_par_iter()
        .with_min_len(8)
        .map_init(
            || (vec![0.0f64; mmax * nc], vec![false; nc], Vec::<u32>::new()),
            |(acc, mark, touched), unit| {
                let (q0, q1, c0, ma) = if unit < nagg {
                    (
                        m.astart[unit] as usize,
                        m.astart[unit + 1] as usize,
                        cstart[unit] as usize,
                        (cstart[unit + 1] - cstart[unit]) as usize,
                    )
                } else {
                    let q = m.na + unit - nagg;
                    (q, q + 1, cq0 + unit - nagg, 1)
                };
                let mut out = Vec::new();
                if ma == 0 {
                    return out;
                }
                let ra = q1 - q0;
                for q in q0..q1 {
                    for o in m.ptr[q]..m.ptr[q + 1] {
                        let (j, v) = (m.idx[o] as usize, m.val[o]);
                        let mut add = |col: usize, pv: f64| {
                            if !mark[col] {
                                mark[col] = true;
                                touched.push(col as u32);
                            }
                            for sv in 0..ma {
                                let wgt = if unit < nagg {
                                    phi[poff[unit] + sv * ra + (q - q0)]
                                } else {
                                    1.0
                                };
                                acc[sv * nc + col] += wgt * pv;
                            }
                        };
                        if j < m.na {
                            let b = agg_of[j] as usize;
                            let b0 = m.astart[b] as usize;
                            let rb = m.astart[b + 1] as usize - b0;
                            for tt in 0..(cstart[b + 1] - cstart[b]) as usize {
                                add(
                                    cstart[b] as usize + tt,
                                    v * phi[poff[b] + tt * rb + (j - b0)],
                                );
                            }
                        } else {
                            add(cq0 + j - m.na, v);
                        }
                    }
                }
                for sv in 0..ma {
                    let row = c0 + sv;
                    if !mark[row] {
                        out.push((row as u32, row as u32, 0.0));
                    }
                    for &col in touched.iter() {
                        let col = col as usize;
                        let v = acc[sv * nc + col];
                        acc[sv * nc + col] = 0.0;
                        if col < row && v != 0.0 || col == row {
                            out.push((col as u32, row as u32, v));
                        }
                    }
                }
                for &col in touched.iter() {
                    mark[col as usize] = false;
                }
                touched.clear();
                out
            },
        )
        .flatten_iter()
        .collect()
}

/// Groups the nodes (unknown ranges `node_start`) of a matrix given by its lower triangle into
/// aggregates of at most `cap` unknowns, breadth first along the strongest couplings (|a_ij| over
/// √(a_ii a_jj), summed over two nodes' unknowns). Returns each node's aggregate and offset in it,
/// the aggregates' unknown ranges, and each unknown's new position.
fn aggregate(
    lower: &[(u32, u32, f64)],
    node_start: &[u32],
    cap: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let nn = node_start.len() - 1;
    let nd = node_start[nn] as usize;
    let mut node_of = vec![0u32; nd];
    for v in 0..nn {
        for q in node_start[v]..node_start[v + 1] {
            node_of[q as usize] = v as u32;
        }
    }
    let mut d = vec![0.0; nd];
    for &(c, r, v) in lower {
        if c == r && (c as usize) < nd {
            d[c as usize] = v;
        }
    }
    let mut e: Vec<(u32, u32, f32)> = lower
        .iter()
        .filter_map(|&(c, r, v)| {
            let (c, r) = (c as usize, r as usize);
            if c >= nd || r >= nd {
                return None;
            }
            let (a, b) = (node_of[c], node_of[r]);
            let dd = d[c] * d[r];
            (a != b && dd > 0.0).then(|| (a.min(b), a.max(b), (v.abs() / dd.sqrt()) as f32))
        })
        .collect();
    e.par_sort_unstable_by_key(|x| (x.0, x.1));
    let mut merged: Vec<(u32, u32, f32)> = Vec::new();
    for x in e {
        if let Some(l) = merged.last_mut() {
            if l.0 == x.0 && l.1 == x.1 {
                l.2 += x.2;
                continue;
            }
        }
        merged.push(x);
    }
    let mut cnt = vec![0usize; nn];
    for &(a, b, _) in &merged {
        cnt[a as usize] += 1;
        cnt[b as usize] += 1;
    }
    let aptr = offsets_of(cnt.into_iter(), nn);
    let mut next = aptr.clone();
    let mut anb = vec![(0u32, 0f32); aptr[nn]];
    for &(a, b, sv) in &merged {
        anb[next[a as usize]] = (b, sv);
        next[a as usize] += 1;
        anb[next[b as usize]] = (a, sv);
        next[b as usize] += 1;
    }
    for v in 0..nn {
        anb[aptr[v]..aptr[v + 1]]
            .sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    }
    let size = |v: usize| (node_start[v + 1] - node_start[v]) as usize;
    let mut grp = vec![u32::MAX; nn];
    let (mut order, mut gptr): (Vec<u32>, Vec<usize>) = (Vec::new(), vec![0]);
    for seed in 0..nn {
        if size(seed) == 0 || grp[seed] != u32::MAX {
            continue;
        }
        let id = (gptr.len() - 1) as u32;
        let first = order.len();
        grp[seed] = id;
        order.push(seed as u32);
        let mut dofs = size(seed);
        let (mut flo, mut fhi) = (first, order.len());
        while flo < fhi {
            for qi in flo..fhi {
                let u = order[qi] as usize;
                for &(h, _) in &anb[aptr[u]..aptr[u + 1]] {
                    let h = h as usize;
                    if grp[h] == u32::MAX && size(h) > 0 && dofs + size(h) <= cap {
                        grp[h] = id;
                        order.push(h as u32);
                        dofs += size(h);
                    }
                }
            }
            flo = fhi;
            fhi = order.len();
        }
        gptr.push(order.len());
    }
    if std::env::var("AGGDBG").is_ok() {
        let ng = gptr.len() - 1;
        let mut hn = [0usize; 6];
        let mut hd = [0usize; 6];
        for g in 0..ng {
            let nodes = gptr[g + 1] - gptr[g];
            let dofs: usize = order[gptr[g]..gptr[g + 1]]
                .iter()
                .map(|&v| size(v as usize))
                .sum();
            hn[[1, 2, 4, 8, 16, usize::MAX]
                .iter()
                .position(|&e| nodes <= e)
                .unwrap()] += 1;
            hd[[2, 4, 8, 16, 31, usize::MAX]
                .iter()
                .position(|&e| dofs <= e)
                .unwrap()] += 1;
        }
        let deg: Vec<usize> = (0..nn).map(|v| aptr[v + 1] - aptr[v]).collect();
        println!(
            "AGGDBG nodes={nn} empty_nodes={} groups={ng} nodes/group<=1,2,4,8,16,more {:?} unknowns/group<=2,4,8,16,31,more {:?} node_degree mean={:.1} zero={} edges={}",
            (0..nn).filter(|&v| size(v) == 0).count(),
            hn,
            hd,
            deg.iter().sum::<usize>() as f64 / nn as f64,
            deg.iter().filter(|&&x| x == 0).count(),
            merged.len()
        );
    }
    let mut astart = vec![0u32];
    let mut newpos = vec![u32::MAX; nd];
    let mut node_off = vec![0u32; nn];
    let mut p = 0u32;
    for g in 0..gptr.len() - 1 {
        let g0 = p;
        for &v in &order[gptr[g]..gptr[g + 1]] {
            let v = v as usize;
            node_off[v] = p - g0;
            for q in node_start[v]..node_start[v + 1] {
                newpos[q as usize] = p;
                p += 1;
            }
        }
        astart.push(p);
    }
    (grp, node_off, astart, newpos)
}

/// A matrix below S: CSR with the aggregates' unknowns contiguous, the blocks' pseudo-inverses
/// (the aggregates, then the outside unknowns) for a symmetric block Gauss–Seidel sweep, and P to
/// the next matrix. `dense`: the last matrix, its pseudo-inverse packed.
struct Lvl {
    n: usize,
    na: usize,
    ptr: Vec<usize>,
    idx: Vec<u32>,
    val: Vec<f64>,
    astart: Vec<u32>,
    bstart: Vec<u32>,
    boff: Vec<usize>,
    binv: Vec<f64>,
    cstart: Vec<u32>,
    poff: Vec<usize>,
    phi: Vec<f64>,
    /// A column of P → the next matrix's unknown; empty when no matrix follows.
    cperm: Vec<u32>,
    dense: Option<Vec<f64>>,
}

/// The matrices S₁, S₂, … and the cycle that solves with S₁ approximately: block Gauss–Seidel
/// forward from zero, the next matrix's cycle on the residual, block Gauss–Seidel backward.
struct Hier {
    levels: Vec<Lvl>,
    /// S₁'s unknown as the top P numbers it → as the first level orders it.
    perm0: Vec<u32>,
}

impl Hier {
    /// `lower`: S₁'s lower triangle with its nodes' unknown ranges `node_start` (a node: one
    /// window's columns), then nq outside unknowns. `node`/`foff`/`fw`: each window unknown of S
    /// as a combination of its node's unknowns.
    fn build(
        s: &Sys,
        pos: &[u32],
        nw: usize,
        mut lower: Vec<(u32, u32, f64)>,
        mut node_start: Vec<u32>,
        nq: usize,
        mut node: Vec<u32>,
        mut foff: Vec<usize>,
        mut fw: Vec<f64>,
        mcap: usize,
        ctau: f64,
        wcut: f64,
        nnz_s: usize,
        panel: &str,
    ) -> Hier {
        let (ndense, maxlvl, cap, stall) = (
            env_u("NDENSE", 1500),
            env_u("CLEVELS", 8),
            env_u("ACAP", 32),
            env_f("CSTALL", 0.8),
        );
        let mut levels: Vec<Lvl> = Vec::new();
        let mut perms: Vec<Vec<u32>> = Vec::new();
        let (mut tot_nnz, mut tot_inv) = (0usize, 0usize);
        loop {
            let t0 = Instant::now();
            let nd = *node_start.last().unwrap() as usize;
            let n = nd + nq;
            let k = levels.len() + 1;
            let nnz = 2 * lower.len() - n;
            if n <= ndense || k > maxlvl {
                let mut a = Mat::<f64>::zeros(n, n);
                for &(c, r, v) in &lower {
                    a[(r as usize, c as usize)] = v;
                    a[(c as usize, r as usize)] = v;
                }
                let mut packed = vec![0.0; n * (n + 1) / 2];
                pinv_packed(&a, 1e-11, &mut packed);
                tot_inv += packed.len();
                println!(
                    "HIER {panel} matrix={k} unknowns={n} nnz={nnz} last: dense pseudo-inverse, values={} build_s={:.3}",
                    packed.len(),
                    t0.elapsed().as_secs_f64()
                );
                perms.push((0..n as u32).collect());
                levels.push(Lvl {
                    n,
                    na: nd,
                    ptr: Vec::new(),
                    idx: Vec::new(),
                    val: Vec::new(),
                    astart: Vec::new(),
                    bstart: Vec::new(),
                    boff: Vec::new(),
                    binv: Vec::new(),
                    cstart: Vec::new(),
                    poff: Vec::new(),
                    phi: Vec::new(),
                    cperm: Vec::new(),
                    dense: Some(packed),
                });
                break;
            }
            let (grp, node_off, astart, newpos) = aggregate(&lower, &node_start, cap);
            let mut perm = newpos;
            perm.extend((0..nq).map(|j| (nd + j) as u32));
            let mut cnt = vec![0usize; n];
            for &(c, r, _) in &lower {
                cnt[perm[r as usize] as usize] += 1;
                if c != r {
                    cnt[perm[c as usize] as usize] += 1;
                }
            }
            let ptr = offsets_of(cnt.into_iter(), n);
            let mut next = ptr.clone();
            let mut ent = vec![(0u32, 0.0f64); ptr[n]];
            for &(c, r, v) in &lower {
                let (pc, pr) = (perm[c as usize], perm[r as usize]);
                ent[next[pr as usize]] = (pc, v);
                next[pr as usize] += 1;
                if c != r {
                    ent[next[pc as usize]] = (pr, v);
                    next[pc as usize] += 1;
                }
            }
            drop((lower, next));
            for q in 0..n {
                ent[ptr[q]..ptr[q + 1]].sort_unstable_by_key(|x| x.0);
            }
            let (idx, val): (Vec<u32>, Vec<f64>) = ent.into_iter().unzip();
            let mut bstart = astart.clone();
            if nq > 0 && nq <= 64 {
                bstart.push(n as u32);
            } else {
                bstart.extend((1..=nq).map(|j| (nd + j) as u32));
            }
            let nb = bstart.len() - 1;
            let mut boff = vec![0usize];
            for b in 0..nb {
                let msz = (bstart[b + 1] - bstart[b]) as usize;
                boff.push(boff[b] + msz * (msz + 1) / 2);
            }
            let mut binv = vec![0.0; boff[nb]];
            {
                let mut rest = &mut binv[..];
                let mut parts = Vec::with_capacity(nb);
                for b in 0..nb {
                    let (a, c) = rest.split_at_mut(boff[b + 1] - boff[b]);
                    parts.push(a);
                    rest = c;
                }
                parts
                    .into_par_iter()
                    .enumerate()
                    .with_min_len(16)
                    .for_each(|(b, out)| {
                        let (bs, be) = (bstart[b] as usize, bstart[b + 1] as usize);
                        let mut blk = Mat::<f64>::zeros(be - bs, be - bs);
                        for q in bs..be {
                            for o in ptr[q]..ptr[q + 1] {
                                let j = idx[o] as usize;
                                if j >= bs && j < be {
                                    blk[(q - bs, j - bs)] = val[o];
                                }
                            }
                        }
                        pinv_packed(&blk, wcut, out);
                    });
            }
            let fm = FineMap {
                agg: node
                    .iter()
                    .map(|&v| if v == u32::MAX { v } else { grp[v as usize] })
                    .collect(),
                loc: node
                    .iter()
                    .map(|&v| {
                        if v == u32::MAX {
                            0
                        } else {
                            node_off[v as usize]
                        }
                    })
                    .collect(),
                off: std::mem::take(&mut foff),
                w: std::mem::take(&mut fw),
            };
            let view = MatView {
                n,
                na: nd,
                ptr: &ptr,
                idx: &idx,
                val: &val,
                astart: &astart,
            };
            let (outs, st) = agg_vectors(s, pos, nw, &fm, &view, mcap, ctau, wcut);
            let (cstart, poff, phi, hist, whole) = pack_vectors(&outs);
            drop(outs);
            let nagg = astart.len() - 1;
            let cq0 = cstart[nagg] as usize;
            let nc = cq0 + nq;
            let stop = nc as f64 > stall * n as f64;
            tot_nnz += nnz;
            tot_inv += binv.len();
            println!(
                "HIER {panel} matrix={k} unknowns={n} nnz={nnz} nnz_over_nnzS={:.3} aggregates={nagg} unknowns_per_aggregate={:.1} block_values={} columns={nc} columns_per_unknown={:.3} home_obs_share={:.3} aggregates_all_kept={:.3} aggregates_no_home={} mu<= {hist} build_s={:.3}{}",
                nnz as f64 / nnz_s as f64,
                nd as f64 / nagg.max(1) as f64,
                binv.len(),
                nc as f64 / n as f64,
                st.obs_in as f64 / s.nobs as f64,
                whole as f64 / nagg.max(1) as f64,
                st.no_home,
                t0.elapsed().as_secs_f64(),
                if stop { " STALLED: no matrix below, block Gauss-Seidel only" } else { "" }
            );
            perms.push(perm);
            if stop {
                levels.push(Lvl {
                    n,
                    na: nd,
                    ptr,
                    idx,
                    val,
                    astart,
                    bstart,
                    boff,
                    binv,
                    cstart: Vec::new(),
                    poff: Vec::new(),
                    phi: Vec::new(),
                    cperm: Vec::new(),
                    dense: None,
                });
                break;
            }
            let lower2 = galerkin(&view, &cstart, &poff, &phi);
            // S's window unknowns in the next matrix: their weights through this aggregate's vectors
            let (mut node2, mut foff2, mut fw2) = (vec![u32::MAX; nw], vec![0usize], Vec::new());
            for q in 0..nw {
                let a = fm.agg[q];
                if a != u32::MAX {
                    let a = a as usize;
                    let (ra, ma) = (
                        (astart[a + 1] - astart[a]) as usize,
                        (cstart[a + 1] - cstart[a]) as usize,
                    );
                    let w = &fm.w[fm.off[q]..fm.off[q + 1]];
                    if ma > 0 && !w.is_empty() {
                        node2[q] = a as u32;
                        for c in 0..ma {
                            let col = &phi[poff[a] + c * ra + fm.loc[q] as usize..][..w.len()];
                            fw2.push(dot(w, col));
                        }
                    }
                }
                foff2.push(fw2.len());
            }
            levels.push(Lvl {
                n,
                na: nd,
                ptr,
                idx,
                val,
                astart,
                bstart,
                boff,
                binv,
                cstart: cstart.clone(),
                poff,
                phi,
                cperm: Vec::new(),
                dense: None,
            });
            lower = lower2;
            node_start = cstart;
            node = node2;
            foff = foff2;
            fw = fw2;
        }
        let perm0 = perms.remove(0);
        for (lv, p) in levels.iter_mut().zip(perms) {
            lv.cperm = p;
        }
        println!(
            "HIERSUM {panel} matrices={} nnz_all_over_nnzS={:.3} inverse_values_over_nnzS={:.3}",
            levels.len(),
            tot_nnz as f64 / nnz_s as f64,
            tot_inv as f64 / nnz_s as f64
        );
        Hier { levels, perm0 }
    }

    /// x ≈ S_k⁺ r, one cycle from zero.
    fn solve(&self, k: usize, r: &[f64]) -> Vec<f64> {
        let lv = &self.levels[k];
        let n = lv.n;
        let mut x = vec![0.0; n];
        if let Some(d) = &lv.dense {
            sym_packed_mul(d, r, &mut x);
            return x;
        }
        let nb = lv.bstart.len() - 1;
        let (mut t, mut y): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        let bracket = |q: usize, x: &[f64]| {
            let (a, b) = (lv.ptr[q], lv.ptr[q + 1]);
            r[q] - lv.val[a..b]
                .iter()
                .zip(&lv.idx[a..b])
                .map(|(v, &j)| v * x[j as usize])
                .sum::<f64>()
        };
        for b in 0..nb {
            let (bs, be) = (lv.bstart[b] as usize, lv.bstart[b + 1] as usize);
            t.clear();
            t.extend((bs..be).map(|q| bracket(q, &x)));
            sym_packed_mul(&lv.binv[lv.boff[b]..lv.boff[b + 1]], &t, &mut x[bs..be]);
        }
        if !lv.cperm.is_empty() {
            let res: Vec<f64> = (0..n)
                .into_par_iter()
                .with_min_len(512)
                .map(|q| bracket(q, &x))
                .collect();
            let nagg = lv.astart.len() - 1;
            let cq0 = lv.cstart[nagg] as usize;
            let nq = n - lv.na;
            let mut rc = vec![0.0; cq0 + nq];
            for a in 0..nagg {
                let (ws, we) = (lv.astart[a] as usize, lv.astart[a + 1] as usize);
                for tt in 0..(lv.cstart[a + 1] - lv.cstart[a]) as usize {
                    let c = lv.cstart[a] as usize + tt;
                    let col = &lv.phi[lv.poff[a] + tt * (we - ws)..][..we - ws];
                    rc[lv.cperm[c] as usize] = dot(col, &res[ws..we]);
                }
            }
            for j in 0..nq {
                rc[lv.cperm[cq0 + j] as usize] = res[lv.na + j];
            }
            let xc = self.solve(k + 1, &rc);
            for a in 0..nagg {
                let (ws, we) = (lv.astart[a] as usize, lv.astart[a + 1] as usize);
                for tt in 0..(lv.cstart[a + 1] - lv.cstart[a]) as usize {
                    let u = xc[lv.cperm[lv.cstart[a] as usize + tt] as usize];
                    let col = &lv.phi[lv.poff[a] + tt * (we - ws)..][..we - ws];
                    x[ws..we].iter_mut().zip(col).for_each(|(x, c)| *x += u * c);
                }
            }
            for j in 0..nq {
                x[lv.na + j] += xc[lv.cperm[cq0 + j] as usize];
            }
        }
        for b in (0..nb).rev() {
            let (bs, be) = (lv.bstart[b] as usize, lv.bstart[b + 1] as usize);
            t.clear();
            t.extend((bs..be).map(|q| bracket(q, &x)));
            y.clear();
            y.resize(be - bs, 0.0);
            sym_packed_mul(&lv.binv[lv.boff[b]..lv.boff[b + 1]], &t, &mut y);
            x[bs..be].iter_mut().zip(&y).for_each(|(x, y)| *x += y);
        }
        x
    }
}

struct CoarseScratch {
    rp: Vec<f64>,
    x: Vec<f64>,
    r: Vec<f64>,
    y: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
}

/// The coarse correction C = P S₁⁺ Pᵀ on the sweep's layout. P is block diagonal over the windows
/// (window a's columns are `cstart[a]..cstart[a+1]`, its values `phi[poff[a]..]` column by column)
/// and the identity on the unknowns outside the windows (columns from `cq0`).
struct Coarse {
    nc: usize,
    cq0: usize,
    cstart: Vec<u32>,
    poff: Vec<usize>,
    phi: Vec<f64>,
    /// The exact solve of S₁, or (CDEG > 0) `cheb`: CDEG Chebyshev steps on S₁ scaled by its diagonal.
    factor: Option<Factor>,
    cheb: Option<Cheb>,
    /// CHIER=1: S₁⁺ replaced by one cycle through the matrices below it.
    hier: Option<Hier>,
    scratch: Mutex<CoarseScratch>,
}

/// S₁ in CSR, 1/√diag, and the interval [lo, hi] the Chebyshev steps target.
struct Cheb {
    ptr: Vec<usize>,
    idx: Vec<u32>,
    val: Vec<f64>,
    isd: Vec<f64>,
    deg: usize,
    lo: f64,
    hi: f64,
}
impl Cheb {
    /// out = D^-1/2 S₁ D^-1/2 x.
    fn mul(&self, x: &[f64], out: &mut [f64]) {
        out.par_iter_mut()
            .enumerate()
            .with_min_len(512)
            .for_each(|(i, o)| {
                let (a, b) = (self.ptr[i], self.ptr[i + 1]);
                *o = self.isd[i]
                    * self.val[a..b]
                        .iter()
                        .zip(&self.idx[a..b])
                        .map(|(v, &j)| v * self.isd[j as usize] * x[j as usize])
                        .sum::<f64>();
            });
    }
    /// v ← q(S₁) v, q the Chebyshev polynomial of `deg` steps from zero: symmetric, positive on
    /// [0, hi], and λ q(λ) ≤ 1 + its ripple.
    fn solve(&self, v: &mut [f64]) {
        let n = v.len();
        let (theta, delta) = (0.5 * (self.hi + self.lo), 0.5 * (self.hi - self.lo));
        let sigma = theta / delta;
        let mut rho = 1.0 / sigma;
        let mut r: Vec<f64> = v.iter().zip(&self.isd).map(|(a, s)| a * s).collect();
        let mut d: Vec<f64> = r.iter().map(|x| x / theta).collect();
        let (mut x, mut ad) = (vec![0.0; n], vec![0.0; n]);
        for step in 0..self.deg {
            x.iter_mut().zip(&d).for_each(|(x, d)| *x += d);
            if step + 1 == self.deg {
                break;
            }
            self.mul(&d, &mut ad);
            r.iter_mut().zip(&ad).for_each(|(r, a)| *r -= a);
            let rho1 = 1.0 / (2.0 * sigma - rho);
            let (c1, c2) = (rho1 * rho, 2.0 * rho1 / delta);
            d.iter_mut()
                .zip(&r)
                .for_each(|(d, r)| *d = c1 * *d + c2 * r);
            rho = rho1;
        }
        v.iter_mut()
            .zip(&x)
            .zip(&self.isd)
            .for_each(|((v, x), s)| *v = x * s);
    }
}

/// The given vectors in the sweep's layout, scaled by √diag S, with orthonormal columns.
fn slow_basis(vs: &[Vec<f64>], sw: &Sweep, sd: &[f64]) -> Mat<f64> {
    let (p, k0) = (sw.p, vs.len());
    let y0 = Mat::from_fn(p, k0, |q, c| vs[c][sw.orig[q] as usize] * sd[q]);
    let (gl, gz) = eigh(&(y0.transpose() * &y0));
    let gmax = gl.iter().cloned().fold(0.0, f64::max);
    let keep: Vec<usize> = (0..k0)
        .filter(|&e| gl[e] > env_f("AGRAM", 1e-6) * gmax)
        .collect();
    let t = Mat::from_fn(k0, keep.len(), |i, j| gz[(i, keep[j])] / gl[keep[j]].sqrt());
    &y0 * &t
}

/// APAIR τ: per pair of windows (a, b) that S couples, the eigenvectors of
/// S_UU v = λ (S_aa ⊕ S_bb) v, U = a ∪ b, with λ < τ: what a sweep over the two windows alone
/// would leave slow (λ_min = 1 − γ, γ the pair's CBS constant). Each vector's
/// two pieces go to their windows; per window the pieces are compressed to an orthonormal set
/// (in the √diag S scaling), at most `mcap`, largest singular value first.
fn pair_vectors(
    s: &Sys,
    sw: &Sweep,
    tau: f64,
    mcap: usize,
    wcut: f64,
    slow: Option<&[Vec<f64>]>,
    panel: &str,
) -> Vec<AggOut> {
    let t0 = Instant::now();
    let nw = sw.nw;
    let nwin = sw.wstart.len() - 1;
    let sd: Vec<f64> = sw
        .orig
        .iter()
        .map(|&d| s.d[d as usize].max(0.0).sqrt())
        .collect();
    let mut agg = vec![0u32; nw];
    for a in 0..nwin {
        for q in sw.wstart[a]..sw.wstart[a + 1] {
            agg[q as usize] = a as u32;
        }
    }
    // The modes of one pair: dense eigenproblem on the union of the two windows.
    let modes = |a: usize, b: usize| -> Vec<(u32, Vec<f64>)> {
        let (sa, ea) = (sw.wstart[a] as usize, sw.wstart[a + 1] as usize);
        let (sb, eb) = (sw.wstart[b] as usize, sw.wstart[b + 1] as usize);
        let (ma, mb) = (ea - sa, eb - sb);
        let m = ma + mb;
        let loc = |j: usize| -> Option<usize> {
            if j >= sa && j < ea {
                Some(j - sa)
            } else if j >= sb && j < eb {
                Some(ma + j - sb)
            } else {
                None
            }
        };
        let mut su = Mat::<f64>::zeros(m, m);
        for q in (sa..ea).chain(sb..eb) {
            let i = loc(q).unwrap();
            for o in sw.ptr[q]..sw.ptr[q + 1] {
                if let Some(j) = loc(sw.idx[o] as usize) {
                    su[(i, j)] = sw.val[o];
                }
            }
        }
        // T: the range of S_aa ⊕ S_bb, scaled to make it the identity
        let mut tcols: Vec<Vec<f64>> = Vec::new();
        for (off, mm) in [(0usize, ma), (ma, mb)] {
            let blk = Mat::from_fn(mm, mm, |i, j| su[(off + i, off + j)]);
            let (lam, u) = eigh(&blk);
            let lmax = lam.iter().cloned().fold(0.0, f64::max).max(1e-300);
            for e in 0..mm {
                if lam[e] > wcut * lmax {
                    let mut c = vec![0.0; m];
                    for i in 0..mm {
                        c[off + i] = u[(i, e)] / lam[e].sqrt();
                    }
                    tcols.push(c);
                }
            }
        }
        let r = tcols.len();
        if r == 0 {
            return Vec::new();
        }
        let tm = Mat::from_fn(m, r, |i, j| tcols[j][i]);
        let c = tm.transpose() * &(&su * &tm);
        let (lam, z) = eigh(&c);
        let mut out = Vec::new();
        for e in 0..r {
            if lam[e] < tau {
                let v: Vec<f64> = (0..m)
                    .map(|i| (0..r).map(|k| tm[(i, k)] * z[(k, e)]).sum())
                    .collect();
                out.push((a as u32, v[..ma].to_vec()));
                out.push((b as u32, v[ma..].to_vec()));
            }
        }
        out
    };
    // Screen, from the sweep's window inverses alone. E = S_ab lives on the rows I of a and the
    // columns J of b that the coupling touches; the pair's eigenvalues are 1 ± σ_i with
    // Σ σ_i² = tr(S_aa⁺[I,I] · E · S_bb⁺[J,J] · Eᵀ). A pair with Σ σ_i² < (1 − τ)² has no
    // eigenvalue below τ, so it needs no eigenproblem. APSCREEN=0 turns the screen off.
    let pk = |w: usize, i: usize, j: usize| -> f64 {
        let (hi, lo) = if i >= j { (i, j) } else { (j, i) };
        sw.binv[sw.boff[w] + hi * (hi + 1) / 2 + lo]
    };
    let screen = env_u("APSCREEN", 1) != 0;
    let thr = (1.0 - tau) * (1.0 - tau) * (1.0 - 1e-9);
    let eig_ns = AtomicUsize::new(0);
    let per_win: Vec<(usize, usize, Vec<Vec<(u32, Vec<f64>)>>)> = (0..nwin)
        .into_par_iter()
        .with_min_len(16)
        .map(|a| {
            let (ws, we) = (sw.wstart[a] as usize, sw.wstart[a + 1] as usize);
            // couplings to later windows: (window, row in a, column in b, value)
            let mut ent: Vec<(u32, u32, u32, f64)> = Vec::new();
            for q in ws..we {
                for o in sw.ptr[q] + sw.lend[q] as usize..sw.ptr[q] + sw.pend[q] as usize {
                    let j = sw.idx[o] as usize;
                    if j >= we && sw.val[o] != 0.0 {
                        let b = agg[j];
                        ent.push((
                            b,
                            (q - ws) as u32,
                            j as u32 - sw.wstart[b as usize],
                            sw.val[o],
                        ));
                    }
                }
            }
            ent.sort_unstable_by_key(|e| e.0);
            let (mut npairs, mut npass, mut out) = (0usize, 0usize, Vec::new());
            let (mut is, mut js): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
            let (mut e, mut x, mut c): (Vec<f64>, Vec<f64>, Vec<f64>) =
                (Vec::new(), Vec::new(), Vec::new());
            let mut lo = 0;
            while lo < ent.len() {
                let b = ent[lo].0 as usize;
                let mut hi = lo;
                while hi < ent.len() && ent[hi].0 as usize == b {
                    hi += 1;
                }
                let g = &ent[lo..hi];
                lo = hi;
                npairs += 1;
                let mut pass = !screen;
                if screen {
                    is.clear();
                    js.clear();
                    is.extend(g.iter().map(|t| t.1));
                    js.extend(g.iter().map(|t| t.2));
                    is.sort_unstable();
                    is.dedup();
                    js.sort_unstable();
                    js.dedup();
                    let (ni, nj) = (is.len(), js.len());
                    e.clear();
                    e.resize(ni * nj, 0.0);
                    for t in g {
                        let (i, j) = (
                            is.binary_search(&t.1).unwrap(),
                            js.binary_search(&t.2).unwrap(),
                        );
                        e[i * nj + j] += t.3;
                    }
                    // X = E · S_bb⁺[J,J]
                    x.clear();
                    x.resize(ni * nj, 0.0);
                    for i in 0..ni {
                        for j in 0..nj {
                            let v = e[i * nj + j];
                            if v != 0.0 {
                                for k in 0..nj {
                                    x[i * nj + k] += v * pk(b, js[j] as usize, js[k] as usize);
                                }
                            }
                        }
                    }
                    // C = X · Eᵀ, then tr(S_aa⁺[I,I] · C)
                    c.clear();
                    c.resize(ni * ni, 0.0);
                    for i in 0..ni {
                        for k in 0..ni {
                            c[i * ni + k] = (0..nj).map(|j| x[i * nj + j] * e[k * nj + j]).sum();
                        }
                    }
                    let mut tr = 0.0;
                    for i in 0..ni {
                        for k in 0..ni {
                            tr += pk(a, is[i] as usize, is[k] as usize) * c[k * ni + i];
                        }
                    }
                    pass = tr >= thr;
                }
                if pass {
                    npass += 1;
                    let t1 = Instant::now();
                    let f = modes(a, b);
                    eig_ns.fetch_add(t1.elapsed().as_nanos() as usize, Relaxed);
                    if !f.is_empty() {
                        out.push(f);
                    }
                }
            }
            (npairs, npass, out)
        })
        .collect();
    let npairs: usize = per_win.iter().map(|w| w.0).sum();
    let npass: usize = per_win.iter().map(|w| w.1).sum();
    let found: Vec<Vec<(u32, Vec<f64>)>> = per_win.into_iter().flat_map(|w| w.2).collect();
    let t_pairs = t0.elapsed().as_secs_f64();
    let pairs_hit = found.iter().filter(|f| !f.is_empty()).count();
    let mut per: Vec<Vec<Vec<f64>>> = vec![Vec::new(); nwin];
    let mut nmodes = 0usize;
    for f in found {
        nmodes += f.len() / 2;
        for (a, v) in f {
            per[a as usize].push(v);
        }
    }
    let y = slow.map(|vs| slow_basis(vs, sw, &sd));
    let (mut cap_mass, mut tot_mass) = (0.0, 0.0);
    let relcut = env_f("APSV", 1e-8);
    let mut outs = Vec::with_capacity(nwin);
    let (mut cols, mut wins) = (0usize, 0usize);
    for a in 0..nwin {
        let (ws, we) = (sw.wstart[a] as usize, sw.wstart[a + 1] as usize);
        let msz = we - ws;
        let mut phi = Vec::new();
        let mut nsel = 0usize;
        let mut usel: Vec<Vec<f64>> = Vec::new();
        if !per[a].is_empty() {
            // pieces in the √diag S scaling, each of unit length
            let pcs: Vec<Vec<f64>> = per[a]
                .iter()
                .filter_map(|v| {
                    let w: Vec<f64> = (0..msz).map(|i| v[i] * sd[ws + i]).collect();
                    let nn = norm(&w);
                    (nn > 0.0).then(|| w.iter().map(|x| x / nn).collect())
                })
                .collect();
            let g = Mat::from_fn(msz, msz, |i, j| {
                pcs.iter().map(|c| c[i] * c[j]).sum::<f64>()
            });
            let (sg, u) = eigh(&g);
            let smax = sg.iter().cloned().fold(0.0, f64::max);
            let mut ord: Vec<usize> = (0..msz)
                .filter(|&e| sg[e] > relcut * smax && sg[e] > 0.0)
                .collect();
            ord.sort_by(|&x, &y| sg[y].partial_cmp(&sg[x]).unwrap());
            ord.truncate(mcap);
            nsel = ord.len();
            for &e in &ord {
                for i in 0..msz {
                    phi.push(if sd[ws + i] > 0.0 {
                        u[(i, e)] / sd[ws + i]
                    } else {
                        0.0
                    });
                }
                usel.push((0..msz).map(|i| u[(i, e)]).collect());
            }
        }
        if let Some(y) = &y {
            for c in 0..y.ncols() {
                tot_mass += (0..msz)
                    .map(|i| y[(ws + i, c)] * y[(ws + i, c)])
                    .sum::<f64>();
                for uv in &usel {
                    let d: f64 = (0..msz).map(|i| uv[i] * y[(ws + i, c)]).sum();
                    cap_mass += d * d;
                }
            }
        }
        cols += nsel;
        wins += (nsel > 0) as usize;
        outs.push(AggOut {
            phi,
            mu: vec![0.0; nsel],
            rank: msz,
            diag: (msz, 0, 0, 0.0, 0.0, 0.0),
        });
    }
    println!(
        "APAIR {panel} tau={tau} windows={nwin} pairs={npairs} eigenproblems={npass} pairs_with_modes={pairs_hit} modes={nmodes} window_columns={cols} windows_with_columns={wins} slow_mass_captured={} pairs_s={t_pairs:.3} eig_cpu_s={:.3} secs={:.3}",
        if y.is_some() { format!("{:.4}", cap_mass / tot_mass.max(1e-300)) } else { "-".into() },
        eig_ns.load(Relaxed) as f64 * 1e-9,
        t0.elapsed().as_secs_f64()
    );
    outs
}

/// CHANSPLIT=1 (dense, small panels): how well S is matched by its channel blocks alone.
/// P = the diagonal blocks of S by channel (each kept term's intercepts, its slopes, …), in four
/// per-level bases of a two-channel term: as given; slope made S-orthogonal to the intercept;
/// intercept made S-orthogonal to the slope; the eigenvectors of the level's scaled 2×2 block.
/// Prints the spectrum of P⁺S on the range (λ in (0, #channels]), and for every channel block
/// the lowest eigenvalue of its comparison matrix (unit diagonal): ≥ 0 iff factor width ≤ 2.
fn chan_split(s: &Sys, panel: &str) {
    let n = s.n;
    let live: Vec<usize> = (0..n).filter(|&j| s.live[j]).collect();
    let nl = live.len();
    assert!(nl <= 8000, "CHANSPLIT is dense");
    let mut at = vec![usize::MAX; n];
    for (r, &j) in live.iter().enumerate() {
        at[j] = r;
    }
    let mut sm = Mat::<f64>::zeros(nl, nl);
    let (mut e, mut y) = (vec![0.0; n], vec![0.0; n]);
    for (c, &j) in live.iter().enumerate() {
        e[j] = 1.0;
        s.s_mul(&e, &mut y);
        for (r, &i) in live.iter().enumerate() {
            sm[(r, c)] = y[i];
        }
        e[j] = 0.0;
    }
    // channel label per live unknown, and the level pairs of two-channel terms
    let mut label = vec![0usize; nl];
    let mut nlab = 0;
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for k in &s.kept {
        for c in 0..k.width {
            for l in 0..k.nl {
                let r = at[k.dof(c, l)];
                if r != usize::MAX {
                    label[r] = nlab + c;
                }
            }
        }
        if k.width == 2 {
            for l in 0..k.nl {
                let (a, b) = (at[k.dof(0, l)], at[k.dof(1, l)]);
                if a != usize::MAX && b != usize::MAX {
                    pairs.push((a, b));
                }
            }
        }
        nlab += k.width;
    }
    for (name, var) in [
        ("as_given", 0),
        ("slope_orth_to_intercept", 1),
        ("intercept_orth_to_slope", 2),
        ("level_eigenvectors", 3),
    ] {
        // Q: the per-level change of basis, columns the new unknowns
        let mut q = Mat::<f64>::identity(nl, nl);
        for &(a, b) in &pairs {
            let (saa, sab, sbb) = (sm[(a, a)], sm[(a, b)], sm[(b, b)]);
            match var {
                1 => q[(a, b)] = -sab / saa,
                2 => q[(b, a)] = -sab / sbb,
                3 => {
                    let blk = Mat::from_fn(2, 2, |i, j| {
                        let v = [[saa, sab], [sab, sbb]][i][j];
                        v / ([saa, sbb][i] * [saa, sbb][j]).sqrt()
                    });
                    let (_, u) = eigh(&blk);
                    for (col, dst) in [(0usize, a), (1usize, b)] {
                        q[(a, dst)] = u[(0, col)] / saa.sqrt();
                        q[(b, dst)] = u[(1, col)] / sbb.sqrt();
                    }
                }
                _ => {}
            }
        }
        let sq = q.transpose() * &(&sm * &q);
        let dmax = (0..nl).map(|r| sq[(r, r)]).fold(0.0, f64::max);
        let mut tcols: Vec<(usize, Vec<f64>)> = Vec::new();
        let mut fw = Vec::new();
        for lab in 0..nlab {
            // unknowns whose diagonal vanished in the new basis (a singular level block) drop out
            let idx: Vec<usize> = (0..nl)
                .filter(|&r| label[r] == lab && sq[(r, r)] > 1e-10 * dmax)
                .collect();
            let m = idx.len();
            if m == 0 {
                continue;
            }
            let blk = Mat::from_fn(m, m, |i, j| sq[(idx[i], idx[j])]);
            let cmp = Mat::from_fn(m, m, |i, j| {
                let v = blk[(i, j)].abs() / (blk[(i, i)] * blk[(j, j)]).sqrt();
                if i == j {
                    1.0
                } else {
                    -v
                }
            });
            let (cl, _) = eigh(&cmp);
            fw.push(format!(
                "{:.2e}",
                cl.iter().cloned().fold(f64::INFINITY, f64::min)
            ));
            let (lam, u) = eigh(&blk);
            let lmax = lam.iter().cloned().fold(0.0, f64::max);
            for ev in 0..m {
                if lam[ev] > 1e-10 * lmax {
                    tcols.push((lab, (0..m).map(|i| u[(i, ev)] / lam[ev].sqrt()).collect()));
                }
            }
            let _ = idx;
        }
        let r = tcols.len();
        let mut tm = Mat::<f64>::zeros(nl, r);
        let mut cnt = vec![0usize; nlab];
        let idxs: Vec<Vec<usize>> = (0..nlab)
            .map(|lab| {
                (0..nl)
                    .filter(|&x| label[x] == lab && sq[(x, x)] > 1e-10 * dmax)
                    .collect()
            })
            .collect();
        for (c, (lab, v)) in tcols.iter().enumerate() {
            for (i, &x) in v.iter().enumerate() {
                tm[(idxs[*lab][i], c)] = x;
            }
            cnt[*lab] += 1;
        }
        let c = tm.transpose() * &(&sq * &tm);
        let (mut lam, _) = eigh(&c);
        lam.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pos: Vec<f64> = lam.iter().cloned().filter(|&x| x > 1e-9).collect();
        println!(
            "CHANSPLIT {panel} basis={name} live={nl} channels={nlab} rank={r} zero={} lam_min={:.3e} lam_max={:.3} kappa={:.1} below_1e-2={} below_1e-1={} lowest {} comparison_min {}",
            lam.len() - pos.len(),
            pos[0],
            pos[pos.len() - 1],
            pos[pos.len() - 1] / pos[0],
            pos.iter().filter(|&&x| x < 1e-2).count(),
            pos.iter().filter(|&&x| x < 1e-1).count(),
            pos.iter().take(6).map(|x| format!("{x:.1e}")).collect::<Vec<_>>().join(" "),
            fw.join(" ")
        );
    }
}

/// #668 ceiling check, dense (small panels): the preconditioner `Q · blockdiag(QᵀSQ)⁺ · Qᵀ` on
/// the live unknowns. Blocks: one per channel (`by_term` false) or one per kept term (true).
/// `centred`: per level of a two-channel term the slope unknown is sheared by `−S_is/S_ii`
/// (level blocks singular to 1e-6 keep their basis). Also prints how many eliminated levels
/// (workers) touch 1, 2, ≥3 levels of each kept term.
fn chan_blocks(
    s: &Sys,
    panel: &str,
    centred: bool,
    by_term: bool,
    raw: Option<&[f64]>,
) -> (Vec<usize>, Mat<f64>) {
    let n = s.n;
    let live: Vec<usize> = (0..n).filter(|&j| s.live[j]).collect();
    let nl = live.len();
    assert!(nl <= 8000, "chan arms are dense");
    let mut at = vec![usize::MAX; n];
    for (r, &j) in live.iter().enumerate() {
        at[j] = r;
    }
    let mut sm = Mat::<f64>::zeros(nl, nl);
    let (mut e, mut y) = (vec![0.0; n], vec![0.0; n]);
    for (c, &j) in live.iter().enumerate() {
        e[j] = 1.0;
        s.s_mul(&e, &mut y);
        for (r, &i) in live.iter().enumerate() {
            sm[(r, c)] = y[i];
        }
        e[j] = 0.0;
    }
    let mut label = vec![0usize; nl];
    let mut nlab = 0;
    let mut q = Mat::<f64>::identity(nl, nl);
    let mut sheared = 0;
    for (t, k) in s.kept.iter().enumerate() {
        for c in 0..k.width {
            for l in 0..k.nl {
                let r = at[k.dof(c, l)];
                if r != usize::MAX {
                    label[r] = if by_term { t } else { nlab + c };
                }
            }
        }
        if k.width == 2 && centred {
            for l in 0..k.nl {
                let (a, b) = (at[k.dof(0, l)], at[k.dof(1, l)]);
                if a != usize::MAX && b != usize::MAX {
                    let (saa, sab, sbb) = (sm[(a, a)], sm[(a, b)], sm[(b, b)]);
                    if 1.0 - sab * sab / (saa * sbb) > 1e-6 {
                        q[(a, b)] = -sab / saa;
                        sheared += 1;
                    }
                }
            }
        }
        nlab += if by_term { 1 } else { k.width };
    }
    // The potential gauge: t the common raw slope (in this basis the levels' slope norms), the
    // intercepts that go with it psi = -S_ii^+ S_is t, and per level the shear psi_l / t_l.
    if let Some(raw) = raw {
        for k in s.kept.iter().filter(|k| k.width == 2) {
            let ia: Vec<usize> = (0..k.nl)
                .map(|l| at[k.dof(0, l)])
                .filter(|&r| r != usize::MAX)
                .collect();
            let ib: Vec<usize> = (0..k.nl)
                .map(|l| at[k.dof(1, l)])
                .filter(|&r| r != usize::MAX)
                .collect();
            let a = Mat::from_fn(ia.len(), ia.len(), |i, j| sm[(ia[i], ia[j])]);
            let (lam, u) = eigh(&a);
            let lmax = lam.iter().cloned().fold(0.0, f64::max);
            let rhs: Vec<f64> = ia
                .iter()
                .map(|&r| -ib.iter().map(|&c| sm[(r, c)] * raw[live[c]]).sum::<f64>())
                .collect();
            let mut psi = vec![0.0; ia.len()];
            for ev in (0..ia.len()).filter(|&ev| lam[ev] > 1e-10 * lmax) {
                let c = (0..ia.len()).map(|i| u[(i, ev)] * rhs[i]).sum::<f64>() / lam[ev];
                (0..ia.len()).for_each(|i| psi[i] += c * u[(i, ev)]);
            }
            let mut pos = vec![usize::MAX; nl];
            ia.iter().enumerate().for_each(|(i, &r)| pos[r] = i);
            // energies of the common slope: alone, with the level-wise raw means, with psi
            let en = |with: &dyn Fn(usize) -> f64| {
                let v: Vec<f64> = (0..nl)
                    .map(|r| {
                        if pos[r] != usize::MAX {
                            with(r)
                        } else if ib.contains(&r) {
                            raw[live[r]]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                (0..nl)
                    .map(|r| v[r] * (0..nl).map(|c| sm[(r, c)] * v[c]).sum::<f64>())
                    .sum::<f64>()
            };
            let (e0, e1, e2) = (en(&|_| 0.0), en(&|r| raw[live[r]]), en(&|r| psi[pos[r]]));
            for l in 0..k.nl {
                let (a, b) = (at[k.dof(0, l)], at[k.dof(1, l)]);
                if a != usize::MAX && b != usize::MAX && raw[live[b]] > 0.0 {
                    q[(a, b)] = psi[pos[a]] / raw[live[b]];
                    sheared += 1;
                }
            }
            println!("POTENTIAL {panel} common_slope_energy: slope_only={e0:.4e} with_raw_means={e1:.4e} with_potential={e2:.4e}");
        }
    }
    let sq = q.transpose() * &(&sm * &q);
    let mut mi = Mat::<f64>::zeros(nl, nl);
    let mut sizes = Vec::new();
    for lab in 0..nlab {
        let idx: Vec<usize> = (0..nl).filter(|&r| label[r] == lab).collect();
        let m = idx.len();
        if m == 0 {
            continue;
        }
        let blk = Mat::from_fn(m, m, |i, j| sq[(idx[i], idx[j])]);
        let (lam, u) = eigh(&blk);
        let lmax = lam.iter().cloned().fold(0.0, f64::max);
        let keep: Vec<usize> = (0..m).filter(|&ev| lam[ev] > 1e-10 * lmax).collect();
        let us = Mat::from_fn(m, keep.len(), |i, c| u[(i, keep[c])] / lam[keep[c]].sqrt());
        let inv = &us * us.transpose();
        for i in 0..m {
            for j in 0..m {
                mi[(idx[i], idx[j])] = inv[(i, j)];
            }
        }
        sizes.push(format!("{m}/{}", keep.len()));
    }
    let m = &q * &(&mi * q.transpose());
    // how many levels of each kept term an eliminated level touches
    let mut touch = Vec::new();
    for k in &s.kept {
        let mut cnt = [0usize; 4];
        let mut seen: Vec<u32> = Vec::new();
        for w in 0..s.wptr.len() - 1 {
            seen.clear();
            for i in s.wptr[w]..s.wptr[w + 1] {
                let l = k.lev[i];
                if !seen.contains(&l) {
                    seen.push(l);
                }
            }
            cnt[seen.len().min(3)] += 1;
        }
        touch.push(format!("{}:{}:{}", cnt[1], cnt[2], cnt[3]));
    }
    println!(
        "CHANBLOCKS {panel} centred={centred} potential={} by_term={by_term} live={nl} blocks(size/rank)={} levels_sheared={sheared} eliminated_levels_touching_1:2:>=3_levels_per_term={}",
        raw.is_some(),
        sizes.join(","),
        touch.join(" ")
    );
    (live, m)
}

/// Dense pseudo-inverse, eigenvalues ≤ rel·λmax dropped; also the rank.
fn pinv_dense(a: &Mat<f64>, rel: f64) -> (Mat<f64>, usize) {
    let m = a.nrows();
    let (lam, u) = eigh(a);
    let lmax = lam.iter().cloned().fold(0.0, f64::max);
    let keep: Vec<usize> = (0..m).filter(|&ev| lam[ev] > rel * lmax).collect();
    let us = Mat::from_fn(m, keep.len(), |i, c| u[(i, keep[c])] / lam[keep[c]].sqrt());
    (&us * us.transpose(), keep.len())
}

/// The eigenvalues of `x⁺ᐟ² t x⁺ᐟ²` on range(x): how `x` does as a stand-in for `t`.
fn gen_spec(t: &Mat<f64>, x: &Mat<f64>) -> String {
    let m = x.nrows();
    let (lam, u) = eigh(x);
    let lmax = lam.iter().cloned().fold(0.0, f64::max);
    let keep: Vec<usize> = (0..m).filter(|&ev| lam[ev] > 1e-10 * lmax).collect();
    let us = Mat::from_fn(m, keep.len(), |i, c| u[(i, keep[c])] / lam[keep[c]].sqrt());
    let c = us.transpose() * &(t * &us);
    let (mut g, _) = eigh(&c);
    g.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let gmax = g[g.len() - 1];
    let pos: Vec<f64> = g.iter().cloned().filter(|&v| v > 1e-9 * gmax).collect();
    format!(
        "rank={} lam_min={:.2e} lam_max={:.2e} kappa={:.1e} below_1e-2_of_max={} below_1e-1_of_max={}",
        keep.len(),
        pos[0],
        gmax,
        gmax / pos[0],
        pos.iter().filter(|&&v| v < 1e-2 * gmax).count(),
        pos.iter().filter(|&&v| v < 1e-1 * gmax).count()
    )
}

/// A factor-width-2 matrix ≥ `t` (PSD): `t`'s off-diagonal entries on `keep` (all when None),
/// the others dropped, and the diagonal raised row by row just enough for the result to be
/// diagonally dominant after a scaling `d`; `d` is chosen to make the summed raise small
/// (Perron start, then descent). Returns the matrix and the mean / max relative raise.
fn width2(t: &Mat<f64>, keep: Option<&Mat<f64>>) -> (Mat<f64>, f64, f64, f64) {
    let m = t.nrows();
    let dmax = (0..m).map(|i| t[(i, i)]).fold(0.0, f64::max);
    let act: Vec<usize> = (0..m).filter(|&i| t[(i, i)] > 1e-10 * dmax).collect();
    let na = act.len();
    let kept = |i: usize, j: usize| keep.is_none_or(|k| k[(act[i], act[j])].abs() > 1e-14 * dmax);
    // pk: |scaled| kept off-diagonal, pd: dropped
    let mut pk = Mat::<f64>::zeros(na, na);
    let mut pd = Mat::<f64>::zeros(na, na);
    for i in 0..na {
        for j in 0..na {
            if i != j {
                let v =
                    t[(act[i], act[j])].abs() / (t[(act[i], act[i])] * t[(act[j], act[j])]).sqrt();
                if kept(i, j) {
                    pk[(i, j)] = v
                } else {
                    pd[(i, j)] = v
                }
            }
        }
    }
    let eval = |x: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let ex = Mat::from_fn(na, 1, |i, _| x[i].exp());
        let (rk, rd) = (&pk * &ex, &pd * &ex);
        let rk: Vec<f64> = (0..na).map(|i| rk[(i, 0)] / ex[(i, 0)]).collect();
        let rd: Vec<f64> = (0..na).map(|i| rd[(i, 0)] / ex[(i, 0)]).collect();
        let f = (0..na).map(|i| (rk[i] - 1.0).max(0.0) + rd[i]).sum::<f64>();
        (f, rk, rd)
    };
    // Perron start on the kept part
    let mut d = vec![1.0; na];
    for _ in 0..60 {
        let dv = Mat::from_fn(na, 1, |i, _| d[i]);
        let y = &pk * &dv;
        let nn = (0..na).map(|i| y[(i, 0)] * y[(i, 0)]).sum::<f64>().sqrt();
        if nn == 0.0 {
            break;
        }
        for i in 0..na {
            d[i] = (y[(i, 0)] / nn).max(1e-12);
        }
    }
    let mut x: Vec<f64> = d.iter().map(|v| v.ln()).collect();
    let (f0p, _, _) = eval(&x);
    let (f0z, _, _) = eval(&vec![0.0; na]);
    if f0z < f0p {
        x = vec![0.0; na];
    }
    let (mut f, mut rk, mut rd) = eval(&x);
    let mut eta = 0.5;
    for _ in 0..400 {
        let ex: Vec<f64> = x.iter().map(|v| v.exp()).collect();
        // grad_k = -(a_k rk_k + rd_k) + e^{x_k} Σ_i e^{-x_i} (a_i pk_ik + pd_ik)
        let wk = Mat::from_fn(na, 1, |i, _| if rk[i] > 1.0 { 1.0 / ex[i] } else { 0.0 });
        let wd = Mat::from_fn(na, 1, |i, _| 1.0 / ex[i]);
        let (ck, cd) = (pk.transpose() * &wk, pd.transpose() * &wd);
        let g: Vec<f64> = (0..na)
            .map(|k| {
                -(if rk[k] > 1.0 { rk[k] } else { 0.0 }) - rd[k] + ex[k] * (ck[(k, 0)] + cd[(k, 0)])
            })
            .collect();
        let gn = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        if gn < 1e-12 {
            break;
        }
        let mut moved = false;
        for _ in 0..20 {
            let xn: Vec<f64> = (0..na)
                .map(|i| x[i] - eta * g[i] / gn * (na as f64).sqrt() * 0.05)
                .collect();
            let (fnew, a, b) = eval(&xn);
            if fnew < f {
                (x, f, rk, rd) = (xn, fnew, a, b);
                eta *= 1.3;
                moved = true;
                break;
            }
            eta *= 0.5;
        }
        if !moved {
            break;
        }
    }
    let mut out = Mat::<f64>::zeros(m, m);
    let (mut sum, mut mx, mut nz) = (0.0, 0.0f64, 0usize);
    for i in 0..na {
        let raise = (rk[i] - 1.0).max(0.0) + rd[i];
        sum += raise;
        mx = mx.max(raise);
        nz += (raise > 1e-12) as usize;
        for j in 0..na {
            if i == j {
                out[(act[i], act[i])] = t[(act[i], act[i])] * (1.0 + raise);
            } else if kept(i, j) {
                out[(act[i], act[j])] = t[(act[i], act[j])];
            }
        }
    }
    (out, sum / na as f64, mx, nz as f64 / na as f64)
}

/// #668 check, dense (small panels): the two-channel kept term solved jointly by block
/// elimination, `first` channel block `a`, then the remaining block `t = c − bᵀa⁺b` of the other
/// channel, with stand-ins for `t` (and `a`). Returns the live unknowns and, per variant, the
/// dense preconditioner (other kept terms: their own block, exact).
fn ldl_variants(s: &Sys, panel: &str) -> (Vec<usize>, Vec<(String, Mat<f64>)>) {
    let n = s.n;
    let live: Vec<usize> = (0..n).filter(|&j| s.live[j]).collect();
    let nl = live.len();
    assert!(nl <= 8000, "ldl arms are dense");
    let mut at = vec![usize::MAX; n];
    for (r, &j) in live.iter().enumerate() {
        at[j] = r;
    }
    let mut sm = Mat::<f64>::zeros(nl, nl);
    let (mut e, mut y) = (vec![0.0; n], vec![0.0; n]);
    for (c, &j) in live.iter().enumerate() {
        e[j] = 1.0;
        s.s_mul(&e, &mut y);
        for (r, &i) in live.iter().enumerate() {
            sm[(r, c)] = y[i];
        }
        e[j] = 0.0;
    }
    let kf = s
        .kept
        .iter()
        .position(|k| k.width == 2)
        .expect("a two-channel kept term");
    let k = &s.kept[kf];
    let chan: [Vec<usize>; 2] = [0, 1].map(|c| {
        (0..k.nl)
            .map(|l| at[k.dof(c, l)])
            .filter(|&r| r != usize::MAX)
            .collect()
    });
    let mut other = Mat::<f64>::zeros(nl, nl);
    for (t2, k2) in s.kept.iter().enumerate() {
        if t2 == kf {
            continue;
        }
        let idx: Vec<usize> = (0..k2.nl * k2.width)
            .map(|q| at[k2.start + q])
            .filter(|&r| r != usize::MAX)
            .collect();
        let blk = Mat::from_fn(idx.len(), idx.len(), |i, j| sm[(idx[i], idx[j])]);
        let (inv, _) = pinv_dense(&blk, 1e-10);
        for i in 0..idx.len() {
            for j in 0..idx.len() {
                other[(idx[i], idx[j])] = inv[(i, j)];
            }
        }
    }
    // The per-worker sum: each eliminated level's term on the two-channel term's unknowns, and
    // its own complement onto each channel (the other channel eliminated inside the worker).
    let mut esum = Mat::<f64>::zeros(nl, nl);
    let mut low: [Mat<f64>; 2] = [Mat::zeros(nl, nl), Mat::zeros(nl, nl)];
    for w in 0..s.wptr.len() - 1 {
        let (lo, hi) = (s.wptr[w], s.wptr[w + 1]);
        let mut levs: Vec<u32> = Vec::new();
        for i in lo..hi {
            if !levs.contains(&k.lev[i]) {
                levs.push(k.lev[i]);
            }
        }
        let nf = levs.len();
        // residual columns, order: channel 0 of each level, then channel 1
        let mut cols: Vec<Vec<f64>> = Vec::with_capacity(2 * nf);
        let mut gid: Vec<usize> = Vec::with_capacity(2 * nf);
        for c in 0..2 {
            for &l in &levs {
                let mut v: Vec<f64> = (lo..hi)
                    .map(|i| if k.lev[i] == l { k.r(c, i) } else { 0.0 })
                    .collect();
                for ce in 0..s.ne {
                    let p = (lo..hi).map(|i| s.de(ce, i) * v[i - lo]).sum::<f64>() * s.dinv[w][ce];
                    for i in lo..hi {
                        v[i - lo] -= p * s.de(ce, i);
                    }
                }
                cols.push(v);
                gid.push(at[k.dof(c, l as usize)]);
            }
        }
        let el = Mat::from_fn(2 * nf, 2 * nf, |i, j| {
            if gid[i] == usize::MAX || gid[j] == usize::MAX {
                0.0
            } else {
                dot(&cols[i], &cols[j])
            }
        });
        for i in 0..2 * nf {
            for j in 0..2 * nf {
                if gid[i] != usize::MAX && gid[j] != usize::MAX {
                    esum[(gid[i], gid[j])] += el[(i, j)];
                }
            }
        }
        for first in 0..2 {
            let (fi, se): (Vec<usize>, Vec<usize>) = if first == 0 {
                ((0..nf).collect(), (nf..2 * nf).collect())
            } else {
                ((nf..2 * nf).collect(), (0..nf).collect())
            };
            let a = Mat::from_fn(nf, nf, |i, j| el[(fi[i], fi[j])]);
            let b = Mat::from_fn(nf, nf, |i, j| el[(fi[i], se[j])]);
            let emax = (0..2 * nf).map(|i| el[(i, i)]).fold(0.0, f64::max);
            let (lam, u) = eigh(&a);
            let keep: Vec<usize> = (0..nf).filter(|&ev| lam[ev] > 1e-9 * emax).collect();
            let us = Mat::from_fn(nf, keep.len(), |i, c| u[(i, keep[c])] / lam[keep[c]].sqrt());
            let ub = us.transpose() * &b;
            let corr = ub.transpose() * &ub;
            for i in 0..nf {
                for j in 0..nf {
                    if gid[se[i]] != usize::MAX && gid[se[j]] != usize::MAX {
                        low[first][(gid[se[i]], gid[se[j]])] += el[(se[i], se[j])] - corr[(i, j)];
                    }
                }
            }
        }
    }
    let mut dev = 0.0f64;
    let mut smax = 0.0f64;
    for c in 0..2 {
        for c2 in 0..2 {
            for &i in &chan[c] {
                for &j in &chan[c2] {
                    dev = dev.max((esum[(i, j)] - sm[(i, j)]).abs());
                    smax = smax.max(sm[(i, j)].abs());
                }
            }
        }
    }
    println!(
        "LDL {panel} per_worker_sum_vs_S max_abs_dev={:.2e} of max_entry={:.2e}",
        dev, smax
    );

    let mut out: Vec<(String, Mat<f64>)> = Vec::new();
    for first in 0..2 {
        let (fi, se) = (&chan[first], &chan[1 - first]);
        let (m1, m2) = (fi.len(), se.len());
        let a = Mat::from_fn(m1, m1, |i, j| sm[(fi[i], fi[j])]);
        let b = Mat::from_fn(m1, m2, |i, j| sm[(fi[i], se[j])]);
        let c = Mat::from_fn(m2, m2, |i, j| sm[(se[i], se[j])]);
        let (ainv, ra) = pinv_dense(&a, 1e-10);
        let t = &c - b.transpose() * &(&ainv * &b);
        let tlow = Mat::from_fn(m2, m2, |i, j| low[first][(se[i], se[j])]);
        let (tw2, mean_t, max_t, share_t) = width2(&t, None);
        let (tw2s, mean_ts, max_ts, share_ts) = width2(&t, Some(&c));
        let (aw2, mean_a, max_a, share_a) = width2(&a, None);
        let (cw2, mean_c, max_c, share_c) = width2(&c, None);
        let nm = ["intercept_first", "slope_first"][first];
        let offpat = {
            let dmax = (0..m2).map(|i| c[(i, i)]).fold(0.0, f64::max);
            let (mut on, mut off) = (0.0, 0.0);
            for i in 0..m2 {
                for j in 0..m2 {
                    if i != j {
                        let v = t[(i, j)] * t[(i, j)];
                        if c[(i, j)].abs() > 1e-14 * dmax {
                            on += v
                        } else {
                            off += v
                        }
                    }
                }
            }
            off / (on + off)
        };
        println!("LDL {panel} {nm} first_block={m1} rank={ra} remaining_block={m2} offdiag_mass_of_remaining_outside_mover_pattern={offpat:.3}");
        println!("LDL {panel} {nm} width2 raise mean/max/share_of_rows: remaining={mean_t:.3}/{max_t:.2}/{share_t:.2} remaining_on_mover_pattern={mean_ts:.3}/{max_ts:.2}/{share_ts:.2} first={mean_a:.3}/{max_a:.2}/{share_a:.2} plain_second={mean_c:.3}/{max_c:.2}/{share_c:.2}");
        for (lab, x) in [
            ("plain_second", &c),
            ("per_worker", &tlow),
            ("width2", &tw2),
            ("width2_mover_pattern", &tw2s),
        ] {
            println!("LDL {panel} {nm} remaining_vs_{lab}: {}", gen_spec(&t, x));
        }
        println!("LDL {panel} {nm} first_vs_width2: {}", gen_spec(&a, &aw2));
        let (aw2inv, _) = pinv_dense(&aw2, 1e-10);
        let mut build = |tag: &str, ai: &Mat<f64>, tt: &Mat<f64>| {
            let (ti, _) = pinv_dense(tt, 1e-10);
            let aib = ai * &b;
            let x12 = &aib * &ti;
            let x11 = ai + &x12 * aib.transpose();
            let mut mm = other.clone();
            for i in 0..m1 {
                for j in 0..m1 {
                    mm[(fi[i], fi[j])] = x11[(i, j)];
                }
                for j in 0..m2 {
                    mm[(fi[i], se[j])] = -x12[(i, j)];
                    mm[(se[j], fi[i])] = -x12[(i, j)];
                }
            }
            for i in 0..m2 {
                for j in 0..m2 {
                    mm[(se[i], se[j])] = ti[(i, j)];
                }
            }
            out.push((format!("ldl:{nm}:{tag}"), mm));
        };
        build("exact", &ainv, &t);
        build("remaining=plain_second", &ainv, &c);
        build("remaining=per_worker", &ainv, &tlow);
        build("remaining=width2", &ainv, &tw2);
        build("remaining=width2_mover_pattern", &ainv, &tw2s);
        build("both=width2", &aw2inv, &tw2);
        build("both=width2_mover_pattern", &aw2inv, &tw2s);
        let _ = (&cw2, mean_c);
    }
    (live, out)
}

impl Coarse {
    fn build(
        s: &Sys,
        sw: &Sweep,
        mcap: usize,
        ctau: f64,
        wcut: f64,
        null_pivot: f64,
        panel: &str,
        slow: Option<&[Vec<f64>]>,
    ) -> Coarse {
        let t0 = Instant::now();
        let (n, p, nw) = (sw.n, sw.p, sw.nw);
        let nwin = sw.wstart.len() - 1;
        let nq = p - nw;
        let mut pos = vec![u32::MAX; n];
        for (q, &d) in sw.orig.iter().enumerate() {
            pos[d as usize] = q as u32;
        }
        let mut fm = FineMap {
            agg: vec![0u32; nw],
            loc: vec![0u32; nw],
            off: (0..=nw).collect(),
            w: vec![1.0; nw],
        };
        for w in 0..nwin {
            for q in sw.wstart[w]..sw.wstart[w + 1] {
                fm.agg[q as usize] = w as u32;
                fm.loc[q as usize] = q - sw.wstart[w];
            }
        }
        let view = MatView {
            n: p,
            na: nw,
            ptr: &sw.ptr,
            idx: &sw.idx,
            val: &sw.val,
            astart: &sw.wstart,
        };
        let pair_tau = env_f("APAIR", 0.0);
        let (outs, st) = match slow {
            _ if pair_tau > 0.0 => (
                pair_vectors(s, sw, pair_tau, mcap, wcut, slow, panel),
                HomeStats {
                    obs_in: 0,
                    obs_straddle: 0,
                    no_home: 0,
                },
            ),
            None => agg_vectors(s, &pos, nw, &fm, &view, mcap, ctau, wcut),
            // ASLOW: the given vectors (slow modes of the clusters map) cut into window pieces.
            // Y = D^1/2 V with orthonormal columns; per window the left singular vectors of its
            // rows of Y, largest σ first, at most CM and those with σ² > ASV.
            Some(vs) => {
                let k0 = vs.len();
                let sd: Vec<f64> = sw
                    .orig
                    .iter()
                    .map(|&d| s.d[d as usize].max(0.0).sqrt())
                    .collect();
                let y0 = Mat::from_fn(p, k0, |q, c| vs[c][sw.orig[q] as usize] * sd[q]);
                let (gl, gz) = eigh(&(y0.transpose() * &y0));
                let gmax = gl.iter().cloned().fold(0.0, f64::max);
                let keep: Vec<usize> = (0..k0)
                    .filter(|&e| gl[e] > env_f("AGRAM", 1e-6) * gmax)
                    .collect();
                let k = keep.len();
                let t = Mat::from_fn(k0, k, |i, j| gz[(i, keep[j])] / gl[keep[j]].sqrt());
                let y = &y0 * &t;
                let asv = env_f("ASV", 0.0);
                let caps = [1usize, 2, 4, 8, 16, 32];
                let cuts = [1e-2, 1e-3, 1e-4, 1e-6, 1e-8];
                let (mut cap_cols, mut cap_mass) = ([0usize; 6], [0.0f64; 6]);
                let (mut cut_cols, mut cut_mass) = ([0usize; 5], [0.0f64; 5]);
                let (mut win_mass, mut touched) = (0.0, 0usize);
                let mut outs = Vec::with_capacity(nwin);
                for a in 0..nwin {
                    let (ws, we) = (sw.wstart[a] as usize, sw.wstart[a + 1] as usize);
                    let msz = we - ws;
                    let x = Mat::from_fn(msz, k, |i, j| y[(ws + i, j)]);
                    let (sg, u) = eigh(&(&x * x.transpose()));
                    let mut ord: Vec<usize> = (0..msz).collect();
                    ord.sort_by(|&a, &b| sg[b].partial_cmp(&sg[a]).unwrap());
                    let tot: f64 = sg.iter().map(|v| v.max(0.0)).sum();
                    win_mass += tot;
                    touched += (tot > 1e-6) as usize;
                    for (ci, &m) in caps.iter().enumerate() {
                        for &e in ord.iter().take(m) {
                            if sg[e] > 1e-14 {
                                cap_cols[ci] += 1;
                                cap_mass[ci] += sg[e];
                            }
                        }
                    }
                    for (ci, &c) in cuts.iter().enumerate() {
                        for &e in &ord {
                            if sg[e] > c {
                                cut_cols[ci] += 1;
                                cut_mass[ci] += sg[e];
                            }
                        }
                    }
                    let sel: Vec<usize> = ord
                        .iter()
                        .cloned()
                        .take(mcap)
                        .filter(|&e| sg[e] > asv.max(1e-14))
                        .collect();
                    let mut phi = Vec::with_capacity(msz * sel.len());
                    for &e in &sel {
                        for i in 0..msz {
                            phi.push(if sd[ws + i] > 0.0 {
                                u[(i, e)] / sd[ws + i]
                            } else {
                                0.0
                            });
                        }
                    }
                    outs.push(AggOut {
                        phi,
                        mu: vec![0.0; sel.len()],
                        rank: msz,
                        diag: (msz, 0, 0, 0.0, 0.0, 0.0),
                    });
                }
                let kf = k as f64;
                println!(
                    "ASLOW {panel} vectors={k0} independent={k} windows={nwin} windows_touched(mass>1e-6)={touched} mass_on_windows={:.4} | cap: {} | sigma2 cut: {}",
                    win_mass / kf,
                    caps.iter()
                        .enumerate()
                        .map(|(i, m)| format!("m={m} cols={} mass={:.4}", cap_cols[i], cap_mass[i] / kf))
                        .collect::<Vec<_>>()
                        .join(", "),
                    cuts.iter()
                        .enumerate()
                        .map(|(i, c)| format!(">{c:.0e} cols={} mass={:.4}", cut_cols[i], cut_mass[i] / kf))
                        .collect::<Vec<_>>()
                        .join(", "),
                );
                (
                    outs,
                    HomeStats {
                        obs_in: 0,
                        obs_straddle: 0,
                        no_home: 0,
                    },
                )
            }
        };
        let t_vec = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let (cstart, poff, phi, hist, whole) = pack_vectors(&outs);
        drop(outs);
        let cq0 = cstart[nwin] as usize;
        let nc = cq0 + nq;
        let lower = galerkin(&view, &cstart, &poff, &phi);
        let nnz_s1 = 2 * lower.len() - nc;
        let t_s1 = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let deg = env_u("CDEG", 0);
        let cheb = (deg > 0).then(|| {
            let mut cnt = vec![0usize; nc];
            for &(c, r, _) in &lower {
                cnt[r as usize] += 1;
                if c != r {
                    cnt[c as usize] += 1;
                }
            }
            let ptr = offsets_of(cnt.into_iter(), nc);
            let mut next = ptr.clone();
            let (mut idx, mut val) = (vec![0u32; ptr[nc]], vec![0.0; ptr[nc]]);
            let mut isd = vec![0.0; nc];
            for &(c, r, v) in &lower {
                idx[next[r as usize]] = c;
                val[next[r as usize]] = v;
                next[r as usize] += 1;
                if c != r {
                    idx[next[c as usize]] = r;
                    val[next[c as usize]] = v;
                    next[c as usize] += 1;
                } else if v > 0.0 {
                    isd[c as usize] = 1.0 / v.sqrt();
                }
            }
            let mut ch = Cheb {
                ptr,
                idx,
                val,
                isd,
                deg,
                lo: 0.0,
                hi: 0.0,
            };
            // λmax of the scaled S₁ by power steps
            let mut x: Vec<f64> = (0..nc).map(|j| 1.0 + ((j * 7919) % 13) as f64).collect();
            let (mut y, mut lam) = (vec![0.0; nc], 0.0);
            for _ in 0..60 {
                let nx = norm(&x);
                x.iter_mut().for_each(|v| *v /= nx);
                ch.mul(&x, &mut y);
                lam = dot(&x, &y);
                std::mem::swap(&mut x, &mut y);
            }
            ch.hi = 1.1 * lam;
            ch.lo = ch.hi / env_f("CRATIO", 30.0);
            ch
        });
        if let Some(ch) = &cheb {
            println!(
                "CHEB {panel} steps={} interval=[{:.3e}, {:.3e}] of the scaled S1",
                ch.deg, ch.lo, ch.hi
            );
        }
        let use_hier = cheb.is_none() && env_u("CHIER", 0) > 0;
        let mut factor = None;
        let mut hier = None;
        if use_hier {
            // S's window unknowns in S₁: their window's node, weights the window's vectors' rows
            let (mut node, mut foff, mut fw) = (vec![u32::MAX; nw], vec![0usize], Vec::new());
            for q in 0..nw {
                let a = fm.agg[q] as usize;
                let (ra, ma) = (
                    (sw.wstart[a + 1] - sw.wstart[a]) as usize,
                    (cstart[a + 1] - cstart[a]) as usize,
                );
                if ma > 0 {
                    node[q] = a as u32;
                    for c in 0..ma {
                        fw.push(phi[poff[a] + c * ra + fm.loc[q] as usize]);
                    }
                }
                foff.push(fw.len());
            }
            hier = Some(Hier::build(
                s,
                &pos,
                nw,
                lower,
                cstart.clone(),
                nq,
                node,
                foff,
                fw,
                mcap,
                ctau,
                wcut,
                sw.val.len(),
                panel,
            ));
        } else if cheb.is_none() {
            factor = Some(Factor::new(nc, lower, null_pivot));
        }
        let t_fac = t2.elapsed().as_secs_f64();
        let nnz_l = factor.as_ref().map_or(0, |f| f.l.len());
        println!(
            "COARSE {panel} cm={mcap} ctau={ctau} columns={nc} (windows {cq0}, outside {nq}) columns_per_unknown={:.3} nnzS1={nnz_s1} nnzS1_over_nnzS={:.3} nnzL={} nnzL_over_nnzS={:.3} home_obs_share={:.3} straddle_obs_share={:.3} windows_all_kept={:.3} windows_no_home={} mu<= {hist} build_s vectors={t_vec:.3} s1={t_s1:.3} factor={t_fac:.3}",
            nc as f64 / p as f64,
            nnz_s1 as f64 / sw.val.len() as f64,
            nnz_l,
            nnz_l as f64 / sw.val.len() as f64,
            st.obs_in as f64 / s.nobs as f64,
            st.obs_straddle as f64 / s.nobs as f64,
            whole as f64 / nwin.max(1) as f64,
            st.no_home,
        );
        Coarse {
            nc,
            cq0,
            cstart,
            poff,
            phi,
            factor,
            cheb,
            hier,
            scratch: Mutex::new(CoarseScratch {
                rp: vec![0.0; p],
                x: vec![0.0; p],
                r: vec![0.0; p],
                y: vec![0.0; p],
                a: vec![0.0; n],
                b: vec![0.0; n],
            }),
        }
    }

    /// y = C r in the sweep's layout.
    fn correct(&self, sw: &Sweep, r: &[f64], y: &mut [f64]) {
        let nwin = sw.wstart.len() - 1;
        let mut rc = vec![0.0; self.nc];
        for a in 0..nwin {
            let (ws, we) = (sw.wstart[a] as usize, sw.wstart[a + 1] as usize);
            for tt in 0..(self.cstart[a + 1] - self.cstart[a]) as usize {
                let col = &self.phi[self.poff[a] + tt * (we - ws)..][..we - ws];
                rc[self.cstart[a] as usize + tt] = dot(col, &r[ws..we]);
            }
        }
        rc[self.cq0..].copy_from_slice(&r[sw.nw..]);
        match (&self.cheb, &self.factor, &self.hier) {
            (Some(ch), _, _) => ch.solve(&mut rc),
            (None, Some(f), _) => f.solve(&mut rc),
            (None, None, Some(h)) => {
                let mut rp = vec![0.0; self.nc];
                for c in 0..self.nc {
                    rp[h.perm0[c] as usize] = rc[c];
                }
                let xc = h.solve(0, &rp);
                for c in 0..self.nc {
                    rc[c] = xc[h.perm0[c] as usize];
                }
            }
            _ => unreachable!(),
        }
        for a in 0..nwin {
            let (ws, we) = (sw.wstart[a] as usize, sw.wstart[a + 1] as usize);
            y[ws..we].fill(0.0);
            for tt in 0..(self.cstart[a + 1] - self.cstart[a]) as usize {
                let col = &self.phi[self.poff[a] + tt * (we - ws)..][..we - ws];
                let u = rc[self.cstart[a] as usize + tt];
                y[ws..we].iter_mut().zip(col).for_each(|(y, c)| *y += u * c);
            }
        }
        y[sw.nw..].copy_from_slice(&rc[self.cq0..]);
    }

    /// out = B x in the kept layout: C, then `mid` on the residual, then C on the residual.
    fn apply(
        &self,
        sw: &Sweep,
        mid: &(dyn Fn(&[f64], &mut [f64]) + Sync),
        x: &[f64],
        out: &mut [f64],
    ) {
        let mut guard = self.scratch.lock().unwrap();
        let CoarseScratch {
            rp,
            x: xs,
            r,
            y,
            a,
            b,
        } = &mut *guard;
        for (q, &d) in sw.orig.iter().enumerate() {
            rp[q] = x[d as usize];
        }
        self.correct(sw, rp, xs);
        sw.s_mul_sweep(xs, r);
        a.fill(0.0);
        for (q, &d) in sw.orig.iter().enumerate() {
            a[d as usize] = rp[q] - r[q];
        }
        mid(a, b);
        for (q, &d) in sw.orig.iter().enumerate() {
            xs[q] += b[d as usize];
        }
        sw.s_mul_sweep(xs, r);
        r.iter_mut().zip(rp.iter()).for_each(|(r, &g)| *r = g - *r);
        self.correct(sw, r, y);
        out.fill(0.0);
        for (q, &d) in sw.orig.iter().enumerate() {
            out[d as usize] = xs[q] + y[q];
        }
    }
}

/// DIAG: preconditioned CG on S x = g as Lanczos. Returns the tridiagonal of the preconditioned
/// operator (diagonal, off-diagonal; the last off-diagonal entry couples to the vector not taken),
/// the M-norm residual history, and (within `vec_bytes`) v_k = (−1)^k z_k/√ρ_k, whose combinations
/// with the tridiagonal's eigenvectors are the Ritz vectors of B S.
fn pcg_lanczos(
    s: &Sys,
    m: &(dyn Fn(&[f64], &mut [f64]) + Sync),
    g: &[f64],
    kmax: usize,
    rtol: f64,
    vec_bytes: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<Vec<f32>>) {
    let n = g.len();
    let mut r = g.to_vec();
    let mut z = vec![0.0; n];
    m(&r, &mut z);
    let mut p = z.clone();
    let mut q = vec![0.0; n];
    let mut rho = dot(&r, &z);
    let rho0 = rho;
    let (mut diag, mut off, mut hist) = (Vec::new(), Vec::new(), Vec::new());
    let mut vs: Vec<Vec<f32>> = Vec::new();
    let mut keep = vec_bytes > 0;
    let (mut a_prev, mut b_prev) = (1.0, 0.0);
    for k in 0..kmax {
        if keep && (vs.len() + 1) * n * 4 > vec_bytes {
            keep = false;
            vs = Vec::new();
        }
        if keep {
            let sc = if k % 2 == 0 { 1.0 } else { -1.0 } / rho.sqrt();
            vs.push(z.iter().map(|&v| (v * sc) as f32).collect());
        }
        s.s_mul(&p, &mut q);
        let alpha = rho / dot(&p, &q);
        r.iter_mut().zip(&q).for_each(|(r, q)| *r -= alpha * q);
        m(&r, &mut z);
        let rho1 = dot(&r, &z);
        if !(rho1 > 0.0) || !alpha.is_finite() {
            break;
        }
        let beta = rho1 / rho;
        diag.push(1.0 / alpha + if k > 0 { b_prev / a_prev } else { 0.0 });
        off.push(beta.sqrt() / alpha);
        hist.push((rho1 / rho0).sqrt());
        p.iter_mut().zip(&z).for_each(|(p, z)| *p = z + beta * *p);
        (a_prev, b_prev, rho) = (alpha, beta, rho1);
        if (rho / rho0).sqrt() < rtol {
            break;
        }
    }
    vs.truncate(diag.len());
    (diag, off, hist, vs)
}

/// Eigenvalues below x of the symmetric tridiagonal (a, b).
fn sturm(a: &[f64], b: &[f64], x: f64) -> usize {
    let (mut c, mut d) = (0, 1.0f64);
    for i in 0..a.len() {
        d = a[i] - x - if i > 0 { b[i - 1] * b[i - 1] / d } else { 0.0 };
        if d == 0.0 {
            d = 1e-300;
        }
        c += (d < 0.0) as usize;
    }
    c
}

/// The j-th smallest eigenvalue of the symmetric tridiagonal (a, b), by bisection.
fn tri_eig(a: &[f64], b: &[f64], j: usize, hi0: f64) -> f64 {
    let (mut lo, mut hi) = (-1e-9 * hi0, hi0);
    for _ in 0..300 {
        if hi - lo <= 1e-13 * hi.abs() {
            break;
        }
        let mid = 0.5 * (lo + hi);
        if sturm(a, b, mid) > j {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The `low` smallest Ritz values of the Lanczos tridiagonal (a, b) without its ghosts
/// (Cullum–Willoughby): numerically multiple values count once; a simple value that is also an
/// eigenvalue of the tridiagonal without its first row has no component along the start, so it
/// was born of rounding (an unconverged copy, or a kernel direction) and is dropped.
fn ritz_clean(a: &[f64], b: &[f64], low: usize, hi0: f64, lmax: f64) -> Vec<f64> {
    let k = a.len();
    let t: Vec<f64> = (0..low.min(k))
        .into_par_iter()
        .map(|j| tri_eig(a, b, j, hi0))
        .collect();
    let h: Vec<f64> = (0..low.min(k - 1))
        .into_par_iter()
        .map(|j| tri_eig(&a[1..], &b[1..], j, hi0))
        .collect();
    let tol = |x: f64| (1e-9 * x.abs()).max(1e-14 * lmax);
    let mut out = Vec::new();
    let mut i = 0;
    while i < t.len() {
        let mut j = i + 1;
        while j < t.len() && t[j] - t[j - 1] <= tol(t[j]) {
            j += 1;
        }
        let x = t[i];
        let q = h.partition_point(|&y| y < x - tol(x));
        if j - i > 1 || !(q < h.len() && h[q] <= x + tol(x)) {
            out.push(x);
        }
        i = j;
    }
    out
}

const DIAG_CUTS: [f64; 9] = [3e-1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6];

static T_A: AtomicU64 = AtomicU64::new(0);
static T_AT: AtomicU64 = AtomicU64::new(0);
static T_M: AtomicU64 = AtomicU64::new(0);
static T_B: AtomicU64 = AtomicU64::new(0);
fn timed<R>(slot: &AtomicU64, f: impl FnOnce() -> R) -> R {
    let t = Instant::now();
    let r = f();
    slot.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    r
}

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
        _: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        timed(&T_A, || self.0.a_mul(x, y));
        Ok(())
    }
    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        _: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        timed(&T_AT, || self.0.at_mul(x, y));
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
        _: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        timed(&T_B, || (self.1)(x, y));
        Ok(())
    }
    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        _: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        timed(&T_B, || (self.1)(x, y));
        Ok(())
    }
}

fn main() {
    let dir = std::env::args().nth(1).expect("panel dir");
    let panel = dir
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap()
        .to_string();
    let arms: Vec<String> = std::env::var("ARMS")
        .unwrap_or_else(|_| "schwarz,clusters".into())
        .split(',')
        .map(|s| s.to_string())
        .collect();
    let (part, wcut, maxit, reps) = (
        env_u("PART", 16),
        env_f("WCUT", 1e-10),
        env_u("MAXIT", 40000),
        env_u("REPS", 1),
    );
    let (terms, resp, weights) = load(&dir);
    heap_lap();

    let t = Instant::now();
    let effects: Vec<Effect> = terms
        .iter()
        .map(|(c, i, z)| match z {
            Some(z) => Effect::new(c, *i, [&z[..]]).unwrap(),
            None => Effect::new(c, *i, std::iter::empty::<&[f64]>()).unwrap(),
        })
        .collect();
    let design = Design::new(effects).unwrap();
    let config = PreconditionerConfig::Schwarz(Schwarz {
        local_solver: LocalSolverConfig::default(),
    });
    let solver = Solver::new(design, weights.as_deref(), &config).expect("solver");
    let t_within = t.elapsed().as_secs_f64();
    let (h_within, h_within_peak) = heap_lap();
    let pre = solver.preconditioner().expect("map");

    let t = Instant::now();
    let (mut s, e) = build_sys(&terms, weights.as_deref());
    let n = s.n;
    assert_eq!(pre.nrows(), n, "within's kept layout");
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
    // The common raw slope of each two-channel kept term in the orthogonal basis: the level's
    // raw mean on its intercept, the centred slope's norm on its slope.
    let raw_slope: Vec<f64> = {
        let mut v = vec![0.0; s.n];
        let mut kk = 0;
        for t in (0..terms.len()).filter(|&t| t != e) {
            let k = &s.kept[kk];
            kk += 1;
            if let (true, Some(z)) = (terms[t].1, &terms[t].2) {
                let wt = |i: usize| weights.as_ref().map_or(1.0, |w| w[i]);
                let (mut cnt, mut sum, mut ss) =
                    (vec![0.0; k.nl], vec![0.0; k.nl], vec![0.0; k.nl]);
                for (i, (&c, &x)) in terms[t].0.iter().zip(z).enumerate() {
                    cnt[c as usize] += wt(i);
                    sum[c as usize] += wt(i) * x;
                }
                for (i, (&c, &x)) in terms[t].0.iter().zip(z).enumerate() {
                    let m = sum[c as usize] / cnt[c as usize];
                    ss[c as usize] += wt(i) * (x - m) * (x - m);
                }
                for l in 0..k.nl {
                    v[k.dof(0, l)] = sum[l] / cnt[l];
                    v[k.dof(1, l)] = ss[l].sqrt();
                }
            }
        }
        v
    };
    let (d, col) = diagonals(&s);
    let liverel = env_f("LIVEREL", 1e-12);
    s.live = (0..n)
        .map(|j| col[j] > 0.0 && d[j] > liverel * col[j])
        .collect();
    s.d = d;
    let s = s;
    let nlive = s.live.iter().filter(|&&l| l).count();
    let t_sys = t.elapsed().as_secs_f64();
    let (h_sys, _) = heap_lap();
    let desc: Vec<String> = s
        .kept
        .iter()
        .map(|k| format!("{}x{}", k.nl, k.width))
        .collect();
    println!(
        "PANEL {panel} n_obs={} eliminated=t{e} ({} levels x {}) kept={} unknowns={n} live={nlive} threads={} within_build_s={t_within:.3} within_heap_mb={:.1} within_build_peak_mb={:.1} harness_sys_s={t_sys:.3} harness_sys_mb={:.1}",
        s.nobs,
        s.wptr.len() - 1,
        s.ne,
        desc.join("+"),
        rayon::current_num_threads(),
        h_within as f64 / 1e6,
        h_within_peak as f64 / 1e6,
        (h_sys as f64 - h_within as f64) / 1e6,
    );

    // within's Schwarz in the kept layout; A_rᵀ's output is already masked.
    let stack = Mutex::new(MemBuffer::new(pre.scratch()));
    let schwarz = |x: &[f64], y: &mut [f64]| {
        timed(&T_M, || {
            let mut buf = stack.lock().unwrap();
            pre.apply_with(x, y, MemStack::new(&mut buf))
                .expect("within apply");
        });
        for (v, &l) in y.iter_mut().zip(&s.live) {
            if !l {
                *v = 0.0;
            }
        }
    };

    if env_u("CHANSPLIT", 0) != 0 {
        chan_split(&s, &panel);
        return;
    }
    let sweep = arms.iter().any(|a| a == "clusters" || a == "additive" || a == "coarse").then(|| {
        heap_lap();
        let t = Instant::now();
        let sw = Sweep::build(&s, part, wcut);
        let t_build = t.elapsed().as_secs_f64();
        let (now, peak) = heap_lap();
        let c = &sw.counts;
        let obs = s.nobs as f64;
        println!(
            "SWEEP {panel} part={part} slope_levels={} windows={} dofs_mean={:.1} dofs_max={} window_unknowns={} other_unknowns={} colours={} largest_colour={} nnzS={} nnzS_per_obs={:.3} nnzPP={} nnzQQ={} work_per_apply_nnzS={:.2} inv_values_per_obs={:.3} bytes_per_obs={:.1} build_s={t_build:.3} (graph {:.3} cluster {:.3} fill {:.3}) build_heap_peak_over_final_mb={:.1} heap_after_mb={:.1} serial_colours={} serial_share={:.3}",
            c.slope_nodes,
            c.windows,
            sw.nw as f64 / c.windows.max(1) as f64,
            c.max_dofs,
            sw.nw,
            sw.p - sw.nw,
            c.colours,
            c.largest_colour,
            c.nnz,
            c.nnz as f64 / obs,
            c.nnz_pp,
            c.nnz_qq,
            c.work as f64 / c.nnz.max(1) as f64,
            c.inv_values as f64 / obs,
            c.bytes as f64 / obs,
            c.t_graph,
            c.t_cluster,
            c.t_fill,
            (peak - now) as f64 / 1e6,
            now as f64 / 1e6,
            c.serial_colours,
            c.serial_share,
        );
        (sw, t_build)
    });
    let clusters = |x: &[f64], y: &mut [f64]| sweep.as_ref().unwrap().0.apply(&schwarz, x, y);
    // ASLOW c: (dense, small panels) the eigenvectors of the clusters map times S below c·λmax,
    // v = B S^1/2 u for the eigenvectors u of S^1/2 B S^1/2; the coarse arm cuts them into
    // window pieces instead of running the windows' own test.
    // ALANCZOS k: instead of the dense eigenvectors, k Lanczos steps on A B Aᵀ (its nonzero
    // eigenvalues are those of B S, and its Krylov space never leaves the range of A) from
    // A x, x pseudo-random; the Ritz vectors B Aᵀ u with θ < ASLOW·θmax.
    let lanczos_steps = env_u("ALANCZOS", 0);
    let slow_lanczos: Option<Vec<Vec<f64>>> = (lanczos_steps > 0 && arms.iter().any(|a| a == "coarse")).then(|| {
        let cut = env_f("ASLOW", 1e-2);
        let t = Instant::now();
        let mut z = 0x9e3779b97f4a7c15u64;
        let x: Vec<f64> = (0..n)
            .map(|j| {
                z ^= z << 13;
                z ^= z >> 7;
                z ^= z << 17;
                if s.live[j] { (z >> 11) as f64 / (1u64 << 53) as f64 - 0.5 } else { 0.0 }
            })
            .collect();
        let mut u = vec![0.0; s.nobs];
        s.a_mul(&x, &mut u);
        let nu = norm(&u);
        u.iter_mut().for_each(|v| *v /= nu);
        let mut u_prev = vec![0.0; s.nobs];
        let (mut al, mut be): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        let mut ws: Vec<Vec<f32>> = Vec::new();
        let (mut g, mut w, mut tu) = (vec![0.0; n], vec![0.0; n], vec![0.0; s.nobs]);
        let mut b_prev = 0.0;
        for _ in 0..lanczos_steps {
            s.at_mul(&u, &mut g);
            clusters(&g, &mut w);
            s.a_mul(&w, &mut tu);
            let a = dot(&u, &tu);
            tu.iter_mut().zip(&u).zip(&u_prev).for_each(|((t, u), up)| *t -= a * u + b_prev * up);
            let b = norm(&tu);
            al.push(a);
            ws.push(w.iter().map(|&v| v as f32).collect());
            if !(b > 1e-12 * a.abs()) {
                break;
            }
            be.push(b);
            std::mem::swap(&mut u_prev, &mut u);
            u.iter_mut().zip(&tu).for_each(|(u, t)| *u = t / b);
            b_prev = b;
        }
        let k = al.len();
        let tm = Mat::from_fn(k, k, |i, j| {
            if i == j {
                al[i]
            } else if i + 1 == j || j + 1 == i {
                be[i.min(j)]
            } else {
                0.0
            }
        });
        let (th, yv) = eigh(&tm);
        let thmax = th.iter().cloned().fold(0.0, f64::max);
        let pick: Vec<usize> = (0..k).filter(|&e| th[e] > 1e-10 * thmax && th[e] < cut * thmax).collect();
        let blast = be.last().cloned().unwrap_or(0.0);
        let settled = pick.iter().filter(|&&e| (blast * yv[(k - 1, e)]).abs() < 1e-3 * thmax).count();
        let mut low: Vec<f64> = pick.iter().map(|&e| th[e] / thmax).collect();
        low.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "ALANCZOS {panel} steps={k} cut={cut:.0e} theta_max={thmax:.3e} ritz_below_cut={} settled(res<1e-3)={settled} lowest/max {} secs={:.2}",
            pick.len(),
            low.iter().take(8).map(|x| format!("{x:.2e}")).collect::<Vec<_>>().join(" "),
            t.elapsed().as_secs_f64()
        );
        pick.iter()
            .map(|&e| {
                let mut v = vec![0.0; n];
                for (j, wj) in ws.iter().enumerate() {
                    let c = yv[(j, e)];
                    v.iter_mut().zip(wj).for_each(|(v, &w)| *v += c * w as f64);
                }
                v
            })
            .collect()
    });
    let slow: Option<Vec<Vec<f64>>> = if slow_lanczos.is_some() {
        slow_lanczos
    } else {
        (std::env::var("ASLOW").is_ok() && arms.iter().any(|a| a == "coarse")).then(|| {
            let cut = env_f("ASLOW", 1e-2);
            let live: Vec<usize> = (0..n).filter(|&j| s.live[j]).collect();
            let nl = live.len();
            assert!(nl <= 8000, "ASLOW is dense");
            let dense = |f: &dyn Fn(&[f64], &mut [f64])| -> Mat<f64> {
                let mut out = Mat::<f64>::zeros(nl, nl);
                let (mut e, mut y) = (vec![0.0; n], vec![0.0; n]);
                for (c, &j) in live.iter().enumerate() {
                    e[j] = 1.0;
                    f(&e, &mut y);
                    for (r, &i) in live.iter().enumerate() {
                        out[(r, c)] = y[i];
                    }
                    e[j] = 0.0;
                }
                out
            };
            let (lam, u) = eigh(&dense(&|x, y| s.s_mul(x, y)));
            let us = Mat::from_fn(nl, nl, |i, j| u[(i, j)] * lam[j].max(0.0).sqrt());
            let h = &us * u.transpose();
            let c = &(&h * &dense(&clusters)) * &h;
            let (ev, eu) = eigh(&c);
            let lmax = ev.iter().cloned().fold(0.0, f64::max);
            let pick: Vec<usize> = (0..nl)
                .filter(|&e| ev[e] > 1e-10 * lmax && ev[e] < cut * lmax)
                .collect();
            let nonzero = ev.iter().filter(|&&x| x > 1e-10 * lmax).count();
            println!(
                "ASLOWSPEC {panel} cut={cut:.0e} nonzero={nonzero} below_cut={} lmax={lmax:.3e}",
                pick.len()
            );
            pick.iter()
                .map(|&e| {
                    let (mut x, mut v) = (vec![0.0; n], vec![0.0; n]);
                    for (r, &i) in live.iter().enumerate() {
                        x[i] = (0..nl).map(|j| h[(r, j)] * eu[(j, e)]).sum();
                    }
                    clusters(&x, &mut v);
                    v
                })
                .collect()
        })
    };
    let coarse = arms.iter().any(|a| a == "coarse").then(|| {
        let (h0, _) = heap_lap();
        let c = Coarse::build(
            &s,
            &sweep.as_ref().unwrap().0,
            env_u("CM", 2),
            env_f("CTAU", 1.0),
            wcut,
            env_f("NULLPIV", 1e-9),
            &panel,
            slow.as_deref(),
        );
        let (h1, hp) = heap_lap();
        println!(
            "COARSEHEAP {panel} kept_mb={:.1} build_peak_over_start_mb={:.1}",
            (h1 as f64 - h0 as f64) / 1e6,
            (hp as f64 - h0 as f64) / 1e6
        );
        c
    });
    let coarse_map = |x: &[f64], y: &mut [f64]| {
        coarse
            .as_ref()
            .unwrap()
            .apply(&sweep.as_ref().unwrap().0, &clusters, x, y)
    };
    // The additive arm: M + θW, W the windows' block Jacobi. THETA a number (1), or `auto` for
    // 1/λmax(WS), λmax by 40 power steps.
    let theta = if arms.iter().any(|a| a == "additive") {
        let sw = &sweep.as_ref().unwrap().0;
        let mut x: Vec<f64> = (0..n)
            .map(|j| if s.live[j] { 1.0 + (j % 7) as f64 } else { 0.0 })
            .collect();
        let (mut y, mut lam) = (vec![0.0; n], 0.0);
        for _ in 0..40 {
            sw.s_mul(&x, &mut y);
            let nx = norm(&x);
            x.fill(0.0);
            sw.add_windows(1.0, &y, &mut x);
            lam = norm(&x) / nx;
            let nn = norm(&x);
            x.iter_mut().for_each(|v| *v /= nn);
        }
        let theta = match std::env::var("THETA").as_deref() {
            Ok("auto") => 1.0 / lam,
            _ => env_f("THETA", 1.0),
        };
        println!("ADDITIVE {panel} lmax_WS={lam:.3} theta={theta:.4}");
        theta
    } else {
        0.0
    };
    let additive = |x: &[f64], y: &mut [f64]| {
        schwarz(x, y);
        sweep.as_ref().unwrap().0.add_windows(theta, x, y);
    };

    if std::env::var("CHECK").is_ok() {
        let rnd = |seed: u64| -> Vec<f64> {
            let mut z = seed;
            (0..n)
                .map(|j| {
                    z = z
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    if s.live[j] {
                        ((z >> 11) as f64 / (1u64 << 53) as f64) - 0.5
                    } else {
                        0.0
                    }
                })
                .collect()
        };
        let (u, v) = (rnd(1), rnd(2));
        if let Some((sw, _)) = &sweep {
            let (mut y1, mut y2) = (vec![0.0; n], vec![0.0; n]);
            s.s_mul(&u, &mut y1);
            sw.s_mul(&u, &mut y2);
            let err = y1
                .iter()
                .zip(&y2)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            println!("CHECK S against A_r'A_r: rel {:.2e}", err / norm(&y1));
            let (mut bu, mut bv) = (vec![0.0; n], vec![0.0; n]);
            clusters(&u, &mut bu);
            clusters(&v, &mut bv);
            let (a, b) = (dot(&v, &bu), dot(&u, &bv));
            println!(
                "CHECK map symmetry: v'Bu {a:.6e}  u'Bv {b:.6e}  rel {:.2e}  u'Bu {:.3e}",
                (a - b).abs() / a.abs().max(b.abs()),
                dot(&u, &bu)
            );
            // a window sweep alone must leave no residual on any window against exact inverses
            let zero = |_: &[f64], y: &mut [f64]| y.fill(0.0);
            let mut x1 = vec![0.0; n];
            let mut su = vec![0.0; n];
            sw.s_mul(&u, &mut su);
            let u = su;
            sw.apply(&zero, &u, &mut x1);
            let mut r = vec![0.0; n];
            sw.s_mul(&x1, &mut r);
            let (mut num, mut den) = (0.0, 0.0);
            let w0 = (
                sw.wstart[0] as usize,
                sw.wstart[1.min(sw.wstart.len() - 1)] as usize,
            );
            for q in w0.0..w0.1 {
                let dd = sw.orig[q] as usize;
                num += (u[dd] - r[dd]).powi(2);
                den += u[dd] * u[dd];
            }
            println!("CHECK first window's residual after the sweeps, rhs in range S: rel {:.2e}; modes cut in the window inverses: {}", (num / den.max(1e-300)).sqrt(), CUT_MODES.load(Relaxed));
        }
        if let (Some(co), Some((sw, _))) = (&coarse, &sweep) {
            let (mut bu, mut bv) = (vec![0.0; n], vec![0.0; n]);
            coarse_map(&u, &mut bu);
            coarse_map(&v, &mut bv);
            let (a, b) = (dot(&v, &bu), dot(&u, &bv));
            // after one correction of a right-hand side in range S, Pᵀ(r − S C r) must vanish
            let p = sw.p;
            let ug: Vec<f64> = sw.orig.iter().map(|&d| u[d as usize]).collect();
            let (mut r, mut y, mut sy, mut z) =
                (vec![0.0; p], vec![0.0; p], vec![0.0; p], vec![0.0; p]);
            sw.s_mul_sweep(&ug, &mut r);
            co.correct(sw, &r, &mut y);
            sw.s_mul_sweep(&y, &mut sy);
            let res: Vec<f64> = r.iter().zip(&sy).map(|(a, b)| a - b).collect();
            co.correct(sw, &res, &mut z);
            sw.s_mul_sweep(&z, &mut sy);
            println!(
                "CHECK coarse map symmetry: rel {:.2e}  u'Bu {:.3e}; second correction's energy over the first's: {:.2e}",
                (a - b).abs() / a.abs().max(b.abs()),
                dot(&u, &bu),
                dot(&z, &sy) / dot(&y, &r).max(1e-300)
            );
        }
        let (mut mu, mut mv) = (vec![0.0; n], vec![0.0; n]);
        schwarz(&u, &mut mu);
        schwarz(&v, &mut mv);
        let (a, b) = (dot(&v, &mu), dot(&u, &mv));
        println!(
            "CHECK Schwarz symmetry: rel {:.2e}",
            (a - b).abs() / a.abs().max(b.abs())
        );
    }

    let mut b = yv.clone();
    s.proj(&mut b);
    let mut g0 = vec![0.0; n];
    s.at_mul(&b, &mut g0);
    let g0n = norm(&g0);

    if std::env::var("DIAG").is_ok() {
        let (sw, _) = sweep
            .as_ref()
            .expect("DIAG needs the clusters or additive arm");
        println!("WIN {panel} part={part} {}", sw.window_stats());
        let (kmax, nm, rtol, low) = (
            env_u("DIAG_KMAX", 12000),
            env_u("DIAG_MODES", 12),
            env_f("DIAG_RTOL", 1e-10),
            env_u("DIAG_LOW", 1500),
        );
        let vec_bytes = (env_f("DIAG_VEC_GB", 3.0) * 1e9) as usize;
        let maps: [(&str, &(dyn Fn(&[f64], &mut [f64]) + Sync), usize); 3] = [
            ("schwarz", &schwarz, 0),
            ("additive", &additive, 0),
            ("clusters", &clusters, vec_bytes),
        ];
        for (arm, m, bytes) in maps {
            if !arms.iter().any(|a| a == arm) {
                continue;
            }
            let (a, off, hist, vs) = pcg_lanczos(&s, m, &g0, kmax, rtol, bytes);
            let k = a.len();
            let b = &off[..k - 1];
            let hi0 = (0..k)
                .map(|i| {
                    a[i] + if i > 0 { b[i - 1].abs() } else { 0.0 }
                        + if i + 1 < k { b[i].abs() } else { 0.0 }
                })
                .fold(0.0, f64::max);
            let lmax = tri_eig(&a, b, k - 1, hi0);
            let dl = ritz_clean(&a, b, low, hi0, lmax);
            let top = tri_eig(&a, b, low.min(k) - 1, hi0);
            let counts: Vec<String> = DIAG_CUTS
                .iter()
                .map(|&c| {
                    let raw = sturm(&a, b, c * lmax);
                    if c * lmax <= top {
                        format!("{c:.0e}:{}", dl.iter().filter(|&&x| x < c * lmax).count())
                    } else {
                        format!("{c:.0e}:<={raw}")
                    }
                })
                .collect();
            let cross: Vec<String> = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
                .iter()
                .map(|&t| {
                    hist.iter()
                        .position(|&h| h < t)
                        .map_or("-".into(), |i| format!("{}", i + 1))
                })
                .collect();
            println!(
                "RITZ {panel} arm={arm} its={k} its_to_1e-2..1e-10={} lmax={lmax:.3e} lmin={:.3e} kappa={:.3e} distinct_below_cut_x_lmax {} lowest/lmax {}",
                cross.join(","),
                dl[0],
                lmax / dl[0],
                counts.join(" "),
                dl.iter()
                    .take(12)
                    .map(|x| format!("{:.2e}", x / lmax))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            if vs.len() == k && k <= 6000 && nm > 0 {
                let t = Mat::from_fn(k, k, |i, j| {
                    if i == j {
                        a[i]
                    } else if i.abs_diff(j) == 1 {
                        b[i.min(j)]
                    } else {
                        0.0
                    }
                });
                let (lam, u) = eigh(&t);
                for (done, &theta) in dl.iter().take(nm).enumerate() {
                    // among the copies of this Ritz value, the one best seen from the start
                    let e = (0..k)
                        .filter(|&e| (lam[e] - theta).abs() <= 1e-6 * theta.abs())
                        .max_by(|&i, &j| u[(0, i)].abs().partial_cmp(&u[(0, j)].abs()).unwrap())
                        .expect("Ritz value in the dense spectrum");
                    let done = done + 1;
                    let mut x = vec![0.0f64; n];
                    for (kk, v) in vs.iter().enumerate() {
                        let c = u[(kk, e)];
                        x.iter_mut().zip(v).for_each(|(x, &v)| *x += c * v as f64);
                    }
                    println!(
                        "MODE {panel} arm={arm} i={done} theta/lmax={:.2e} ritz_res={:.1e} {}",
                        lam[e] / lmax,
                        off[k - 1] * u[(k - 1, e)].abs() / lam[e],
                        sw.mode_stats(&x)
                    );
                }
            }
        }
        if std::env::var("DIAG_DENSE").is_ok() && n <= 8000 {
            let live: Vec<usize> = (0..n).filter(|&j| s.live[j]).collect();
            let nl = live.len();
            let dense = |f: &dyn Fn(&[f64], &mut [f64])| -> Mat<f64> {
                let mut out = Mat::<f64>::zeros(nl, nl);
                let (mut e, mut y) = (vec![0.0; n], vec![0.0; n]);
                for (c, &j) in live.iter().enumerate() {
                    e[j] = 1.0;
                    f(&e, &mut y);
                    for (r, &i) in live.iter().enumerate() {
                        out[(r, c)] = y[i];
                    }
                    e[j] = 0.0;
                }
                out
            };
            let (lam, u) = eigh(&dense(&|x, y| s.s_mul(x, y)));
            let us = Mat::from_fn(nl, nl, |i, j| u[(i, j)] * lam[j].max(0.0).sqrt());
            let h = &us * u.transpose();
            let smax = lam.iter().cloned().fold(0.0, f64::max);
            println!(
                "DENSE {panel} S: live={nl} kernel(<=1e-10 max)={}",
                lam.iter().filter(|&&x| x <= 1e-10 * smax).count()
            );
            let maps: [(&str, &dyn Fn(&[f64], &mut [f64])); 3] = [
                ("schwarz", &schwarz),
                ("additive", &additive),
                ("clusters", &clusters),
            ];
            for (arm, m) in maps {
                if !arms.iter().any(|a| a == arm) {
                    continue;
                }
                let c = &(&h * &dense(m)) * &h;
                let (mut ev, _) = eigh(&c);
                ev.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let lmax = *ev.last().unwrap();
                let nz: Vec<f64> = ev.iter().cloned().filter(|&x| x > 1e-10 * lmax).collect();
                println!(
                    "DENSE {panel} arm={arm} nonzero={} lmax={lmax:.3e} lmin={:.3e} kappa={:.3e} below_cut_x_lmax {} lowest/lmax {}",
                    nz.len(),
                    nz[0],
                    lmax / nz[0],
                    DIAG_CUTS
                        .iter()
                        .map(|&c| format!("{c:.0e}:{}", nz.iter().filter(|&&x| x < c * lmax).count()))
                        .collect::<Vec<_>>()
                        .join(" "),
                    nz.iter()
                        .take(12)
                        .map(|x| format!("{:.2e}", x / lmax))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
        }
        return;
    }

    let dense_arm = |name: &str, centred: bool, by_term: bool, pot: bool| {
        (arms.iter().any(|a| a == name))
            .then(|| chan_blocks(&s, &panel, centred, by_term, pot.then_some(&raw_slope[..])))
    };
    let dense_maps = [
        ("chan_given", dense_arm("chan_given", false, false, false)),
        (
            "chan_centred",
            dense_arm("chan_centred", true, false, false),
        ),
        ("term_given", dense_arm("term_given", false, true, false)),
        (
            "chan_potential",
            dense_arm("chan_potential", false, false, true),
        ),
    ];
    let dense_apply = |which: usize, x: &[f64], y: &mut [f64]| {
        let (live, m) = dense_maps[which].1.as_ref().unwrap();
        let xl = Mat::from_fn(live.len(), 1, |i, _| x[live[i]]);
        let yl = m * &xl;
        y.fill(0.0);
        for (i, &j) in live.iter().enumerate() {
            y[j] = yl[(i, 0)];
        }
    };
    let chan_given = |x: &[f64], y: &mut [f64]| dense_apply(0, x, y);
    let chan_centred = |x: &[f64], y: &mut [f64]| dense_apply(1, x, y);
    let term_given = |x: &[f64], y: &mut [f64]| dense_apply(2, x, y);
    let chan_potential = |x: &[f64], y: &mut [f64]| dense_apply(3, x, y);

    let ldl = arms
        .iter()
        .any(|a| a == "ldl")
        .then(|| ldl_variants(&s, &panel));
    let arms: Vec<String> = arms
        .iter()
        .flat_map(|a| {
            if a == "ldl" {
                ldl.as_ref()
                    .unwrap()
                    .1
                    .iter()
                    .map(|(nm, _)| nm.clone())
                    .collect::<Vec<_>>()
            } else {
                vec![a.clone()]
            }
        })
        .collect();

    for rep in 0..reps {
        for arm in &arms {
            if arm == "within" {
                let opts = LsmrOptions {
                    tol: env_f("TOL", 1e-8),
                    maxiter: maxit,
                    local_size: None,
                };
                let t = Instant::now();
                match solver.solve(&resp, &opts) {
                    Ok(r) => println!(
                        "RESULT {panel} arm=within rep={rep} resid_norm={:.12e} resid_mark={:.9e} its={} converged={} rel={:.1e} solve_s={:.3} wall_s={:.3} ms_it={:.4}",
                        r.demeaned.iter().map(|v| v * v).sum::<f64>().sqrt(),
                        r.demeaned.iter().enumerate().map(|(i, v)| v * ((i % 97) as f64 + 1.0)).sum::<f64>(),
                        r.iterations,
                        r.converged,
                        r.residual,
                        r.time_solve,
                        t.elapsed().as_secs_f64(),
                        1e3 * r.time_solve / r.iterations.max(1) as f64
                    ),
                    Err(err) => println!("RESULT {panel} arm=within rep={rep} error {err}"),
                }
                continue;
            }
            let ldl_map = |x: &[f64], y: &mut [f64]| {
                let (live, vars) = ldl.as_ref().unwrap();
                let m = &vars.iter().find(|(nm, _)| nm == arm).unwrap().1;
                let xl = Mat::from_fn(live.len(), 1, |i, _| x[live[i]]);
                let yl = m * &xl;
                y.fill(0.0);
                for (i, &j) in live.iter().enumerate() {
                    y[j] = yl[(i, 0)];
                }
            };
            let m: &(dyn Fn(&[f64], &mut [f64]) + Sync) = match arm.as_str() {
                a if a.starts_with("ldl:") => &ldl_map,
                "schwarz" => &schwarz,
                "clusters" => &clusters,
                "additive" => &additive,
                "coarse" => &coarse_map,
                "chan_given" => &chan_given,
                "chan_centred" => &chan_centred,
                "term_given" => &term_given,
                "chan_potential" => &chan_potential,
                a => panic!("ARMS: {a}"),
            };
            for slot in [&T_A, &T_AT, &T_M, &T_B] {
                slot.store(0, Relaxed);
            }
            let opts = schwarz_precond::MlsmrOptions {
                escalation: None,
                local_size: None,
            };
            let t = Instant::now();
            let out = schwarz_precond::mlsmr(
                &AOp(&s),
                &b,
                &MOp(n, m),
                env_f("TOL", 1e-8),
                maxit,
                None,
                opts,
            );
            let secs = t.elapsed().as_secs_f64();
            let ns = |slot: &AtomicU64| slot.load(Relaxed) as f64 / 1e9;
            let (ta, tat, tm, tb) = (ns(&T_A), ns(&T_AT), ns(&T_M), ns(&T_B));
            match out {
                Ok(r) => {
                    let (mut ax, mut g) = (vec![0.0; s.nobs], vec![0.0; n]);
                    s.a_mul(&r.x, &mut ax);
                    ax.iter_mut().zip(&b).for_each(|(a, bi)| *a = bi - *a);
                    s.at_mul(&ax, &mut g);
                    let its = r.iterations.max(1) as f64;
                    println!(
                        "RESULT {panel} arm={arm} rep={rep} its={} stop={:?} relM={:.1e} true_rel={:.1e} solve_s={secs:.3} ms_it={:.4} A_s={ta:.3} At_s={tat:.3} schwarz_s={tm:.3} sweep_s={:.3} lsmr_rest_s={:.3} peak_rss_mb={:.0}",
                        r.iterations,
                        r.stop_reason,
                        r.normal_eq_residual,
                        norm(&g) / g0n,
                        1e3 * secs / its,
                        tb - tm,
                        secs - ta - tat - tb,
                        maxrss_mb()
                    );
                }
                Err(err) => println!("RESULT {panel} arm={arm} rep={rep} error {err}"),
            }
        }
    }
}
