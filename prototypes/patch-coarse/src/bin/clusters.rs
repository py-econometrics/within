//! #668 step 4: non-overlapping cluster windows around within's Schwarz, sparse, in within's LSMR.
//!
//! clusters <panel dir>
//!   ARMS  schwarz,clusters   runs, interleaved REPS times (also: within = within's own Solver::solve)
//!   PART 16   levels per cluster      WCUT 1e-10   pseudo-inverse cut of a window block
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

use faer::{Mat, Side};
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
                        node_columns(s, g, sp);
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
        for seed in 0..s.nnodes {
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
                        node_columns(s, g as usize, sp);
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
                        pinv_packed(&blk, wcut, &mut job.binv[boff[u] - b0..boff[u + 1] - b0]);
                    }
                }
            },
        );
        drop((unodes, units, pos, dof_node));
        let t_fill = t2.elapsed().as_secs_f64();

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
        let counts = Counts {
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
        let colpar: Vec<bool> = colptr
            .windows(2)
            .map(|c| {
                ptr[wstart[c[1] as usize] as usize] - ptr[wstart[c[0] as usize] as usize]
                    >= PAR_WORK
            })
            .collect();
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
}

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

    let sweep = arms.iter().any(|a| a == "clusters").then(|| {
        heap_lap();
        let t = Instant::now();
        let sw = Sweep::build(&s, part, wcut);
        let t_build = t.elapsed().as_secs_f64();
        let (now, peak) = heap_lap();
        let c = &sw.counts;
        let obs = s.nobs as f64;
        println!(
            "SWEEP {panel} part={part} slope_levels={} windows={} dofs_mean={:.1} dofs_max={} window_unknowns={} other_unknowns={} colours={} largest_colour={} nnzS={} nnzS_per_obs={:.3} nnzPP={} nnzQQ={} work_per_apply_nnzS={:.2} inv_values_per_obs={:.3} bytes_per_obs={:.1} build_s={t_build:.3} (graph {:.3} cluster {:.3} fill {:.3}) build_heap_peak_over_final_mb={:.1} heap_after_mb={:.1}",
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
        );
        (sw, t_build)
    });
    let clusters = |x: &[f64], y: &mut [f64]| sweep.as_ref().unwrap().0.apply(&schwarz, x, y);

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
                        "RESULT {panel} arm=within rep={rep} its={} converged={} rel={:.1e} solve_s={:.3} wall_s={:.3} ms_it={:.4}",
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
            let m: &(dyn Fn(&[f64], &mut [f64]) + Sync) = match arm.as_str() {
                "schwarz" => &schwarz,
                "clusters" => &clusters,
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
