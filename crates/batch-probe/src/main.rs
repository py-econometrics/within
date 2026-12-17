#![allow(clippy::all)]
//! Prototype harness for #649: one batch (or one-by-one) solve of a panel written as raw binaries,
//! printed as one `RESULT {json}` line. Throwaway: it lives on `prototype/649-*` only.
//!
//! A panel directory holds `codes{0,1,2}.u32` (worker, firm, year), optional `wslope*.f64` and
//! `fslope*.f64` (the worker's and firm's slope covariates), `ys.f64` (K responses, one after
//! another) and an optional `weights.f64`.
//!
//! Usage: `batch-probe <panel> <batch|single> [k]`; threads from `RAYON_NUM_THREADS`, the LSMR
//! tolerance from `PROBE_TOL` (1e-8), its budget from `PROBE_MAXITER` (20000).
//!
//! Per phase (setup = `Solver::new`, solve = the solves): wall seconds, instructions retired
//! (`proc_pid_rusage`, macOS), and the peak live bytes of a tracking allocator (capacity, not
//! touched pages). Per column: iterations, converged, and the full design's measured backward
//! error `‖Dᵀ W r‖ / (‖W^{1/2} D‖₂ ‖W^{1/2} r‖)`. Checksums: FNV-1a over the bits of every
//! column's `x` and `demeaned`, per column and over all.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use within::config::LsmrOptions;
use within::{Effect, Solver};

struct Tracking;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            PEAK.fetch_max(now, Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            PEAK.fetch_max(now, Relaxed);
        }
        p
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, layout, new) };
        if !q.is_null() {
            if new >= layout.size() {
                let now = LIVE.fetch_add(new - layout.size(), Relaxed) + new - layout.size();
                PEAK.fetch_max(now, Relaxed);
            } else {
                LIVE.fetch_sub(layout.size() - new, Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static GLOBAL: Tracking = Tracking;

#[repr(C)]
struct RusageV4 {
    uuid: [u8; 16],
    fields: [u64; 35],
}
#[cfg(target_os = "macos")]
extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageV4) -> i32;
}
/// Instructions retired by this process so far (`ri_instructions`, rusage_info_v4); 0 elsewhere.
fn instructions() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut r = RusageV4 {
            uuid: [0; 16],
            fields: [0; 35],
        };
        assert_eq!(
            unsafe { proc_pid_rusage(std::process::id() as i32, 4, &mut r) },
            0
        );
        r.fields[29]
    }
    #[cfg(not(target_os = "macos"))]
    0
}

/// Wall seconds, instructions and the tracking allocator's peak above its level at the start.
struct Phase {
    started: Instant,
    instructions: u64,
    live: usize,
}
impl Phase {
    fn start() -> Self {
        let live = LIVE.load(Relaxed);
        PEAK.store(live, Relaxed);
        Self {
            started: Instant::now(),
            instructions: instructions(),
            live,
        }
    }
    fn end(self) -> (f64, u64, usize, isize) {
        let kept = LIVE.load(Relaxed) as isize - self.live as isize;
        (
            self.started.elapsed().as_secs_f64(),
            instructions() - self.instructions,
            PEAK.load(Relaxed) - self.live,
            kept,
        )
    }
}

fn read<T: Copy + Default>(path: &Path) -> Option<Vec<T>> {
    let bytes = std::fs::read(path).ok()?;
    let size = std::mem::size_of::<T>();
    assert_eq!(bytes.len() % size, 0, "{}", path.display());
    let mut out = vec![T::default(); bytes.len() / size];
    // SAFETY: plain-old-data, lengths checked.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), bytes.len());
    }
    Some(out)
}

fn fnv(h: &mut u64, values: &[f64]) {
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
}
const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

/// The full design `W^{1/2} D`: per factor, an intercept column per level and one per slope.
struct Full<'a> {
    codes: [&'a [u32]; 3],
    n_levels: [usize; 3],
    slopes: [Vec<&'a [f64]>; 3],
    sqrt_w: Option<Vec<f64>>,
}
impl Full<'_> {
    fn n_cols(&self) -> usize {
        (0..3)
            .map(|f| self.n_levels[f] * (1 + self.slopes[f].len()))
            .sum()
    }
    fn s(&self, i: usize) -> f64 {
        self.sqrt_w.as_ref().map_or(1.0, |s| s[i])
    }
    /// `out = (W^{1/2} D)ᵀ v`.
    fn adjoint(&self, v: &[f64], out: &mut [f64]) {
        out.iter_mut().for_each(|o| *o = 0.0);
        let mut at = 0;
        for f in 0..3 {
            let nl = self.n_levels[f];
            for (i, &l) in self.codes[f].iter().enumerate() {
                let sv = self.s(i) * v[i];
                out[at + l as usize] += sv;
                for (k, z) in self.slopes[f].iter().enumerate() {
                    out[at + (k + 1) * nl + l as usize] += z[i] * sv;
                }
            }
            at += nl * (1 + self.slopes[f].len());
        }
    }
    /// `out = W^{1/2} D x`.
    fn forward(&self, x: &[f64], out: &mut [f64]) {
        out.iter_mut().for_each(|o| *o = 0.0);
        let mut at = 0;
        for f in 0..3 {
            let nl = self.n_levels[f];
            for (i, &l) in self.codes[f].iter().enumerate() {
                let mut d = x[at + l as usize];
                for (k, z) in self.slopes[f].iter().enumerate() {
                    d += z[i] * x[at + (k + 1) * nl + l as usize];
                }
                out[i] += d;
            }
            at += nl * (1 + self.slopes[f].len());
        }
        for (i, o) in out.iter_mut().enumerate() {
            *o *= self.s(i);
        }
    }
    /// `‖W^{1/2} D‖₂` from 30 steps of power iteration on `DᵀWD` from a fixed start.
    fn norm(&self, n_obs: usize) -> f64 {
        let n = self.n_cols();
        let mut x: Vec<f64> = (0..n)
            .map(|j| 1.0 + ((j * 7919) % 13) as f64 / 13.0)
            .collect();
        let mut y = vec![0.0; n_obs];
        let mut sigma = 0.0;
        for _ in 0..30 {
            let nx = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            x.iter_mut().for_each(|v| *v /= nx);
            self.forward(&x, &mut y);
            sigma = y.iter().map(|v| v * v).sum::<f64>().sqrt();
            self.adjoint(&y, &mut x);
        }
        sigma
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let mode = args.get(2).map_or("batch", String::as_str);
    let codes: Vec<Vec<u32>> = (0..3)
        .map(|f| read(&dir.join(format!("codes{f}.u32"))).expect("codes"))
        .collect();
    let n_obs = codes[0].len();
    let slopes = |prefix: &str| -> Vec<Vec<f64>> {
        (0..)
            .map_while(|k| read(&dir.join(format!("{prefix}{k}.f64"))))
            .collect()
    };
    let (ws, fs) = (slopes("wslope"), slopes("fslope"));
    let ys: Vec<f64> = read(&dir.join("ys.f64")).expect("ys");
    let k_all = ys.len() / n_obs;
    let k: usize = args.get(3).map_or(k_all, |s| s.parse().unwrap());
    let ys: Vec<&[f64]> = ys.chunks(n_obs).take(k).collect();
    let weights: Option<Vec<f64>> = read(&dir.join("weights.f64"));
    let tol: f64 = std::env::var("PROBE_TOL").map_or(1e-8, |s| s.parse().unwrap());
    let maxiter: usize = std::env::var("PROBE_MAXITER").map_or(20_000, |s| s.parse().unwrap());
    let lsmr = LsmrOptions {
        tol,
        maxiter,
        ..LsmrOptions::default()
    };
    let threads = rayon::current_num_threads();

    let effects = vec![
        Effect::new(&codes[0], true, ws.iter().map(Vec::as_slice)).unwrap(),
        Effect::new(&codes[1], true, fs.iter().map(Vec::as_slice)).unwrap(),
        Effect::new(&codes[2], true, std::iter::empty()).unwrap(),
    ];
    let design = within::Design::new(effects).unwrap();

    let phase = Phase::start();
    // Prototype for inflight#91: `PROBE_LOG=warn|info|debug|trace` hears the call through a log
    // that formats each record and drops it.
    struct Discard(Option<inflight::Level>);
    impl inflight::log::Sink for Discard {
        fn threshold(&self) -> Option<inflight::Level> {
            self.0
        }
        fn record(&self, record: inflight::log::Record) {
            std::hint::black_box(record.to_string());
        }
    }
    let sink = Discard(match std::env::var("PROBE_LOG").as_deref() {
        Ok("warn") => Some(inflight::Level::Warn),
        Ok("info") => Some(inflight::Level::Info),
        Ok("debug") => Some(inflight::Level::Debug),
        Ok("trace") => Some(inflight::Level::Trace),
        _ => None,
    });
    let log = inflight::log::Log::new(&sink);
    let listen: &dyn inflight::Listen<within::Step> = match &log {
        Some(log) => log,
        None => &(),
    };
    let control = inflight::Control::listening(listen);
    let solver = Solver::new_with(
        design,
        weights.as_deref(),
        None::<&within::PreconditionerConfig>,
        control,
    )
    .unwrap();
    let setup = phase.end();

    let phase = Phase::start();
    let (xs, demeaned, iterations, converged, deferred_build): (
        Vec<Vec<f64>>,
        Vec<Vec<f64>>,
        Vec<usize>,
        Vec<bool>,
        f64,
    ) = match mode {
        "batch" => {
            let r = solver.solve_batch_with(&ys, &lsmr, control).unwrap();
            (
                (0..k).map(|j| r.x(j).to_vec()).collect(),
                (0..k).map(|j| r.demeaned(j).to_vec()).collect(),
                r.iterations.clone(),
                r.converged.clone(),
                r.time_setup,
            )
        }
        "single" => {
            let rs: Vec<_> = ys
                .iter()
                .map(|y| solver.solve_with(y, &lsmr, control).unwrap())
                .collect();
            (
                rs.iter().map(|r| r.x.clone()).collect(),
                rs.iter().map(|r| r.demeaned.clone()).collect(),
                rs.iter().map(|r| r.iterations).collect(),
                rs.iter().map(|r| r.converged).collect(),
                rs.iter().map(|r| r.time_setup).sum(),
            )
        }
        other => panic!("mode {other}"),
    };
    let solve = phase.end();

    let mut all = FNV0;
    let per_column: Vec<String> = (0..k)
        .map(|j| {
            let mut h = FNV0;
            fnv(&mut h, &xs[j]);
            fnv(&mut h, &demeaned[j]);
            fnv(&mut all, &xs[j]);
            fnv(&mut all, &demeaned[j]);
            format!("\"{:016x}\"", h)
        })
        .collect();

    // The contract, measured on the full design outside the solver.
    let backward = if std::env::var("PROBE_NO_CONTRACT").is_ok() {
        vec![]
    } else {
        let full = Full {
            codes: [&codes[0], &codes[1], &codes[2]],
            n_levels: [0, 1, 2].map(|f| codes[f].iter().max().map_or(0, |&m| m as usize + 1)),
            slopes: [
                ws.iter().map(Vec::as_slice).collect(),
                fs.iter().map(Vec::as_slice).collect(),
                vec![],
            ],
            sqrt_w: weights
                .as_ref()
                .map(|w| w.iter().map(|v| v.sqrt()).collect()),
        };
        let norm = full.norm(n_obs);
        let mut g = vec![0.0; full.n_cols()];
        demeaned
            .iter()
            .map(|r| {
                let wr: Vec<f64> = (0..n_obs).map(|i| full.s(i) * r[i]).collect();
                full.adjoint(&wr, &mut g);
                let ng = g.iter().map(|v| v * v).sum::<f64>().sqrt();
                let nr = wr.iter().map(|v| v * v).sum::<f64>().sqrt();
                if nr == 0.0 {
                    0.0
                } else {
                    ng / (norm * nr)
                }
            })
            .collect()
    };
    let fmt = |v: &[f64]| {
        v.iter()
            .map(|b| format!("{b:.3e}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    println!(
        "RESULT {{\"panel\":\"{}\",\"mode\":\"{mode}\",\"k\":{k},\"threads\":{threads},\"n_obs\":{n_obs},\
\"setup_s\":{:.4},\"setup_instr\":{},\"setup_peak\":{},\"setup_kept\":{},\
\"solve_s\":{:.4},\"solve_instr\":{},\"solve_peak\":{},\"solve_kept\":{},\"deferred_build_s\":{:.4},\
\"iters\":{:?},\"converged\":{:?},\"backward\":[{}],\"sum\":\"{:016x}\",\"col_sums\":[{}]}}",
        dir.file_name().unwrap().to_string_lossy(),
        setup.0,
        setup.1,
        setup.2,
        setup.3,
        solve.0,
        solve.1,
        solve.2,
        solve.3,
        deferred_build,
        iterations,
        converged,
        fmt(&backward),
        all,
        per_column.join(","),
    );
}
