//! Prototype for inflight#62 only.
//!
//! `harness <mode> <case> <threads> <precond> [stop_at_ms]`, one JSON line on stdout.
//! - mode `time`: design, setup and solve timed, with instructions and peak bytes, and a checksum
//!   over the bits of `x` and `demeaned`;
//! - mode `trace`: every safe point recorded; per phase, the longest stretch any thread spent
//!   between two points, with the points around it;
//! - mode `stop`: the flag raised `stop_at_ms` after design starts; the time from the raise to the
//!   call's return, where the first point saw it, and the phase it was raised in.
//! - case: `difficult:<rows>`, `random:<rows>`, `slopes:<rows>`; precond: `schwarz` or `default`.
#![allow(unsafe_code)]

mod peak;

use std::collections::BTreeMap;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use within::config::{LsmrOptions, PreconditionerConfig};
use within::{Design, Effect, Solver};

#[repr(C)]
struct RusageInfoV4 {
    uuid: [u8; 16],
    fields: [u64; 64],
}

extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfoV4) -> i32;
    fn getpid() -> i32;
    fn getloadavg(loadavg: *mut f64, nelem: i32) -> i32;
}

fn instructions() -> u64 {
    let mut info = RusageInfoV4 {
        uuid: [0; 16],
        fields: [0; 64],
    };
    // SAFETY: a `rusage_info_v4` sized buffer.
    let ok = unsafe { proc_pid_rusage(getpid(), 4, &mut info) };
    assert_eq!(ok, 0);
    info.fields[29]
}

fn load() -> f64 {
    let mut l = [0.0f64; 3];
    // SAFETY: three doubles.
    unsafe { getloadavg(l.as_mut_ptr(), 3) };
    l[0]
}

struct Phase {
    wall_s: f64,
    instructions: u64,
    peak_bytes: usize,
}

fn phase<R>(run: impl FnOnce() -> R) -> (R, Phase) {
    let (i0, t0) = (instructions(), Instant::now());
    let (result, peak) = peak::peak_while(run);
    let p = Phase {
        wall_s: t0.elapsed().as_secs_f64(),
        instructions: instructions() - i0,
        peak_bytes: peak,
    };
    (result, p)
}

/// The level columns, slope columns per term, and `y` of `case`.
type Panel = (Vec<Vec<u32>>, Vec<Vec<Vec<f64>>>, Vec<f64>);

fn panel(case: &str) -> Panel {
    let (kind, rows) = case.split_once(':').expect("case kind:rows");
    let n: usize = rows.parse().expect("rows");
    let mut rng = SmallRng::seed_from_u64(42);
    let (years, per_firm) = (10usize, 23usize);
    let indiv = (n / years).max(1);
    let firms = (indiv / per_firm).max(1);
    let (mut w, mut t, mut f) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for i in 0..n {
        w.push((i / years) as u32);
        t.push((i % years) as u32);
        f.push(match kind {
            "difficult" => (i % firms) as u32,
            _ => rng.random_range(0..firms) as u32,
        });
    }
    let mut slopes = vec![Vec::new(), Vec::new(), Vec::new()];
    if kind == "slopes" {
        // Worker experience: the year plus a worker's own start, a slope on the worker term.
        let exp: Vec<f64> = (0..n)
            .map(|i| (i % years) as f64 + (i / years % 7) as f64)
            .collect();
        slopes[0].push(exp);
    }
    let y = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
    (vec![w, t, f], slopes, y)
}

fn design<'a>(levels: &'a [Vec<u32>], slopes: &'a [Vec<Vec<f64>>]) -> Design<'a> {
    let effects = levels
        .iter()
        .zip(slopes)
        .map(|(l, s)| Effect::new(l, true, s.iter().map(|c| c.as_slice())).expect("valid effect"));
    Design::new(effects).expect("valid design")
}

fn config(precond: &str) -> PreconditionerConfig {
    match precond {
        "schwarz" => PreconditionerConfig::Schwarz(within::Schwarz::default()),
        "default" => PreconditionerConfig::default(),
        other => panic!("precond {other}"),
    }
}

fn lsmr() -> LsmrOptions {
    LsmrOptions {
        tol: 1e-6,
        maxiter: 2000,
        ..Default::default()
    }
}

fn checksum(values: impl Iterator<Item = f64>) -> u64 {
    values.fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
        (h ^ v.to_bits()).wrapping_mul(0x100_0000_01b3)
    })
}

// The phase now running, for `stop`: 0 none, 1 design, 2 setup, 3 solve, 4 returned.
static RUNNING: AtomicU8 = AtomicU8::new(0);
const NAMES: [&str; 5] = ["none", "design", "setup", "solve", "returned"];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mode, case, threads, precond) = (
        &args[1],
        &args[2],
        args[3].parse::<usize>().unwrap(),
        &args[4],
    );
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .unwrap();
    stop_probe::install(std::env::var("PROBE_PAIR").is_ok_and(|v| v == "1"));
    let (levels, slopes, y) = panel(case);
    let cfg = config(precond);
    let opts = lsmr();
    let head = format!(
        "\"case\":\"{case}\",\"threads\":{threads},\"precond\":\"{precond}\",\"arm\":\"{}\",\"load\":{:.2}",
        std::env::var("ARM").unwrap_or_default(),
        load()
    );
    match mode.as_str() {
        "time" => {
            let (d, pd) = phase(|| design(&levels, &slopes));
            let (solver, ps) = phase(|| Solver::new(d, None, &cfg).expect("setup"));
            let (r, pv) = phase(|| solver.solve(&y, &opts).expect("solve"));
            let sum = checksum(r.x.iter().chain(&r.demeaned).copied());
            let p = |p: &Phase| {
                format!(
                    "{{\"wall_s\":{:.5},\"instructions\":{},\"peak_bytes\":{}}}",
                    p.wall_s, p.instructions, p.peak_bytes
                )
            };
            println!(
                "{{{head},\"checksum\":\"{sum:016x}\",\"iterations\":{},\"converged\":{},\"escalated\":{},\"phases\":{{\"design\":{},\"setup\":{},\"solve\":{}}}}}",
                r.iterations, r.converged, solver.has_escalated(), p(&pd), p(&ps), p(&pv)
            );
        }
        "trace" => {
            stop_probe::trace(true);
            let marks = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mark = |name: &'static str| marks.lock().unwrap().push((Instant::now(), name));
            mark("design");
            let d = design(&levels, &slopes);
            mark("setup");
            let solver = Solver::new(d, None, &cfg).expect("setup");
            mark("solve");
            let r = solver.solve(&y, &opts).expect("solve");
            mark("returned");
            std::hint::black_box(&r);
            let log = stop_probe::take_trace();
            let marks = marks.lock().unwrap().clone();
            let phase_of = |at: Instant| {
                marks
                    .iter()
                    .rev()
                    .find(|(t, _)| *t <= at)
                    .map_or("none", |m| m.1)
            };
            // Per thread, consecutive points; a phase's own start and end bound the first and last.
            let mut by_thread: BTreeMap<u64, Vec<(Instant, &str)>> = BTreeMap::new();
            for &(k, at, label) in &log {
                by_thread.entry(k).or_default().push((at, label));
            }
            let main_key = log.first().map(|e| e.0);
            let mut worst: BTreeMap<&str, (f64, String)> = BTreeMap::new();
            let mut gaps: Vec<(f64, &str, String)> = Vec::new();
            for (k, points) in &mut by_thread {
                points.sort_by_key(|p| p.0);
                // The calling thread's stretches also run from each phase start and to its end.
                if Some(*k) == main_key {
                    for (t, name) in &marks {
                        points.push((*t, name));
                    }
                    points.sort_by_key(|p| p.0);
                }
                for w in points.windows(2) {
                    let gap = (w[1].0 - w[0].0).as_secs_f64() * 1e3;
                    let ph = phase_of(w[0].0);
                    let label = format!("{}→{}", w[0].1, w[1].1);
                    gaps.push((gap, ph, label.clone()));
                    let e = worst.entry(ph).or_insert((0.0, String::new()));
                    if gap > e.0 {
                        *e = (gap, label);
                    }
                }
            }
            gaps.sort_by(|a, b| b.0.total_cmp(&a.0));
            let span = |a: &str, b: &str| {
                let t = |n: &str| marks.iter().find(|m| m.1 == n).unwrap().0;
                (t(b) - t(a)).as_secs_f64() * 1e3
            };
            let worst_s: Vec<String> = worst
                .iter()
                .map(|(ph, (g, l))| format!("\"{ph}\":{{\"gap_ms\":{g:.2},\"between\":\"{l}\"}}"))
                .collect();
            let top: Vec<String> = gaps
                .iter()
                .take(12)
                .map(|(g, ph, l)| format!("[{g:.2},\"{ph}\",\"{l}\"]"))
                .collect();
            println!(
                "{{{head},\"points\":{},\"iterations\":{},\"escalated\":{},\"phase_ms\":{{\"design\":{:.1},\"setup\":{:.1},\"solve\":{:.1}}},\"worst\":{{{}}},\"top\":[{}]}}",
                log.len(), r.iterations, solver.has_escalated(), span("design", "setup"), span("setup", "solve"), span("solve", "returned"),
                worst_s.join(","), top.join(",")
            );
        }
        "stop" => {
            let at = Duration::from_secs_f64(args[5].parse::<f64>().unwrap() / 1e3);
            let start = Instant::now();
            let raised = Arc::new(std::sync::Mutex::new(None));
            {
                let raised = raised.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(at.saturating_sub(start.elapsed()));
                    let ph = RUNNING.load(Ordering::SeqCst);
                    *raised.lock().unwrap() = Some((Instant::now(), ph));
                    stop_probe::raise();
                });
            }
            let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
                RUNNING.store(1, Ordering::SeqCst);
                let d = design(&levels, &slopes);
                RUNNING.store(2, Ordering::SeqCst);
                let solver = Solver::new(d, None, &cfg).expect("setup");
                RUNNING.store(3, Ordering::SeqCst);
                let r = solver.solve(&y, &opts).expect("solve");
                RUNNING.store(4, Ordering::SeqCst);
                r.iterations
            }));
            let returned = Instant::now();
            let stopped = match &outcome {
                Ok(_) => false,
                Err(payload) if payload.is::<stop_probe::Stopped>() => true,
                Err(_) => panic::resume_unwind(outcome.unwrap_err()),
            };
            // Let the raiser finish if the run ended first.
            while raised.lock().unwrap().is_none() && start.elapsed() < at + Duration::from_secs(5)
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            let (raise_at, ph) = raised.lock().unwrap().unwrap_or((returned, 4));
            let latency = match stopped {
                true => (returned - raise_at).as_secs_f64() * 1e3,
                false => f64::NAN,
            };
            let seen = stop_probe::seen();
            let to_seen = seen.map_or(f64::NAN, |(t, _)| {
                (t.saturating_duration_since(raise_at)).as_secs_f64() * 1e3
            });
            println!(
                "{{{head},\"stop_at_ms\":{:.1},\"phase\":\"{}\",\"stopped\":{stopped},\"latency_ms\":{latency:.3},\"to_first_point_ms\":{to_seen:.3},\"seen_at\":\"{}\",\"total_ms\":{:.1}}}",
                at.as_secs_f64() * 1e3,
                NAMES[ph as usize],
                seen.map_or("", |s| s.1),
                (returned - start).as_secs_f64() * 1e3
            );
        }
        other => panic!("mode {other}"),
    }
}
