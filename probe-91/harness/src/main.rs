//! Prototype for inflight#91 only.
//!
//! `harness <mode> <case> <threads> <precond> [stop_at_ms]`, one JSON line on stdout.
//! - `time`: design, setup and solve timed, with instructions, peak bytes and a checksum over the
//!   bits of `x` and `demeaned`. With the `proto` feature, `LOG=warn|info|debug|trace` hears the
//!   call through a log whose sink formats every record and drops it; unset, no listener.
//! - `stop` (proto): a flag raised `stop_at_ms` after design starts; the time from the raise to
//!   the call's return, and the phase it was raised in.
//! - `trace` (proto): every check recorded; per phase, the longest stretch a thread spent
//!   between two checks.
//! - case: `difficult:<rows>`, `random:<rows>`, `slopes:<rows>`; precond: `schwarz` or `default`.
#![allow(unsafe_code)]

mod peak;

use std::time::Instant;

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use within::config::{LsmrOptions, PreconditionerConfig};
use within::{Design, Effect};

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

fn p(p: &Phase) -> String {
    format!(
        "{{\"wall_s\":{:.5},\"instructions\":{},\"peak_bytes\":{}}}",
        p.wall_s, p.instructions, p.peak_bytes
    )
}

#[cfg(feature = "proto")]
mod proto {
    use std::collections::BTreeMap;
    use std::ops::ControlFlow;
    use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use inflight::log::{Log, Record, Sink};
    use inflight::{Control, Flag, Interrupt, Interruption, Level, Listen};
    use within::{Solver, Step};

    use super::*;

    /// Formats every record, as a handler would, and drops it.
    pub struct Discard(pub Option<Level>, pub AtomicU64);

    impl Sink for Discard {
        fn threshold(&self) -> Option<Level> {
            self.0
        }
        fn record(&self, record: Record) {
            let line = record.to_string();
            self.1.fetch_add(line.len() as u64, Ordering::Relaxed);
            if std::env::var_os("PRINT").is_some() {
                eprintln!("{line}");
            }
        }
    }

    pub fn level() -> Option<Level> {
        match std::env::var("LOG").as_deref() {
            Ok("warn") => Some(Level::Warn),
            Ok("info") => Some(Level::Info),
            Ok("debug") => Some(Level::Debug),
            Ok("trace") => Some(Level::Trace),
            _ => None,
        }
    }

    pub fn time(case: &str, precond: &str, head: &str) {
        let (levels, slopes, y) = panel(case);
        let (cfg, opts) = (config(precond), lsmr());
        let sink = Discard(level(), AtomicU64::new(0));
        let log = Log::new(&sink);
        let listen: &dyn Listen<Step> = match (&log, sink.0) {
            (Some(log), Some(_)) => log,
            _ => &(),
        };
        let control = Control::listening(listen);
        let (d, pd) = phase(|| design(&levels, &slopes));
        let (solver, ps) = phase(|| Solver::new_with(d, None, &cfg, control).expect("setup"));
        let (r, pv) = phase(|| solver.solve_with(&y, &opts, control).expect("solve"));
        let sum = checksum(r.x.iter().chain(&r.demeaned).copied());
        println!(
            "{{{head},\"checksum\":\"{sum:016x}\",\"iterations\":{},\"converged\":{},\"escalated\":{},\"log_bytes\":{},\"phases\":{{\"design\":{},\"setup\":{},\"solve\":{}}}}}",
            r.iterations, r.converged, solver.has_escalated(), sink.1.load(Ordering::Relaxed), p(&pd), p(&ps), p(&pv)
        );
    }

    // The phase now running: 0 none, 1 design, 2 setup, 3 solve, 4 returned.
    static RUNNING: AtomicU8 = AtomicU8::new(0);
    const NAMES: [&str; 5] = ["none", "design", "setup", "solve", "returned"];

    pub fn stop(case: &str, precond: &str, head: &str, at_ms: f64) {
        let (levels, slopes, y) = panel(case);
        let (cfg, opts) = (config(precond), lsmr());
        let at = Duration::from_secs_f64(at_ms / 1e3);
        let flag = Arc::new(Flag::new());
        let start = Instant::now();
        let raised = Arc::new(Mutex::new(None));
        {
            let (raised, flag) = (raised.clone(), flag.clone());
            std::thread::spawn(move || {
                std::thread::sleep(at.saturating_sub(start.elapsed()));
                let ph = RUNNING.load(Ordering::SeqCst);
                *raised.lock().unwrap() = Some((Instant::now(), ph));
                flag.raise(Interruption::Requested);
            });
        }
        let control = Control::new(&*flag, &());
        let stopped = (|| {
            RUNNING.store(1, Ordering::SeqCst);
            let d = design(&levels, &slopes);
            RUNNING.store(2, Ordering::SeqCst);
            let solver = match Solver::new_with(d, None, &cfg, control) {
                Err(within::BuildError::Interrupted(_)) => return true,
                other => other.expect("setup"),
            };
            RUNNING.store(3, Ordering::SeqCst);
            let r = solver.solve_with(&y, &opts, control);
            RUNNING.store(4, Ordering::SeqCst);
            match r {
                Ok(_) => false,
                Err(e) if inflight::Interrupting::interruption(&e).is_some() => true,
                Err(e) => panic!("solve: {e}"),
            }
        })();
        let returned = Instant::now();
        while raised.lock().unwrap().is_none() && start.elapsed() < at + Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let (raise_at, ph) = raised.lock().unwrap().unwrap_or((returned, 4));
        let latency = match stopped {
            true => (returned - raise_at).as_secs_f64() * 1e3,
            false => f64::NAN,
        };
        println!(
            "{{{head},\"stop_at_ms\":{:.1},\"phase\":\"{}\",\"stopped\":{stopped},\"latency_ms\":{latency:.3},\"total_ms\":{:.1}}}",
            at.as_secs_f64() * 1e3,
            NAMES[ph as usize],
            (returned - start).as_secs_f64() * 1e3
        );
    }

    /// Records each check: its thread and instant.
    struct Recorder(Mutex<Vec<(std::thread::ThreadId, Instant)>>);

    impl Interrupt for Recorder {
        fn check(&self) -> ControlFlow<Interruption> {
            let now = Instant::now();
            self.0.lock().unwrap().push((std::thread::current().id(), now));
            ControlFlow::Continue(())
        }
    }

    pub fn trace(case: &str, precond: &str, head: &str) {
        let (levels, slopes, y) = panel(case);
        let (cfg, opts) = (config(precond), lsmr());
        let recorder = Recorder(Mutex::new(Vec::new()));
        let control = Control::new(&recorder, &());
        let mark0 = Instant::now();
        let d = design(&levels, &slopes);
        let mark1 = Instant::now();
        let solver = Solver::new_with(d, None, &cfg, control).expect("setup");
        let mark2 = Instant::now();
        let r = solver.solve_with(&y, &opts, control).expect("solve");
        let mark3 = Instant::now();
        std::hint::black_box(&r);
        let marks = [(mark0, "design"), (mark1, "setup"), (mark2, "solve"), (mark3, "returned")];
        let log = recorder.0.into_inner().unwrap();
        let caller = std::thread::current().id();
        let phase_of = |at: Instant| marks.iter().rev().find(|(t, _)| *t <= at).map_or("none", |m| m.1);
        let mut by_thread: BTreeMap<String, Vec<Instant>> = BTreeMap::new();
        for (thread, at) in &log {
            by_thread.entry(format!("{thread:?}")).or_default().push(*at);
        }
        // The caller's stretches also run from each phase's start and to its end.
        by_thread
            .entry(format!("{caller:?}"))
            .or_default()
            .extend(marks.iter().map(|m| m.0));
        let mut worst: BTreeMap<&str, f64> = BTreeMap::new();
        for points in by_thread.values_mut() {
            points.sort();
            for w in points.windows(2) {
                let gap = (w[1] - w[0]).as_secs_f64() * 1e3;
                let e = worst.entry(phase_of(w[0])).or_insert(0.0);
                *e = e.max(gap);
            }
        }
        let span = |a: usize| (marks[a + 1].0 - marks[a].0).as_secs_f64() * 1e3;
        let worst: Vec<String> = worst.iter().map(|(ph, g)| format!("\"{ph}\":{g:.2}")).collect();
        println!(
            "{{{head},\"checks\":{},\"phase_ms\":{{\"design\":{:.1},\"setup\":{:.1},\"solve\":{:.1}}},\"worst_gap_ms\":{{{}}}}}",
            log.len(), span(0), span(1), span(2), worst.join(",")
        );
    }
}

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
    let head = format!(
        "\"case\":\"{case}/{precond}\",\"threads\":{threads},\"arm\":\"{}\",\"load\":{:.2}",
        std::env::var("ARM").unwrap_or_default(),
        load()
    );
    #[cfg(feature = "proto")]
    match mode.as_str() {
        "time" => proto::time(case, precond, &head),
        "stop" => proto::stop(case, precond, &head, args[5].parse().unwrap()),
        "trace" => proto::trace(case, precond, &head),
        other => panic!("mode {other}"),
    }
    #[cfg(not(feature = "proto"))]
    {
        assert_eq!(mode, "time", "main's harness only times");
        let (levels, slopes, y) = panel(case);
        let (cfg, opts) = (config(precond), lsmr());
        let (d, pd) = phase(|| design(&levels, &slopes));
        let (solver, ps) = phase(|| within::Solver::new(d, None, &cfg).expect("setup"));
        let (r, pv) = phase(|| solver.solve(&y, &opts).expect("solve"));
        let sum = checksum(r.x.iter().chain(&r.demeaned).copied());
        println!(
            "{{{head},\"checksum\":\"{sum:016x}\",\"iterations\":{},\"converged\":{},\"escalated\":{},\"log_bytes\":0,\"phases\":{{\"design\":{},\"setup\":{},\"solve\":{}}}}}",
            r.iterations, r.converged, solver.has_escalated(), p(&pd), p(&ps), p(&pv)
        );
    }
}
