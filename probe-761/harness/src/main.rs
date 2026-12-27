//! Prototype for within#761 only, from inflight#91's harness.
//!
//! `harness-761 <time|stop|gaps> <case> <threads> <precond> [stop_at_ms]`, one JSON line on stdout.
//! - case: `difficult:<rows>:<columns>`, `random:..`, `slopes:..` at tol 1e-6, or
//!   `hard:<panel>:<batch|single>` read from `$HARD` at tol 1e-8; precond `schwarz` or `default`.
//! - `time`: design, setup and solve, each with wall time, instructions and peak bytes, and a
//!   checksum over the bits of every `x` and `demeaned`. With `proto`, `LOG=warn|info|debug|trace`
//!   hears the call through a log whose sink formats every record and drops it.
//! - `stop` (proto): a flag raised `stop_at_ms` after the setup starts; the time from the raise to
//!   the call's return, and the phase it was raised in.
//! - `gaps` (proto, 1 thread): never stopped; the longest times between two checks, each with where
//!   the first and the second were asked. The longest is the longest a stop can wait.
#![allow(unsafe_code)]

mod peak;

use std::time::Instant;

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use within::config::{LsmrOptions, PreconditionerConfig};
use within::{Design, Effect, WithinError};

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

struct Problem {
    levels: Vec<Vec<u32>>,
    slopes: Vec<Vec<Vec<f64>>>,
    ys: Vec<Vec<f64>>,
    weights: Option<Vec<f64>>,
    /// Each column in a call of its own.
    single: bool,
    tol: f64,
}

fn read<const N: usize, T>(path: &str, of: fn([u8; N]) -> T) -> Option<Vec<T>> {
    let bytes = std::fs::read(path).ok()?;
    let values = bytes.chunks_exact(N).map(|b| of(b.try_into().unwrap()));
    Some(values.collect())
}

fn hard(panel: &str, single: bool) -> Problem {
    let dir = format!("{}/{panel}", std::env::var("HARD").expect("HARD"));
    let f64s = |name: String| read(&format!("{dir}/{name}.f64"), f64::from_le_bytes);
    let slopes = |p: &str| (0..).map_while(|k| f64s(format!("{p}{k}"))).collect();
    let codes = |t| read(&format!("{dir}/codes{t}.u32"), u32::from_le_bytes).expect("codes");
    let levels: Vec<Vec<u32>> = (0..3).map(codes).collect();
    let n = levels[0].len();
    Problem {
        slopes: vec![slopes("wslope"), slopes("fslope"), vec![]],
        ys: f64s("ys".into())
            .expect("ys")
            .chunks(n)
            .map(<[f64]>::to_vec)
            .collect(),
        weights: f64s("weights".into()),
        levels,
        single,
        tol: 1e-8,
    }
}

fn problem(case: &str) -> Problem {
    let [kind, size, columns] = case.split(':').collect::<Vec<_>>()[..] else {
        panic!("case kind:rows:columns")
    };
    if kind == "hard" {
        return hard(size, columns == "single");
    }
    let (n, k): (usize, usize) = (size.parse().unwrap(), columns.parse().unwrap());
    let mut rng = SmallRng::seed_from_u64(42);
    let years = 10;
    let firms = (n / years / 23).max(1);
    let firm = |i: usize, rng: &mut SmallRng| match kind {
        "difficult" => i % firms,
        _ => rng.random_range(0..firms),
    };
    let levels = vec![
        (0..n).map(|i| (i / years) as u32).collect(),
        (0..n).map(|i| firm(i, &mut rng) as u32).collect(),
        (0..n).map(|i| (i % years) as u32).collect(),
    ];
    let mut slopes = vec![Vec::new(), Vec::new(), Vec::new()];
    if kind == "slopes" {
        slopes[0].push(
            (0..n)
                .map(|i| (i % years) as f64 + (i / years % 7) as f64)
                .collect(),
        );
    }
    let ys = (0..k).map(|_| (0..n).map(|_| rng.random_range(-1.0..1.0)).collect());
    Problem {
        ys: ys.collect(),
        levels,
        slopes,
        weights: None,
        single: k == 1,
        tol: 1e-6,
    }
}

fn design(p: &Problem) -> Design<'_> {
    let terms = p.levels.iter().zip(&p.slopes);
    Design::new(terms.map(|(l, s)| {
        Effect::new(&l[..], true, s.iter().map(|c| c.as_slice())).expect("valid effect")
    }))
    .expect("valid design")
}

fn config(precond: &str) -> PreconditionerConfig {
    match precond {
        "schwarz" => PreconditionerConfig::Schwarz(within::Schwarz::default()),
        "default" => PreconditionerConfig::default(),
        other => panic!("precond {other}"),
    }
}

/// What a solve hands back: its `x` and `demeaned` values, iterations, and columns converged.
type Solved = (Vec<Vec<f64>>, Vec<usize>, usize);

fn solve_all(
    p: &Problem,
    one: impl Fn(&[f64], &LsmrOptions) -> Result<within::SolveResult, WithinError>,
    batch: impl Fn(&[&[f64]], &LsmrOptions) -> Result<within::BatchSolveResult, WithinError>,
) -> Result<Solved, WithinError> {
    let opts = LsmrOptions {
        tol: p.tol,
        maxiter: 20_000,
        ..Default::default()
    };
    let (mut values, mut iterations, mut converged) = (vec![], vec![], 0);
    if p.single {
        for y in &p.ys {
            let r = one(y, &opts)?;
            values.extend([r.x, r.demeaned]);
            iterations.push(r.iterations);
            converged += usize::from(r.converged);
        }
    } else {
        let ys: Vec<&[f64]> = p.ys.iter().map(Vec::as_slice).collect();
        let r = batch(&ys, &opts)?;
        converged = r.converged.iter().filter(|&&c| c).count();
        iterations = r.iterations;
        values.extend([r.x, r.demeaned]);
    }
    Ok((values, iterations, converged))
}

fn json(p: &Phase) -> String {
    format!(
        "{{\"wall_s\":{:.5},\"instructions\":{},\"peak_bytes\":{}}}",
        p.wall_s, p.instructions, p.peak_bytes
    )
}

fn print(head: &str, (values, iterations, converged): Solved, log_bytes: u64, phases: [Phase; 3]) {
    let bits = values.iter().flatten().map(|v| v.to_bits());
    let sum = bits.fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ b).wrapping_mul(0x100_0000_01b3)
    });
    let [d, s, v] = phases.map(|p| json(&p));
    println!("{{{head},\"checksum\":\"{sum:016x}\",\"iterations\":{iterations:?},\"converged\":{converged},\"log_bytes\":{log_bytes},\"phases\":{{\"design\":{d},\"setup\":{s},\"solve\":{v}}}}}");
}

#[cfg(feature = "proto")]
mod proto {
    use std::backtrace::Backtrace;
    use std::ops::ControlFlow;
    use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::SeqCst};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use inflight::log::{Log, Record, Sink};
    use inflight::{Control, Flag, Interrupt, Interrupting, Interruption, Level, Listen};
    use within::{Solver, Step};

    use super::*;

    /// Formats every record, as a handler would, and drops it.
    struct Discard(AtomicU64);

    impl Sink for Discard {
        fn record(&self, record: Record) {
            let line = record.to_string();
            self.0.fetch_add(line.len() as u64, SeqCst);
            if std::env::var_os("PRINT").is_some() {
                eprintln!("{line}");
            }
        }
    }

    pub fn time(p: &Problem, precond: &str, head: &str) {
        let level = match std::env::var("LOG").as_deref() {
            Ok("warn") => Some(Level::Warn),
            Ok("info") => Some(Level::Info),
            Ok("debug") => Some(Level::Debug),
            Ok("trace") => Some(Level::Trace),
            _ => None,
        };
        let sink = Arc::new(Discard(AtomicU64::new(0)));
        let log = level.map(|threshold| Log::new(sink.clone(), threshold, false));
        let listen: &dyn Listen<Step> = match &log {
            Some(log) => log,
            None => &(),
        };
        let control = Control::listening(listen);
        let (cfg, w) = (config(precond), p.weights.as_deref());
        let (d, pd) = phase(|| design(p));
        let (solver, ps) = phase(|| Solver::new_with(d, w, &cfg, control).expect("setup"));
        let (r, pv) = phase(|| {
            solve_all(
                p,
                |y, o| solver.solve_with(y, o, control),
                |ys, o| solver.solve_batch_with(ys, o, control),
            )
            .expect("solve")
        });
        print(head, r, sink.0.load(SeqCst), [pd, ps, pv]);
    }

    struct Gaps(
        Mutex<(Instant, Backtrace, Vec<(f64, f64, String)>)>,
        Instant,
    );

    impl Gaps {
        fn asked(&self) {
            let mut last = self.0.lock().unwrap();
            let gap = last.0.elapsed().as_secs_f64() * 1e3;
            let here = Backtrace::force_capture();
            if gap > 5.0 {
                let at = (last.0 - self.1).as_secs_f64() * 1e3;
                let sites = format!("{}  ->  {}", site(&last.1), site(&here));
                last.2.push((gap, at, sites));
            }
            last.1 = here;
            last.0 = Instant::now();
        }
    }

    impl Interrupt for Gaps {
        fn check(&self) -> ControlFlow<Interruption> {
            self.asked();
            ControlFlow::Continue(())
        }
    }

    /// The innermost lines of within's and schwarz-precond's own code.
    fn site(trace: &Backtrace) -> String {
        let text = trace.to_string();
        let ours = text
            .lines()
            .filter_map(|l| l.split_once("crates/").map(|(_, l)| l));
        let skip = |l: &&str| !l.contains("harness") && !l.contains("watch.rs");
        ours.filter(skip).take(4).collect::<Vec<_>>().join(" < ")
    }

    pub fn gaps(p: &Problem, precond: &str, head: &str) {
        let (cfg, d) = (config(precond), design(p));
        let start = Instant::now();
        let gaps = Gaps(
            Mutex::new((start, Backtrace::force_capture(), vec![])),
            start,
        );
        let control = Control::new(&gaps, &());
        let solver = Solver::new_with(d, p.weights.as_deref(), &cfg, control).expect("setup");
        let one = |y: &[f64], o: &LsmrOptions| solver.solve_with(y, o, control);
        solve_all(p, one, |ys, o| solver.solve_batch_with(ys, o, control)).expect("solve");
        gaps.asked();
        println!("{{{head}}} {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
        let mut found = gaps.0.into_inner().unwrap().2;
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (gap, at, sites) in found.iter().take(30) {
            println!("{gap:7.1} ms at {at:6.0}: {sites}");
        }
    }

    pub fn stop(p: &Problem, precond: &str, head: &str, at_ms: f64) {
        // 0 setup, 1 solve, 2 returned.
        static RUNNING: AtomicU8 = AtomicU8::new(0);
        let (cfg, d) = (config(precond), design(p));
        let at = Duration::from_secs_f64(at_ms / 1e3);
        let (flag, raised) = (Arc::new(Flag::new()), Arc::new(Mutex::new(None)));
        let start = Instant::now();
        let raiser = {
            let (raised, flag) = (raised.clone(), flag.clone());
            std::thread::spawn(move || {
                std::thread::sleep(at.saturating_sub(start.elapsed()));
                *raised.lock().unwrap() = Some((Instant::now(), RUNNING.load(SeqCst)));
                flag.raise(Interruption::Requested);
            })
        };
        let control = Control::new(&*flag, &());
        let run = || {
            let solver = Solver::new_with(d, p.weights.as_deref(), &cfg, control)?;
            RUNNING.store(1, SeqCst);
            solve_all(
                p,
                |y, o| solver.solve_with(y, o, control),
                |ys, o| solver.solve_batch_with(ys, o, control),
            )
        };
        let result = run();
        let returned = Instant::now();
        RUNNING.store(2, SeqCst);
        let stopped = match result {
            Ok(_) => false,
            Err(e) if e.interruption().is_some() => true,
            Err(e) => panic!("{e}"),
        };
        raiser.join().unwrap();
        let (raise_at, ph) = raised.lock().unwrap().expect("raised");
        let latency = if stopped {
            (returned - raise_at).as_secs_f64() * 1e3
        } else {
            -1.0
        };
        println!(
            "{{{head},\"stop_at_ms\":{at_ms:.1},\"phase\":\"{}\",\"stopped\":{stopped},\"latency_ms\":{latency:.3},\"total_ms\":{:.1}}}",
            ["setup", "solve", "returned"][ph as usize],
            (returned - start).as_secs_f64() * 1e3
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mode, case, threads, precond) = (&args[1], &args[2], &args[3], &args[4]);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.parse().unwrap())
        .build_global()
        .unwrap();
    let head = format!(
        "\"case\":\"{case}/{precond}\",\"threads\":{threads},\"arm\":\"{}\",\"load\":{:.2}",
        std::env::var("ARM").unwrap_or_default(),
        load()
    );
    let p = problem(case);
    #[cfg(feature = "proto")]
    match mode.as_str() {
        "time" => proto::time(&p, precond, &head),
        "stop" => proto::stop(&p, precond, &head, args[5].parse().unwrap()),
        "gaps" => proto::gaps(&p, precond, &head),
        other => panic!("mode {other}"),
    }
    #[cfg(not(feature = "proto"))]
    {
        assert_eq!(mode, "time", "main's harness only times");
        let (cfg, w) = (config(precond), p.weights.as_deref());
        let (d, pd) = phase(|| design(&p));
        let (solver, ps) = phase(|| within::Solver::new(d, w, &cfg).expect("setup"));
        let (r, pv) = phase(|| {
            solve_all(
                &p,
                |y, o| solver.solve(y, o),
                |ys, o| solver.solve_batch(ys, o),
            )
            .expect("solve")
        });
        print(&head, r, 0, [pd, ps, pv]);
    }
}
