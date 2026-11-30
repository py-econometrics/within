//! Probe for the factory prototype aai-institute/inflight#54: the 3-FE difficult panel (10 years
//! per worker, ~23 workers per firm, firms round-robin), rows shuffled by a fixed seed, through
//! design, a `Schwarz` setup and one solve. Per phase: seconds and peak bytes per observation (a
//! counting allocator, capacities). One JSON line per run goes to `--out`.
//!
//! `cargo run --release -p within --features probe --example probe_54 -- \
//!     --n 40000000 --schur approx|exact --label base --out results.jsonl`

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::Mutex;
use std::time::Instant;

use within::config::{LocalSolverConfig, LsmrOptions, PreconditionerConfig, SchurMode};
use within::{Design, Effect, Schwarz, Solver};

#[global_allocator]
static GLOBAL: probe_alloc::Counting = probe_alloc::Counting;

struct Log {
    clock: Instant,
    phases: Vec<(&'static str, f64, usize)>,
    notes: BTreeMap<(&'static str, usize), Vec<f64>>,
}

static LOG: Mutex<Option<Log>> = Mutex::new(None);

fn mark(name: &'static str) {
    let now = Instant::now();
    let (_, peak) = probe_alloc::read();
    let mut log = LOG.lock().unwrap();
    let log = log.as_mut().unwrap();
    log.phases
        .push((name, (now - log.clock).as_secs_f64(), peak));
    log.clock = now;
}

fn note(name: &'static str, tag: usize, secs: f64) {
    let mut log = LOG.lock().unwrap();
    let log = log.as_mut().unwrap();
    log.notes.entry((name, tag)).or_default().push(secs);
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// FNV-1a over the bits.
fn checksum(v: &[f64]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325, |h, x| {
        (h ^ x.to_bits()).wrapping_mul(0x100_0000_01b3)
    })
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = arg(&args, "--n").map_or(40_000_000, |s| s.parse().unwrap());
    let exact = arg(&args, "--schur").is_some_and(|s| s == "exact");
    let label = arg(&args, "--label").unwrap_or_else(|| "run".into());
    let out = arg(&args, "--out");
    let threads = rayon::current_num_threads();
    let hooks = || within::probe::Hooks { mark, note };
    within::probe::HOOKS.set(hooks()).ok().unwrap();
    approx_chol::probe::HOOKS
        .set(approx_chol::probe::Hooks { mark, note })
        .ok()
        .unwrap();

    let n_indiv = (n / 10).max(1);
    let n_firm = ((n_indiv as f64 / 23.0).round() as usize).max(1) as u32;
    let mut rng = 42u64;
    let mut rows: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        rows.swap(i, (splitmix(&mut rng) % (i as u64 + 1)) as usize);
    }
    let indiv: Vec<u32> = rows.iter().map(|&i| i / 10).collect();
    let year: Vec<u32> = rows.iter().map(|&i| i % 10).collect();
    let firm: Vec<u32> = rows.iter().map(|&i| i % n_firm).collect();
    let y: Vec<f64> = rows
        .iter()
        .map(|&i| {
            let mut s = u64::from(i) ^ 0x5555;
            (splitmix(&mut s) >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect();
    drop(rows);

    *LOG.lock().unwrap() = Some(Log {
        clock: Instant::now(),
        phases: Vec::new(),
        notes: BTreeMap::new(),
    });
    let input = probe_alloc::read().0;
    mark("start");
    let effects = [&indiv, &year, &firm].map(|c| Effect::new(c, true, []).unwrap());
    let design = Design::new(effects).unwrap();
    mark("design");
    let local_solver = LocalSolverConfig {
        schur: if exact {
            SchurMode::Exact
        } else {
            SchurMode::default()
        },
        ..LocalSolverConfig::default()
    };
    let precond = PreconditionerConfig::Schwarz(Schwarz { local_solver });
    let solver = Solver::new(design, None, precond).unwrap();
    mark("setup");
    let r = solver.solve(&y, &LsmrOptions::default()).unwrap();
    mark("solve");

    let log = LOG.lock().unwrap().take().unwrap();
    let per = |b: usize| b as f64 / n as f64;
    let mut json = format!(
        "{{\"label\":\"{label}\",\"n\":{n},\"schur\":\"{}\",\"threads\":{threads},\
         \"input_bpo\":{:.2},\"iters\":{},\"checksum\":\"{:016x}\",\"phases\":{{",
        if exact { "exact" } else { "approx" },
        per(input),
        r.iterations,
        checksum(&r.demeaned)
    );
    for (i, (name, secs, peak)) in log.phases.iter().enumerate() {
        let sep = if i == 0 { "" } else { "," };
        write!(json, "{sep}\"{name}\":[{secs:.5},{:.2}]", per(*peak)).unwrap();
    }
    json.push_str("},\"notes\":{");
    for (i, ((name, tag), secs)) in log.notes.iter().enumerate() {
        let sep = if i == 0 { "" } else { "," };
        let list: Vec<String> = secs.iter().map(|s| format!("{s:.5}")).collect();
        write!(json, "{sep}\"{name}/{tag}\":[{}]", list.join(",")).unwrap();
    }
    json.push_str("}}");
    eprintln!("{json}");
    if let Some(out) = out {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out)
            .unwrap();
        writeln!(f, "{json}").unwrap();
    }
}
