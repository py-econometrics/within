//! A solve returns the same bits at any thread count, run after run (#472).

use inflight::parallel::testing::{assert_pool_independent, in_pool};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rstest::{fixture, rstest};
use within::{Design, Effect, LsmrOptions, PreconditionerConfig, Solution, Solver, Staleness};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::quiet;

/// Worker + firm with a slope + region, rows in no term's order: the design sorts them by the worker,
/// its sort term, before it solves, and both unsorted level reductions run.
struct Panel {
    worker: Vec<u32>,
    firm: Vec<u32>,
    tenure: Vec<f64>,
    region: Vec<u32>,
    ys: [Vec<f64>; 2],
    weights: Vec<f64>,
}

// Above 2^16, the most keys inflight groups in one pass: the worker's rows are grouped in two
// passes, whose inner chunks follow the threads.
const WORKERS: u32 = 66_000;
const SPELL: usize = 2;
const FIRMS: u32 = 2_000;
// 8.8 rows per region and 66 per firm: below and above the 12 rows per level that split by row.
const REGIONS: u32 = 15_000;

/// 132k rows and 85k coefficients: both exceed the length below which a sum runs on one thread.
/// Order matters on it: with the firm's per-level sum cut into one leaf per thread, every case fails
/// at 2 threads.
#[fixture]
#[once]
fn panel() -> Panel {
    let mut rng = SmallRng::seed_from_u64(472);
    let n = WORKERS as usize * SPELL;
    let mut firm = Vec::with_capacity(n);
    for _ in 0..WORKERS {
        let (from, to) = (rng.random_range(0..FIRMS), rng.random_range(0..FIRMS));
        let moves_at = rng.random_range(1..=SPELL);
        firm.extend((0..SPELL).map(|t| if t < moves_at { from } else { to }));
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.shuffle(&mut rng);
    let mut draw =
        |lo: f64, hi: f64| -> Vec<f64> { (0..n).map(|_| rng.random_range(lo..hi)).collect() };
    Panel {
        worker: order.iter().map(|&i| (i / SPELL) as u32).collect(),
        firm: order.iter().map(|&i| firm[i]).collect(),
        tenure: draw(-0.5, 0.5),
        region: order
            .iter()
            .map(|&i| (i as u32 * 7_919) % REGIONS)
            .collect(),
        ys: [draw(-1.0, 1.0), draw(-1.0, 1.0)],
        weights: draw(0.1, 2.0),
    }
}

/// Everything a caller reads off a solution, floats as bits.
#[derive(PartialEq, Eq)]
struct Fingerprint {
    x: Vec<u64>,
    demeaned: Vec<u64>,
    normal_eq_residual: u64,
    iterations: usize,
    stop: String,
}

impl Panel {
    fn design(&self) -> Design<'_> {
        Design::new([
            Effect::new(&self.worker, true, []).expect("worker"),
            Effect::new(&self.firm, true, [&self.tenure[..]]).expect("firm"),
            Effect::new(&self.region, true, []).expect("region"),
        ])
        .expect("design")
    }

    fn solver(&self, precond: &PreconditionerConfig, weighted: bool) -> Solver<'_> {
        let weights = weighted.then_some(&self.weights[..]);
        Solver::new(self.design(), weights, precond, quiet()).expect("solver")
    }

    fn fingerprint(&self, solver: &Solver<'_>) -> Vec<Fingerprint> {
        let lsmr = LsmrOptions {
            tol: 1e-6,
            // Enough: a sum cut by the thread count, in a level's sum, a level reduction or LSMR's
            // norms, fails every case by the third iteration, and so does the order of Schwarz's
            // sums the cases that build it.
            maxiter: 4,
            local_size: None,
        };
        let r = solver.solve(&self.ys, &lsmr, quiet()).expect("solve");
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect();
        let fingerprint = |s: &Solution| Fingerprint {
            x: bits(&s.x),
            demeaned: bits(&s.demeaned),
            normal_eq_residual: s.normal_eq_residual.to_bits(),
            iterations: s.iterations,
            stop: format!("{:?}", s.stop),
        };
        r.solutions.iter().map(fingerprint).collect()
    }
}

/// Escalates on the first stall, so the ladder reaches its Schwarz build on this panel.
fn eager_adaptive() -> PreconditionerConfig {
    PreconditionerConfig::Adaptive {
        stall: Staleness::try_new(1, 0.0).expect("valid staleness"),
        schwarz: within::Schwarz::default(),
    }
}

/// Off and the diagonal run different LSMR drivers; Adaptive builds a weighted Schwarz on a stall.
#[rstest]
#[case::off(PreconditionerConfig::Off, false)]
#[case::diagonal_weighted(PreconditionerConfig::Diagonal, true)]
#[case::additive(common::additive(), false)]
#[case::adaptive_weighted(eager_adaptive(), true)]
fn a_solve_returns_the_same_bits_at_any_thread_count(
    panel: &Panel,
    #[case] precond: PreconditionerConfig,
    #[case] weighted: bool,
) {
    let reference =
        assert_pool_independent(|| panel.fingerprint(&panel.solver(&precond, weighted)));
    // A solver carries nothing of the pool that built it.
    let solver = in_pool(1, || panel.solver(&precond, weighted));
    assert!(
        in_pool(8, || panel.fingerprint(&solver)) == reference,
        "built on 1 thread, solved on 8"
    );
    assert_eq!(
        solver.has_escalated(),
        matches!(precond, PreconditionerConfig::Adaptive { .. }),
        "only the weighted ladder reaches its Schwarz build"
    );
}
