//! A solve returns the same bits at any thread count, run after run (#472).

use inflight::parallel::testing::{assert_pool_independent, in_pool};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rstest::{fixture, rstest};
use within::{
    BuildWarning, CoarseDecline, Design, Effect, LocalSolverConfig, LsmrOptions,
    PreconditionerConfig, Rung, Solver, Staleness,
};

#[path = "common/orchestrate_helpers.rs"]
mod common;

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

const WORKERS: u32 = 40_000;
const SPELL: usize = 3;
const FIRMS: u32 = 2_000;
// 4 rows per region and 60 per firm: below and above the 12 rows per level that split by row.
const REGIONS: u32 = 30_000;

/// 120k rows and 74k coefficients: both exceed the length below which a sum runs on one thread.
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

/// Everything a caller reads off a batch solve, floats as bits.
#[derive(PartialEq, Eq)]
struct Fingerprint {
    x: Vec<u64>,
    demeaned: Vec<u64>,
    residual: Vec<u64>,
    iterations: Vec<usize>,
    converged: Vec<bool>,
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

    /// Worker and firm with tenure each, and region: the rows glue `Coarse`'s rigid components.
    fn sloped_design(&self) -> Design<'_> {
        Design::new([
            Effect::new(&self.worker, true, [&self.tenure[..]]).expect("worker"),
            Effect::new(&self.firm, true, [&self.tenure[..]]).expect("firm"),
            Effect::new(&self.region, true, []).expect("region"),
        ])
        .expect("design")
    }

    fn solver(&self, precond: &PreconditionerConfig, weighted: bool) -> Solver<'_> {
        let weights = weighted.then_some(&self.weights[..]);
        Solver::new(self.design(), weights, precond).expect("solver")
    }

    fn fingerprint(&self, solver: &Solver<'_>) -> Fingerprint {
        let lsmr = LsmrOptions {
            tol: 1e-6,
            maxiter: 200,
            local_size: None,
        };
        let r = solver
            .solve_batch(&self.ys.each_ref().map(Vec::as_slice), &lsmr)
            .expect("solve");
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect();
        Fingerprint {
            x: bits(&r.x),
            demeaned: bits(&r.demeaned),
            residual: bits(&r.residual),
            iterations: r.iterations,
            converged: r.converged,
        }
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
    let adaptive = matches!(precond, PreconditionerConfig::Adaptive { .. });
    assert_pool_independent(|| panel.fingerprint(&panel.solver(&precond, weighted)));
    // A solver built at 1 thread is solved again in every pool, but Adaptive's: its second solve
    // starts from the Schwarz its first one built (#370).
    let solver = in_pool(1, || panel.solver(&precond, weighted));
    match adaptive {
        true => drop(in_pool(1, || panel.fingerprint(&solver))),
        false => drop(assert_pool_independent(|| panel.fingerprint(&solver))),
    }
    assert_eq!(
        solver.has_escalated(),
        adaptive,
        "only the weighted ladder reaches its Schwarz build"
    );
}

const RING_FIRMS: u32 = 200;
const RING_SPELL: u32 = 40;

/// A ring of firms, each with two stayers of `RING_SPELL` rows and a mover with `RING_SPELL` rows
/// there and one at the next: 24,200 rows whose spells glue each firm rigidly.
fn ring() -> Panel {
    let mut rng = SmallRng::seed_from_u64(626);
    let (mut worker, mut firm, mut region) = (vec![], vec![], vec![]);
    for f in 0..RING_FIRMS {
        for w in 3 * f..3 * f + 3 {
            for t in 0..RING_SPELL + u32::from(w % 3 == 2) {
                worker.push(w);
                firm.push(if t < RING_SPELL {
                    f
                } else {
                    (f + 1) % RING_FIRMS
                });
                region.push(t % 7);
            }
        }
    }
    let n = worker.len();
    let mut draw =
        |lo: f64, hi: f64| -> Vec<f64> { (0..n).map(|_| rng.random_range(lo..hi)).collect() };
    Panel {
        worker,
        firm,
        tenure: draw(-0.5, 0.5),
        region,
        ys: [draw(-1.0, 1.0), draw(-1.0, 1.0)],
        weights: draw(0.1, 2.0),
    }
}

/// On the ring, weighted, a solve with the coarse correction returns the same bits in every pool:
/// `Coarse` from construction, and `Adaptive` climbing to it, each of the batch's responses up
/// its own ladder.
#[rstest]
#[case::fixed(PreconditionerConfig::Coarse { local_solver: LocalSolverConfig::default() })]
#[case::climbed(eager_adaptive())]
fn a_coarse_solve_returns_the_same_bits_at_any_thread_count(#[case] config: PreconditionerConfig) {
    let ring = ring();
    assert_pool_independent(|| {
        let weights = Some(&ring.weights[..]);
        let solver = Solver::new(ring.sloped_design(), weights, &config).expect("solver");
        let fingerprint = ring.fingerprint(&solver);
        assert_eq!(solver.rung(), Some(Rung::Coarse));
        fingerprint
    });
}

/// On the ring's intercepts the coarse space declines: each response of the batch, stalled on
/// Schwarz, goes on with its pass whatever its siblings settled, to the same bits in every pool.
#[test]
fn a_declined_climb_returns_the_same_bits_at_any_thread_count() {
    let ring = ring();
    let fixed = PreconditionerConfig::Coarse {
        local_solver: LocalSolverConfig::default(),
    };
    let fixed = Solver::new(ring.design(), None, &fixed).expect("solver");
    // Declined in the build, not unoffered: the climb's rung is then built at Schwarz's stall.
    assert!(matches!(
        fixed.warnings(),
        [BuildWarning::CoarseDeclined { reason }] if *reason != CoarseDecline::NoAnchorTerm
    ));
    assert_pool_independent(|| {
        let solver = Solver::new(ring.design(), None, eager_adaptive()).expect("solver");
        let fingerprint = ring.fingerprint(&solver);
        assert_eq!(solver.rung(), Some(Rung::Schwarz));
        fingerprint
    });
}
