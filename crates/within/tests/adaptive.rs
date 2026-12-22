//! Behavior of the `Adaptive` (diagonal→Schwarz) preconditioner strategy (#260).

use rand::{rngs::SmallRng, RngExt, SeedableRng};
use rstest::rstest;
use within::{Design, LsmrOptions, PreconditionerConfig, SolveResult, Solver, Staleness};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::additive;

/// Escalates after any single non-vanishing contraction, so a handoff is deterministic.
fn eager_stall() -> Staleness {
    Staleness::try_new(1, 0.0).expect("valid staleness")
}

fn adaptive(stall: Staleness) -> PreconditionerConfig {
    PreconditionerConfig::Adaptive {
        stall,
        schwarz: within::Schwarz::default(),
    }
}

/// Tight enough that finishing on the diagonal costs visibly more iterations than a handoff.
fn tight() -> LsmrOptions {
    LsmrOptions {
        tol: 1e-10,
        maxiter: 5000,
        ..Default::default()
    }
}

/// Crossed workers/firms with periodic mobility: the diagonal needs enough iterations for a
/// re-probe or a lost handoff to be visible, and Schwarz converges in strictly fewer.
fn crossed_panel() -> Design<'static> {
    common::make_design(crossed_categories()).expect("design")
}

fn crossed_categories() -> Vec<Vec<u32>> {
    let n = 20_000;
    let workers: Vec<u32> = (0..n).map(|i| (i / 8) as u32).collect();
    let firms: Vec<u32> = (0..n)
        .map(|i| ((i / 8 + i % 8 * 977) % 500) as u32)
        .collect();
    vec![workers, firms]
}

#[rstest]
fn the_escalated_answer_matches_a_cold_additive_solve(#[values(false, true)] weighted: bool) {
    let cats = crossed_categories();
    let weights: Option<Vec<f64>> = weighted.then(|| {
        (0..cats[0].len())
            .map(|i| 0.5 + (i % 7) as f64 * 0.25)
            .collect()
    });
    let y = common::make_deterministic_y(&crossed_panel());

    let ladder =
        Solver::new(crossed_panel(), weights.as_deref(), adaptive(eager_stall())).expect("solver");
    let escalated = ladder.solve(&y, &tight()).expect("adaptive solve");
    let cold = Solver::new(crossed_panel(), weights.as_deref(), additive()).expect("solver");
    let reference = cold.solve(&y, &tight()).expect("additive solve");

    // Visible in the solver's lifecycle...
    assert!(ladder.has_escalated(), "eager stall must hand off");
    assert!(!cold.has_escalated());

    // ...invisible in the answer: the fitted values `Dx` agree with a cold Schwarz solve.
    // Raw coefficients agree only up to `null(D)` — a warm-started resume shares the unique
    // fitted values but its min-norm correction picks a different null-space representative.
    common::assert_converged(&escalated);
    common::assert_normal_equations_satisfied(&cats, weights.as_deref(), &y, &escalated, 1e-6);
    common::assert_solutions_close(&escalated.demeaned, &reference.demeaned, 1e-6);
}

#[test]
fn without_a_target_it_behaves_like_diagonal() {
    // A single factor has no cross-factor pair, so there is nothing to escalate to.
    let design = || common::make_design(vec![vec![0, 1, 2, 0, 1, 2]]).expect("design");
    let y = common::make_deterministic_y(&design());

    let solver = Solver::new(design(), None, adaptive(eager_stall())).expect("solver");
    // Settled at construction, so even the first solve is plain diagonal rather than a probe.
    assert_eq!(
        solver.preconditioner().expect("a base map").variant_name(),
        "Diagonal"
    );
    let first = solver.solve(&y, None).expect("first solve");
    let diagonal = Solver::new(design(), None, &PreconditionerConfig::Diagonal)
        .expect("solver")
        .solve(&y, None)
        .expect("diagonal solve");

    assert!(
        !solver.has_escalated(),
        "no factor-pair target means no escalation"
    );
    // No probe means no restart: the answer and the iteration count match `Diagonal` outright.
    assert_eq!(first.iterations, diagonal.iterations);
    common::assert_solutions_close(&first.demeaned, &diagonal.demeaned, 1e-6);
}

/// The whole ladder shares the caller's budget: rung 2 gets what rung 1 left, and a stall on
/// the last permitted iteration leaves it nothing, so the map is not built at all.
#[rstest]
// Schwarz needs a few dozen iterations on the crossed panel, so what rung 1 leaves of 6 binds.
#[case::rung_two_gets_the_remainder(6, true)]
// The crossed panel's eager stall fires on iteration 2, so that is exactly the budget to grant.
#[case::a_final_iteration_stall_builds_nothing(2, false)]
fn the_ladder_spends_exactly_the_callers_budget(#[case] maxiter: usize, #[case] escalates: bool) {
    let y = common::make_deterministic_y(&crossed_panel());
    let budget = LsmrOptions {
        tol: 1e-14,
        maxiter,
        ..Default::default()
    };
    let solver = Solver::new(crossed_panel(), None, adaptive(eager_stall())).expect("solver");
    let result = solver.solve(&y, &budget).expect("solve");

    assert_eq!(solver.has_escalated(), escalates);
    assert!(
        !result.converged,
        "the budget must be too small to converge"
    );
    assert_eq!(
        result.iterations, maxiter,
        "the ladder must spend exactly the caller's budget"
    );
}

/// Once the map is built the ladder is over: later solves must cost exactly what a cold
/// Schwarz solver costs, not a fresh diagonal stall streak plus a handoff.
#[test]
fn later_solves_cost_the_same_as_a_cold_schwarz_solver() {
    let y = common::make_deterministic_y(&crossed_panel());

    // A wide window makes the wasted streak long, so a re-probe cannot hide in the noise.
    let stall = Staleness::try_new(8, 0.5).expect("valid staleness");
    let solver = Solver::new(crossed_panel(), None, adaptive(stall)).expect("solver");
    let escalating = solver.solve(&y, &tight()).expect("escalating solve");
    assert!(solver.has_escalated(), "the ladder must hand off");
    let later = solver.solve(&y, &tight()).expect("later solve");

    let cold = Solver::new(crossed_panel(), None, additive())
        .expect("solver")
        .solve(&y, &tight())
        .expect("cold schwarz solve");

    assert_eq!(
        later.iterations, cold.iterations,
        "a built ladder re-probed the diagonal: {} iterations vs a cold {}",
        later.iterations, cold.iterations
    );
    assert!(
        later.iterations < escalating.iterations,
        "the escalating solve should be the expensive one ({} vs {})",
        escalating.iterations,
        later.iterations
    );
}

/// A map taken before any solve, reused in memory or off the wire, escalates like its source.
#[rstest]
fn an_unescalated_map_reuses_as_the_ladder(#[values(false, true)] through_wire: bool) {
    let y = common::make_deterministic_y(&crossed_panel());
    let source = Solver::new(crossed_panel(), None, adaptive(eager_stall())).expect("solver");
    let taken = source.preconditioner().expect("a base map").clone();
    assert_eq!(taken.variant_name(), "Diagonal");
    assert_eq!(taken.config(), adaptive(eager_stall()));
    let taken = if through_wire {
        let bytes = postcard::to_stdvec(&taken).expect("serialize");
        postcard::from_bytes(&bytes).expect("deserialize")
    } else {
        taken
    };

    let reused = Solver::new(crossed_panel(), None, taken).expect("solver");
    let resumed = reused.solve(&y, &tight()).expect("reused solve");
    let original = source.solve(&y, &tight()).expect("source solve");

    assert!(
        reused.has_escalated(),
        "a reused ladder must still hand off"
    );
    assert_eq!(resumed.iterations, original.iterations);
    assert_eq!(resumed.demeaned, original.demeaned);
}

/// The batch builds once, between passes, and every stalled RHS resumes on the map; the build
/// is charged to that batch's `time_setup` and never again to a later one.
#[test]
fn every_batch_rhs_resumes_on_the_escalated_rung() {
    let y = common::make_deterministic_y(&crossed_panel());
    let ys: Vec<Vec<f64>> = (0..8)
        .map(|k| {
            y.iter()
                .enumerate()
                .map(|(i, v)| v * (1.0 + 0.1 * k as f64) + ((i * (k + 1)) as f64).sin())
                .collect()
        })
        .collect();
    let refs: Vec<&[f64]> = ys.iter().map(Vec::as_slice).collect();
    let stall = Staleness::try_new(8, 0.5).expect("valid staleness");

    let diagonal = Solver::new(crossed_panel(), None, &PreconditionerConfig::Diagonal)
        .expect("solver")
        .solve_batch(&refs, &tight())
        .expect("diagonal batch");
    let solver = Solver::new(crossed_panel(), None, adaptive(stall)).expect("solver");
    let batch = solver.solve_batch(&refs, &tight()).expect("adaptive batch");
    assert!(solver.has_escalated(), "the ladder must hand off");
    assert!(batch.converged.iter().all(|&c| c), "{:?}", batch.converged);

    for (k, (&ladder, &diagonal)) in batch
        .iterations
        .iter()
        .zip(&diagonal.iterations)
        .enumerate()
    {
        assert!(
            ladder < diagonal,
            "RHS {k} finished on the diagonal in the batch: {ladder} iterations vs {diagonal}"
        );
    }

    assert_eq!(
        solver.preconditioner().expect("built").variant_name(),
        "Additive"
    );
    assert!(
        batch.time_setup > 0.0,
        "the batch that built the rung must charge for it"
    );
    let later = solver.solve_batch(&refs, &tight()).expect("second batch");
    assert_eq!(
        later.time_setup, 0.0,
        "a batch that built nothing reported {} s of setup",
        later.time_setup
    );
}

/// Concurrent first solves all beat a diagonal-only solve, whichever of them wins the build.
#[rstest]
#[case::plain_threads(2, None)]
// Workers wait too: the build runs on a pool of its own, so no worker can be holding a build job.
#[case::rayon_workers(4, Some(4))]
fn concurrent_first_solves_all_finish_on_the_map(
    #[case] solves: usize,
    #[case] pool_threads: Option<usize>,
) {
    let y = common::make_deterministic_y(&crossed_panel());
    let diagonal = Solver::new(crossed_panel(), None, &PreconditionerConfig::Diagonal)
        .expect("solver")
        .solve(&y, &tight())
        .expect("diagonal solve");

    let solver = Solver::new(crossed_panel(), None, adaptive(eager_stall())).expect("solver");
    let pool = pool_threads.map(|threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
    });
    // The gate blocks plain threads only; `install` is what puts a solve on a worker.
    let gate = std::sync::Barrier::new(solves);
    let results = std::thread::scope(|s| {
        let handles: Vec<_> = (0..solves)
            .map(|_| {
                s.spawn(|| {
                    gate.wait();
                    let solve = || solver.solve(&y, &tight()).expect("concurrent solve");
                    match &pool {
                        Some(pool) => pool.install(solve),
                        None => solve(),
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("thread"))
            .collect::<Vec<_>>()
    });

    assert!(solver.has_escalated(), "the ladder must hand off");
    for (k, r) in results.iter().enumerate() {
        assert!(
            r.converged && r.iterations < diagonal.iterations,
            "solve {k} finished on the diagonal: {} iterations vs {}",
            r.iterations,
            diagonal.iterations
        );
    }
}

/// Never fires, so only a refuted stop can climb.
fn never_stalls() -> PreconditionerConfig {
    adaptive(Staleness::try_new(usize::MAX, 0.7).expect("valid staleness"))
}

/// A small two-way panel with weights up to 16 decades apart, on which LSMR's audits refute some
/// of the diagonal's stops at a tight `tol`. Which ones hangs on rounding, so tests draw many.
struct WideWeights {
    categories: Vec<Vec<u32>>,
    design: Design<'static>,
    weights: Vec<f64>,
    ys: [Vec<f64>; 4],
}

impl WideWeights {
    fn new(seed: u64) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);
        let f: Vec<u32> = (0..40).map(|i| i % 5).collect();
        let g: Vec<u32> = (0..40).map(|_| rng.random_range(0..2)).collect();
        let decades = [(); 2].map(|()| 16.0 * rng.random::<f64>());
        Self {
            weights: g
                .iter()
                .map(|&g| 10f64.powf(-decades[g as usize]))
                .collect(),
            design: common::make_design(vec![f.clone(), g.clone()]).expect("design"),
            categories: vec![f, g],
            ys: [(); 4].map(|()| (0..40).map(|_| rng.random::<f64>() - 0.5).collect()),
        }
    }

    fn solver(&self, precond: impl Into<within::PreconditionerInput>) -> Solver<'_> {
        Solver::new(&self.design, Some(&self.weights), precond).expect("solver")
    }

    fn solve(
        &self,
        precond: impl Into<within::PreconditionerInput>,
        maxiter: usize,
    ) -> SolveResult {
        self.solver(precond)
            .solve(&self.ys[0], &tol_1e13(maxiter))
            .expect("solve")
    }
}

fn tol_1e13(maxiter: usize) -> LsmrOptions {
    LsmrOptions {
        tol: 1e-13,
        maxiter,
        ..Default::default()
    }
}

/// `‖DᵀWr‖` at the demeaned response, in units of what rounding leaves of it: `ε·‖DᵀW|y|‖`. Two
/// answers within a few units are equally good.
fn gradient_ulps(
    categories: &[Vec<u32>],
    weights: Option<&[f64]>,
    y: &[f64],
    result: &SolveResult,
) -> f64 {
    let norm = |v: &[f64]| common::dtw_sq_norm(categories, weights, v).sqrt();
    let magnitudes: Vec<f64> = y.iter().map(|y| y.abs()).collect();
    norm(&result.demeaned) / (f64::EPSILON * norm(&magnitudes))
}

/// The ladder is the diagonal where that certifies, and a cold Schwarz solve after it where the
/// diagonal's stop is refuted; `iterations` counts both, and uncertified it returns the better.
#[test]
fn a_refuted_diagonal_stop_starts_schwarz_cold() {
    let maxiter = 1000;
    let (mut rescued, mut improved) = (0, 0);
    for seed in 0..600 {
        let panel = WideWeights::new(seed);
        let diagonal = panel.solve(&PreconditionerConfig::Diagonal, maxiter);
        let solver = panel.solver(never_stalls());
        let ladder = solver
            .solve(&panel.ys[0], &tol_1e13(maxiter))
            .expect("solve");

        let refuted = !diagonal.converged && diagonal.iterations < maxiter;
        assert_eq!(solver.has_escalated(), refuted, "seed {seed}");
        if !refuted {
            assert_eq!(ladder.iterations, diagonal.iterations, "seed {seed}");
            assert_eq!(ladder.x, diagonal.x, "seed {seed}");
            continue;
        }
        let schwarz = panel.solve(additive(), maxiter - diagonal.iterations);
        assert_eq!(
            ladder.iterations,
            diagonal.iterations + schwarz.iterations,
            "seed {seed}"
        );
        assert_eq!(ladder.converged, schwarz.converged, "seed {seed}");
        if schwarz.converged {
            rescued += 1;
            assert_eq!(ladder.x, schwarz.x, "seed {seed}");
            assert_eq!(ladder.residual, schwarz.residual, "seed {seed}");
        } else {
            let [taken, climbed, below] = [&ladder, &schwarz, &diagonal]
                .map(|r| gradient_ulps(&panel.categories, Some(&panel.weights), &panel.ys[0], r));
            assert!(
                taken <= 2.0 * climbed.min(below) + 4.0,
                "seed {seed}: {taken:e} of {climbed:e} and {below:e}"
            );
            improved += usize::from(ladder.x == schwarz.x && climbed + 4.0 < below);
        }
    }
    assert!(
        rescued > 0 && improved > 0,
        "{rescued} rescued, {improved} improved"
    );
}

/// The climb takes what the diagonal left of `maxiter`. With nothing left it builds no Schwarz; one
/// iteration rarely matches a diagonal at rounding level, whose answer then stands.
#[rstest]
fn a_cut_off_climb_keeps_the_diagonals_answer(#[values(0, 1)] left: usize) {
    // Below what rounding attains, so the audits refute almost every draw.
    let unattainable = |maxiter| LsmrOptions {
        tol: 3e-17,
        maxiter,
        ..Default::default()
    };
    let mut kept = 0;
    for seed in 0..8 {
        let mut rng = SmallRng::seed_from_u64(seed);
        let factor = |levels| (0..300).map(|_| rng.random_range(0..levels)).collect();
        let categories: Vec<Vec<u32>> = [60, 40, 7].map(factor).to_vec();
        let design = common::make_design(categories.clone()).expect("design");
        let y = common::make_deterministic_y(&design);
        let diagonal = Solver::new(&design, None, &PreconditionerConfig::Diagonal)
            .expect("solver")
            .solve(&y, &unattainable(1000))
            .expect("solve");
        if diagonal.converged || diagonal.iterations == 1000 {
            continue;
        }
        let solver = Solver::new(&design, None, never_stalls()).expect("solver");
        let maxiter = diagonal.iterations + left;
        let ladder = solver.solve(&y, &unattainable(maxiter)).expect("solve");
        assert_eq!(solver.has_escalated(), left > 0, "seed {seed}");
        assert_eq!(ladder.iterations, maxiter, "seed {seed}");
        assert!(!ladder.converged, "seed {seed}");
        if ladder.x == diagonal.x {
            kept += 1;
            assert_eq!(ladder.residual, diagonal.residual, "seed {seed}");
        } else {
            let [climbed, below] =
                [&ladder, &diagonal].map(|r| gradient_ulps(&categories, None, &y, r));
            assert!(
                left > 0 && climbed <= below + 4.0,
                "seed {seed}: {climbed:e} vs {below:e}"
            );
        }
    }
    assert!(kept > 0, "no draw kept the diagonal's answer");
}

/// Each response of a batch climbs on its own refuted stop: it ends as it does solved alone.
#[test]
fn a_refuted_stop_in_a_batch_climbs_alone() {
    let mut mixed = 0;
    for seed in 0..150 {
        let panel = WideWeights::new(seed);
        let solver = panel.solver(never_stalls());
        let ys = panel.ys.each_ref().map(Vec::as_slice);
        let batch = solver.solve_batch(&ys, &tol_1e13(1000)).expect("batch");
        let mut climbed = 0;
        for (k, y) in ys.iter().enumerate() {
            let alone = panel.solver(never_stalls());
            let result = alone.solve(y, &tol_1e13(1000)).expect("solve");
            climbed += usize::from(alone.has_escalated());
            assert_eq!(batch.x(k), result.x, "seed {seed}, response {k}");
            assert_eq!(
                batch.iterations[k], result.iterations,
                "seed {seed}, response {k}"
            );
        }
        assert_eq!(solver.has_escalated(), climbed > 0, "seed {seed}");
        mixed += usize::from(0 < climbed && climbed < ys.len());
    }
    assert!(mixed > 0, "no batch with some refuted stops drawn");
}
