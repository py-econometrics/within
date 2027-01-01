//! Behavior of the `Adaptive` (diagonal→Schwarz) preconditioner strategy (#260).

use std::fmt::Debug;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use inflight::parallel::testing::in_pool;
use inflight::{Closed, Listen, Opened};
use rstest::rstest;
use within::{
    Control, Design, Effect, Flag, History, Interrupt, Interrupting, Interruption, LsmrOptions,
    PreconditionerConfig, ScalingFailure, Schwarz, Solver, Staleness, Step, Stop, Timings,
};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::{additive, quiet};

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

    let ladder = Solver::new(
        crossed_panel(),
        weights.as_deref(),
        adaptive(eager_stall()),
        quiet(),
    )
    .expect("solver");
    let escalated = common::solve_one(&ladder, &y, &tight());
    let cold =
        Solver::new(crossed_panel(), weights.as_deref(), additive(), quiet()).expect("solver");
    let reference = common::solve_one(&cold, &y, &tight());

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

    let solver = Solver::new(design(), None, adaptive(eager_stall()), quiet()).expect("solver");
    // Settled at construction, so even the first solve is plain diagonal rather than a probe.
    assert_eq!(
        solver.preconditioner().expect("a base map").variant_name(),
        "Diagonal"
    );
    let first = common::solve_one(&solver, &y, None);
    let diagonal = common::one(
        Solver::new(design(), None, &PreconditionerConfig::Diagonal, quiet())
            .expect("solver")
            .solve([&y], None, quiet()),
    );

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
    let solver =
        Solver::new(crossed_panel(), None, adaptive(eager_stall()), quiet()).expect("solver");
    let result = common::solve_one(&solver, &y, &budget);

    assert_eq!(solver.has_escalated(), escalates);
    assert_eq!(result.stop, Stop::IterationLimit);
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
    let solver = Solver::new(crossed_panel(), None, adaptive(stall), quiet()).expect("solver");
    let escalating = common::solve_one(&solver, &y, &tight());
    assert!(solver.has_escalated(), "the ladder must hand off");
    let later = common::solve_one(&solver, &y, &tight());

    let cold = Solver::new(crossed_panel(), None, additive(), quiet()).expect("solver");
    let cold = common::solve_one(&cold, &y, &tight());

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
    let source =
        Solver::new(crossed_panel(), None, adaptive(eager_stall()), quiet()).expect("solver");
    let taken = source.preconditioner().expect("a base map").clone();
    assert_eq!(taken.variant_name(), "Diagonal");
    assert_eq!(taken.config(), adaptive(eager_stall()));
    let taken = if through_wire {
        let bytes = postcard::to_stdvec(&taken).expect("serialize");
        postcard::from_bytes(&bytes).expect("deserialize")
    } else {
        taken
    };

    let reused = Solver::new(crossed_panel(), None, taken, quiet()).expect("solver");
    let resumed = common::solve_one(&reused, &y, &tight());
    let original = common::solve_one(&source, &y, &tight());

    assert!(
        reused.has_escalated(),
        "a reused ladder must still hand off"
    );
    assert_eq!(resumed.iterations, original.iterations);
    assert_eq!(resumed.demeaned, original.demeaned);
}

/// The batch builds once, between passes, and every stalled RHS resumes on the map; a later
/// batch builds nothing.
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
    let stall = Staleness::try_new(8, 0.5).expect("valid staleness");

    let alone = |solver: &Solver<'_>| -> Vec<usize> {
        let solve = |y: &Vec<f64>| common::solve_one(solver, y, &tight()).iterations;
        ys.iter().map(solve).collect()
    };
    let diagonal = Solver::new(
        crossed_panel(),
        None,
        &PreconditionerConfig::Diagonal,
        quiet(),
    );
    let diagonal = alone(&diagonal.expect("solver"));
    let solver = Solver::new(crossed_panel(), None, adaptive(stall), quiet()).expect("solver");
    let timed = || {
        let timings = Timings::new();
        let batch = solver.solve(&ys, &tight(), Control::listening(&timings));
        let parts: Vec<_> = timings.totals().into_keys().collect();
        (batch.expect("adaptive batch"), parts)
    };
    let (batch, parts) = timed();
    assert_eq!(parts, ["lsmr", "preconditioner", "solve"]);
    assert!(solver.has_escalated(), "the ladder must hand off");
    assert!(batch.converged());

    for (k, (ladder, &diagonal)) in batch.solutions.iter().zip(&diagonal).enumerate() {
        let ladder = ladder.iterations;
        assert!(
            ladder < diagonal,
            "RHS {k} finished on the diagonal in the batch: {ladder} iterations vs {diagonal}"
        );
    }

    assert_eq!(
        solver.preconditioner().expect("built").variant_name(),
        "Additive"
    );
    let (later, parts) = timed();
    assert_eq!(parts, ["lsmr", "solve"]);
    let together: Vec<_> = later.solutions.iter().map(|s| s.iterations).collect();
    let alone = alone(&solver);
    assert!(
        together.iter().sum::<usize>() < alone.iter().sum(),
        "a shared space saved nothing: {together:?} against {alone:?}"
    );
}

/// A column solved on the diagonal ends there, and its neighbours climb without it. A history tells
/// them apart on both.
#[test]
fn a_column_that_never_stalls_ends_on_the_diagonal() {
    let hard = common::make_deterministic_y(&crossed_panel());
    // Each worker's moves are the same cyclic shifts, so a Fourier mode of the firms is an
    // eigenvector, and few iterations solve it.
    let mode = |&firm: &u32| (f64::from(firm) * std::f64::consts::TAU / 500.0).cos();
    let easy: Vec<f64> = crossed_categories()[1].iter().map(mode).collect();
    let stall = Staleness::try_new(8, 0.5).expect("valid staleness");
    let solver = Solver::new(crossed_panel(), None, adaptive(stall), quiet()).expect("solver");

    let history = History::new();
    let heard = Control::listening(&history);
    // On so few rows, up to four would get a space each.
    let batch = solver.solve([&hard, &easy, &hard, &hard, &hard], &tight(), heard);
    let batch = batch.expect("mixed batch");
    assert!(solver.has_escalated());
    assert!(batch.converged());
    // Fewer than a stall takes, so it never saw the map.
    assert!(
        (1..=8).contains(&batch.solutions[1].iterations),
        "{:?}",
        batch.solutions[1].iterations
    );
    let told = history.records();
    let told = told.iter().map(|at| (at.response, at.iteration));
    let counts = batch.solutions.iter().map(|s| 1..=s.iterations);
    let all = counts
        .enumerate()
        .flat_map(|(j, counts)| counts.map(move |k| (j, k)));
    assert!(told.eq(all));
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
    let diagonal = Solver::new(
        crossed_panel(),
        None,
        &PreconditionerConfig::Diagonal,
        quiet(),
    );
    let diagonal = common::one(diagonal.expect("solver").solve([&y], &tight(), quiet()));

    let solver =
        Solver::new(crossed_panel(), None, adaptive(eager_stall()), quiet()).expect("solver");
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
                    let solve = || common::solve_one(&solver, &y, &tight());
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
            r.converged() && r.iterations < diagonal.iterations,
            "solve {k} finished on the diagonal: {} iterations vs {}",
            r.iterations,
            diagonal.iterations
        );
    }
}

/// Stops the call at the ask this many others came before.
struct StopAfter(AtomicUsize);

impl Interrupt for StopAfter {
    fn check(&self) -> ControlFlow<Interruption> {
        match self.0.fetch_sub(1, Relaxed) {
            0 => ControlFlow::Break(Interruption::Deadline),
            _ => ControlFlow::Continue(()),
        }
    }
}

/// Stops `call` at each of its asks in turn, until it ends before.
fn stop_everywhere<R, E: Interrupting + Debug>(call: impl Fn(Control<'_, Step>) -> Result<R, E>) {
    for asks in 0..10_000 {
        let stop = StopAfter(asks.into());
        let error = call(Control::new(&stop, &())).err();
        if stop.0.into_inner() <= asks {
            return assert!(asks > 3, "{asks}");
        }
        let reason = error.as_ref().and_then(E::interruption);
        assert_eq!(reason, Some(Interruption::Deadline), "{asks}: {error:?}");
    }
    panic!("a later call still ends in a stop");
}

/// Wherever it comes: in the block of a covariate two terms share, which a build can do without, or
/// beside a block that fails by itself.
#[rstest]
fn a_stop_ends_a_setup_with_its_reason(#[values(false, true)] fails: bool) {
    let mut schwarz = Schwarz::default();
    if fails {
        let scaling = &mut schwarz.local_solver.scaling;
        (scaling.max_iterations, scaling.on_failure) = (0, ScalingFailure::Error);
    }
    let levels = crossed_categories();
    let year: Vec<f64> = (0..800).map(|i| f64::from(i % 8)).collect();
    let term = |l| Effect::new(l, true, [&year[..]]).expect("effect");
    let terms = || levels.iter().map(|l| term(&l[..800])).collect::<Vec<_>>();
    let config = PreconditionerConfig::Schwarz(schwarz);
    stop_everywhere(|control| Solver::new(terms(), None, &config, control));
}

/// Holds every preconditioner build it hears until told to go on.
struct HoldBuilds {
    began: Sender<()>,
    go_on: Mutex<Receiver<()>>,
}

impl Listen<Step> for HoldBuilds {
    fn open(&self, step: &Step) -> Opened<'_, Step> {
        if let Step::Preconditioner = step {
            self.began.send(()).expect("the test listens");
            let go_on = self.go_on.lock().expect("one build");
            go_on
                .recv_timeout(Duration::from_secs(10))
                .expect("the other solve waits for this build though stopped");
        }
        Opened::Same
    }
}

/// Raises its flag as a run of LSMR ends, the first scope of a solve to close.
#[derive(Default)]
struct StopAfterLsmr(Flag);

impl Listen<Step> for StopAfterLsmr {
    fn closed(&self, _: Closed) {
        self.0.raise(Interruption::Requested);
    }
}

#[test]
fn a_stop_reaches_a_solve_that_waits_for_the_build_of_another() {
    let solver = Solver::new(crossed_panel(), None, adaptive(eager_stall()), quiet()).unwrap();
    let y = common::make_deterministic_y(&crossed_panel());
    let (began, begins) = channel();
    let (go_on, goes_on) = channel();
    let hold = HoldBuilds {
        began,
        go_on: Mutex::new(goes_on),
    };
    thread::scope(|s| {
        let builder = s.spawn(|| solver.solve([&y], &tight(), Control::listening(&hold)));
        begins
            .recv_timeout(Duration::from_secs(10))
            .expect("an eager stall builds");
        let stop = StopAfterLsmr::default();
        let waited = solver.solve([&y], &tight(), Control::new(&stop.0, &stop));
        // Gone where the build gave up on this, and then the builder's panic tells.
        let _ = go_on.send(());
        let stop = &waited.expect("solve").solutions[0].stop;
        assert!(
            matches!(stop, Stop::Interrupted(Interruption::Requested)),
            "{stop:?}"
        );
        let built = builder.join().expect("the build goes on in time");
        assert!(built.expect("solve").solutions[0].converged());
    });
}

/// Each at the iterate a budget of its iterations gives, also within the deferred build; and a later
/// solve builds what the stopped one left unbuilt.
#[test]
fn a_stop_leaves_a_solve_its_last_iterate() {
    let mut levels = crossed_categories();
    levels.iter_mut().for_each(|l| l.truncate(2000));
    let design = common::make_design(levels).expect("design");
    let y = common::make_deterministic_y(&design);
    // Each deferred build starts a pool of the current one's size.
    in_pool(2, || {
        stop_everywhere(|control| {
            let solver = || {
                let config = adaptive(eager_stall());
                Solver::new(&design, None, config, quiet()).expect("solver")
            };
            let stopping = solver();
            let stopped = common::one(stopping.solve([&y], &tight(), control));
            let Stop::Interrupted(reason) = stopped.stop else {
                return Ok(());
            };
            let few = LsmrOptions {
                maxiter: stopped.iterations,
                ..tight()
            };
            let same = common::solve_one(&solver(), &y, &few);
            assert_eq!((&stopped.x, &stopped.demeaned), (&same.x, &same.demeaned));
            assert!(stopped.backward_error.is_some());
            assert_eq!(stopped.backward_error, same.backward_error);
            assert!(
                common::solve_one(&stopping, &y, &tight()).converged() && stopping.has_escalated()
            );
            Err(reason)
        });
    });
}
