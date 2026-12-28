//! What a Schwarz build counts: the vertices it factors, so its count moves inside one large block.

use std::sync::Mutex;

use inflight::{Control, Tally};
use within::{IntoDesign, Solver, Step};

#[path = "common/orchestrate_helpers.rs"]
mod common;

#[test]
fn a_schwarz_rung_with_one_block_counts_inside_it() {
    let (workers, firms, years) = (4000, 3000, 8);
    // Two terms, so one block: the firms, every one of them observed.
    let categories = ndarray::Array2::from_shape_fn((workers * years, 2), |(row, term)| {
        let (worker, year) = (row / years, row % years);
        [worker, (worker * 7 + year * 13) % firms][term] as u32
    });
    let seen = Mutex::new(Vec::new());
    let tally = Tally::summing(|step| matches!(step, Step::Rung { .. }))
        .on_progress(|done, total| seen.lock().unwrap().push((done, total)));
    Solver::new_with(
        categories.view(),
        None,
        common::additive(),
        Control::listening(&tally),
    )
    .expect("setup");
    let seen = seen.into_inner().unwrap();
    let total = Some(firms as u64);
    assert!(seen.iter().all(|&(_, of)| of == total), "{seen:?}");
    assert!(seen.is_sorted(), "{seen:?}");
    assert_eq!(seen.last(), Some(&(firms as u64, total)));
    assert!(seen.len() > 3, "moved inside the block: {seen:?}");
}

/// What a batch's block reports: the scopes opened, and the convergence of each.
#[derive(Default)]
struct Blocks(Mutex<Vec<(String, f64, f64)>>);

struct Block<'b>(&'b Blocks, String);

impl inflight::Listen<Step> for Blocks {
    fn open<'o>(&'o self, scope: &Step) -> inflight::Opened<'o, Step> {
        inflight::Opened::With(Box::new(Block(self, scope.to_string())))
    }
}

impl inflight::Listen<Step> for Block<'_> {
    fn open<'o>(&'o self, scope: &Step) -> inflight::Opened<'o, Step> {
        inflight::Opened::With(Box::new(Block(self.0, scope.to_string())))
    }
    fn converge(&self, at: inflight::Convergence) {
        let mut seen = self.0 .0.lock().unwrap();
        seen.push((self.1.clone(), at.estimate, at.tol));
    }
}

#[test]
fn columns_solved_together_converge_as_the_furthest_of_them() {
    let (categories, ys) = common::hard_panel();
    let ys: Vec<&[f64]> = ys.iter().map(|y| &y[..]).collect();
    let heard = Blocks::default();
    let control = Control::listening(&heard);
    let batch = within::solve_batch_with(categories.view(), &ys, None, None, None, control);
    let batch = batch.expect("solve");
    let seen = heard.0.into_inner().unwrap();
    let block: Vec<_> = seen
        .iter()
        .filter(|s| s.0 == "5 columns together")
        .collect();
    assert!(block.len() > 3, "{seen:?}");
    let &&(_, last, tol) = block.last().unwrap();
    assert!(
        batch.converged.iter().all(|&c| c) && last <= tol,
        "{block:?}"
    );
}

/// A batch counts a column where LSMR ends on it, not where it moves on to the next preconditioner.
#[test]
fn a_batch_counts_each_column_once() {
    let (categories, ys) = common::hard_panel();
    let ys: Vec<&[f64]> = ys.iter().map(|y| &y[..]).collect();
    let seen = Mutex::new(Vec::new());
    let tally = Tally::new().on_progress(|done, total| seen.lock().unwrap().push((done, total)));
    let control = Control::listening(&tally);
    let solver = Solver::new(categories.view(), None, None).expect("setup");
    let _ = solver.solve_batch_with(&ys, None, control).expect("solve");
    assert!(solver.has_escalated());
    let seen = seen.into_inner().unwrap();
    let all = ys.len() as u64;
    assert_eq!(seen.last(), Some(&(all, Some(all))), "{seen:?}");
    assert!(
        seen.iter().any(|&(done, _)| 0 < done && done < all),
        "{seen:?}"
    );
}

/// Breaks at the `at`th check, and counts them.
struct At {
    at: usize,
    asked: std::sync::atomic::AtomicUsize,
}

impl inflight::Interrupt for At {
    fn check(&self) -> std::ops::ControlFlow<inflight::Interruption> {
        let asked = self
            .asked
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        match asked >= self.at {
            true => std::ops::ControlFlow::Break(inflight::Interruption::Requested),
            false => std::ops::ControlFlow::Continue(()),
        }
    }
}

/// A design asks before each pass over a column, on rows it has to sort, and its error is the stop's.
#[test]
fn a_design_stops_between_its_passes_over_the_columns() {
    use inflight::Interrupting;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let n = 1000;
    let [workers, firms] = [301, 17].map(|m| (0..n).map(|i| i * 7 % m).collect::<Vec<u32>>());
    let slope: Vec<f64> = (0..n).map(|i| f64::from(i % 13)).collect();
    // Whether the design is built where the check gives out after `at` asks, and the asks.
    let build = |at: usize| {
        let effects = vec![
            within::Effect::new(&workers, true, [&slope[..]]).unwrap(),
            within::Effect::new(&firms, true, []).unwrap(),
        ];
        let asked = AtomicUsize::new(0);
        let built = effects.into_design(&|| match asked.fetch_add(1, Relaxed) < at {
            true => Ok(()),
            false => Err(inflight::Interruption::Requested),
        });
        (built.map(drop), asked.into_inner())
    };
    let (built, asks) = build(usize::MAX);
    // Each term's levels compacted, sorted and indexed, and the slope sorted.
    assert!(built.is_ok() && asks >= 7, "{asks}");
    for at in 0..asks {
        let stopped = build(at).0.expect_err("stopped").interruption();
        assert_eq!(stopped, Some(inflight::Interruption::Requested), "at {at}");
    }
}

/// Whatever safe point a stop lands at, a batch ends interrupted, and the solver solves again to the
/// bits it gives unstopped: a build cut short settles nothing.
#[test]
fn a_batch_stops_at_every_safe_point_and_solves_again() {
    use inflight::Interrupting;
    let (categories, ys) = common::hard_panel();
    let ys: Vec<&[f64]> = ys.iter().map(|y| &y[..]).collect();
    let stop = |at| At {
        at,
        asked: 0.into(),
    };
    let new = || Solver::new(categories.view(), None, None).expect("setup");
    let reference = new().solve_batch(&ys, None).expect("solve");
    let never = stop(usize::MAX);
    let all = new().solve_batch_with(&ys, None, Control::new(&never, &()));
    assert_eq!(all.expect("solve").x, reference.x);
    let checks = never.asked.into_inner();
    assert!(checks > 50, "{checks}");
    for at in (0..checks / 2).step_by((checks / 24).max(1)) {
        let (solver, token) = (new(), stop(at));
        let stopped = solver.solve_batch_with(&ys, None, Control::new(&token, &()));
        let reason = stopped.expect_err("stopped").interruption();
        assert_eq!(reason, Some(inflight::Interruption::Requested), "at {at}");
        if solver.has_escalated() {
            continue; // starts on Schwarz: right, but other bits
        }
        assert_eq!(solver.solve_batch(&ys, None).expect("solve").x, reference.x);
    }
}

/// Every part of a call whose columns stall on the diagonal and climb is timed.
#[test]
fn a_timer_times_every_part_of_a_call_that_escalates() {
    let (categories, ys) = common::hard_panel();
    let timer = within::Timer::default();
    let control = Control::listening(&timer);
    let solved = within::solve_with(categories.view(), &ys[0], None, None, None, control);
    assert!(solved.expect("solve").converged);
    let t = timer.timings();
    let parts = [t.design, t.diagonal, t.rhs, t.lsmr, t.fit, t.schwarz];
    assert!(parts.iter().all(|part| !part.is_zero()), "{t:?}");
    assert!(t.design + t.diagonal <= t.setup, "{t:?}");
    assert!(t.schwarz <= t.escalation, "{t:?}");
    assert!(t.rhs + t.lsmr + t.fit + t.escalation <= t.solve, "{t:?}");
    assert!(t.setup + t.solve <= t.total, "{t:?}");
}

/// Two terms with slopes on one covariate: finding it and factoring its block stop as well.
#[test]
fn a_solve_with_a_shared_covariate_stops_at_its_safe_points() {
    use inflight::Interrupting;
    let n = 2_000;
    let rows = |of: fn(usize) -> usize| -> Vec<u32> { (0..n).map(|i| of(i) as u32).collect() };
    let (workers, firms) = (
        rows(|i| i / 8),
        rows(|i| (i / 64 + i % 8 / (2 + i / 8 % 7)) % 25),
    );
    let year: Vec<f64> = (0..n).map(|i| (i % 8) as f64).collect();
    let y: Vec<f64> = (0..n).map(|i| (i * 7919 % 1009) as f64).collect();
    let config = common::additive();
    let solve = |control: Control<'_, Step>| {
        let effects =
            [&workers, &firms].map(|levels| within::Effect::new(levels, true, [&year[..]]));
        let effects = Vec::from(effects.map(|effect| effect.expect("effect")));
        within::solve_with(effects, &y, None, None, &config, control)
    };
    let stop = |at| At {
        at,
        asked: Default::default(),
    };
    let lines = inflight::Collect::new(|note: &within::Note| Some(note.to_string()));
    let counting = stop(usize::MAX);
    let _ = solve(Control::new(&counting, &lines)).expect("solve");
    let lines = lines.into_inner();
    assert!(
        lines.iter().any(|l| l.contains("1 over shared covariates")),
        "{lines:?}"
    );
    let asked = counting.asked.into_inner();
    for at in (0..asked).step_by(asked.div_ceil(100)) {
        let stop = stop(at);
        let error = solve(Control::new(&stop, &())).expect_err("stopped");
        let reason = error.interruption();
        assert_eq!(
            reason,
            Some(inflight::Interruption::Requested),
            "{at} of {asked}"
        );
    }
}
