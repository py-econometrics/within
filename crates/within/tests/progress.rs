//! What a Schwarz build counts: the vertices it factors, so its count moves inside one large block.

use std::sync::Mutex;

use inflight::{Control, Tally};
use within::{Solver, Step};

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

/// Three terms, one response per column, which `Adaptive` climbs on: every column stalls on the
/// diagonal, so all of them share a block.
fn hard_panel() -> (ndarray::Array2<u32>, Vec<Vec<f64>>) {
    let (n, sorted) = (20_000, 40);
    let categories = ndarray::Array2::from_shape_fn((n, 3), |(row, term)| {
        let worker = row / 5;
        [worker, worker / sorted + row % 5 % 2, row % 5][term] as u32
    });
    let ys = (0..5).map(|k| {
        let noise = move |i: usize| ((i * (7919 + 13 * k) + k) % 1009) as f64 / 1009.0 - 0.5;
        (0..n).map(noise).collect()
    });
    (categories, ys.collect())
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
    let (categories, ys) = hard_panel();
    let ys: Vec<&[f64]> = ys.iter().map(|y| &y[..]).collect();
    let plain = within::solve_batch(categories.view(), &ys, None, None, None).expect("solve");
    let heard = Blocks::default();
    let control = Control::listening(&heard);
    let batch = within::solve_batch_with(categories.view(), &ys, None, None, None, control);
    let batch = batch.expect("solve");
    assert_eq!(plain.x, batch.x, "a listener changes no bit");
    assert_eq!(plain.demeaned, batch.demeaned);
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

/// Whatever safe point a stop lands at, a batch ends interrupted, and the solver solves again to the
/// bits it gives unstopped: a build cut short settles nothing.
#[test]
fn a_batch_stops_at_every_safe_point_and_solves_again() {
    use inflight::Interrupting;
    let (categories, ys) = hard_panel();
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
