//! What a solve's listener hears of its iterations: [`Recorder`]'s history, and a listener of one's
//! own that keeps iterates.

use std::sync::Mutex;

use inflight::{Control, Level, Listen, Opened};
use within::{LsmrOptions, Note, PreconditionerConfig, Record, Recorder, Solver, Step};

/// Three terms, one response per column, which `Adaptive` climbs on: every column stalls on the
/// diagonal, so all of them share a block on Schwarz.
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

#[test]
fn a_history_numbers_columns_and_iterations_as_the_caller_does() {
    let (categories, ys) = hard_panel();
    let ys: Vec<&[f64]> = ys.iter().map(|y| &y[..]).collect();
    let tol = LsmrOptions::default().tol;
    let plain = within::solve_batch(categories.view(), &ys, None, None, None).expect("solve");
    let recorder = Recorder::default();
    let control = Control::listening(&recorder);
    let batch = within::solve_batch_with(categories.view(), &ys, None, None, None, control);
    let batch = batch.expect("solve");
    assert_eq!(plain.x, batch.x, "a listener changes no bit");
    assert_eq!(plain.demeaned, batch.demeaned);

    let history = recorder.history();
    assert!(history.iter().all(|r| r.solve == 0));
    for (column, &iterations) in batch.iterations.iter().enumerate() {
        let own: Vec<&Record> = history.iter().filter(|r| r.column == column).collect();
        let counted: Vec<usize> = own.iter().map(|r| r.iteration).collect();
        assert_eq!(counted, Vec::from_iter(1..=iterations), "column {column}");
        let climbed = own.partition_point(|r| r.preconditioner == "diagonal");
        assert!(0 < climbed && climbed < iterations, "column {column}");
        assert!(own[climbed..].iter().all(|r| r.preconditioner == "schwarz"));
        let last = own.last().expect("iterated");
        assert!(last.audited && last.backward_error <= tol, "{last:?}");
        assert_eq!(last.normal_eq, batch.residual[column]);
        assert!(own[0].backward_error > 1e3 * tol);
    }
}

#[test]
fn a_recorder_tells_the_solves_it_heard_apart() {
    let (categories, ys) = hard_panel();
    let solver = Solver::new(categories.view(), None, &PreconditionerConfig::Off).expect("setup");
    let recorder = Recorder::default();
    let options = LsmrOptions {
        maxiter: 7,
        ..LsmrOptions::default()
    };
    for y in &ys[..2] {
        let control = Control::listening(&recorder);
        let result = solver.solve_with(y, &options, control).expect("solve");
        assert_eq!(result.iterations, 7);
    }
    let history = recorder.history();
    let at: Vec<_> = history.iter().map(|r| (r.solve, r.iteration)).collect();
    let expected = (0..2).flat_map(|solve| (1..=7).map(move |k| (solve, k)));
    assert_eq!(at, Vec::from_iter(expected));
    assert!(history.iter().all(|r| r.preconditioner == "none"));
}

/// Stops a call once its recorder holds `at` records.
struct Once<'r>(&'r Recorder, usize);

impl inflight::Interrupt for Once<'_> {
    fn check(&self) -> std::ops::ControlFlow<inflight::Interruption> {
        match self.0.history().len() < self.1 {
            true => std::ops::ControlFlow::Continue(()),
            false => std::ops::ControlFlow::Break(inflight::Interruption::Requested),
        }
    }
}

#[test]
fn a_stopped_solve_keeps_its_history() {
    let (categories, ys) = hard_panel();
    let whole = Recorder::default();
    let solve = |control| within::solve_with(categories.view(), &ys[0], None, None, None, control);
    let _ = solve(Control::listening(&whole)).expect("solve");
    let stopped = Recorder::default();
    let stop = Once(&stopped, 5);
    assert!(solve(Control::new(&stop, &stopped)).is_err());
    assert_eq!(stopped.history(), whole.history()[..5]);
}

/// A listener of one's own: every iterate of column 0.
#[derive(Default)]
struct Iterates(Mutex<Vec<Vec<f64>>>);

impl Listen<Step> for Iterates {
    fn open(&self, _: &Step) -> Opened<'_, Step> {
        Opened::Same
    }
    fn hears(&self, level: Level) -> bool {
        level == Level::Trace
    }
    fn event(&self, _: Level, event: &Note) {
        if let Note::Iteration { state, .. } = event {
            if state.column == 0 {
                self.0.lock().unwrap().push(state.x());
            }
        }
    }
}

#[test]
fn a_listener_of_ones_own_can_keep_the_iterates() {
    let (categories, ys) = hard_panel();
    let iterates = Iterates::default();
    let control = Control::listening(&iterates);
    let solver = Solver::new(categories.view(), None, None).expect("setup");
    let result = solver.solve_with(&ys[0], None, control).expect("solve");
    let iterates = iterates.0.into_inner().unwrap();
    assert_eq!(iterates.len(), result.iterations);
    let kept = solver.preconditioner().expect("built").nrows();
    assert!(iterates.iter().all(|x| x.len() == kept));
    let last = iterates.last().expect("iterated");
    let off = |x: &Vec<f64>| -> f64 {
        let squares = x.iter().zip(last).map(|(a, b)| (a - b).powi(2));
        squares.sum::<f64>().sqrt()
    };
    let (first, near) = (off(&iterates[0]), off(&iterates[iterates.len() - 2]));
    assert!(0.0 < near && near < 1e-4 * first, "{near:e} of {first:e}");
}
