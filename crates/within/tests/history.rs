//! What a solve's listener hears of its iterations: [`Recorder`]'s history, and a listener of one's
//! own that keeps iterates.

use inflight::{Collect, Control, Rule};
use within::{LsmrOptions, Note, PreconditionerConfig, Record, Recorder, Solver};

#[path = "common/orchestrate_helpers.rs"]
mod common;

#[test]
fn a_history_numbers_columns_and_iterations_as_the_caller_does() {
    let (categories, ys) = common::hard_panel();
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
    let (categories, ys) = common::hard_panel();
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

#[test]
fn a_stopped_solve_keeps_its_history() {
    let (categories, ys) = common::hard_panel();
    let whole = Recorder::default();
    let solve = |control| within::solve_with(categories.view(), &ys[0], None, None, None, control);
    let _ = solve(Control::listening(&whole)).expect("solve");
    let stopped = Recorder::default();
    let fifth = |note: &Note| matches!(note, Note::Iteration { state, .. } if state.iteration == 5);
    let stop = Rule::new("fifth iteration", fifth);
    assert!(solve(Control::new(&stop, &(&stop, &stopped))).is_err());
    assert_eq!(stopped.history(), whole.history()[..5]);
}

#[test]
fn a_listener_of_ones_own_can_keep_the_iterates() {
    let (categories, ys) = common::hard_panel();
    let iterates = Collect::new(|note: &Note| match note {
        Note::Iteration { state, .. } => Some(state.x()),
        _ => None,
    });
    let control = Control::listening(&iterates);
    let solver = Solver::new(categories.view(), None, None).expect("setup");
    let result = solver.solve_with(&ys[0], None, control).expect("solve");
    let iterates = iterates.into_inner();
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
