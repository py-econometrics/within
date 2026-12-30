//! Solves that start from given coefficients.

use rstest::rstest;
use within::{
    Design, Effect, LsmrOptions, PreconditionerConfig, ResponseInput, Solution, Solver, WithinError,
};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::{adaptive, additive, assert_converged, assert_solutions_close, one, quiet, solve_one};

const N: usize = 10_000;

/// Firms in a ring, each tied to the next by one worker who moves, so that a cold solve is slow, with
/// a slope on the firms: a constant one in firm 7, where the data cannot identify it.
struct Panel {
    workers: Vec<u32>,
    firms: Vec<u32>,
    years: Vec<u32>,
    slope: Vec<f64>,
}

fn draw(i: usize, m: usize) -> f64 {
    (i * m % 10_007) as f64 / 10_007.0 - 0.5
}

impl Panel {
    fn new() -> Self {
        let firm = |i: usize| ((i / 80 + (i % 80) / 75) % 125) as u32;
        let firms: Vec<u32> = (0..N).map(firm).collect();
        let slope = |i: usize| if firms[i] == 7 { 2.0 } else { draw(i, 7919) };
        Self {
            workers: (0..N).map(|i| (i / 10) as u32).collect(),
            years: (0..N).map(|i| (i % 10) as u32).collect(),
            slope: (0..N).map(slope).collect(),
            firms,
        }
    }

    fn design(&self) -> Design<'_> {
        Design::new([
            Effect::new(&self.workers, true, []).unwrap(),
            Effect::new(&self.firms, true, [&self.slope[..]]).unwrap(),
            Effect::new(&self.years, true, []).unwrap(),
        ])
        .unwrap()
    }
}

fn response(m: usize) -> Vec<f64> {
    (0..N).map(|i| draw(i, m) + (i / 80 % 9) as f64).collect()
}

/// Zero on every row of firm 3, and on scattered ones.
fn weights(panel: &Panel, step: f64) -> Vec<f64> {
    let weight = |i: usize| {
        if panel.firms[i] == 3 || i.is_multiple_of(97) {
            0.0
        } else {
            1.0 + step * draw(i, 31)
        }
    };
    (0..N).map(weight).collect()
}

fn tight() -> LsmrOptions {
    LsmrOptions {
        tol: 1e-11,
        maxiter: 5000,
        ..Default::default()
    }
}

fn warm(solver: &Solver<'_>, y: &[f64], x: &[f64], options: &LsmrOptions) -> Solution {
    one(solver.solve([ResponseInput::new(y).with_start(x)], options, quiet()))
}

#[rstest]
fn a_solution_is_where_its_solve_ends(
    #[values(
        PreconditionerConfig::Off,
        PreconditionerConfig::Diagonal,
        additive(),
        adaptive()
    )]
    preconditioner: PreconditionerConfig,
    #[values(false, true)] weighted: bool,
) {
    let (panel, y) = (Panel::new(), response(8191));
    let weights = weighted.then(|| weights(&panel, 0.5));
    let solver =
        Solver::new(panel.design(), weights.as_deref(), preconditioner, quiet()).expect("solver");
    let cold = solve_one(&solver, &y, &tight());
    assert_converged(&cold);
    let again = warm(&solver, &y, &cold.x, &LsmrOptions::default());
    assert_converged(&again);
    assert!(
        again.iterations <= 2,
        "{} iterations from the solution, {} from zero",
        again.iterations,
        cold.iterations
    );
    assert_solutions_close(&again.demeaned, &cold.demeaned, 1e-8);
}

/// As a reweighted fit does: the start comes from a solver with other weights.
#[rstest]
fn a_start_from_other_weights_saves_iterations(
    #[values(PreconditionerConfig::Diagonal, additive())] preconditioner: PreconditionerConfig,
) {
    let (panel, y) = (Panel::new(), response(8191));
    let design = panel.design();
    let solver = |step| {
        let weights = weights(&panel, step);
        Solver::new(&design, Some(&weights), &preconditioner, quiet()).expect("solver")
    };
    let before = solve_one(&solver(0.5), &y, &tight());
    let next = solver(0.500_1);
    let cold = solve_one(&next, &y, &tight());
    let started = warm(&next, &y, &before.x, &tight());
    assert_converged(&started);
    assert!(
        started.iterations < cold.iterations,
        "{} against {}",
        started.iterations,
        cold.iterations
    );
    // Both certify `tol`, which leaves the slow directions of the ring room. A row of weight 0 can tie
    // a worker to a firm nothing else identifies, so its fitted value depends on the shift between them.
    let weights = weights(&panel, 0.500_1);
    let weighed = |solution: &Solution| -> Vec<f64> {
        let rows = solution.demeaned.iter().zip(&weights);
        rows.filter(|(_, &w)| w > 0.0).map(|(&r, _)| r).collect()
    };
    assert_solutions_close(&weighed(&started), &weighed(&cold), 1e-6);
}

/// Junk in the slots a solve does not read stays out of its solution.
#[test]
fn unidentified_and_eliminated_slots_are_not_read() {
    let (panel, y) = (Panel::new(), response(8191));
    let weights = weights(&panel, 0.5);
    let solver = Solver::new(panel.design(), Some(&weights), additive(), quiet()).expect("solver");
    let result = solver.solve([&y], &tight(), quiet()).expect("solve");
    let slot = |at| result.layout.index(at).expect("a coefficient");
    let unidentified: Vec<usize> = result.unidentified.iter().copied().map(slot).collect();
    assert!(unidentified.len() >= 3, "{unidentified:?}");

    let clean = &result.solutions[0].x;
    let mut junk = clean.clone();
    unidentified.iter().for_each(|&i| junk[i] = 1e6);
    junk[..result.layout.n_levels(0).unwrap()].fill(-1e6);
    let from_clean = warm(&solver, &y, clean, &tight());
    let from_junk = warm(&solver, &y, &junk, &tight());
    assert_eq!(from_junk.x, from_clean.x);
    assert!(unidentified.iter().all(|&i| from_junk.x[i] == 0.0));
}

/// Its reduced right-hand side is 0, for which 0 is exact: a start could only lose accuracy.
#[test]
fn a_response_in_the_largest_terms_span_ignores_its_start() {
    let panel = Panel::new();
    let y: Vec<f64> = (panel.workers.iter())
        .map(|&w| f64::from(w % 13) - 6.0)
        .collect();
    let solver = Solver::new(panel.design(), None, additive(), quiet()).expect("solver");
    let cold = solve_one(&solver, &y, None);
    let started = warm(&solver, &y, &vec![1.0; solver.n_dofs()], &tight());
    assert_eq!((started.iterations, started.converged), (0, true));
    assert_eq!(started.x, cold.x);
}

/// From far enough, `b − A x` is all rounding, on which a solve would certify garbage.
#[rstest]
fn a_start_beyond_rounding_is_not_used(
    #[values(PreconditionerConfig::Diagonal, additive())] preconditioner: PreconditionerConfig,
    #[values(1e8, 1e50, 1e300)] value: f64,
) {
    let (panel, y) = (Panel::new(), response(8191));
    let solver = Solver::new(panel.design(), None, preconditioner, quiet()).expect("solver");
    let cold = solve_one(&solver, &y, &tight());
    let started = warm(&solver, &y, &vec![value; solver.n_dofs()], &tight());
    assert_converged(&started);
    assert_eq!(started.x, cold.x);
}

/// Integers are exact at any shift, so rounding shows only in the largest term's means, where no
/// gradient sees it. It grows with a level's rows if they are weighted.
#[rstest]
#[case::small_levels(N, [700, 90], false)]
#[case::large_weighted_levels(200_000, [8, 5], true)]
fn a_shifted_start_leaves_the_residual_of_an_exact_fit(
    #[case] n: usize,
    #[case] levels: [usize; 2],
    #[case] weighted: bool,
    #[values(PreconditionerConfig::Diagonal, additive())] preconditioner: PreconditionerConfig,
    #[values(1e6, 1e10, 1e12, 1e14, 1e15)] shift: f64,
) {
    let term = |m: usize, levels: usize| -> Vec<u32> {
        (0..n).map(|i| (i * m % 10_007 % levels) as u32).collect()
    };
    let (a, f) = (term(7919, levels[0]), term(4241, levels[1]));
    let effect = |level: u32| f64::from(level * 37 % 101) - 50.0;
    let y: Vec<f64> = a
        .iter()
        .zip(&f)
        .map(|(&a, &f)| effect(a) + effect(f))
        .collect();
    let weights: Vec<f64> = (0..n)
        .map(|i| if weighted { 1.0 + draw(i, 31) } else { 1.0 })
        .collect();
    let design = Design::new([&a, &f].map(|t| Effect::new(t, true, []).unwrap())).unwrap();
    let solver = Solver::new(design, Some(&weights), preconditioner, quiet()).unwrap();
    let start: Vec<f64> = (0..levels[0] as u32)
        .map(|l| effect(l) - shift - 1.0)
        .chain((0..levels[1] as u32).map(|l| effect(l) + shift + 1.0))
        .collect();
    let started = warm(&solver, &y, &start, &LsmrOptions::default());
    assert_converged(&started);

    // `tol` is relative to `y` without the largest term.
    let mut means = vec![[0.0; 2]; levels[0]];
    for ((&a, y), w) in a.iter().zip(&y).zip(&weights) {
        let [sum, weight] = &mut means[a as usize];
        (*sum, *weight) = (*sum + w * y, *weight + w);
    }
    let norm = |r: &dyn Fn(usize) -> f64| {
        let squares = (0..n).map(|i| weights[i] * r(i).powi(2));
        squares.sum::<f64>().sqrt()
    };
    let b = norm(&|i| {
        let [sum, weight] = means[a[i] as usize];
        y[i] - sum / weight
    });
    let error = norm(&|i| started.demeaned[i]) / b;
    let tol = LsmrOptions::default().tol;
    assert!(error <= tol, "a residual of {error:e} on an exact fit");
}

/// Responses solved together, one of them without a start.
#[test]
fn each_response_has_its_own_start() {
    let panel = Panel::new();
    let solver = Solver::new(panel.design(), None, adaptive(), quiet()).expect("solver");
    let ys = [response(8191), response(7907), response(6007)];
    let cold = solver.solve(&ys, &tight(), quiet()).expect("solve");
    assert!(solver.has_escalated(), "the panel stalls the diagonal");
    let responses = [
        ResponseInput::new(&ys[0]).with_start(&cold.solutions[0].x),
        ResponseInput::from(&ys[1]),
        ResponseInput::new(&ys[2]).with_start(&cold.solutions[2].x),
    ];
    let started = solver.solve(responses, &tight(), quiet()).expect("solve");
    for (started, cold) in started.solutions.iter().zip(&cold.solutions) {
        assert_converged(started);
        assert_solutions_close(&started.demeaned, &cold.demeaned, 1e-8);
    }
}

#[test]
fn borrowed_inputs_keep_their_starts() {
    let (panel, y) = (Panel::new(), response(8191));
    let solver = Solver::new(panel.design(), None, None, quiet()).expect("solver");
    let cold = solve_one(&solver, &y, &tight());
    let inputs = vec![ResponseInput::new(&y).with_start(&cold.x)];
    let borrowed = one(solver.solve(&inputs, &tight(), quiet()));
    let owned = one(solver.solve(inputs, &tight(), quiet()));
    assert!(borrowed.iterations < cold.iterations);
    assert_eq!(borrowed.iterations, owned.iterations);
    assert_eq!(borrowed.x, owned.x);
}

#[test]
fn a_start_that_does_not_fit_is_refused() {
    let (panel, y) = (Panel::new(), response(8191));
    let solver = Solver::new(panel.design(), None, None, quiet()).expect("solver");
    let refused = |start: Vec<f64>| {
        let response = ResponseInput::new(&y).with_start(start);
        solver.solve([response], None, quiet()).unwrap_err()
    };
    let n = solver.n_dofs();
    let short = refused(vec![0.0; n - 1]);
    assert!(
        matches!(short, WithinError::StartLengthMismatch { expected, got } if (expected, got) == (n, n - 1)),
        "{short:?}"
    );
    let mut start = vec![0.0; n];
    start[4] = f64::NAN;
    let nan = refused(start);
    assert!(
        matches!(nan, WithinError::InvalidStart { index: 4, .. }),
        "{nan:?}"
    );
}
