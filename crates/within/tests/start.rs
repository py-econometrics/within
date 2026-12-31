//! Solves that start from given coefficients.

use rstest::rstest;
use within::{
    Design, Effect, LsmrOptions, PreconditionerConfig, ResponseInput, Solution, Solver, Stop,
};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::{
    adaptive, additive, assert_converged, assert_solutions_close, make_design, one, quiet,
    solve_one,
};

const N: usize = 10_000;

fn draw(i: usize, m: usize) -> f64 {
    (i * m % 10_007) as f64 / 10_007.0 - 0.5
}

/// Firms in a ring, each tied to the next by one worker who moves, so that a solve from zero is slow.
fn firm(i: usize) -> usize {
    (i / 80 + i % 80 / 75) % 125
}

/// With a slope on the firms: a constant one in firm 7, where the data cannot identify it.
fn panel() -> Design<'static> {
    let levels = |f: fn(usize) -> usize| (0..N).map(|i| f(i) as u32).collect::<Vec<_>>();
    let (workers, firms, years) = (levels(|i| i / 10), levels(firm), levels(|i| i % 10));
    let slope = |i| if firm(i) == 7 { 2.0 } else { draw(i, 7919) };
    let slope: Vec<f64> = (0..N).map(slope).collect();
    let terms = [
        Effect::new(&workers, true, []),
        Effect::new(&firms, true, [&slope[..]]),
        Effect::new(&years, true, []),
    ];
    Design::new(terms.map(Result::unwrap)).unwrap().into_owned()
}

fn response(m: usize) -> Vec<f64> {
    (0..N).map(|i| draw(i, m) + (i / 80 % 9) as f64).collect()
}

/// Zero on every row of firm 3, and on scattered ones.
fn weights(step: f64) -> Vec<f64> {
    let weight = |i: usize| {
        if firm(i) == 3 || i.is_multiple_of(97) {
            0.0
        } else {
            1.0 + step * draw(i, 31)
        }
    };
    (0..N).map(weight).collect()
}

/// What a solution leaves of the rows that have weight.
fn weighed(solution: &Solution, weights: &[f64]) -> Vec<f64> {
    let rows = solution.demeaned.iter().zip(weights);
    rows.filter(|(_, &w)| w > 0.0).map(|(&r, _)| r).collect()
}

fn tight() -> LsmrOptions<'static> {
    LsmrOptions {
        tol: 1e-11,
        maxiter: 5000,
        ..Default::default()
    }
}

fn warm(solver: &Solver<'_>, y: &[f64], x: &[f64], options: &LsmrOptions) -> Solution {
    one(solver.solve([ResponseInput::new(y).with_start(x)], options, quiet()))
}

/// As a reweighted fit does: the start comes from a solver with other weights.
#[rstest]
fn a_start_from_other_weights_saves_iterations(
    #[values(PreconditionerConfig::Diagonal, adaptive())] preconditioner: PreconditionerConfig,
) {
    let (design, y) = (panel(), response(8191));
    let solver = |step| {
        let weights = weights(step);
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
    let weights = weights(0.500_1);
    assert_solutions_close(
        &weighed(&started, &weights),
        &weighed(&cold, &weights),
        1e-6,
    );
}

/// A start is a guess in every slot, those the data cannot identify included.
#[test]
fn junk_in_unidentified_and_eliminated_slots_is_corrected() {
    let (panel, y) = (panel(), response(8191));
    let weights = weights(0.5);
    let solver = Solver::new(panel, Some(&weights), additive(), quiet()).expect("solver");
    let result = solver.solve([&y], &tight(), quiet()).expect("solve");
    let slot = |at| result.layout.index(at).expect("a coefficient");
    let unidentified: Vec<usize> = result.unidentified.iter().copied().map(slot).collect();
    assert!(unidentified.len() >= 3, "{unidentified:?}");

    let clean = &result.solutions[0].x;
    let mut junk = clean.clone();
    unidentified.iter().for_each(|&i| junk[i] = 1e6);
    junk[..result.layout.n_levels(0).unwrap()].fill(-1e6);
    let from_junk = warm(&solver, &y, &junk, &tight());
    assert_converged(&from_junk);
    let cold = weighed(&result.solutions[0], &weights);
    assert_solutions_close(&weighed(&from_junk, &weights), &cold, 1e-8);
    assert!(unidentified.iter().all(|&i| from_junk.x[i] == 0.0));
}

/// Its reduced right-hand side is 0, for which 0 is exact: a start could only lose accuracy.
#[test]
fn a_response_in_the_largest_terms_span_ignores_its_start() {
    let panel = panel();
    let y: Vec<f64> = (0..N).map(|i| (i / 10 % 13) as f64 - 6.0).collect();
    let solver = Solver::new(panel, None, additive(), quiet()).expect("solver");
    let cold = solve_one(&solver, &y, None);
    let started = warm(&solver, &y, &vec![1.0; solver.n_dofs()], &tight());
    assert_eq!((started.iterations, started.stop), (0, Stop::Exact));
    assert_eq!(started.x, cold.x);
}

/// A shift between terms cancels but for its rounding, which no gradient sees in the largest term's means:
/// it must be within the tolerance, of `y` for an exact fit and else of the residual.
#[rstest]
#[case::exact(0.0, 1.0, true)]
#[case::exact_far(0.0, 1e10, false)]
#[case::small_residual(1e-5, 0.0, true)]
#[case::small_residual_far(1e-5, 1e2, false)]
fn a_shifted_start_converges_within_rounding(
    #[case] noise: f64,
    #[case] shift: f64,
    #[case] converges: bool,
    #[values(PreconditionerConfig::Diagonal, additive())] preconditioner: PreconditionerConfig,
) {
    let levels = |m: usize, n: usize| (0..N).map(move |i| (i * m % 10_007 % n) as u32);
    let (a, f): (Vec<u32>, Vec<u32>) = (levels(7919, 8).collect(), levels(4241, 5).collect());
    let y: Vec<f64> = (0..N)
        .map(|i| draw(a[i] as usize, 31) + draw(f[i] as usize, 47) + noise * draw(i, 8191))
        .collect();
    let weights: Vec<f64> = (0..N).map(|i| 1.0 + draw(i, 31)).collect();
    let design = make_design(vec![a, f]).unwrap();
    let solver = Solver::new(design, Some(&weights), preconditioner, quiet()).unwrap();
    let cold = solve_one(&solver, &y, &tight());
    let third = shift / 3.0;
    let mut start = cold.x.clone();
    start[..8].iter_mut().for_each(|x| *x -= third);
    start[8..].iter_mut().for_each(|x| *x += third);
    let started = warm(&solver, &y, &start, &LsmrOptions::default());
    assert_eq!(started.converged(), converges);
    if converges {
        assert_solutions_close(&started.demeaned, &cold.demeaned, 1e-9);
    }
}

/// The square of a large `y` overflows, which must not pass what the shift rounds away.
#[test]
fn a_large_response_hides_no_rounding() {
    let design = make_design(vec![vec![0, 0, 1, 1], vec![0, 1, 0, 1]]).unwrap();
    let solver = Solver::new(design, None, PreconditionerConfig::Diagonal, quiet()).unwrap();
    let (crossed, first) = ([1.0, -1.0, -1.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
    let y = [0, 1, 2, 3].map(|i| 1e155 + 1e145 * crossed[i] + 1e141 * first[i]);
    let loose = LsmrOptions {
        tol: 1e-2,
        ..Default::default()
    };
    let started = |size| warm(&solver, &y, &[size; 4], &loose);
    assert_converged(&started(1e155));
    assert_eq!(started(1e160).stop, Stop::StartRefuted);
}

/// Responses solved together, one of them without a start, on a budget only the others converge on. The
/// last starts too far off to converge, which leaves the rest as they are.
#[test]
fn each_response_has_its_own_start() {
    let panel = panel();
    let solver = Solver::new(panel, None, additive(), quiet()).expect("solver");
    let ys = [8191, 7907, 6007, 4241].map(response);
    let cold = solver.solve(&ys, &tight(), quiet()).expect("solve");
    let from = |i: usize| ResponseInput::new(&ys[i]).with_start(&cold.solutions[i].x);
    let far = vec![1e12; solver.n_dofs()];
    let responses = [
        from(0),
        ResponseInput::from(&ys[1]),
        from(2),
        ResponseInput::new(&ys[3]).with_start(&far),
    ];
    let budget = LsmrOptions {
        maxiter: 3,
        ..Default::default()
    };
    let started = solver.solve(&responses, &budget, quiet()).expect("solve");
    for i in [1, 3] {
        assert_eq!(started.solutions[i].stop, Stop::IterationLimit);
    }
    for i in [0, 2] {
        let (started, cold) = (&started.solutions[i], &cold.solutions[i]);
        assert_converged(started);
        assert_solutions_close(&started.demeaned, &cold.demeaned, 1e-8);
    }
}

/// Two terms in a chain, along which a smooth start has next to no gradient: far from the solution, a loose
/// tolerance would pass it.
#[test]
fn a_start_worse_than_zero_does_not_converge() {
    let n = 399;
    let f: Vec<u32> = (0..2 * n).map(|i| i / 2).collect();
    let a: Vec<u32> = (0..2 * n).map(|i| i / 2 + i % 2).collect();
    let y: Vec<f64> = (0..2 * n as usize).map(|i| draw(i, 4241)).collect();
    let design = make_design(vec![a, f]).unwrap();
    let solver = Solver::new(design, None, PreconditionerConfig::Diagonal, quiet()).unwrap();
    let smooth = |j: u32| 1e4 * (std::f64::consts::PI * (f64::from(j) + 0.5) / f64::from(n)).cos();
    let start: Vec<f64> = (0..=n).map(|_| 0.0).chain((0..n).map(smooth)).collect();
    let loose = LsmrOptions {
        tol: 1e-2,
        ..Default::default()
    };
    let started = warm(&solver, &y, &start, &loose);
    assert_converged(&solve_one(&solver, &y, &loose));
    assert_eq!(started.stop, Stop::StartRefuted);
}

/// The rounding of a large `y` is that of a solve from zero too: it does not refute its own solution.
#[rstest]
fn a_solution_is_a_start_at_any_offset_and_tolerance(
    #[values(0.0, 1e5, 1e8)] offset: f64,
    #[values(1e-8, 1e-10, 1e-12)] tol: f64,
) {
    let panel = panel();
    let y: Vec<f64> = response(8191).iter().map(|y| y + offset).collect();
    let solver = Solver::new(panel, None, additive(), quiet()).expect("solver");
    let options = LsmrOptions { tol, ..tight() };
    let cold = solve_one(&solver, &y, &options);
    assert_converged(&cold);
    let again = warm(&solver, &y, &cold.x, &options);
    assert_converged(&again);
    assert!(again.iterations <= 2, "{} iterations", again.iterations);
}

/// A start whose fit overflows ends the call, by the name of its response.
#[test]
fn a_start_that_overflows_is_an_error() {
    let (panel, y) = (panel(), response(8191));
    let solver = Solver::new(panel, None, None, quiet()).expect("solver");
    let start = [1.7e308, -1.7e308].repeat(solver.n_dofs() / 2);
    let far = ResponseInput::new(&y).with_start(start);
    let error = solver.solve([ResponseInput::new(&y), far], None, quiet());
    let error = error.unwrap_err().to_string();
    assert!(error.contains("right-hand side 1"), "{error}");
}
