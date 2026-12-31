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

/// What a solution leaves of the rows that have weight.
fn weighed(solution: &Solution, weights: &[f64]) -> Vec<f64> {
    let rows = solution.demeaned.iter().zip(weights);
    rows.filter(|(_, &w)| w > 0.0).map(|(&r, _)| r).collect()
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
    assert_solutions_close(
        &weighed(&started, &weights),
        &weighed(&cold, &weights),
        1e-6,
    );
}

/// A start is a guess in every slot, those the data cannot identify included.
#[test]
fn junk_in_unidentified_and_eliminated_slots_is_corrected() {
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
    let from_junk = warm(&solver, &y, &junk, &tight());
    assert_converged(&from_junk);
    let cold = weighed(&result.solutions[0], &weights);
    assert_solutions_close(&weighed(&from_junk, &weights), &cold, 1e-8);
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

/// Two terms in a chain, along which a smooth start has next to no gradient: far from the solution, a loose
/// tolerance would pass it.
#[test]
fn a_start_worse_than_zero_is_not_used() {
    let n = 399;
    let f: Vec<u32> = (0..2 * n).map(|i| i / 2).collect();
    let a: Vec<u32> = (0..2 * n).map(|i| i / 2 + i % 2).collect();
    let y: Vec<f64> = (0..2 * n as usize).map(|i| draw(i, 4241)).collect();
    let design = Design::new([&a, &f].map(|t| Effect::new(t, true, []).unwrap())).unwrap();
    let solver = Solver::new(design, None, PreconditionerConfig::Diagonal, quiet()).unwrap();
    let smooth = |j: u32| 1e4 * (std::f64::consts::PI * (f64::from(j) + 0.5) / f64::from(n)).cos();
    let start: Vec<f64> = (0..=n).map(|_| 0.0).chain((0..n).map(smooth)).collect();
    let loose = LsmrOptions {
        tol: 1e-2,
        ..Default::default()
    };
    let started = warm(&solver, &y, &start, &loose);
    assert_eq!(started.x, solve_one(&solver, &y, &loose).x);
}

/// Shifts and trends that cancel between terms, up to where the start rounds `y` away: what comes back
/// converged is `y − D x` of the `x` beside it.
#[rstest]
fn a_solution_agrees_with_its_coefficients(
    #[values(PreconditionerConfig::Diagonal, additive())] preconditioner: PreconditionerConfig,
    #[values(1.0, 1e4, 1e8, 1e12, 1e17)] size: f64,
) {
    let term = |m: usize, levels: usize| -> Vec<u32> {
        (0..N).map(|i| (i * m % 10_007 % levels) as u32).collect()
    };
    let (a, f, t) = (term(7919, 700), term(4241, 90), term(6007, 12));
    let year: Vec<f64> = t.iter().map(|&t| 2000.0 + f64::from(t)).collect();
    let y = response(8191);
    let design = Design::new([
        Effect::new(&a, true, []).unwrap(),
        Effect::new(&f, true, [&year[..]]).unwrap(),
        Effect::new(&t, true, []).unwrap(),
    ]);
    let solver = Solver::new(design.unwrap(), None, preconditioner, quiet()).unwrap();
    let cold = solve_one(&solver, &y, &tight());
    let mut start = cold.x.clone();
    start[..700].iter_mut().for_each(|x| *x -= size);
    start[700..790].iter_mut().for_each(|x| *x += size);
    start[790..880].iter_mut().for_each(|x| *x += size / 1e4);
    for (t, x) in start[880..].iter_mut().enumerate() {
        *x -= size / 1e4 * (2000.0 + t as f64);
    }
    let started = warm(&solver, &y, &start, &LsmrOptions::default());
    assert_converged(&started);
    assert_solutions_close(&started.demeaned, &cold.demeaned, 1e-6);
    let x = &started.x;
    let left = |i: usize| {
        let (a, f, t) = (a[i] as usize, f[i] as usize, t[i] as usize);
        y[i] - (x[700 + f] + x[790 + f] * year[i] + x[880 + t] + x[a])
    };
    let left: Vec<f64> = (0..N).map(left).collect();
    assert_solutions_close(&left, &started.demeaned, 1e-6);
}

/// Two terms, the first with fewer rows per level, whose rows meet at random.
fn crossed(levels: [usize; 2]) -> [Vec<u32>; 2] {
    [(7919, levels[0]), (4241, levels[1])]
        .map(|(m, levels)| (0..N).map(|i| (i * m % 10_007 % levels) as u32).collect())
}

/// A bad start can stall the diagonal where zero does not. Dropped, it leaves the solve from zero as it is
/// without one, which ran on the lower rung.
#[test]
fn a_dropped_start_leaves_the_solve_from_zero() {
    let mut climbed = 0;
    for seed in 1..60 {
        let draws = |m: usize| (0..30).map(move |i| draw(i + 31 * seed, m) + 0.5);
        let level = |m, levels: f64| draws(m).map(|u| (u * levels) as u32).collect::<Vec<_>>();
        let (a, f) = (level(7919, 4.0), level(4241, 3.0));
        let year: Vec<f64> = draws(6007).map(|u| 2000.0 + (u * 15.0).floor()).collect();
        let (z, y): (Vec<f64>, Vec<f64>) = (draws(3571).collect(), draws(8191).collect());
        let square: Vec<f64> = year.iter().map(|z| z * z).collect();
        let solver = || {
            let design = Design::new([
                Effect::new(&a, true, [&year[..], &z[..]]).unwrap(),
                Effect::new(&f, true, [&square[..], &z[..]]).unwrap(),
            ]);
            Solver::new(design.unwrap(), None, adaptive(), quiet()).unwrap()
        };
        let (cold, started) = (solver(), solver());
        let from_zero = solve_one(&cold, &y, None);
        let start = vec![1e9; started.n_dofs()];
        let from_start = warm(&started, &y, &start, &LsmrOptions::default());
        assert_eq!(from_start.x, from_zero.x, "seed {seed}");
        assert_eq!(from_start.converged, from_zero.converged, "seed {seed}");
        climbed += usize::from(started.has_escalated() && !cold.has_escalated());
    }
    assert!(climbed > 0, "no start stalls the diagonal");
}

/// Where the fit is good but not exact, the tolerance is relative to the residual, and a shift's rounding
/// is not hidden behind `y`.
#[rstest]
fn a_shifted_start_leaves_a_small_residual_orthogonal(
    #[values(1e2, 1e5, 1e8)] shift: f64,
    #[values(PreconditionerConfig::Diagonal, additive())] preconditioner: PreconditionerConfig,
) {
    let [a, f] = crossed([8, 5]);
    let noise = 1e-5;
    let y: Vec<f64> = (0..N)
        .map(|i| draw(a[i] as usize, 31) + draw(f[i] as usize, 47) + noise * draw(i, 8191))
        .collect();
    let design = Design::new([&a, &f].map(|t| Effect::new(t, true, []).unwrap())).unwrap();
    let weights: Vec<f64> = (0..N).map(|i| 1.0 + draw(i, 31)).collect();
    let solver = Solver::new(design, Some(&weights), preconditioner, quiet()).unwrap();
    let mut start = solve_one(&solver, &y, &tight()).x;
    let third = shift / 3.0;
    start[..8].iter_mut().for_each(|x| *x -= third);
    start[8..].iter_mut().for_each(|x| *x += third);
    let started = warm(&solver, &y, &start, &LsmrOptions::default());
    assert_converged(&started);
    let (mut sums, mut square) = ([0.0; 8], 0.0);
    for ((&a, r), w) in a.iter().zip(&started.demeaned).zip(&weights) {
        sums[a as usize] += w * r;
        square += w * r * r;
    }
    let gradient = sums.iter().map(|s| s * s).sum::<f64>();
    let backward = (gradient / square / (N as f64 / 8.0)).sqrt();
    assert!(backward < 2e-9, "a backward error of {backward:e}");
}

/// The largest term's coefficients overflow only once they are recovered.
#[test]
fn a_start_that_overflows_the_fit_is_dropped() {
    let slope = [1e-100; 8];
    let terms = [1, 2, 4].map(|k| (0..8).map(|i| i / k % 2).collect::<Vec<u32>>());
    let effects = terms
        .each_ref()
        .map(|t| Effect::new(t, false, [&slope[..]]).unwrap());
    let y: Vec<f64> = (0..8).map(|i| f64::from(i % 7)).collect();
    let design = Design::new(effects).unwrap();
    let solver = Solver::new(design, None, PreconditionerConfig::Diagonal, quiet()).unwrap();
    let cold = solve_one(&solver, &y, None);
    let started = warm(&solver, &y, &[1e308; 6], &LsmrOptions::default());
    assert_eq!(started.x, cold.x);
}
