//! Varying slopes on one factor (#59, #60): coefficient recovery in the
//! user's parametrization, fitted-value invariance under the internal
//! reparametrization, and deterministic rank-drop reporting.

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rstest::rstest;
use within::{
    Channel, CoefficientAddress, Effect, LsmrOptions, PreconditionerConfig, SolveResult, Solver,
};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::{additive, assert_converged, assert_solutions_close, quiet};

const TOL: f64 = 1e-6;

fn assert_close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= TOL * (1.0 + expected.abs()),
        "{what}: got {actual}, expected {expected}"
    );
}

/// Per-level weighted OLS of `y` on `[1, z]` — the un-reparametrized
/// reference fit for an `f[z]` term. Levels with degenerate `z` are the
/// caller's concern.
fn per_level_intercept_slope(
    levels: &[u32],
    z: &[f64],
    y: &[f64],
    w: Option<&[f64]>,
    n_levels: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut s = vec![[0.0f64; 5]; n_levels];
    for i in 0..levels.len() {
        let wi = w.map_or(1.0, |w| w[i]);
        let acc = &mut s[levels[i] as usize];
        acc[0] += wi;
        acc[1] += wi * z[i];
        acc[2] += wi * z[i] * z[i];
        acc[3] += wi * y[i];
        acc[4] += wi * z[i] * y[i];
    }
    let mut a = vec![0.0; n_levels];
    let mut b = vec![0.0; n_levels];
    for l in 0..n_levels {
        let [sw, sz, szz, sy, szy] = s[l];
        let denom = sw * szz - sz * sz;
        b[l] = (sw * szy - sz * sy) / denom;
        a[l] = (sy - b[l] * sz) / sw;
    }
    (a, b)
}

fn synthetic_y(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (i as f64 * 0.9 - 1.0).sin() * 2.0 + 0.5)
        .collect()
}

fn solve_with(
    levels: &[u32],
    z: &[f64],
    intercept: bool,
    weights: Option<&[f64]>,
    y: &[f64],
    config: &PreconditionerConfig,
) -> SolveResult {
    Solver::new(
        vec![Effect::new(levels, intercept, [z]).expect("effect")],
        weights,
        config,
        quiet(),
    )
    .expect("solver")
    .solve([y], &LsmrOptions::default(), quiet())
    .expect("solve")
}

fn solve_single(
    levels: &[u32],
    z: &[f64],
    intercept: bool,
    weights: Option<&[f64]>,
    y: &[f64],
) -> SolveResult {
    solve_with(
        levels,
        z,
        intercept,
        weights,
        y,
        &PreconditionerConfig::default(),
    )
}

/// `unidentified` as comparable `(term, level, column)` triples.
fn drops(r: &SolveResult) -> Vec<(usize, u32, usize)> {
    r.unidentified
        .iter()
        .map(|d| (d.channel.term, d.level, d.channel.column))
        .collect()
}

fn coefficient(r: &SolveResult, level: u32, column: usize) -> f64 {
    let index = r
        .layout
        .index(CoefficientAddress {
            channel: Channel { term: 0, column },
            level,
        })
        .expect("observed level has a coefficient");

    r.solutions[0].x[index]
}

#[test]
fn single_slope_recovers_per_level_ols_and_fitted_values() {
    // Non-monotonic factor so the locality sort is genuinely exercised.
    let levels: Vec<u32> = vec![2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1];
    let z: Vec<f64> = vec![
        0.5, -1.2, 3.3, 1.5, 0.7, -2.1, 2.5, 1.9, 0.4, -0.5, -1.0, 1.1,
    ];
    let y = synthetic_y(levels.len());

    let result = solve_single(&levels, &z, true, None, &y);
    let r = &result.solutions[0];
    assert!(r.converged());
    assert!(result.unidentified.is_empty());

    let (a, b) = per_level_intercept_slope(&levels, &z, &y, None, 3);
    for l in 0..3 {
        assert_close(r.x[l], a[l], &format!("intercept of level {l}"));
        assert_close(r.x[3 + l], b[l], &format!("slope of level {l}"));
    }
    // Fitted values must equal the un-reparametrized fit.
    for i in 0..levels.len() {
        let l = levels[i] as usize;
        assert_close(
            y[i] - r.demeaned[i],
            a[l] + b[l] * z[i],
            &format!("fitted value {i}"),
        );
    }
}

#[test]
fn slope_only_term_recovers_per_level_projection() {
    let levels: Vec<u32> = vec![0, 0, 0, 1, 1, 1, 2, 2, 2];
    let z: Vec<f64> = vec![1.0, 2.0, -1.5, 0.5, 3.0, 1.0, -2.0, 0.7, 1.3];
    let y = synthetic_y(levels.len());

    let result = solve_single(&levels, &z, false, None, &y);
    let r = &result.solutions[0];
    assert!(r.converged());
    assert!(result.unidentified.is_empty());
    assert_eq!(r.x.len(), 3);

    // Reference: per-level projection onto z alone, b = Σzy / Σz².
    for (l, &x) in r.x.iter().enumerate() {
        let (szy, szz) = levels
            .iter()
            .zip(z.iter().zip(y.iter()))
            .filter(|(&li, _)| li as usize == l)
            .fold((0.0, 0.0), |(szy, szz), (_, (&zi, &yi))| {
                (szy + zi * yi, szz + zi * zi)
            });
        assert_close(x, szy / szz, &format!("slope of level {l}"));
    }
    for i in 0..levels.len() {
        let l = levels[i] as usize;
        assert_close(
            y[i] - r.demeaned[i],
            r.x[l] * z[i],
            &format!("fitted value {i}"),
        );
    }
}

#[test]
fn rank_drops_report_deterministically_with_exact_zeros() {
    // Level 1 never occurs and is compacted away. Level 2's slope is constant,
    // so only that slope is unidentified.
    let levels: Vec<u32> = vec![0, 0, 0, 2, 2, 2, 3, 3, 3];
    let z: Vec<f64> = vec![1.0, 2.0, -1.5, 2.5, 2.5, 2.5, -2.0, 0.7, 1.3];
    let y = synthetic_y(levels.len());
    let run = |config: &PreconditionerConfig| solve_with(&levels, &z, true, None, &y, config);

    let result = run(&additive());
    let r = &result.solutions[0];
    assert!(r.converged());
    // Ascending (level, column) order.
    assert_eq!(drops(&result), [(0, 2, 1)]);

    // Minimal-norm 0 at exactly the dropped slot; everything else finite.
    assert_eq!(r.x.len(), 6);
    assert_eq!(coefficient(&result, 2, 1), 0.0);
    assert!(r.x.iter().all(|v| v.is_finite()));

    // The constant level degrades to intercept-only: a = mean(y within level).
    assert_close(
        coefficient(&result, 2, 0),
        (y[3] + y[4] + y[5]) / 3.0,
        "constant level intercept",
    );
    let (a, b) = per_level_intercept_slope(&levels, &z, &y, None, 4);
    for l in [0u32, 3] {
        assert_close(
            coefficient(&result, l, 0),
            a[l as usize],
            &format!("intercept of level {l}"),
        );
        assert_close(
            coefficient(&result, l, 1),
            b[l as usize],
            &format!("slope of level {l}"),
        );
    }

    // The diagonal preconditioner agrees with Schwarz.
    let diag = run(&PreconditionerConfig::Diagonal);
    assert_eq!(diag.unidentified, result.unidentified);
    for (i, (d, j)) in r.x.iter().zip(diag.solutions[0].x.iter()).enumerate() {
        assert_close(*j, *d, &format!("coefficient {i}"));
    }
}

/// A slope's units change its coefficients, not the fit: a slope that depends on two others drops
/// however small one of them is beside the rest.
#[rstest]
fn a_dependent_slope_drops_in_any_units(
    #[values(1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5)] scale: f64,
    #[values([0, 1, 2], [2, 1, 0], [1, 2, 0])] order: [usize; 3],
) {
    let (n_levels, rows) = (200, 5);
    let n = n_levels * rows;
    let mut rng = SmallRng::seed_from_u64(807);
    let levels: Vec<u32> = (0..n).map(|i| (i / rows) as u32).collect();
    let year: Vec<f64> = (0..n).map(|i| (i % rows) as f64 - 2.4).collect();
    let large: Vec<f64> = (0..n).map(|_| 100.0 * rng.random::<f64>()).collect();
    let y: Vec<f64> = (0..n).map(|_| rng.random::<f64>() - 0.5).collect();

    let small: Vec<f64> = year.iter().map(|t| scale * t).collect();
    let both: Vec<f64> = (large.iter().zip(&small))
        .map(|(l, s)| 0.5 * l + s)
        .collect();
    let slopes = [&small[..], &large[..], &both[..]];
    let solve = |slopes: &[&[f64]]| {
        let effect = Effect::new(&levels, true, slopes.iter().copied()).unwrap();
        let config = PreconditionerConfig::default();
        let solver = Solver::new(vec![effect], None, &config, quiet()).unwrap();
        solver
            .solve([&y], &LsmrOptions::default(), quiet())
            .unwrap()
    };
    let independent = solve(&[&year, &large]);
    let dependent = solve(&order.map(|j| slopes[j]));

    assert_eq!(dependent.unidentified.len(), n_levels);
    let fits = [&independent, &dependent].map(|r| &r.solutions[0].demeaned);
    for (i, (expected, actual)) in fits[0].iter().zip(fits[1]).enumerate() {
        assert_close(*actual, *expected, &format!("residual {i}"));
    }
}

/// Of two slopes proportional up to the rank tolerance every level drops the smaller, so
/// coefficients compare across levels.
#[rstest]
#[case::three_times(3.0, 0.0, 0.0)]
#[case::a_tenth(0.1, 0.0, 0.0)]
#[case::a_thousand_times(1000.0, 0.0, 0.0)]
#[case::nearly_equal_and_near_another_slope(1.0 + 1e-8, 1.0, 0.0)]
#[case::stored_as_f32(365.0, 0.0, 1e-7)]
fn the_smaller_of_two_proportional_slopes_drops(
    #[case] factor: f64,
    #[case] along_large: f64,
    #[case] rounding: f64,
) {
    let (n_levels, rows) = (200, 5);
    let n = n_levels * rows;
    let mut rng = SmallRng::seed_from_u64(809);
    let mut random = |scale: f64| -> Vec<f64> {
        (0..n)
            .map(|_| scale * (rng.random::<f64>() - 0.5))
            .collect()
    };
    let (large, own, y) = (random(1e4), random(1.0), random(1.0));
    let z: Vec<f64> = (large.iter().zip(&own))
        .map(|(l, o)| along_large * l + o)
        .collect();
    let levels: Vec<u32> = (0..n).map(|i| (i / rows) as u32).collect();
    let multiple: Vec<f64> = (z.iter().zip(random(rounding)))
        .map(|(z, e)| factor * z * (1.0 + e))
        .collect();

    let effect = Effect::new(&levels, true, [&large[..], &z, &multiple]).unwrap();
    let solver = Solver::new(vec![effect], None, None, quiet()).unwrap();
    let result = solver.solve([&y], None, quiet()).unwrap();
    let smaller = if factor > 1.0 { 2 } else { 3 };
    let expected: Vec<_> = (0..n_levels as u32).map(|l| (0, l, smaller)).collect();
    assert!(drops(&result) == expected);
}

#[test]
fn weighted_solve_matches_closed_form_and_masks_zero_weight_rows() {
    // Identification is judged over positive-weight rows, so level 2's slope drops.
    let levels: Vec<u32> = vec![0, 1, 0, 1, 0, 1, 2, 2, 2];
    let z: Vec<f64> = vec![0.5, -1.2, 3.3, 1.5, 0.7, -2.1, 5.0, 5.0, 7.0];
    let w: Vec<f64> = vec![1.0, 0.5, 2.0, 1.5, 3.0, 1.0, 1.0, 1.0, 0.0];
    let y = synthetic_y(levels.len());

    let result = solve_single(&levels, &z, true, Some(&w), &y);
    let r = &result.solutions[0];
    assert!(r.converged());
    assert_eq!(drops(&result), [(0, 2, 1)]);
    assert_eq!(r.x[3 + 2], 0.0);

    let (a, b) = per_level_intercept_slope(&levels, &z, &y, Some(&w), 3);
    for l in 0..2 {
        assert_close(r.x[l], a[l], &format!("intercept of level {l}"));
        assert_close(r.x[3 + l], b[l], &format!("slope of level {l}"));
    }
    // The masked level's intercept is the weighted mean over its w>0 rows.
    assert_close(r.x[2], (y[6] + y[7]) / 2.0, "masked level intercept");
}

#[test]
fn zero_weight_garbage_does_not_poison_identification() {
    let levels: Vec<u32> = vec![0, 0, 0, 1, 1, 1];
    // Pins the left-to-right `w * z * z`: `0 * z` kills it before the square overflows.
    let z: Vec<f64> = vec![1.0, 2.0, 3.0, 5.0, 7.0, 1e300];
    let w: Vec<f64> = vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0];
    let y = synthetic_y(levels.len());
    let run = |config: &PreconditionerConfig| solve_with(&levels, &z, true, Some(&w), &y, config);

    let result = run(&additive());
    let r = &result.solutions[0];
    assert!(result.unidentified.is_empty());
    let (a, b) = per_level_intercept_slope(&levels, &z, &y, Some(&w), 2);
    for l in 0..2 {
        assert_close(r.x[l], a[l], &format!("intercept of level {l}"));
        assert_close(r.x[2 + l], b[l], &format!("slope of level {l}"));
    }

    let diag = run(&PreconditionerConfig::Diagonal);
    for (i, (d, j)) in r.x.iter().zip(diag.solutions[0].x.iter()).enumerate() {
        assert_close(*j, *d, &format!("coefficient {i}"));
    }
}

#[test]
fn three_slopes_solve_bounded_with_exact_rank_drops() {
    // Strongly correlated slopes, and level 1's z2/z3 are exactly collinear on top.
    let n = 24;
    let levels: Vec<u32> = (0..n).map(|i| (i % 3) as u32).collect();
    let z1: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() * 2.0).collect();
    let z2: Vec<f64> = (0..n)
        .map(|i| 0.95 * z1[i] + 0.1 * (i as f64 * 0.9 + 0.2).cos())
        .collect();
    let z3: Vec<f64> = (0..n)
        .map(|i| {
            if i % 3 == 1 {
                2.0 * z2[i]
            } else {
                -0.8 * z1[i] + 0.15 * (i as f64 * 1.7).sin() + 0.1
            }
        })
        .collect();
    let y = synthetic_y(n);

    let result = Solver::new(
        vec![Effect::new(&levels, true, [&z1[..], &z2, &z3]).expect("effect")],
        None,
        PreconditionerConfig::default(),
        quiet(),
    )
    .expect("solver")
    .solve([&y], &LsmrOptions::default(), quiet())
    .expect("solve");
    let r = &result.solutions[0];
    assert!(r.converged());
    assert!(
        r.iterations <= 30,
        "conditioning cliff: {} iterations",
        r.iterations
    );

    // The pivot keeps the larger-variance z3, so z2's column reads exactly 0.
    assert_eq!(drops(&result), [(0, 1, 2)]);
    assert_eq!(r.x[2 * 3 + 1], 0.0);

    // The exact projection and the reported coefficients together pin them with no oracle.
    for l in 0..3 {
        for col in [None, Some(&z1), Some(&z2), Some(&z3)] {
            let dot: f64 = (0..n)
                .filter(|&i| levels[i] as usize == l)
                .map(|i| r.demeaned[i] * col.map_or(1.0, |z| z[i]))
                .sum();
            assert!(dot.abs() < 1e-6, "level {l}: residual·column = {dot}");
        }
    }
    for i in 0..n {
        let l = levels[i] as usize;
        let fitted = r.x[l] + r.x[3 + l] * z1[i] + r.x[6 + l] * z2[i] + r.x[9 + l] * z3[i];
        assert_close(y[i] - r.demeaned[i], fitted, &format!("fitted value {i}"));
    }
}

/// Workers who move between firms next to each other on one line, both terms with a slope on the
/// year, or nearly: slow variants of a shift between the two took hundreds of iterations.
#[rstest]
#[case::equal(|_, z| z)]
#[case::nearly_equal(|i, z| z + 1e-3 * (i as f64).sin())]
#[case::in_other_units(|i, z| 7.0 - 12.0 * (z + 1e-3 * (i as f64).sin()))]
#[case::since_each_worker_started(|i, z| z - (i / 8 * 7 % 30) as f64)]
fn a_covariate_two_terms_share_converges_fast(
    #[case] of_worker: fn(usize, f64) -> f64,
    #[values(false, true)] third_term: bool,
) {
    let n = 16_000;
    let mix = |i: usize| i.wrapping_mul(2_654_435_761) >> 9;
    let worker: Vec<u32> = (0..n).map(|i| (i / 8) as u32).collect();
    let firm: Vec<u32> = (0..n).map(|i| (i / 16 + mix(i) % 4) as u32).collect();
    let year: Vec<f64> = (0..n).map(|i| (2000 + i % 8) as f64).collect();
    let of_workers: Vec<f64> = (0..n).map(|i| of_worker(i, year[i])).collect();
    let y: Vec<f64> = (0..n).map(|i| (i * 40_503 % 1_009) as f64).collect();
    let mut effects = vec![
        Effect::new(&worker, true, [&of_workers[..]]).expect("workers"),
        Effect::new(&firm, true, [&year[..]]).expect("firms"),
    ];
    // Of the most levels, so eliminated in place of the workers.
    let spell: Vec<u32> = (0..n).map(|i| (i / 4) as u32).collect();
    if third_term {
        effects.push(Effect::new(&spell, true, []).expect("spells"));
    }
    let solver = Solver::new(effects, None, additive(), quiet()).expect("solver");
    let r = common::solve_one(&solver, &y, &LsmrOptions::default());
    assert_converged(&r);
    assert!(r.iterations <= 40, "{}", r.iterations);
}

/// Several slopes put one kept term's unknowns in more subdomains than the other's. Where few rows
/// tell the two terms apart, `1/√c` weights on the unknowns took 69 and 439 iterations.
#[rstest]
#[case::mixed(2)]
#[case::nearly_nested(100)]
fn several_slopes_on_a_kept_term_converge_fast(#[case] one_in: usize) {
    let n = 48_000;
    let mix = |i: usize, salt: u64| {
        let z = (i as u64 ^ salt << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((z ^ z >> 31).wrapping_mul(0x94D0_49BB_1331_11EB) >> 33) as usize
    };
    let worker: Vec<u32> = (0..n).map(|i| (i / 8) as u32).collect();
    let moves = |i: usize| if mix(i, 1) % 3 == 0 { i } else { i / 8 };
    let firm: Vec<u32> = (0..n).map(|i| (mix(moves(i), 2) % 600) as u32).collect();
    // Ten firms to a region, but for one row in `one_in`, which is in the next.
    let region = |i: usize| (firm[i] / 10 + (mix(i, 3) % one_in == 0) as u32).min(59);
    let region: Vec<u32> = (0..n).map(region).collect();
    let slopes: [Vec<f64>; 5] = std::array::from_fn(|k| {
        (0..n)
            .map(|i| (mix(i, 4 + k as u64) % 1_009) as f64)
            .collect()
    });
    let y: Vec<f64> = (0..n).map(|i| (mix(i, 9) % 1_009) as f64).collect();
    let effects = vec![
        Effect::new(&worker, true, []).expect("workers"),
        Effect::new(&firm, true, slopes.each_ref().map(|z| &z[..])).expect("firms"),
        Effect::new(&region, true, []).expect("regions"),
    ];
    let solver = Solver::new(effects, None, additive(), quiet()).expect("solver");
    let r = common::solve_one(&solver, &y, &LsmrOptions::default());
    assert_converged(&r);
    assert!(r.iterations <= 40, "{}", r.iterations);
}

/// A row where the shared covariate is at its mean couples nothing: rounding must not join slopes the
/// data keep apart.
#[test]
fn a_shared_covariate_at_its_mean_couples_nothing() {
    let z = [0.0, 2.0, 1.0, 1.0, 2.0, 0.0, 1.0, 1.0].map(|k| k * 0.1 + 0.3);
    let effect = |levels| Effect::new(levels, true, [&z[..]]).expect("effect");
    let effects = vec![
        effect(&[0, 2, 1, 2, 1, 1, 0, 1]),
        effect(&[0, 2, 0, 2, 2, 1, 2, 1]),
    ];
    let solver = Solver::new(effects, None, additive(), quiet()).expect("solver");
    let y = [1.0, -2.0, 0.5, 3.0, -1.5, 2.5, 0.0, 1.0];
    let r = common::solve_one(&solver, &y, &LsmrOptions::default());
    assert_converged(&r);
    assert!(r.iterations <= 10, "{}", r.iterations);
}

/// A row far lighter than the others of its level, a value far smaller, or one without weight far
/// larger leaves the fit of the others alone.
#[rstest]
#[case::light_row(true, vec![vec![1.0, 0.0, 0.0]], vec![1e-280, 1e250, 1e250], [0.0, -0.5, 0.5])]
#[case::small_value(false, vec![vec![1.0, 1e-300, 0.0]], vec![1.0; 3], [0.0, -0.5, 0.5])]
#[case::weightless_row(
    true,
    vec![vec![0.2, 0.0, 0.0, 1.7e308], vec![0.2, 0.1, 0.0, 1.7e308]],
    vec![1.0, 1.0, 1.0, 0.0],
    [0.0; 3]
)]
fn a_level_past_the_float_range_is_solved(
    #[case] intercept: bool,
    #[case] slopes: Vec<Vec<f64>>,
    #[case] weights: Vec<f64>,
    #[case] residual: [f64; 3],
    #[values(PreconditionerConfig::Diagonal, additive())] config: PreconditionerConfig,
) {
    let level = vec![0; weights.len()];
    let effects = vec![
        Effect::new(&level, true, []).expect("effect"),
        Effect::new(&level, intercept, slopes.iter().map(Vec::as_slice)).expect("effect"),
    ];
    let solver = Solver::new(effects, Some(&weights), config, quiet()).expect("solver");
    let y = &[3.0, 1.0, 2.0, 0.0][..weights.len()];
    let r = common::solve_one(&solver, y, &LsmrOptions::default());
    assert_converged(&r);
    // Not the row without weight: its slope entry is past the range.
    assert_solutions_close(&r.demeaned[..3], &residual, TOL);
}

/// The covariate two terms share can overflow on a row without weight, which must not fail the build.
#[test]
fn a_shared_covariate_past_the_float_range_builds() {
    let a = [6e306, 0.0, 0.03125, 0.0, -0.03125];
    let b = [6e306, 0.03125, 0.0, -0.03125, 0.0];
    let sum: Vec<f64> = a.iter().zip(b).map(|(a, b)| a + b).collect();
    let effects = vec![
        Effect::new(&[0; 5], true, [&a[..], &b]).expect("effect"),
        Effect::new(&[0, 0, 0, 1, 1], true, [&sum[..]]).expect("effect"),
    ];
    let weights = [0.0, 1.0, 1.0, 1.0, 1.0];
    Solver::new(effects, Some(&weights), additive(), quiet()).expect("solver");
}
