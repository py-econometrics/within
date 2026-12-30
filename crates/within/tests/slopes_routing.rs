//! Cross-factor signed routing (#61): slope terms solving alongside other
//! factors through balanced/scaled signed subdomains, with frustrated
//! components factored as they are, densely or by signed elimination (#62).

use rstest::rstest;
use within::{
    Effect, LocalSolverConfig, LsmrOptions, Preconditioner, PreconditionerConfig, SchurMode, Solver,
};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::{additive, quiet};

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed
}

#[test]
fn two_factor_slope_solves_with_bounded_iterations() {
    // The signed (f-slope, g-int) pair is structurally balanced after centering.
    let n = 50_000;
    let n_f = 200u64;
    let mut seed = 42u64;
    let f: Vec<u32> = (0..n).map(|_| (lcg(&mut seed) % n_f) as u32).collect();
    let g: Vec<u32> = (0..n).map(|_| (lcg(&mut seed) % 2) as u32).collect();
    let z: Vec<f64> = (0..n)
        .map(|_| (lcg(&mut seed) % 2001) as f64 / 1000.0 - 1.0)
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let fl = f[i] as f64;
            (fl * 0.013).sin()
                + (0.5 + (fl * 0.037).cos()) * z[i]
                + 0.8 * g[i] as f64
                + (i as f64 * 0.61).sin() * 0.3
        })
        .collect();

    let effects = vec![
        Effect::new(&f, true, [&z[..]]).expect("slope effect"),
        Effect::new(&g, true, []).expect("plain effect"),
    ];
    let result = Solver::new(effects, None, additive(), quiet())
        .expect("signed routing builds")
        .solve([&y], &LsmrOptions::default(), quiet())
        .expect("solve");
    let r = &result.solutions[0];

    assert!(r.converged());
    assert!(r.iterations <= 50, "iterations = {}", r.iterations);
    assert!(result.unidentified.is_empty());
}

#[test]
fn unit_trends_plus_time_effects_boundary() {
    // Odd T zeroes the orthogonalized trend mid-period, so the signed pair keeps a live 1×1 route.
    let (n_units, n_times) = (30usize, 9usize);
    let n = n_units * n_times;
    let unit: Vec<u32> = (0..n).map(|i| (i / n_times) as u32).collect();
    let time: Vec<u32> = (0..n).map(|i| (i % n_times) as u32).collect();
    let t: Vec<f64> = time.iter().map(|&k| k as f64).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let u = unit[i] as f64;
            let k = time[i] as f64;
            (u * 0.31).sin() * 2.0
                + (0.1 + (u * 0.7).cos() * 0.05) * k
                + (k * 0.9).sin()
                + (i as f64 * 1.3).sin() * 0.2
        })
        .collect();

    let effects = vec![
        Effect::new(&unit, true, [&t[..]]).expect("trend effect"),
        Effect::new(&time, true, []).expect("time effect"),
    ];
    let r = common::one(
        Solver::new(effects, None, additive(), quiet())
            .expect("PSD-boundary routing builds")
            .solve([&y], &LsmrOptions::default(), quiet()),
    );

    assert!(r.converged());
    assert!(r.iterations <= 60, "iterations = {}", r.iterations);
}

#[test]
fn small_frustrated_component_solves() {
    // Rows (−,+,+)/(−,−,+) contain a negative 4-cycle: the minimal frustrated component.
    let f = [0u32, 0, 0, 1, 1, 1];
    let g = [0u32, 1, 2, 0, 1, 2];
    let z = [-2.0, 1.0, 1.0, -1.0, -1.0, 2.0];
    let y = [1.0, -2.0, 0.5, 3.0, -1.5, 2.5];
    let effects = vec![
        Effect::new(&f, true, [&z[..]]).expect("slope effect"),
        Effect::new(&g, true, []).expect("plain effect"),
    ];

    let result = Solver::new(effects, None, additive(), quiet())
        .expect("frustrated component builds")
        .solve([&y], &LsmrOptions::default(), quiet())
        .expect("solve");
    let r = &result.solutions[0];
    assert!(r.converged());
    assert!(result.unidentified.is_empty());

    for level in 0..2u32 {
        for slope in [None, Some(&z)] {
            let dot: f64 = (0..y.len())
                .filter(|&i| f[i] == level)
                .map(|i| r.demeaned[i] * slope.map_or(1.0, |z| z[i]))
                .sum();
            assert!(dot.abs() < 1e-6, "f level {level}: residual·column = {dot}");
        }
    }
    for level in 0..3u32 {
        let dot: f64 = (0..y.len())
            .filter(|&i| g[i] == level)
            .map(|i| r.demeaned[i])
            .sum();
        assert!(dot.abs() < 1e-6, "g level {level}: residual·column = {dot}");
    }
    for i in 0..y.len() {
        let fitted = r.x[f[i] as usize] + r.x[2 + f[i] as usize] * z[i] + r.x[4 + g[i] as usize];
        assert!(
            (y[i] - r.demeaned[i] - fitted).abs() < 1e-6,
            "fitted value {i}"
        );
    }
}

#[test]
fn frustrated_two_factor_slope_solves_with_bounded_iterations() {
    // A ≥3-level partner generically closes negative cycles: the realistic frustrated regime.
    let n = 50_000;
    let n_f = 200u64;
    let mut seed = 47u64;
    let f: Vec<u32> = (0..n).map(|_| (lcg(&mut seed) % n_f) as u32).collect();
    let g: Vec<u32> = (0..n).map(|_| (lcg(&mut seed) % 5) as u32).collect();
    let z: Vec<f64> = (0..n)
        .map(|_| (lcg(&mut seed) % 2001) as f64 / 1000.0 - 1.0)
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let fl = f[i] as f64;
            (fl * 0.013).sin()
                + (0.5 + (fl * 0.037).cos()) * z[i]
                + 0.4 * g[i] as f64
                + (i as f64 * 0.61).sin() * 0.3
        })
        .collect();

    let effects = vec![
        Effect::new(&f, true, [&z[..]]).expect("slope effect"),
        Effect::new(&g, true, []).expect("plain effect"),
    ];
    let result = Solver::new(effects, None, additive(), quiet())
        .expect("frustrated routing builds")
        .solve([&y], &LsmrOptions::default(), quiet())
        .expect("solve");
    let r = &result.solutions[0];

    assert!(r.converged());
    assert!(r.iterations <= 80, "iterations = {}", r.iterations);
    assert!(result.unidentified.is_empty());
}

/// Above the dense threshold a frustrated component is eliminated signed and sampled: it gives the
/// fit its dense factorization gives, from less memory. Its Gremban cover would take more than either.
#[test]
fn large_frustrated_component_solves_as_dense() {
    let n = 20_000;
    let mut seed = 11u64;
    let mut draw = |m: u64| -> Vec<u64> { (0..n).map(|_| (lcg(&mut seed) >> 33) % m).collect() };
    let f: Vec<u32> = draw(400).into_iter().map(|l| l as u32).collect();
    let g: Vec<u32> = draw(150).into_iter().map(|l| l as u32).collect();
    let z: Vec<f64> = draw(2001)
        .iter()
        .map(|&v| v as f64 / 1000.0 - 1.0)
        .collect();
    let y: Vec<f64> = draw(2001)
        .iter()
        .map(|&v| v as f64 / 1000.0 - 1.0)
        .collect();
    let options = LsmrOptions {
        tol: 1e-11,
        ..LsmrOptions::default()
    };
    let solve = |dense_threshold: usize| {
        let effects = vec![
            Effect::new(&f, true, [&z[..]]).expect("slope effect"),
            Effect::new(&g, true, []).expect("plain effect"),
        ];
        let local_solver = LocalSolverConfig {
            dense_threshold,
            ..LocalSolverConfig::default()
        };
        let config = PreconditionerConfig::Schwarz(within::Schwarz { local_solver });
        let solver = Solver::new(effects, None, config, quiet()).expect("solver builds");
        let mut result = solver.solve([&y], &options, quiet()).expect("solve");
        let stored = postcard::to_stdvec(solver.preconditioner().expect("has preconditioner"));
        (result.solutions.remove(0), stored.expect("serialize").len())
    };
    let (sampled, sampled_bytes) = solve(LocalSolverConfig::default().dense_threshold);
    let (dense, dense_bytes) = solve(usize::MAX);
    assert!(sampled.converged() && dense.converged());
    assert!(
        sampled.iterations <= 40,
        "iterations = {}",
        sampled.iterations
    );
    assert!(
        sampled_bytes < dense_bytes,
        "{sampled_bytes} bytes sampled, {dense_bytes} dense"
    );
    for (i, (a, b)) in sampled.demeaned.iter().zip(&dense.demeaned).enumerate() {
        assert!((a - b).abs() < 1e-8, "row {i}: {a} vs {b}");
    }
}

#[test]
fn near_collinear_cross_term_direction_survives_routing() {
    // Relative surplus 5e-10 sat below the former 1e-9 SURPLUS_TOL, projecting out [1, -1].
    let c = 1.0 - 5e-10;
    let f = [0u32, 0];
    let z1 = [1.0, 0.0];
    let z2 = [c, (1.0f64 - c * c).sqrt()];
    let y: Vec<f64> = (0..2).map(|i| z1[i] - z2[i]).collect();
    let effects = vec![
        Effect::new(&f, false, [&z1[..]]).unwrap(),
        Effect::new(&f, false, [&z2[..]]).unwrap(),
    ];
    let r = common::one(
        Solver::new(effects, None, additive(), quiet())
            .expect("near-collinear pair builds")
            .solve([&y], &LsmrOptions::default(), quiet()),
    );
    assert!(r.converged());
    assert!(
        (r.x[0] - 1.0).abs() < 1e-6 && (r.x[1] + 1.0).abs() < 1e-6,
        "x = {:?}",
        r.x
    );
    let rnorm: f64 = r.demeaned.iter().map(|v| v * v).sum::<f64>().sqrt();
    let ynorm: f64 = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        rnorm <= 1e-6 * ynorm,
        "relative residual {:e}",
        rnorm / ynorm
    );
}

#[test]
fn surplus_component_sampled_matches_exact_reduction() {
    // The default arm exercises the sparse SAMPLED reduction; `Exact` is the reference (#83).
    let n = 8000usize;
    let f: Vec<u32> = (0..n).map(|i| (i % 80) as u32).collect();
    let g: Vec<u32> = (0..n).map(|i| ((i / 80) % 40) as u32).collect();
    let z: Vec<f64> = (0..n)
        .map(|i| 0.5 + ((i * 13) % 100) as f64 / 100.0)
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let fl = f[i] as f64;
            (0.5 + (fl * 0.037).cos()) * z[i]
                + 0.8 * (g[i] as f64 * 0.11).sin()
                + (i as f64 * 0.61).sin() * 0.3
        })
        .collect();

    let solve = |schur: SchurMode| {
        let effects = vec![
            Effect::new(&f, false, [&z[..]]).expect("slope effect"),
            Effect::new(&g, true, []).expect("plain effect"),
        ];
        let config = PreconditionerConfig::Schwarz(within::Schwarz {
            local_solver: within::config::LocalSolverConfig {
                schur,
                ..Default::default()
            },
        });
        Solver::new(effects, None, config, quiet())
            .expect("build")
            .solve([&y], &LsmrOptions::default(), quiet())
            .expect("solve")
    };

    let sampled_result = solve(SchurMode::Approximate(
        within::config::ApproxSchurConfig::default(),
    ));
    let sampled = &sampled_result.solutions[0];
    let result = solve(SchurMode::Exact);
    let exact = &result.solutions[0];
    assert!(sampled.converged(), "sampled arm did not converge");
    assert!(exact.converged(), "exact arm did not converge");
    assert!(sampled_result.unidentified.is_empty());
    assert!(
        sampled.iterations <= 30,
        "iterations = {}",
        sampled.iterations
    );
    // The demeaned response is the kernel-invariant deliverable; both arms must match.
    for (i, ((&s, &e), &yi)) in sampled
        .demeaned
        .iter()
        .zip(&exact.demeaned)
        .zip(&y)
        .enumerate()
    {
        assert!(
            (s - e).abs() <= 1e-6 * (1.0 + yi.abs()),
            "demeaned[{i}]: sampled {s} vs exact {e}"
        );
    }
}

/// Regression for #98: under additive Schwarz, a level observed exactly once in a slope-carrying
/// term that is not the first used to crash LSMR with a preconditioner one column short of the
/// operator. That singleton-slope direction is unidentified, yet it must still count toward the
/// map's shape, whether its term is eliminated or kept. The solve must succeed and land the same
/// identified fit the `Off`/`Diagonal` preconditioners produce.
#[rstest]
// The firm term has the most coefficients, so it is eliminated: the map acts on the worker's 3.
#[case::eliminated(vec![0, 0, 1, 1, 2, 2], vec![2, 0, 0, 1, 1, 0], 3)]
// Seven workers outnumber the firm's 6 coefficients: the firm is kept, its singleton slope last.
#[case::kept(vec![0, 1, 2, 3, 4, 5, 6, 0], vec![0, 0, 1, 1, 0, 1, 0, 2], 6)]
fn singleton_level_in_non_first_slope_term_solves_under_additive_schwarz(
    #[case] worker: Vec<u32>,
    #[case] firm: Vec<u32>,
    #[case] kept: usize,
) {
    let x: Vec<f64> = (0..worker.len())
        .map(|i| (i as f64 * 0.7).sin() + 0.1)
        .collect();
    let y: Vec<f64> = (0..worker.len())
        .map(|i| (i as f64 * 0.31 + 1.0).cos())
        .collect();
    let effects = || {
        vec![
            Effect::new(&worker[..], true, []).expect("plain effect"),
            Effect::new(&firm[..], true, [&x[..]]).expect("slope effect"),
        ]
    };

    let solver =
        Solver::new(effects(), None, additive(), quiet()).expect("Schwarz preconditioner builds");

    // The map matches the operator's column count, uncovered ones included.
    let precond = solver.preconditioner().expect("has a preconditioner");
    assert_eq!((precond.nrows(), precond.ncols()), (kept, kept));

    let result = solver
        .solve([&y], &LsmrOptions::default(), quiet())
        .expect("Schwarz solve");
    let r = &result.solutions[0];
    assert!(r.converged());
    assert_eq!(
        result
            .unidentified
            .iter()
            .map(|d| (d.channel.term, d.level, d.channel.column))
            .collect::<Vec<_>>(),
        vec![(1, 2, 1)],
    );

    // The demeaned residual is gauge-invariant, so it agrees though raw coefficients need not.
    for cfg in [PreconditionerConfig::Off, PreconditionerConfig::Diagonal] {
        let alt = Solver::new(effects(), None, cfg, quiet())
            .expect("alt preconditioner builds")
            .solve([&y], &LsmrOptions::default(), quiet())
            .expect("alt solve");
        for (i, (&d, &a)) in r
            .demeaned
            .iter()
            .zip(&alt.solutions[0].demeaned)
            .enumerate()
        {
            assert!(
                (d - a).abs() < 1e-8,
                "fit mismatch at obs {i}: default {d} vs alt {a}"
            );
        }
    }

    // A dropped column would trip Solver::new's dimension check after the round-trip.
    let bytes = postcard::to_stdvec(precond).expect("serialize");
    let restored: Preconditioner = postcard::from_bytes(&bytes).expect("deserialize");
    let reused = common::one(
        Solver::new(effects(), None, restored, quiet())
            .expect("reused preconditioner accepted")
            .solve([&y], &LsmrOptions::default(), quiet()),
    );
    for (i, (&a, &b)) in r.x.iter().zip(&reused.x).enumerate() {
        assert!(
            (a - b).abs() < 1e-9,
            "reuse coefficient drift at {i}: {a} vs {b}"
        );
    }
}

/// Dual-factor slopes reduce through the exact dense Schur; the trigger is the loading values.
/// Each case is one slope column per sloped factor, as a function of the year code.
#[rstest]
#[case::t_and_t_squared(|t: f64| t, |t: f64| t * t)]
#[case::t_squared_and_t(|t: f64| t * t, |t: f64| t)]
#[case::exp_and_t_squared(|t: f64| (0.3 * t).exp(), |t: f64| t * t)]
#[case::t_and_log(|t: f64| t, |t: f64| (1.0 + t).ln())]
fn dual_factor_slopes_build_across_loading_shapes(
    #[case] worker_loading: fn(f64) -> f64,
    #[case] firm_loading: fn(f64) -> f64,
) {
    const N_YEARS: usize = 10;
    let n_obs = 50_000;
    let n_indiv = n_obs / N_YEARS;
    let n_firm = n_indiv / 23;

    let worker: Vec<u32> = (0..n_obs).map(|i| (i / N_YEARS) as u32).collect();
    let year: Vec<u32> = (0..n_obs).map(|i| (i % N_YEARS) as u32).collect();
    let firm: Vec<u32> = (0..n_obs).map(|i| (i % n_firm) as u32).collect();
    let t: Vec<f64> = year.iter().map(|&y| y as f64).collect();

    let z_worker: Vec<f64> = t.iter().map(|&t| worker_loading(t)).collect();
    let z_firm: Vec<f64> = t.iter().map(|&t| firm_loading(t)).collect();
    let y: Vec<f64> = (0..n_obs)
        .map(|i| {
            (worker[i] as f64 * 0.017).sin() + 0.4 * z_worker[i] - 0.2 * z_firm[i]
                + (i as f64 * 0.31).cos() * 0.1
        })
        .collect();
    let effects = vec![
        Effect::new(&worker, true, [&z_worker[..]]).expect("worker slope"),
        Effect::new(&year, true, []).expect("year effect"),
        Effect::new(&firm, true, [&z_firm[..]]).expect("firm slope"),
    ];
    let r = common::one(
        Solver::new(effects, None, additive(), quiet())
            .expect("build")
            .solve([&y], &LsmrOptions::default(), quiet()),
    );
    assert!(r.converged());
}
