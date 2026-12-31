//! Benchmark: input-path cost — owned columns vs borrowed views (C vs F order).
//! Bench IDs keep their pre-frame names so criterion baselines stay comparable.

use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, SamplingMode};
use ndarray::{Array2, ShapeBuilder};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use within::config::{LsmrOptions, PreconditionerConfig};
use within::{Control, Solver};

const TOL: f64 = 1e-6;
const MAXITER: usize = 20;

struct Problem {
    /// C-contiguous (n_obs, n_factors) category array.
    categories_c: Array2<u32>,
    /// F-contiguous (n_obs, n_factors) category array (same data).
    categories_f: Array2<u32>,
    y: Vec<f64>,
    params: LsmrOptions<'static>,
    preconditioner: Option<PreconditionerConfig>,
    label: String,
}

fn generate_problem(n_obs: usize, n_lev: &[usize], seed: u64) -> Problem {
    let n_factors = n_lev.len();
    let mut rng = SmallRng::seed_from_u64(seed);

    let mut categories_c = Array2::<u32>::zeros((n_obs, n_factors));
    for i in 0..n_obs {
        for (q, &nl) in n_lev.iter().enumerate() {
            categories_c[[i, q]] = rng.random_range(0..nl as u32);
        }
    }

    // F-contiguous copy of the same data.
    let categories_f = {
        let mut f = Array2::<u32>::zeros(categories_c.dim().f());
        f.assign(&categories_c);
        f
    };
    assert!(!categories_f.is_standard_layout(), "should be F-order");

    let y: Vec<f64> = (0..n_obs).map(|_| rng.random::<f64>()).collect();

    let params = LsmrOptions {
        tol: TOL,
        maxiter: MAXITER,
        ..Default::default()
    };
    // Pinned, not the default: the ladder would rebuild and possibly escalate inside `b.iter()`.
    let preconditioner = Some(PreconditionerConfig::Schwarz(within::Schwarz::default()));

    let label = format!(
        "{}FE {} n={}",
        n_factors,
        n_lev
            .iter()
            .map(|n| format!("{n}"))
            .collect::<Vec<_>>()
            .join("x"),
        n_obs,
    );

    Problem {
        categories_c,
        categories_f,
        y,
        params,
        preconditioner,
        label,
    }
}

fn bench_store_backends(c: &mut Criterion) {
    let mut group = c.benchmark_group("store_backend");
    group.sample_size(10);
    group.sampling_mode(SamplingMode::Flat);
    group.warm_up_time(Duration::from_millis(100));
    group.measurement_time(Duration::from_millis(500));

    let cases: Vec<(usize, Vec<usize>, u64)> = vec![
        (100_000, vec![500, 500], 42),
        (500_000, vec![1000, 1000], 43),
        (1_000_000, vec![2000, 2000], 44),
        (1_000_000, vec![500, 500, 500], 45),
        (2_000_000, vec![5000, 5000], 46),
    ];

    for (n_obs, n_lev, seed) in &cases {
        let p = generate_problem(*n_obs, n_lev, *seed);
        let precond_ref = p.preconditioner.as_ref();

        // C-order view: ingest copies each strided column once.
        group.bench_function(BenchmarkId::new("Array(C)", &p.label), |b| {
            b.iter(|| {
                let solver =
                    Solver::new(p.categories_c.view(), None, precond_ref, Control::default())
                        .unwrap();
                let r = solver.solve([&p.y], &p.params, Control::default()).unwrap();
                assert!(r.solutions[0].converged());
            });
        });

        // F-order view: contiguous columns borrowed zero-copy.
        group.bench_function(BenchmarkId::new("Array(F)", &p.label), |b| {
            b.iter(|| {
                let solver =
                    Solver::new(p.categories_f.view(), None, precond_ref, Control::default())
                        .unwrap();
                let r = solver.solve([&p.y], &p.params, Control::default()).unwrap();
                assert!(r.solutions[0].converged());
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_store_backends);
criterion_main!(benches);
