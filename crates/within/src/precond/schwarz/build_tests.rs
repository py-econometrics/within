use std::env;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use super::{build, build_subdomains, n_small, pair_blocks};
use crate::config::{
    ApproxCholConfig, ApproxSchurConfig, LocalSolverConfig, ScalingConfig, ScalingFailure,
    SchurMode, DEFAULT_DENSE_SCHUR_THRESHOLD,
};
use crate::design::Design;
use crate::system::ReducedDesign;
use crate::{BuildError, BuildWarning, Control, Effect};
use schwarz_precond::{LocalSolver, MemBuffer, MemStack, Operator, SchwarzPreconditioner, Threads};

const BLOCK_ELIM_NESTED_RAYON_CHILD_ENV: &str = "WITHIN_TEST_BLOCK_ELIM_NESTED_RAYON_CHILD";

/// One plain pair: `n_keep · elim_ratio` levels, each in three weighted cells of `n_keep`.
fn synthetic_star_design(n_keep: usize, elim_ratio: usize) -> ReducedDesign<'static> {
    let (mut rows, mut cols, mut weights) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n_keep * elim_ratio {
        for (col, w) in [
            (i % n_keep, 1.0),
            ((i + 1) % n_keep, 0.8),
            ((i.wrapping_mul(17).wrapping_add(3)) % n_keep, 0.6),
        ] {
            rows.push(i as u32);
            cols.push(col as u32);
            weights.push(w);
        }
    }
    let design = Design::from_levels_for_test(vec![rows, cols]);
    design.reduce(Some(&weights)).unwrap()
}

fn run_block_elim_nested_rayon_case() {
    let n_keep = 1_024;
    let elim_ratio = 32;
    let config = LocalSolverConfig {
        approx_chol: ApproxCholConfig {
            split_merge: Some(8),
            seed: 42,
        },
        dense_threshold: DEFAULT_DENSE_SCHUR_THRESHOLD,
        ..Default::default()
    };
    let design = synthetic_star_design(n_keep, elim_ratio);
    let n_dofs = design.unknowns().len();
    let (mut subdomains, _) =
        build_subdomains(&design, &config, Control::default()).expect("domains");
    let [domain] = &subdomains[..] else {
        panic!("one component expected, got {}", subdomains.len())
    };
    subdomains.push(domain.clone());
    let rhs: Vec<f64> = (0..n_dofs).map(|i| ((i % 29) as f64) - 14.0).collect();

    let schwarz =
        SchwarzPreconditioner::new(subdomains, n_dofs).expect("build block-elim preconditioner");

    // Two subdomains: inner parallelism is off in a 1-thread pool and on in the larger ones.
    let apply = || {
        let mut z = vec![0.0; n_dofs];
        schwarz.apply(&rhs, &mut z).expect("apply succeeds");
        assert!(z.iter().all(|v| v.is_finite()));
        z.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    inflight::parallel::testing::assert_pool_independent(apply);
}

#[test]
fn test_block_elim_nested_rayon_child() {
    if env::var_os(BLOCK_ELIM_NESTED_RAYON_CHILD_ENV).is_none() {
        return;
    }
    run_block_elim_nested_rayon_case();
}

#[test]
fn test_block_elim_nested_rayon_does_not_deadlock() {
    let current_exe = env::current_exe().expect("test binary path");
    let mut child = Command::new(current_exe)
        .env(BLOCK_ELIM_NESTED_RAYON_CHILD_ENV, "1")
        .arg("test_block_elim_nested_rayon_child")
        .arg("--nocapture")
        .spawn()
        .expect("spawn block-elim nested Rayon regression child");

    let timeout = Duration::from_secs(30);
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().expect("poll nested rayon child") {
            assert!(
                status.success(),
                "block-elim nested rayon regression child exited with status {status}"
            );
            break;
        }

        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "block-elim nested Rayon regression child exceeded {:?}",
                timeout
            );
        }

        thread::sleep(Duration::from_millis(25));
    }
}

#[test]
fn test_build_additive() {
    let design = Design::from_levels_for_test(vec![vec![0, 1, 0, 1, 2], vec![0, 0, 1, 1, 0]])
        .reduce(None)
        .unwrap();
    let (schwarz, _) = build(&design, &LocalSolverConfig::default(), Control::default())
        .expect("plain design builds");
    let schwarz = schwarz.expect("a subdomain to act on");
    assert_eq!(schwarz.nrows(), design.unknowns().len());
    let r = vec![1.0; schwarz.nrows()];
    let mut z = vec![0.0; schwarz.nrows()];
    schwarz.apply(&r, &mut z).expect("schwarz apply succeeds");
}

/// Three-entry eliminated stars, so clique sampling is not
/// deterministic-exact and the two routes are separable.
fn small_subdomain_solve(schur: SchurMode, dense_threshold: usize) -> Vec<f64> {
    let config = LocalSolverConfig {
        approx_chol: ApproxCholConfig::default(),
        schur,
        dense_threshold,
        ..Default::default()
    };
    let design = synthetic_star_design(8, 4);
    let (domains, _) = build_subdomains(&design, &config, Control::default()).expect("domains");
    let [domain] = &domains[..] else {
        panic!("one component expected, got {}", domains.len())
    };
    let mut x: Vec<f64> = (0..domain.solver.n_local())
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let mut buffer = MemBuffer::new(domain.solver.scratch(1, Threads::ONE));
    domain
        .solver
        .solve_local((&mut x).into(), Threads::ONE, MemStack::new(&mut buffer))
        .expect("local solve");
    x
}

#[test]
fn test_schur_mode_is_outranked_by_the_exact_route_for_small_reduced_system() {
    // Agreeing is only possible if both took the exact route.
    let exact = small_subdomain_solve(SchurMode::Exact, DEFAULT_DENSE_SCHUR_THRESHOLD);
    let sampled_mode = small_subdomain_solve(
        SchurMode::Approximate(ApproxSchurConfig::default()),
        DEFAULT_DENSE_SCHUR_THRESHOLD,
    );
    assert_eq!(exact, sampled_mode);
}

#[test]
fn test_dense_threshold_zero_disables_exact_route() {
    let exact = small_subdomain_solve(SchurMode::Exact, DEFAULT_DENSE_SCHUR_THRESHOLD);
    let approximate =
        small_subdomain_solve(SchurMode::Approximate(ApproxSchurConfig::default()), 0);
    assert_ne!(exact, approximate);
}

/// Small blocks form side by side and large ones one at a time, the split following the threads:
/// the subdomains, the warnings' order and the error reported don't.
#[test]
fn small_and_large_blocks_build_alike_at_any_thread_count() {
    const N: usize = 6_000;
    // Slopes of both signs, whose blocks no zero-iteration scaling certifies.
    let terms = [400, 90, 40, 12, 5].map(|n_levels: usize| {
        let mix = |k: usize| k.wrapping_mul(2_654_435_761).wrapping_add(n_levels) >> 7;
        let levels: Vec<u32> = (0..N).map(|k| (mix(k) % n_levels) as u32).collect();
        let z: Vec<f64> = (0..N).map(|k| (mix(k + N) % 13) as f64 - 5.5).collect();
        (levels, z)
    });
    let effects = terms
        .iter()
        .map(|(levels, z)| Effect::new(levels, false, [&z[..]]).expect("slope effect"));
    let design = Design::new(effects).expect("valid design");
    let design = design.reduce(None).unwrap();
    let blocks = pair_blocks(&design);
    let pairs: Vec<_> = blocks.iter().map(|block| block.pair).collect();
    let mut cells: Vec<_> = blocks.iter().map(|block| block.n_cells()).collect();
    cells.sort_unstable();
    let small = |threads| n_small(&cells, N, threads);
    assert!(0 < small(8) && small(8) < small(2) && small(2) < cells.len());

    let config = |on_failure| LocalSolverConfig {
        scaling: ScalingConfig {
            tolerance: 0.0,
            max_iterations: 0,
            on_failure,
        },
        ..Default::default()
    };
    let (_, warned) = inflight::parallel::testing::assert_pool_independent(|| {
        let (domains, warnings) =
            build_subdomains(&design, &config(ScalingFailure::Warn), Control::default())
                .expect("domains");
        let warned: Vec<_> = (warnings.iter())
            .map(|BuildWarning::UnscalableComponent { pair, .. }| *pair)
            .collect();
        (postcard::to_stdvec(&domains).expect("serialize"), warned)
    });
    let order: Vec<_> = (warned.iter())
        .map(|warned| pairs.iter().position(|pair| pair == warned))
        .collect();
    assert!(
        order.is_sorted() && order[0] < order[order.len() - 1],
        "{order:?}"
    );
    let failed = inflight::parallel::testing::assert_pool_independent(|| {
        match build_subdomains(&design, &config(ScalingFailure::Error), Control::default()) {
            Err(BuildError::UnscalableComponent { pair }) => pair,
            other => panic!("{:?}", other.map(|(domains, _)| domains.len())),
        }
    });
    assert_eq!(failed, warned[0]);
}

/// The bound is on the cells of the blocks that form at once, not on each block's.
#[test]
fn blocks_form_side_by_side_while_those_at_once_fit_the_observations() {
    // Ten pairs of five factors of 300 levels fit together, however many threads there are.
    for threads in [1, 4, 11, 12, 64] {
        assert_eq!(n_small(&[90_000; 10], 1_000_000, threads), 10);
    }
    assert_eq!(n_small(&[1, 2, 3, 4], 6, 64), 3);
    // On two threads 3 and 4 would form at once.
    assert_eq!(n_small(&[1, 2, 3, 4], 6, 2), 3);
    assert_eq!(n_small(&[1, 2, 3, 4], 7, 2), 4);
    assert_eq!(n_small(&[7, usize::MAX], 6, 1), 0);
    assert_eq!(n_small(&[6, usize::MAX], usize::MAX - 1, 2), 1);
    assert_eq!(n_small(&[], 6, 4), 0);
}
