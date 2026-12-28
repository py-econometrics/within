mod common;

use std::env;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use inflight::parallel::testing::in_pool;
use rayon::prelude::*;
use rstest::{fixture, rstest};
use schwarz_precond::{
    LocalSolveError, LocalSolver, MemBuffer, MemStack, Operator, PackMut, SchwarzPreconditioner,
    StackReq, Subdomain, Threads,
};

use common::{make_subdomains, FailingLocalSolver, UniformDiagLocalSolver};

fn schwarz_of<S: LocalSolver>(
    subdomains: Vec<Subdomain<S>>,
    n_dofs: usize,
) -> SchwarzPreconditioner<S> {
    SchwarzPreconditioner::new(subdomains, n_dofs).expect("valid subdomains")
}

const NESTED_RAYON_CHILD_ENV: &str = "WITHIN_TEST_NESTED_RAYON_CHILD";

struct NestedRayonIdentitySolver {
    n: usize,
}

impl NestedRayonIdentitySolver {
    const CHUNK_SIZE: usize = 256;

    fn new(n: usize) -> Self {
        Self { n }
    }
}

impl LocalSolver for NestedRayonIdentitySolver {
    fn n_local(&self) -> usize {
        self.n
    }

    fn scratch(&self, _: usize, _: Threads) -> StackReq {
        StackReq::EMPTY
    }

    fn solve_local(
        &self,
        x: PackMut,
        threads: Threads,
        _stack: &mut MemStack,
    ) -> Result<(), LocalSolveError> {
        // Identity, forking per chunk so the apply runs nested Rayon work.
        if threads == Threads::All {
            let x = x.into_flat();
            x.par_chunks_mut(Self::CHUNK_SIZE).for_each(|chunk| {
                std::hint::black_box(chunk);
            });
        }
        Ok(())
    }

    fn inner_parallelism_work_estimate(&self) -> usize {
        self.n.saturating_mul(32)
    }
}

/// Two subdomains, each over every DOF.
fn make_nested_parallel_subdomains(n: usize) -> Vec<Subdomain<NestedRayonIdentitySolver>> {
    let subdomain = |_| Subdomain {
        dofs: (0..n as u32).collect(),
        solver: NestedRayonIdentitySolver::new(n),
    };
    (0..2).map(subdomain).collect()
}

fn run_nested_rayon_regression_case() {
    let n = 16_384;
    let rhs: Vec<f64> = (0..n).map(|i| ((i % 13) as f64) - 6.0).collect();

    in_pool(4, || {
        let schwarz = schwarz_of(make_nested_parallel_subdomains(n), n);

        for _ in 0..8 {
            let mut z = vec![0.0; n];
            schwarz.apply(&rhs, &mut z).expect("apply succeeds");
            // Two identities on every DOF, each with weight 1/2.
            assert_eq!(z, rhs);
        }
    });
}

#[test]
fn test_nested_rayon_deadlock_child() {
    if env::var_os(NESTED_RAYON_CHILD_ENV).is_none() {
        return;
    }
    run_nested_rayon_regression_case();
}

#[test]
fn test_nested_rayon_does_not_deadlock() {
    let current_exe = env::current_exe().expect("test binary path");
    let mut child = Command::new(current_exe)
        .env(NESTED_RAYON_CHILD_ENV, "1")
        .arg("test_nested_rayon_deadlock_child")
        .arg("--exact")
        .arg("--nocapture")
        .spawn()
        .expect("spawn nested rayon regression child");

    let timeout = Duration::from_secs(15);
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().expect("poll nested rayon child") {
            assert!(
                status.success(),
                "nested rayon regression child exited with status {status}"
            );
            break;
        }

        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("nested Rayon regression child exceeded {:?}", timeout);
        }

        thread::sleep(Duration::from_millis(25));
    }
}

/// Additive Schwarz over `make_subdomains(n, 3.0)`, 20 DOFs unless `#[with(n)]` says otherwise.
#[fixture]
fn schwarz(#[default(20)] n: usize) -> SchwarzPreconditioner<UniformDiagLocalSolver> {
    schwarz_of(make_subdomains(n, 3.0), n)
}

#[rstest]
fn test_additive_schwarz_operator_dimensions(
    #[with(10)] schwarz: SchwarzPreconditioner<UniformDiagLocalSolver>,
) {
    let n = 10;
    assert_eq!(schwarz.nrows(), n);
    assert_eq!(schwarz.ncols(), n);

    // apply and apply_adjoint should produce the same result (symmetric)
    let r = vec![1.0; n];
    let mut z1 = vec![0.0; n];
    let mut z2 = vec![0.0; n];
    schwarz.apply(&r, &mut z1).expect("apply succeeds");
    schwarz
        .apply_adjoint(&r, &mut z2)
        .expect("apply_adjoint succeeds");
    for i in 0..n {
        assert!(
            (z1[i] - z2[i]).abs() < 1e-14,
            "apply != apply_adjoint at index {}: {} vs {}",
            i,
            z1[i],
            z2[i]
        );
    }
}

const DEEP_OVERLAP_DOFS: usize = 20_000;

/// 64-DOF windows every 8 DOFs: interior DOFs sum 8 terms, so their order shows in the bits.
#[fixture]
fn deep_overlap() -> Vec<Subdomain<UniformDiagLocalSolver>> {
    (0..=DEEP_OVERLAP_DOFS - 64)
        .step_by(8)
        .map(|start| {
            // Diagonals over six decades, so one DOF's summands differ in scale.
            let h = (start as u64 * 31) * 2_654_435_761 % 1_000;
            let diag = 10f64.powf((h as f64 / 1_000.0 - 0.5) * 6.0);
            Subdomain {
                dofs: (start as u32..start as u32 + 64).collect(),
                solver: UniformDiagLocalSolver::new(64, diag),
            }
        })
        .collect()
}

/// Entries spanning 30 decades, so a reordered sum rounds differently.
#[fixture]
fn wide_range_rhs() -> Vec<f64> {
    (0..DEEP_OVERLAP_DOFS)
        .map(|i| ((i * 7919) % 997) as f64 * 10f64.powi((i % 31) as i32 - 15))
        .collect()
}

/// `Σᵢ ωᵢ Rᵢᵀ Aᵢ⁻¹ Rᵢ r`, accumulated by hand in subdomain order. Every window has a DOF in 8 of them, so
/// every `ωᵢ` is 1/8.
#[fixture]
fn subdomain_order_sum(
    deep_overlap: Vec<Subdomain<UniformDiagLocalSolver>>,
    wide_range_rhs: Vec<f64>,
) -> Vec<f64> {
    let mut sum = vec![0.0; DEEP_OVERLAP_DOFS];
    for Subdomain { dofs, solver } in &deep_overlap {
        for g in dofs.iter().map(|&g| g as usize) {
            sum[g] += wide_range_rhs[g] / 8.0 * solver.inv_diag;
        }
    }
    sum
}

#[rstest]
fn test_additive_apply_is_the_subdomain_order_sum_at_any_thread_count(
    deep_overlap: Vec<Subdomain<UniformDiagLocalSolver>>,
    wide_range_rhs: Vec<f64>,
    subdomain_order_sum: Vec<f64>,
    #[values(1, 2, 3, 8)] threads: usize,
) {
    let schwarz = schwarz_of(deep_overlap, DEEP_OVERLAP_DOFS);
    let mut z = vec![f64::NAN; DEEP_OVERLAP_DOFS];
    in_pool(threads, || schwarz.apply(&wide_range_rhs, &mut z)).expect("apply succeeds");
    assert!(z
        .iter()
        .map(|v| v.to_bits())
        .eq(subdomain_order_sum.iter().map(|v| v.to_bits())));
}

use schwarz_precond::{BuildError, SolveError};
use std::error::Error;

// ============================================================================
// Additive Schwarz edge cases
// ============================================================================

#[test]
fn test_additive_schwarz_apply_subdomain_empty_indices() {
    // A subdomain without DOFs and a solver with n_local=0 is degenerate but not
    // erroneous; apply against a zero-length r/z slice should be a no-op.
    let empty = Subdomain {
        dofs: vec![],
        solver: UniformDiagLocalSolver::new(0, 1.0),
    };
    let schwarz = schwarz_of(vec![empty], 0);
    assert_eq!(schwarz.nrows(), 0);

    let r: Vec<f64> = vec![];
    let mut z: Vec<f64> = vec![];
    schwarz
        .apply(&r, &mut z)
        .expect("apply with empty subdomain succeeds");
}

#[test]
fn test_solve_local_gets_x_of_its_own_length_beside_larger_subdomains() {
    let subdomain = |dofs: Vec<u32>| Subdomain {
        solver: UniformDiagLocalSolver::new(dofs.len(), 1.0),
        dofs,
    };
    let schwarz = schwarz_of(vec![subdomain(vec![0, 1, 2]), subdomain(vec![3])], 4);
    let mut z = vec![0.0; 4];
    schwarz
        .apply(&[1.0, 2.0, 3.0, 4.0], &mut z)
        .expect("apply succeeds");
    assert_eq!(z, [1.0, 2.0, 3.0, 4.0]);
}

// ============================================================================
// Error Display and source() tests
// ============================================================================

#[test]
fn test_solve_error_source() {
    let local_err = LocalSolveError::BackendFailed {
        context: "test",
        message: "err".to_string(),
    };
    let err = SolveError::LocalSolveFailed {
        subdomain: 0,
        source: local_err,
    };
    assert!(
        err.source().is_some(),
        "LocalSolveFailed should have a source"
    );
}

#[test]
fn test_solve_error_invalid_input_display_and_source() {
    let err = SolveError::InvalidInput {
        context: "test",
        message: "bad dimension".to_string(),
    };
    let msg = err.to_string();
    assert!(msg.contains("test"));
    assert!(msg.contains("bad dimension"));
    assert!(err.source().is_none());
}
// ============================================================================
// Validation error tests
// ============================================================================

#[rstest]
#[case::solver_of_another_size(
    vec![0, 1], 3, 2,
    BuildError::LocalDofCountMismatch { index_count: 2, solver_n_local: 3 }
)]
#[case::dof_past_the_end(
    vec![0, 2], 2, 2,
    BuildError::DofOutOfRange { dof: 2, n_dofs: 2 }
)]
#[case::dof_listed_twice(
    vec![1, 0, 1], 3, 2,
    BuildError::DuplicateDof { subdomain: 0, dof: 1 }
)]
#[cfg_attr(target_pointer_width = "64", case::index_past_u32(
    vec![0], 1, (1 << 32) + 1,
    BuildError::TooManyDofs { n_dofs: (1 << 32) + 1 }
))]
fn invalid_subdomains_are_refused(
    #[case] dofs: Vec<u32>,
    #[case] n_local: usize,
    #[case] n_dofs: usize,
    #[case] error: BuildError,
) {
    let solver = UniformDiagLocalSolver::new(n_local, 1.0);
    let refused = SchwarzPreconditioner::new(vec![Subdomain { dofs, solver }], n_dofs);
    assert_eq!(refused.err(), Some(error));
}

/// Three subdomains share DOF 1, so weigh 1/3 each, which leaves 2/3 on DOF 0 for the last.
#[test]
fn each_subdomain_applies_its_own_weight() {
    let subdomain = |(dofs, diag): (&[u32], f64)| Subdomain {
        dofs: dofs.to_vec(),
        solver: UniformDiagLocalSolver::new(dofs.len(), diag),
    };
    let subdomains = [(&[0, 1][..], 1.0), (&[1], 0.5), (&[1], 0.25), (&[0], 0.125)];
    let schwarz = schwarz_of(subdomains.map(subdomain).into(), 2);
    let mut z = [f64::NAN; 2];
    schwarz.apply(&[3.0, 3.0], &mut z).expect("apply succeeds");
    for (z, expected) in z.iter().zip([1.0 + 16.0, 1.0 + 2.0 + 4.0]) {
        assert!((z - expected).abs() < 1e-12, "{z} is not {expected}");
    }
}

/// Enough DOFs that the prolongation runs in many chunks.
#[test]
fn test_additive_schwarz_parallel_readout_large_n() {
    let n = 150_002usize;
    let schwarz = schwarz_of(make_subdomains(n, 2.0), n);
    assert_eq!(schwarz.nrows(), n);

    let rhs = vec![4.0; n];
    let mut z = vec![0.0; n];
    let result = schwarz.apply(&rhs, &mut z);
    assert!(result.is_ok(), "apply should succeed: {:?}", result);

    // Each DOF is in one subdomain, so its weight is 1: 4.0 / 2.0 = 2.0
    for (i, &v) in z.iter().enumerate() {
        assert!((v - 2.0_f64).abs() < 1e-12, "z[{i}] = {v}, expected 2.0",);
    }
}

// ============================================================================
// apply propagates local-solver failure
// ============================================================================

#[test]
fn test_additive_schwarz_apply_returns_err_on_solver_failure() {
    // FailingLocalSolver always returns Err — apply must propagate the error
    // (previously this silently filled z with NaN).
    let solver = FailingLocalSolver { n_local: 2 };
    let dofs = vec![0, 1];
    let schwarz = schwarz_of(vec![Subdomain { dofs, solver }], 2);

    let n = schwarz.nrows();
    let rhs = vec![1.0; n];
    let mut z = vec![0.0; n];
    let result = schwarz.apply(&rhs, &mut z);

    match result {
        Err(SolveError::LocalSolveFailed { subdomain, .. }) => {
            assert_eq!(subdomain, 0, "failure should be reported for subdomain 0");
        }
        other => panic!("expected LocalSolveFailed, got: {:?}", other),
    }
}

/// `n_dofs` may exceed the DOFs the subdomains cover; the rest stay in the null space.
#[test]
fn dofs_in_no_subdomain_apply_to_zero() {
    let schwarz = schwarz_of(make_subdomains(2, 2.0), 4);
    assert_eq!((schwarz.nrows(), schwarz.ncols()), (4, 4));
    let mut z = [f64::NAN; 4];
    schwarz.apply(&[4.0; 4], &mut z).expect("apply succeeds");
    assert_eq!(z, [2.0, 2.0, 0.0, 0.0]);
}

/// One subdomain per DOF, each with `solver()`.
fn single_dofs<S: LocalSolver>(n: usize, solver: impl Fn() -> S) -> SchwarzPreconditioner<S> {
    let subdomain = |i| Subdomain {
        dofs: vec![i],
        solver: solver(),
    };
    schwarz_of((0..n as u32).map(subdomain).collect(), n)
}

/// Halves `x` on a workspace that must start on a 256-byte boundary.
struct WideAligned;

impl LocalSolver for WideAligned {
    fn n_local(&self) -> usize {
        1
    }
    fn scratch(&self, _: usize, _: Threads) -> StackReq {
        StackReq::new_aligned::<u8>(100, 256)
    }
    fn solve_local(
        &self,
        x: PackMut,
        _: Threads,
        stack: &mut MemStack,
    ) -> Result<(), LocalSolveError> {
        let (workspace, _) = stack.make_aligned_uninit::<u8>(100, 256);
        assert_eq!(workspace.as_ptr() as usize % 256, 0);
        x.into_flat().iter_mut().for_each(|x| *x *= 0.5);
        Ok(())
    }
}

#[test]
fn a_local_solve_gets_the_alignment_it_asks_for() {
    let schwarz = single_dofs(3, || WideAligned);
    let mut z = vec![0.0; 3];
    schwarz.apply(&[2.0, 4.0, 6.0], &mut z).expect("apply");
    assert_eq!(z, [1.0, 2.0, 3.0]);
}

/// Halves `x`; asks for a mebibyte at every thread and a cache line alone, makes do with the line,
/// and has `work` to share.
struct ByBudget {
    work: usize,
}

impl LocalSolver for ByBudget {
    fn n_local(&self) -> usize {
        1
    }
    fn scratch(&self, _: usize, threads: Threads) -> StackReq {
        match threads {
            Threads::All => StackReq::new::<u8>(1 << 20),
            Threads::Count(_) => StackReq::new::<u8>(64),
        }
    }
    fn solve_local(
        &self,
        x: PackMut,
        threads: Threads,
        stack: &mut MemStack,
    ) -> Result<(), LocalSolveError> {
        let wanted = Some(self.scratch(x.width(), threads)).filter(|&req| stack.can_hold(req));
        let req = wanted.unwrap_or(self.scratch(x.width(), Threads::ONE));
        let _ = stack.make_uninit::<u8>(req.size_bytes());
        x.into_flat().iter_mut().for_each(|x| *x *= 0.5);
        Ok(())
    }
    fn inner_parallelism_work_estimate(&self) -> usize {
        self.work
    }
}

#[rstest]
#[case::one_subdomain_takes_every_thread(1, 1, true)]
#[case::subdomains_without_work_take_one(8, 0, false)]
fn the_stack_holds_each_local_solve_at_the_budget_this_pool_gives_it(
    #[case] n_subdomains: usize,
    #[case] work: usize,
    #[case] every_thread: bool,
) {
    let schwarz = single_dofs(n_subdomains, || ByBudget { work });
    in_pool(4, || {
        assert_eq!(schwarz.scratch(1).size_bytes() >= 1 << 20, every_thread);
        let mut z = vec![0.0; n_subdomains];
        schwarz.apply(&vec![2.0; z.len()], &mut z).expect("apply");
        assert!(z.iter().all(|&v| v == 1.0));
    });
}

/// A stack sized by `scratch()` in one pool must serve an apply in another.
#[test]
fn a_stack_sized_in_one_pool_serves_an_apply_in_another() {
    let schwarz = single_dofs(1, || ByBudget { work: 1 });
    let req = in_pool(1, || schwarz.scratch(1));
    let mut buffer = MemBuffer::new(req);
    let mut z = vec![0.0; 1];
    in_pool(4, || {
        schwarz.apply_with(
            (&[2.0][..]).into(),
            (&mut z).into(),
            MemStack::new(&mut buffer),
        )
    })
    .expect("apply");
    assert_eq!(z, [1.0]);
}
