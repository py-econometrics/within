use ndarray::array;
use rstest::rstest;
use within::{
    solve, ApproxCholConfig, ApproxSchurConfig, Effect, LocalSolverConfig, LsmrOptions, MemBuffer,
    MemStack, Preconditioner, PreconditionerConfig, ScalingConfig, ScalingFailure, SchurMode,
    Solver,
};

#[path = "common/orchestrate_helpers.rs"]
mod common;

fn default_params() -> LsmrOptions {
    LsmrOptions::default()
}

fn categories_and_y() -> (ndarray::Array2<u32>, Vec<f64>) {
    let categories = array![[0u32, 0], [1, 0], [0, 1], [1, 1], [2, 0]];
    let y = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    (categories, y)
}

/// `Solver::new().solve()` and one-shot `solve()` agree under every preconditioner, and the
/// solver holds a map exactly when one was requested.
#[rstest]
fn test_solver_matches_oneshot(
    #[values(
        PreconditionerConfig::Off,
        PreconditionerConfig::Diagonal,
        common::additive(),
        common::adaptive()
    )]
    precond: PreconditionerConfig,
) {
    let (categories, y) = categories_and_y();
    let params = default_params();

    let oneshot = solve(categories.view(), &y, None, &params, &precond).expect("oneshot");

    let solver = Solver::new(categories.view(), None, &precond).expect("solver build");
    assert_eq!(
        solver.preconditioner().is_some(),
        precond != PreconditionerConfig::Off,
        "a map is cached exactly when a preconditioner was requested"
    );
    let result = solver.solve(&y, &params).expect("solver solve");

    assert!(result.converged);
    common::assert_solution_finite(&result);
    assert_eq!(result.x.len(), oneshot.x.len());
    for (a, b) in result.x.iter().zip(oneshot.x.iter()) {
        assert!((a - b).abs() < 1e-12, "x mismatch: {} vs {}", a, b);
    }
}

/// A caller's buffer, kept across applies, gives the bits of an apply on its own stack.
#[rstest]
fn a_kept_buffer_applies_as_a_fresh_stack(
    #[values(PreconditionerConfig::Diagonal, common::additive())] precond: PreconditionerConfig,
) {
    let (categories, _) = categories_and_y();
    let solver = Solver::new(categories.view(), None, &precond).expect("solver build");
    let map = solver.preconditioner().expect("a map");
    let x: Vec<f64> = (0..map.ncols()).map(|i| i as f64 - 1.5).collect();
    let mut fresh = vec![0.0; map.nrows()];
    map.apply(&x, &mut fresh).expect("apply");
    let mut buffer = MemBuffer::new(map.scratch());
    for _ in 0..2 {
        let mut kept = vec![0.0; map.nrows()];
        map.apply_with(&x, &mut kept, MemStack::new(&mut buffer))
            .expect("apply_with");
        assert_eq!(kept, fresh);
    }
}

#[test]
fn test_solver_batch() {
    let (categories, _) = categories_and_y();
    let y1 = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let y2 = vec![5.0, 4.0, 3.0, 2.0, 1.0];
    let y3 = vec![1.0, 1.0, 1.0, 1.0, 1.0];

    let params = default_params();
    let precond = PreconditionerConfig::default();

    let solver = Solver::new(categories.view(), None, &precond).expect("solver build");

    let r1 = solver.solve(&y1, &params).expect("solve y1");
    let r2 = solver.solve(&y2, &params).expect("solve y2");
    let r3 = solver.solve(&y3, &params).expect("solve y3");

    let batch = solver
        .solve_batch(&[&y1, &y2, &y3], &params)
        .expect("solve batch");

    assert_eq!(batch.converged.len(), 3);

    for (batch_x, individual_x) in [
        (batch.x(0), r1.x.as_slice()),
        (batch.x(1), r2.x.as_slice()),
        (batch.x(2), r3.x.as_slice()),
    ] {
        for (a, b) in batch_x.iter().zip(individual_x.iter()) {
            assert!((a - b).abs() < 1e-12, "batch x mismatch");
        }
    }

    assert_eq!(batch.converged.len(), 3);
    assert!(batch.converged.iter().all(|&c| c));

    // The method reuses the already-built preconditioner, so it reports no
    // build cost; the free solve_batch is what folds construction in.
    assert_eq!(batch.time_setup, 0.0);
}

#[test]
fn test_solver_batch_term_design_shares_drop_report() {
    // Level 0's z is constant, so its orthogonalized slope column drops; each batch
    // column must reproduce the single solve and share the drop report.
    let f = [0u32, 0, 0, 1, 1, 1];
    let g = [0u32, 1, 2, 0, 1, 2];
    let z = [3.0, 3.0, 3.0, -1.0, -1.0, 2.0];
    let ys = [
        [1.0, -2.0, 0.5, 3.0, -1.5, 2.5],
        [0.3, 1.1, -0.7, 2.2, 0.9, -1.4],
    ];
    let effects = vec![
        Effect::new(&f, true, [&z[..]]).expect("slope effect"),
        Effect::new(&g, true, []).expect("plain effect"),
    ];
    let params = default_params();

    let solver = Solver::new(effects, None, PreconditionerConfig::default()).expect("solver build");
    let batch = solver
        .solve_batch(&[&ys[0], &ys[1]], &params)
        .expect("solve batch");
    assert!(!batch.unidentified.is_empty(), "level 0 slope should drop");

    for (i, y) in ys.iter().enumerate() {
        let single = solver.solve(y, &params).expect("single solve");
        assert_eq!(batch.unidentified, single.unidentified);
        for (a, b) in batch.x(i).iter().zip(single.x.iter()) {
            assert!((a - b).abs() < 1e-12, "batch x mismatch");
        }
        for (a, b) in batch.demeaned(i).iter().zip(single.demeaned.iter()) {
            assert!((a - b).abs() < 1e-12, "batch demeaned mismatch");
        }
    }
}

#[test]
fn test_unidentified_empty_for_plain_factors() {
    let (categories, y) = categories_and_y();
    let params = default_params();
    let precond = PreconditionerConfig::default();

    let solver = Solver::new(categories.view(), None, &precond).expect("solver build");

    let single = solver.solve(&y, &params).expect("solve");
    assert!(single.unidentified.is_empty());
    assert!(single.x.iter().all(|v| v.is_finite()));

    let batch = solver.solve_batch(&[&y], &params).expect("solve batch");
    assert!(batch.unidentified.is_empty());
}

#[test]
fn test_solver_properties() {
    let (categories, _) = categories_and_y();

    let solver = Solver::new(categories.view(), None, None).expect("solver build");

    assert_eq!(solver.n_dofs(), 5); // 3 levels + 2 levels
    assert_eq!(solver.n_obs(), 5);
}

/// Every non-default field set, so a roundtrip that silently reset one would be caught.
fn fully_specified_additive() -> PreconditionerConfig {
    PreconditionerConfig::Schwarz(within::Schwarz {
        local_solver: LocalSolverConfig {
            approx_chol: ApproxCholConfig {
                seed: 41,
                split_merge: Some(3),
            },
            schur: SchurMode::Approximate(ApproxSchurConfig {
                split: std::num::NonZeroU32::new(2).unwrap(),
            }),
            dense_threshold: 0,
            scaling: ScalingConfig {
                tolerance: 1e-7,
                max_iterations: 123,
                on_failure: ScalingFailure::Error,
            },
        },
    })
}

/// A solved ladder hands out whichever rung it reached, so the axis is the two eager variants.
#[rstest]
#[case::diagonal(PreconditionerConfig::Diagonal)]
#[case::additive(fully_specified_additive())]
fn test_preconditioner_serde_roundtrip(#[case] precond: PreconditionerConfig) {
    let (categories, y) = categories_and_y();
    let params = default_params();

    let solver1 = Solver::new(categories.view(), None, &precond).expect("solver build");
    let r1 = solver1.solve(&y, &params).expect("solve 1");

    let precond_ref = solver1
        .preconditioner()
        .expect("should have preconditioner");
    assert_eq!(precond_ref.config(), precond);
    let bytes = postcard::to_stdvec(precond_ref).expect("serialize");
    assert!(!bytes.is_empty());

    let precond2: Preconditioner = postcard::from_bytes(&bytes).expect("deserialize");
    assert_eq!(precond2.config(), precond);
    assert_eq!(precond2.nrows(), precond_ref.nrows());
    assert_eq!(precond2.ncols(), precond_ref.ncols());
    assert_eq!(precond2.build_duration(), precond_ref.build_duration());

    let x: Vec<f64> = (0..precond_ref.ncols()).map(|i| i as f64 + 0.25).collect();
    let mut y1 = vec![0.0; precond_ref.nrows()];
    let mut y2 = vec![0.0; precond2.nrows()];
    precond_ref.apply(&x, &mut y1).expect("apply original");
    precond2.apply(&x, &mut y2).expect("apply deserialized");
    assert_eq!(y1, y2);

    let solver2 =
        Solver::new(categories.view(), None, precond2).expect("solver from preconditioner");
    assert_eq!(
        solver2
            .preconditioner()
            .expect("reused preconditioner")
            .build_duration(),
        precond_ref.build_duration(),
    );
    let r2 = solver2.solve(&y, &params).expect("solve 2");
    for (a, b) in r1.x.iter().zip(r2.x.iter()) {
        assert!((a - b).abs() < 1e-12, "serde roundtrip x mismatch");
    }
}

#[test]
fn test_solver_accepts_prebuilt_design() {
    let design = common::make_test_design();
    let y = vec![1.0; design.n_obs()];
    let params = default_params();
    let precond = PreconditionerConfig::default();

    let solver = Solver::new(design, None, &precond).expect("prebuilt design");
    let result = solver.solve(&y, &params).expect("solve");
    assert!(result.converged);
}

/// Locality sort vs. the same rows given already sorted, a slope included: equal in caller order.
#[rstest]
#[case::unweighted(false)]
#[case::weighted(true)]
fn test_internal_locality_sort_is_transparent(#[case] weighted: bool) {
    // Factor 0 (4 levels) is the dominant factor and is non-monotonic.
    let col0: Vec<u32> = vec![3, 0, 2, 1, 3, 0, 2, 1, 3, 0, 2, 1];
    let col1: Vec<u32> = vec![0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1];
    let n_obs = col0.len();
    let y: Vec<f64> = (0..n_obs)
        .map(|i| (i as f64 * 1.3 - 2.0).sin() + 0.5)
        .collect();
    let weights: Option<Vec<f64>> =
        weighted.then(|| (0..n_obs).map(|i| 0.5 + 0.1 * i as f64).collect());
    let params = default_params();
    let precond = PreconditionerConfig::default();
    let slope: Vec<f64> = (0..n_obs).map(|i| (i as f64 * 0.7).cos() + 2.0).collect();
    let solve = |cols: Vec<Vec<u32>>, z: &[f64], y: &[f64], weights: Option<&[f64]>| {
        let design = within::Design::new([
            Effect::new(&cols[0], true, [z]).expect("effect 0"),
            Effect::new(&cols[1], true, []).expect("effect 1"),
        ])
        .expect("design");
        Solver::new(design, weights, &precond)
            .expect("solver")
            .solve(y, &params)
            .expect("solve")
    };

    let mut order: Vec<usize> = (0..n_obs).collect();
    order.sort_by_key(|&i| col0[i]);
    let gather = |v: &[u32]| order.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let gather_f = |v: &[f64]| order.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let presorted = solve(
        vec![gather(&col0), gather(&col1)],
        &gather_f(&slope),
        &gather_f(&y),
        weights.as_deref().map(gather_f).as_deref(),
    );
    let sorted = solve(
        vec![col0.clone(), col1.clone()],
        &slope,
        &y,
        weights.as_deref(),
    );
    let mut oracle_demeaned = vec![0.0; n_obs];
    for (k, &i) in order.iter().enumerate() {
        oracle_demeaned[i] = presorted.demeaned[k];
    }
    common::assert_solutions_close(&sorted.x, &presorted.x, 1e-7);
    common::assert_solutions_close(&sorted.demeaned, &oracle_demeaned, 1e-7);
}

/// `demeaned` is `y − D x` for the returned `x`, whichever exit produced it.
#[rstest]
fn test_demeaned_equals_residual_of_returned_x(
    #[values(
        PreconditionerConfig::Off,
        PreconditionerConfig::Diagonal,
        common::additive(),
        common::adaptive()
    )]
    precond: PreconditionerConfig,
    #[values(
        None,
        Some(vec![1.0; 5]),
        Some(vec![0.5, 2.0, 1.0, 3.0, 0.25]),
        Some(vec![0.0, 2.0, 1.0, 3.0, 0.25])
    )]
    weights: Option<Vec<f64>>,
) {
    let (categories, y) = categories_and_y();
    let result = solve(
        categories.view(),
        &y,
        weights.as_deref(),
        &default_params(),
        &precond,
    )
    .expect("solve");

    common::assert_demeaned_is_residual(categories.view(), &y, &result, 1e-12);
}

/// Weights below the rescale threshold still square to past `f64::MAX` in `diag(S)`'s energies.
#[rstest]
#[case::off(PreconditionerConfig::Off)]
#[case::diagonal(PreconditionerConfig::Diagonal)]
fn large_weights_keep_an_exact_fit(#[case] precond: PreconditionerConfig) {
    let categories = array![[0u32, 0], [0, 1], [1, 0], [1, 1]];
    let weights = [1e200; 4];
    let y = [0.0, 0.0, 1.0, 1.0];
    let solver = Solver::new(categories.view(), Some(&weights), &precond).expect("solver build");
    let result = solver.solve(&y, &default_params()).expect("solve");
    assert!(result.converged);
    assert!(
        result.demeaned.iter().all(|r| r.abs() < 1e-9),
        "{:?}",
        result.demeaned
    );
}

/// Firms `0` and `2` are each pinned by one light row beside a heavy one: their energy left after
/// `e` is far below the rounding of `‖a_j‖² − absorbed`, yet both are identified.
#[test]
fn a_column_identified_by_light_rows_is_not_absorbed() {
    // Columns: firm, then `e` (ties go to the last term). `y = α_e + γ_firm` fits exactly.
    let categories = array![[0u32, 0], [0, 1], [1, 1], [1, 1], [2, 1], [2, 2]];
    let weights = [1e8, 1e-10, 1.0, 1.0, 1e-10, 1e8];
    let (alpha, gamma) = ([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]);
    let y: Vec<f64> = categories
        .rows()
        .into_iter()
        .map(|row| gamma[row[0] as usize] + alpha[row[1] as usize])
        .collect();
    let tight = LsmrOptions {
        tol: 1e-12,
        ..default_params()
    };
    let solver = Solver::new(
        categories.view(),
        Some(&weights),
        &PreconditionerConfig::Diagonal,
    )
    .expect("solver build");
    let result = solver.solve(&y, &tight).expect("solve");
    assert!(result.converged);
    assert!(
        result.demeaned.iter().all(|r| r.abs() < 1e-6),
        "{:?}",
        result.demeaned
    );
}

/// On few rows, rounding must not pass for a direction the data identify: neither an entry of the
/// orthogonalized slopes that should be 0, nor the energy `e` leaves of a column it absorbs.
#[rstest]
#[case::entry(
    [vec![0, 0, 0, 1, 1, 0], vec![2, 1, 2, 2, 1, 0]],
    false,
    vec![vec![1.0, 0.0, 3.0, 0.0, 0.0, 3.0], vec![3.0, 2.0, 0.0, 0.0, 2.0, 2.0]],
    vec![1.0; 6]
)]
#[case::entry_at_the_level_mean(
    [vec![0, 1, 0, 1, 1, 1], vec![0, 0, 0, 0, 1, 1]],
    true,
    vec![vec![0.2, 0.3, 0.4, 0.3, 0.2, 0.4]],
    vec![1.0; 6]
)]
#[case::energy(
    [vec![2, 0, 1, 2, 1], vec![0; 5]],
    false,
    vec![vec![2.0, 1.0, 3.0, 3.0, 3.0], vec![1.0, 1.0, 2.0, 2.0, 0.0]],
    vec![0.75, 1.0, 1.75, 1.0, 1.25]
)]
fn rounding_on_few_rows_identifies_nothing(
    #[case] levels: [Vec<u32>; 2],
    #[case] intercept: bool,
    #[case] slopes: Vec<Vec<f64>>,
    #[case] weights: Vec<f64>,
    #[values(PreconditionerConfig::Diagonal, PreconditionerConfig::default())]
    preconditioner: PreconditionerConfig,
) {
    let effects: Vec<_> = levels
        .iter()
        .map(|l| Effect::new(l, intercept, slopes.iter().map(Vec::as_slice)).expect("effect"))
        .collect();
    let ones = vec![1.0; weights.len()];
    let solver = Solver::new(effects, Some(&weights), &preconditioner).expect("build");
    for one in 0..weights.len() {
        let mut y = vec![0.0; weights.len()];
        y[one] = 1.0;
        let result = solver.solve(&y, &default_params()).expect("solve");
        assert!(result.converged, "row {one}");
        // The residual of a least-squares fit is orthogonal to every column.
        for term in &levels {
            for z in slopes.iter().chain(intercept.then_some(&ones)) {
                let mut moments = [0.0; 3];
                for (i, &l) in term.iter().enumerate() {
                    moments[l as usize] += weights[i] * z[i] * result.demeaned[i];
                }
                assert!(
                    moments.iter().all(|m| m.abs() < 1e-6),
                    "row {one}: {moments:?}"
                );
            }
        }
    }
}

/// A level of `e` whose weights sum below `1/f64::MAX` keeps a finite `G_ee⁻¹`. LSMR's tolerance
/// cannot see a row 1e-310 lighter than the rest, so only the others must fit.
#[rstest]
#[case::alone(array![[0u32], [0]], vec![1e-320, 1e-320])]
#[case::beside_unit_weights(
    array![[0u32, 0], [0, 1], [1, 1], [1, 2], [2, 2]],
    vec![1e-310, 1e-310, 1.0, 1.0, 1.0]
)]
fn subnormal_level_weights_stay_finite(
    #[case] categories: ndarray::Array2<u32>,
    #[case] weights: Vec<f64>,
) {
    // `y = Σ_t (t + 1)·level` fits exactly.
    let y: Vec<f64> = categories
        .rows()
        .into_iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(t, &l)| (t + 1) as f64 * l as f64)
                .sum()
        })
        .collect();
    let solver = Solver::new(
        categories.view(),
        Some(&weights),
        &PreconditionerConfig::Off,
    )
    .expect("solver build");
    let result = solver.solve(&y, &default_params()).expect("solve");
    assert!(result.converged);
    let heaviest = weights.iter().copied().fold(0.0, f64::max);
    for (r, &w) in result.demeaned.iter().zip(&weights) {
        assert!(r.is_finite(), "{:?}", result.demeaned);
        assert!(
            w < 1e-300 * heaviest || r.abs() < 1e-9,
            "{:?}",
            result.demeaned
        );
    }
}

/// `eᵢ` less its fit is orthogonal to every effect, so there is nothing to solve for: alone and in a
/// batch it comes back as it is, where a step along the rounding of its gradient would have no bound.
#[rstest]
fn a_response_orthogonal_to_every_effect_is_its_own_residual(
    #[values(PreconditionerConfig::Diagonal, PreconditionerConfig::default())]
    preconditioner: PreconditionerConfig,
) {
    let levels: [Vec<u32>; 2] = [vec![0, 1, 0, 0, 2, 3, 3], vec![0, 1, 2, 2, 2, 0, 1]];
    let slope = [3.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0];
    let effects: Vec<_> = levels
        .iter()
        .map(|l| Effect::new(l, true, [&slope[..]]).expect("effect"))
        .collect();
    let solver = Solver::new(effects, None, &preconditioner).expect("build");
    // Rows 2 and 3 share every level and the slope.
    let y = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let left = [0.0, 0.0, 0.5, -0.5, 0.0, 0.0, 0.0];
    // The squares of the second underflow.
    for unit in [1.0, 1e-170] {
        let alone = (solver.solve(&y.map(|y| y * unit), &default_params())).expect("solve");
        assert!(alone.converged && alone.iterations == 0);
        let demeaned: Vec<f64> = alone.demeaned.iter().map(|r| r / unit).collect();
        common::assert_solutions_close(&demeaned, &left, 1e-12);
    }
    // Beside one that the effects do explain in part.
    let other = [1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 3.0];
    let expected = solver.solve(&other, &default_params()).expect("solve");
    let batch = (solver.solve_batch(&[&y, &other], &default_params())).expect("batch");
    assert!(expected.converged && batch.converged.iter().all(|&c| c));
    for (demeaned, expected) in batch
        .demeaned
        .chunks(7)
        .zip([&left[..], &expected.demeaned])
    {
        common::assert_solutions_close(demeaned, expected, 1e-7);
    }
}

/// The rounding a constant `y` leaves is told from a gradient at the ends of the range too, where the
/// weighted sums it is told by under- or overflow unless each is scaled first.
#[rstest]
fn a_constant_response_under_large_weights_needs_no_iterations(#[values(1e-170, 1.1e160)] y: f64) {
    let categories = array![[0u32, 0], [1, 0], [0, 1], [1, 1], [0, 2], [1, 2]];
    let weights: Vec<f64> = (1..=6).map(|i| 1e280 * f64::from(i)).collect();
    let solver = Solver::new(categories.view(), Some(&weights), None).expect("solver");
    let result = solver.solve(&[y; 6], &default_params()).expect("solve");
    assert!(result.converged && result.iterations == 0);
    assert!(result.demeaned.iter().all(|r| r.abs() < 1e-12 * y));
}

/// A small effect beside a large offset is not taken for rounding on levels of many rows, whose sums
/// round more.
#[test]
fn a_small_effect_on_long_levels_is_solved() {
    let (rows, effect) = (90_000, 0.01);
    let categories = ndarray::Array2::from_shape_fn((rows, 2), |(i, t)| [i % 3, i % 2][t] as u32);
    let y: Vec<f64> = (0..rows).map(|i| 1.7e9 + effect * (i % 2) as f64).collect();
    let solver = Solver::new(categories.view(), None, None).expect("solver");
    let result = solver.solve(&y, &default_params()).expect("solve");
    assert!(result.converged);
    let left = result.demeaned.iter().fold(0.0f64, |m, r| m.max(r.abs()));
    assert!(left < 1e-3 * effect, "{left}");
}

/// Workers explain a `y` constant on each of them, but not a firm effect above the rounding of `y`.
#[rstest]
#[case::explained(1.0, 0.0)]
#[case::explained_near_overflow(1e293, 0.0)]
#[case::signal(1.0, 4.0)]
fn a_response_the_largest_term_explains_needs_no_iterations(
    #[case] unit: f64,
    #[case] signal: f64,
) {
    let categories = ndarray::Array2::from_shape_fn((80, 2), |(i, t)| [i / 2, i % 2][t] as u32);
    let weights: Vec<f64> = (0..80).map(|i| 0.1 + (i % 7) as f64 * 0.3).collect();
    let y: Vec<f64> = (0..80)
        .map(|i| unit * (1e15 + (i / 2) as f64 + signal * (i % 2) as f64))
        .collect();
    let solver = Solver::new(categories.view(), Some(&weights), None).expect("solver");
    let result = solver.solve(&y, &default_params()).expect("solve");
    assert!(result.converged);
    assert_eq!(result.iterations == 0, signal == 0.0);
    let left = result.demeaned.iter().fold(0.0f64, |m, r| m.max(r.abs()));
    assert!(left < 0.25 * unit, "{left}");
}
