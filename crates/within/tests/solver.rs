use inflight::pack::assert_columns_alone;
use inflight::Collect;
use ndarray::array;
use rstest::rstest;
use schwarz_precond::Operator;
use within::{
    solve, ApproxCholConfig, ApproxSchurConfig, Certificate, Control, Design, Effect,
    LocalSolverConfig, LsmrOptions, MemBuffer, MemStack, Preconditioner, PreconditionerConfig,
    ScalingConfig, ScalingFailure, SchurMode, Solver, StepEvent, Stop,
};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::quiet;

fn default_params() -> LsmrOptions {
    LsmrOptions::default()
}

fn categories_and_y() -> (ndarray::Array2<u32>, Vec<f64>) {
    let categories = array![[0u32, 0], [1, 0], [0, 1], [1, 1], [2, 0]];
    let y = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    (categories, y)
}

/// A preconditioner applied to several columns at once gives each the bits it gets alone.
#[rstest]
fn a_preconditioner_applies_to_several_columns(
    #[values(PreconditionerConfig::Diagonal, common::additive())] precond: PreconditionerConfig,
    // One pack, and two.
    #[values(3, 15)] width: usize,
) {
    // Three factors, so subdomains overlap and carry weights; a slope, so one holds level blocks.
    let [a, b, c] = [9, 3, 2].map(|m| (0..60).map(|i| (i + i / m) % m).collect::<Vec<u32>>());
    let slope: Vec<f64> = (0..60).map(|i| f64::from(i * 7 % 11) - 4.5).collect();
    let effects = vec![
        Effect::new(&a, true, []).expect("effect"),
        Effect::new(&b, true, [&slope[..]]).expect("slope effect"),
        Effect::new(&c, true, []).expect("effect"),
    ];
    let solver = Solver::new(effects, None, &precond, quiet()).expect("solver build");
    let map: &dyn Operator = solver.preconditioner().expect("a map");
    let (scratch, n) = (|width| map.scratch(width), map.nrows());
    assert_columns_alone(width, n, n, scratch, |x, y, s| map.apply_with(x, y, s));
}

/// A caller's buffer, kept across applies, gives the bits of an apply on its own stack.
#[rstest]
fn a_kept_buffer_applies_as_a_fresh_stack(
    #[values(PreconditionerConfig::Diagonal, common::additive())] precond: PreconditionerConfig,
) {
    let (categories, _) = categories_and_y();
    let solver = Solver::new(categories.view(), None, &precond, quiet()).expect("solver build");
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

    let solver =
        Solver::new(effects, None, PreconditionerConfig::default(), quiet()).expect("solver build");
    let batch = solver.solve(&ys, &params, quiet()).expect("solve batch");
    let drops: Vec<_> = (batch.unidentified.iter())
        .map(|d| (d.channel.term, d.level, d.channel.column))
        .collect();
    assert_eq!(drops, [(0, 0, 1)]);

    for (i, y) in ys.iter().enumerate() {
        let result = solver.solve([y], &params, quiet()).expect("single solve");
        let single = &result.solutions[0];
        assert_eq!(batch.unidentified, result.unidentified);
        let solution = &batch.solutions[i];
        common::assert_solutions_close(&solution.x, &single.x, 1e-12);
        common::assert_solutions_close(&solution.demeaned, &single.demeaned, 1e-12);
    }
}

#[test]
fn test_solver_properties() {
    let (categories, _) = categories_and_y();

    let solver = Solver::new(categories.view(), None, None, quiet()).expect("solver build");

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
            max_linked: 32,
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

    let solver1 = Solver::new(categories.view(), None, &precond, quiet()).expect("solver build");
    let r1 = common::solve_one(&solver1, &y, &params);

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

    let x: Vec<f64> = (0..precond_ref.ncols()).map(|i| i as f64 + 0.25).collect();
    let mut y1 = vec![0.0; precond_ref.nrows()];
    let mut y2 = vec![0.0; precond2.nrows()];
    precond_ref.apply(&x, &mut y1).expect("apply original");
    precond2.apply(&x, &mut y2).expect("apply deserialized");
    assert_eq!(y1, y2);

    let solver2 = Solver::new(categories.view(), None, precond2, quiet())
        .expect("solver from preconditioner");
    let r2 = common::solve_one(&solver2, &y, &params);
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

    let solver = Solver::new(design, None, &precond, quiet()).expect("prebuilt design");
    let result = common::solve_one(&solver, &y, &params);
    assert!(result.converged());
}

fn uneven_design() -> Design<'static> {
    let levels = vec![
        (0..60).map(|i| i * i % 11).collect(),
        (0..60).map(|i| i / 9).collect(),
    ];
    common::make_design(levels).expect("design")
}

/// Only a response the effects explain ends with a residual within the tolerance.
#[test]
fn a_converged_solve_says_which_measurement_met_the_tolerance() {
    let design = uneven_design();
    let y = common::make_deterministic_y(&design);
    let solver = Solver::new(design, None, None, quiet()).expect("solver");
    let options = LsmrOptions {
        tol: 1e-6,
        ..default_params()
    };
    let solved = common::solve_one(&solver, &y, &options);
    assert_eq!(solved.stop, Stop::Converged(Certificate::BackwardError));
    let error = solved.backward_error.expect("it met the tolerance");
    assert!(0.0 < error && error <= 1e-6, "{error:e}");

    let explained: Vec<f64> = y.iter().zip(&solved.demeaned).map(|(y, r)| y - r).collect();
    let stop = common::solve_one(&solver, &explained, &options).stop;
    assert_eq!(stop, Stop::Converged(Certificate::Residual));
}

/// As one cut off at the iterate another is certified at shows; rows without weight have no part in it,
/// and no square leaves the range.
#[rstest]
fn an_unconverged_solve_has_the_backward_error_an_audit_measures(
    #[values(false, true)] weighted: bool,
    #[values(1.0, 1e-200, 1e200)] scale: f64,
) {
    let design = uneven_design();
    let mut y = common::make_deterministic_y(&design);
    y.iter_mut().for_each(|y| *y *= scale);
    let weights: Vec<f64> = (0..y.len()).map(|i| (i % 4) as f64).collect();
    let weights = weighted.then_some(&weights[..]);
    let solver =
        Solver::new(design, weights, &PreconditionerConfig::Diagonal, quiet()).expect("solver");
    let solve = |tol, maxiter| {
        let options = LsmrOptions {
            tol,
            maxiter,
            ..default_params()
        };
        common::solve_one(&solver, &y, &options)
    };
    let certified = solve(1e-3, 1000);
    let cut = solve(f64::MIN_POSITIVE, certified.iterations);
    assert_eq!(cut.stop, Stop::IterationLimit);
    let [certified, cut] = [certified, cut].map(|s| s.backward_error.expect("measured"));
    assert!(
        (cut / certified - 1.0).abs() < 1e-6,
        "{cut:e}, {certified:e}"
    );
}

/// A gradient that overflows must not read as a zero one.
#[test]
fn a_backward_error_that_overflows_is_none() {
    let design = uneven_design();
    let y = common::make_deterministic_y(&design);
    let y: Vec<f64> = y.iter().map(|y| y * 1e200).collect();
    let solver = Solver::new(design, Some(&[1e200; 60]), None, quiet()).expect("solver");
    let options = LsmrOptions {
        tol: f64::MIN_POSITIVE,
        maxiter: 1,
        ..default_params()
    };
    let cut = common::solve_one(&solver, &y, &options);
    assert_eq!((cut.stop, cut.backward_error), (Stop::IterationLimit, None));
}

/// A zero response needs no iteration, and the other gets too few.
#[test]
fn a_solve_ends_with_how_many_responses_converged() {
    let design = uneven_design();
    let ys = [vec![0.0; 60], common::make_deterministic_y(&design)];
    let few = LsmrOptions {
        maxiter: 1,
        ..default_params()
    };
    let heard = Collect::new(|event: &StepEvent| {
        matches!(event, StepEvent::Solved { .. }).then(|| event.to_string())
    });
    let solver = Solver::new(design, None, &PreconditionerConfig::Diagonal, quiet());
    let result = solver
        .expect("solver")
        .solve(&ys, &few, Control::listening(&heard));
    let result = result.expect("solve");
    let stops: Vec<_> = result.solutions.iter().map(|s| s.stop).collect();
    assert_eq!(stops, [Stop::Exact, Stop::IterationLimit]);
    assert!(!result.converged());
    assert_eq!(heard.into_inner(), ["1 of 2 responses converged"]);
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
        let solver = Solver::new(design, weights, &precond, quiet()).expect("solver");
        common::solve_one(&solver, y, &params)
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
        [&y],
        weights.as_deref(),
        &default_params(),
        &precond,
        quiet(),
    )
    .expect("solve");

    common::assert_demeaned_is_residual(categories.view(), &[&y], &result, 1e-12);
}

/// Weights below the rescale threshold still square to past `f64::MAX` in `diag(S)`'s energies.
#[rstest]
#[case::off(PreconditionerConfig::Off)]
#[case::diagonal(PreconditionerConfig::Diagonal)]
fn large_weights_keep_an_exact_fit(#[case] precond: PreconditionerConfig) {
    let categories = array![[0u32, 0], [0, 1], [1, 0], [1, 1]];
    let weights = [1e200; 4];
    let y = [0.0, 0.0, 1.0, 1.0];
    let solver =
        Solver::new(categories.view(), Some(&weights), &precond, quiet()).expect("solver build");
    let result = common::solve_one(&solver, &y, &default_params());
    assert!(result.converged());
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
        quiet(),
    )
    .expect("solver build");
    let result = common::solve_one(&solver, &y, &tight);
    assert!(result.converged());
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
    let solver = Solver::new(effects, Some(&weights), &preconditioner, quiet()).expect("build");
    for one in 0..weights.len() {
        let mut y = vec![0.0; weights.len()];
        y[one] = 1.0;
        let result = common::solve_one(&solver, &y, &default_params());
        assert!(result.converged(), "row {one}");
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
        quiet(),
    )
    .expect("solver build");
    let result = common::solve_one(&solver, &y, &default_params());
    assert!(result.converged());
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
    let solver = Solver::new(effects, None, &preconditioner, quiet()).expect("build");
    // Rows 2 and 3 share every level and the slope.
    let y = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let left = [0.0, 0.0, 0.5, -0.5, 0.0, 0.0, 0.0];
    // The squares of the second underflow.
    for unit in [1.0, 1e-170] {
        let alone = common::one(solver.solve([&y.map(|y| y * unit)], &default_params(), quiet()));
        assert!(alone.converged() && alone.iterations == 0);
        let demeaned: Vec<f64> = alone.demeaned.iter().map(|r| r / unit).collect();
        common::assert_solutions_close(&demeaned, &left, 1e-12);
    }
    // Beside one that the effects do explain in part, among enough to share a space on so few rows.
    let other = [1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 3.0];
    let expected = common::solve_one(&solver, &other, &default_params());
    let ys = [&y, &other, &y, &other, &y];
    let batch = (solver.solve(ys, &default_params(), quiet())).expect("batch");
    assert!(expected.converged() && batch.converged());
    let expected = [&left[..], &expected.demeaned].into_iter().cycle();
    for (solution, expected) in batch.solutions.iter().zip(expected) {
        common::assert_solutions_close(&solution.demeaned, expected, 1e-7);
    }
}

/// The rounding a constant `y` leaves is told from a gradient at the ends of the range too, where the
/// weighted sums it is told by under- or overflow unless each is scaled first.
#[rstest]
fn a_constant_response_under_large_weights_needs_no_iterations(#[values(1e-170, 1.1e160)] y: f64) {
    let categories = array![[0u32, 0], [1, 0], [0, 1], [1, 1], [0, 2], [1, 2]];
    let weights: Vec<f64> = (1..=6).map(|i| 1e280 * f64::from(i)).collect();
    let solver = Solver::new(categories.view(), Some(&weights), None, quiet()).expect("solver");
    let result = common::one(solver.solve([&[y; 6]], &default_params(), quiet()));
    assert!(result.converged() && result.iterations == 0);
    assert!(result.demeaned.iter().all(|r| r.abs() < 1e-12 * y));
}

/// A small effect beside a large offset is not taken for rounding on levels of many rows, whose sums
/// round more.
#[test]
fn a_small_effect_on_long_levels_is_solved() {
    let (rows, effect) = (90_000, 0.01);
    let categories = ndarray::Array2::from_shape_fn((rows, 2), |(i, t)| [i % 3, i % 2][t] as u32);
    let y: Vec<f64> = (0..rows).map(|i| 1.7e9 + effect * (i % 2) as f64).collect();
    let solver = Solver::new(categories.view(), None, None, quiet()).expect("solver");
    let result = common::solve_one(&solver, &y, &default_params());
    assert!(result.converged());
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
    let solver = Solver::new(categories.view(), Some(&weights), None, quiet()).expect("solver");
    let result = common::solve_one(&solver, &y, &default_params());
    assert!(result.converged());
    assert_eq!(result.iterations == 0, signal == 0.0);
    let left = result.demeaned.iter().fold(0.0f64, |m, r| m.max(r.abs()));
    assert!(left < 0.25 * unit, "{left}");
}

/// The terms leave only the rounding of `f32` in the response: no `x` in `f64` meets `tol`.
#[test]
fn a_response_explained_to_f32_rounding_converges() {
    let levels = |i: u32| [i % 1999, i / 7 % 50];
    let categories = ndarray::Array2::from_shape_fn((20_000, 2), |(i, t)| levels(i as u32)[t]);
    let value = |level: u32, period: f32| (level as f32 * period).sin();
    let y: Vec<f64> = (0..20_000)
        .map(levels)
        .map(|[a, b]| f64::from(value(a, 0.7) + value(b, 1.3)))
        .collect();
    let out = solve(categories.view(), [&y], None, None, None, quiet()).expect("solve");
    let solution = &out.solutions[0];
    assert_eq!(solution.stop, Stop::Converged(Certificate::BackwardError));
    let error = solution.backward_error.expect("it certified the solve");
    assert!(error > LsmrOptions::default().tol, "{error:e}");
}
