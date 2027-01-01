use std::error::Error;

use ndarray::Array2;
use rstest::rstest;
use within::{
    solve, BuildError, Design, Effect, LocalSolverConfig, LsmrOptions, PreconditionerConfig,
    Solver, Staleness, WithinError,
};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::quiet;

// The Display/source()/From plumbing has one wiring check per enum, not per message.

#[test]
fn test_empty_observations_error() {
    let empty = Effect::new(&[], true, []).expect("zero-row effect ok");
    let result = Design::new(vec![empty.clone(), empty]);
    assert!(result.is_err());
    match result.unwrap_err() {
        BuildError::EmptyObservations => {}
        other => panic!("Expected EmptyObservations, got: {:?}", other),
    }
}

/// Rows without a factor are not rows that are missing.
#[test]
fn test_empty_design_error() {
    let none = Design::from_categories(Array2::zeros((5, 0)).view()).unwrap_err();
    assert!(matches!(none, BuildError::EmptyDesign), "{none}");
}

#[test]
fn test_observation_count_mismatch_error() {
    let result = Design::new(vec![
        Effect::new(&[0, 1, 2], true, []).expect("effect 0"),
        Effect::new(&[0, 1], true, []).expect("effect 1"),
    ]);
    match result.unwrap_err() {
        BuildError::ObservationCountMismatch {
            column: 1,
            expected: 3,
            got: 2,
        } => {}
        other => panic!("Expected ObservationCountMismatch, got: {:?}", other),
    }
}

#[test]
fn test_weight_count_mismatch_error() {
    // Weights of wrong length are caught at Solver construction time.
    let design = Design::new(vec![
        Effect::new(&[0, 1, 2], true, []).expect("effect 0"),
        Effect::new(&[0, 1, 0], true, []).expect("effect 1"),
    ])
    .expect("valid design");
    let result = Solver::new(design, Some(&[1.0, 2.0]), None, quiet());
    let err = result.expect_err("expected WeightCountMismatch error, got Ok");
    match err {
        BuildError::WeightCountMismatch { .. } => {}
        other => panic!("Expected WeightCountMismatch, got: {:?}", other),
    }
}

#[test]
fn test_empty_categories_via_solve() {
    let cats = Array2::<u32>::zeros((0, 2));
    let y: Vec<f64> = vec![];
    let params = LsmrOptions::default();
    let precond = PreconditionerConfig::default();
    let result = solve(cats.view(), [&y], None, &params, &precond, quiet());
    assert!(result.is_err());
    match result.unwrap_err() {
        WithinError::Build(BuildError::EmptyObservations) => {}
        other => panic!(
            "Expected Build(EmptyObservations) via solve(), got: {:?}",
            other
        ),
    }
}

#[test]
fn test_preconditioner_dimension_mismatch_error() {
    // Reusing a larger design's preconditioner must trip the dim check in Solver::new.
    let big = Array2::from_shape_vec((4, 2), vec![0u32, 0, 1, 1, 2, 0, 3, 1]).expect("big array");
    let small = Array2::from_shape_vec((3, 2), vec![0u32, 0, 1, 0, 0, 0]).expect("small array");

    let big_solver = Solver::new(big.view(), None, None, quiet()).expect("big solver");
    let prebuilt = big_solver
        .preconditioner()
        .expect("default solver has a preconditioner")
        .clone();

    let result = Solver::new(small.view(), None, prebuilt, quiet());
    let err = result.expect_err("expected PreconditionerDimensionMismatch, got Ok");
    match err {
        BuildError::PreconditionerDimensionMismatch {
            expected,
            actual_rows,
            actual_cols,
        } => {
            assert_ne!(expected, actual_rows);
            assert_eq!(actual_rows, actual_cols);
        }
        other => panic!("Expected PreconditionerDimensionMismatch, got: {:?}", other),
    }
}

#[test]
fn test_non_finite_response_rejected() {
    let cats = Array2::from_shape_vec((3, 1), vec![0u32, 1, 2]).expect("cats");
    let params = LsmrOptions::default();
    let precond = PreconditionerConfig::default();

    // Every response is checked; the bad value is in the 2nd response.
    let good = [1.0, 2.0, 3.0];
    let bad = [1.0, 2.0, f64::INFINITY];
    match solve(
        cats.view(),
        [&good[..], &bad[..]],
        None,
        &params,
        &precond,
        quiet(),
    )
    .unwrap_err()
    {
        WithinError::InvalidResponse {
            response, index, ..
        } => assert_eq!((response, index), (1, 2)),
        other => panic!("Expected InvalidResponse via solve() of two, got: {other:?}"),
    }
}

#[test]
fn test_collinear_finite_slope_is_unidentified_not_rejected() {
    // A duplicated but FINITE slope is rank deficiency, not malformed input (#122).
    let levels = [0u32, 0, 1, 1];
    let z = [1.0, 3.0, 2.0, 5.0];
    let y = [1.0, 2.0, 3.0, 4.0];
    let effects = vec![Effect::new(&levels, true, [&z[..], &z[..]]).expect("effect")];
    let params = LsmrOptions::default();
    let precond = PreconditionerConfig::default();

    let r = solve(effects, [&y], None, &params, &precond, quiet())
        .expect("collinear-but-finite must solve");
    assert!(
        !r.unidentified.is_empty(),
        "a duplicated finite slope must report an unidentified direction"
    );
}

#[test]
fn test_solver_accepts_slope_bearing_design_alongside_other_terms() {
    let levels = [0u32, 1, 0, 1];
    let slope = [1.0, 2.0, 3.0, 4.0];
    let effects = vec![
        within::Effect::new(&levels, true, []).expect("plain effect"),
        within::Effect::new(&levels, true, [&slope[..]]).expect("slope effect"),
    ];
    // Cross-factor routing (#61): slope terms alongside other terms build.
    let design = Design::new(effects).expect("slope design builds");
    Solver::new(design, None, None, quiet()).expect("signed routing builds");
}

#[test]
fn test_response_length_mismatch_rejected() {
    let cats = Array2::from_shape_vec((3, 1), vec![0u32, 1, 2]).expect("cats");
    let solver = Solver::new(cats.view(), None, None, quiet()).expect("solver");
    let ys = [&[1.0, 2.0, 3.0][..], &[1.0, 2.0]];
    match solver.solve(ys, None, quiet()).unwrap_err() {
        WithinError::ResponseLengthMismatch {
            response,
            expected,
            got,
        } => assert_eq!((response, expected, got), (1, 3, 2)),
        other => panic!("Expected ResponseLengthMismatch, got: {other:?}"),
    }
}

// The transparent source() forward.

#[test]
fn test_within_error_source_chains_through_transparent_wrapper() {
    // Transparent: WithinError -> BuildError::Preconditioner -> schwarz_precond::BuildError
    let inner = schwarz_precond::BuildError::LocalDofCountMismatch {
        index_count: 1,
        solver_n_local: 2,
    };
    let e = WithinError::Build(BuildError::Preconditioner(inner));
    assert!(e.source().is_some());
}

/// Adaptive defers the build that would reject these, and with a single factor never runs it.
/// Every dominance comparison is `>`, so an unvalidated NaN tolerance certifies each component
/// silently — no `UnscalableComponent` under `Error`, and no `BuildWarning` under `Warn` either.
#[rstest]
fn test_invalid_local_solver_rejected(
    #[values(-1e-9, 1.0, f64::NAN, f64::INFINITY)] value: f64,
    #[values(false, true)] adaptive: bool,
    #[values(1, 2)] n_factors: usize,
) {
    let f = [0u32, 0, 1, 1];
    let g = [0u32, 1, 0, 1];
    let mut local_solver = LocalSolverConfig::default();
    local_solver.scaling.tolerance = value;
    let precond = if adaptive {
        PreconditionerConfig::Adaptive {
            stall: Staleness::try_new(4, 0.9).expect("stall"),
            schwarz: within::Schwarz { local_solver },
        }
    } else {
        PreconditionerConfig::Schwarz(within::Schwarz { local_solver })
    };
    let mut effects = vec![Effect::new(&f, true, []).expect("f")];
    if n_factors == 2 {
        effects.push(Effect::new(&g, true, []).expect("g"));
    }
    let err = Solver::new(effects, None, &precond, quiet()).expect_err("rejected");
    let BuildError::InvalidScalingTolerance { value: rejected } = err else {
        panic!("expected an invalid tolerance, got {err:?}");
    };
    assert_eq!(rejected.to_bits(), value.to_bits());
}

const SLOPE: [f64; 4] = [1.0, 2.0, 3.0, 5.0];

#[test]
fn a_slope_whose_squares_overflow_is_refused() {
    let z = SLOPE.map(|z| z * 1e155);
    let effects = vec![Effect::new(&[0; 4], true, [&SLOPE[..], &z]).unwrap()];
    let error = Solver::new(effects, None, None, quiet()).expect_err("overflow");
    assert!(matches!(
        error,
        BuildError::SlopeOverflow { term: 0, slope: 1 }
    ));
}

/// Finite in the solver's units, not in the caller's. The first response to overflow is named, on any
/// number of threads.
#[test]
fn a_coefficient_past_the_float_range_is_an_error() {
    let z = SLOPE.map(|z| z * 1e-100);
    let effects = vec![Effect::new(&[0; 4], true, [&z[..]]).unwrap()];
    let error = solve(
        effects,
        [1.0, 1e300, 1e290]
            .map(|scale| SLOPE.map(|y| y * scale))
            .iter(),
        None,
        None,
        None,
        quiet(),
    )
    .unwrap_err();
    let named = "non-finite value at back-transform: right-hand side 1: coefficient 1";
    assert!(error.to_string().starts_with(named), "{error}");
}
