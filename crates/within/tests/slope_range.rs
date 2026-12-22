//! Slope values past what the solver can represent are errors, not a wrong or non-finite fit.

use rstest::rstest;
use within::{BuildError, Effect, PreconditionerConfig, SolveError, Solver, WithinError};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::{adaptive, additive};

const F: [u32; 8] = [0, 0, 0, 0, 1, 1, 1, 1];
const G: [u32; 8] = [0, 1, 0, 1, 0, 1, 0, 1];
const Z: [f64; 8] = [1.0, 2.0, 4.0, 3.0, 2.0, -1.0, 5.0, 4.0];
const Y: [f64; 8] = [1.0, -2.0, 0.5, 3.0, 2.0, 4.0, 1.0, -1.0];

fn effects(z: &[f64]) -> Vec<Effect<'_>> {
    vec![
        Effect::new(&G, true, []).unwrap(),
        Effect::new(&F, true, [&Y[..], z]).unwrap(),
    ]
}

#[rstest]
#[case::slope(1e155, 1.0)]
#[case::with_weight(1e150, 1e10)]
#[case::extreme_weight(1e155, 1e200)]
fn a_slope_whose_squares_overflow_is_refused(
    #[case] scale: f64,
    #[case] weight: f64,
    #[values(PreconditionerConfig::Diagonal, additive(), adaptive())] config: PreconditionerConfig,
) {
    let z = Z.map(|z| z * scale);
    let error = Solver::new(effects(&z), Some(&[weight; 8]), &config).expect_err("overflow");
    assert!(
        matches!(error, BuildError::SlopeOverflow { term: 1, slope: 1 }),
        "{error:?}"
    );
}

/// The first in term and slope order, whichever term finishes first.
#[test]
fn the_first_overflowing_slope_is_named() {
    let z = Z.map(|z| z * 1e155);
    for _ in 0..200 {
        let both = vec![
            Effect::new(&G, true, [&Y[..], &z, &z]).unwrap(),
            Effect::new(&F, true, [&z[..]]).unwrap(),
        ];
        let error = Solver::new(both, None, None).expect_err("overflow");
        assert!(
            matches!(error, BuildError::SlopeOverflow { term: 0, slope: 1 }),
            "{error:?}"
        );
    }
}

/// The fit is finite in the solver's units, and the slope's coefficient is not in the caller's.
#[test]
fn a_coefficient_past_the_float_range_is_an_error() {
    let z = Z.map(|z| z * 1e-100);
    let solver = Solver::new(effects(&z), None, None).expect("solver");
    let error = solver
        .solve(&Y.map(|y| y * y * 1e300), None)
        .expect_err("overflow");
    assert!(
        matches!(
            &error,
            WithinError::Solve(SolveError::NonFinite {
                context: "back-transform",
                ..
            })
        ),
        "{error:?}"
    );
}
