//! Wire-format byte fixture for the serialized [`Preconditioner`]: deserializes
//! a payload from a known-good build and drives a solve, catching silent
//! cross-version encoding shifts the same-build round-trip test cannot.
//! Regenerate via the `#[ignore]`d `regenerate_wire_format_fixture` test.

use rstest::rstest;
use within::{
    Effect, LocalSolverConfig, LsmrOptions, Preconditioner, PreconditionerConfig, Schwarz, Solver,
};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::{additive, quiet};

const WIRE_FORMAT_VERSION: u32 = 27;
const PRECOND_BYTES: &[u8] = include_bytes!("fixtures/preconditioner_v27.postcard");
/// A map with a level subdomain: [`level_panel`]'s.
const LEVELS_BYTES: &[u8] = include_bytes!("fixtures/preconditioner_v27_levels.postcard");
/// Subdomains that carry their partition-of-unity weights: release 0.5.0.
const STORED_WEIGHTS_BYTES: &[u8] = include_bytes!("fixtures/preconditioner_v26.postcard");
/// [`STORED_WEIGHTS_BYTES`] with a level subdomain.
const STORED_WEIGHTS_LEVELS_BYTES: &[u8] =
    include_bytes!("fixtures/preconditioner_v26_levels.postcard");
/// Schwarz's local solvers before the level subdomain joined the pair factors.
const PAIRS_ONLY_BYTES: &[u8] = include_bytes!("fixtures/preconditioner_v25.postcard");
/// Factors in approx-chol 0.8's format.
const APPROX_CHOL_0_8_BYTES: &[u8] = include_bytes!("fixtures/preconditioner_v24.postcard");
/// approx-chol 0.8's factors in a map over the full system's coefficients.
const FULL_SYSTEM_BYTES: &[u8] = include_bytes!("fixtures/preconditioner_v23.postcard");
const PRE_BUMP_BYTES: &[u8] = include_bytes!("fixtures/preconditioner_v22.postcard");
const EARLIER_PRE_BUMP_BYTES: &[u8] = include_bytes!("fixtures/preconditioner_v21.postcard");
const OLDER_PRE_BUMP_BYTES: &[u8] = include_bytes!("fixtures/preconditioner_v20.postcard");
const RELEASE_0_3_0_BYTES: &[u8] = include_bytes!("fixtures/preconditioner_v12.postcard");

fn fixture_problem() -> (Vec<u32>, Vec<u32>, Vec<f64>, Vec<f64>) {
    // The frustrated (f-slope, g) pair pins a signed operator with Scaled coords.
    let f = vec![0u32, 0, 0, 1, 1, 1];
    let g = vec![0u32, 1, 2, 0, 1, 2];
    let z = vec![-2.0, 1.0, 1.0, -1.0, -1.0, 2.0];
    let y = vec![1.0, -2.0, 0.5, 3.0, -1.5, 2.5];
    (f, g, z, y)
}

fn fixture_effects<'a>(f: &'a [u32], g: &'a [u32], z: &'a [f64]) -> Vec<Effect<'a>> {
    vec![
        Effect::new(f, true, [z]).expect("slope effect"),
        Effect::new(g, true, []).expect("plain effect"),
    ]
}

#[test]
fn wire_format_fixture_deserializes_and_solves() {
    let _ = WIRE_FORMAT_VERSION;

    let (f, g, z, y) = fixture_problem();
    let prebuilt: Preconditioner =
        postcard::from_bytes(PRECOND_BYTES).expect("deserialize fixture preconditioner");

    let solver = Solver::new(fixture_effects(&f, &g, &z), None, prebuilt, quiet())
        .expect("build solver from fixture");
    let result = common::solve_one(&solver, &y, &LsmrOptions::default());

    assert!(result.converged(), "fixture-built solver should converge");

    // Compare against a fresh build to detect any semantic regression.
    let fresh =
        Solver::new(fixture_effects(&f, &g, &z), None, additive(), quiet()).expect("fresh solver");
    let fresh_result = common::solve_one(&fresh, &y, &LsmrOptions::default());
    for (a, b) in result.x.iter().zip(fresh_result.x.iter()) {
        assert!(
            (a - b).abs() < 1e-9,
            "fixture vs fresh coefficient drift: {} vs {}",
            a,
            b,
        );
    }
}

/// Schwarz with no component factored densely, so a frustrated one is eliminated signed.
fn never_dense() -> PreconditionerConfig {
    let local_solver = LocalSolverConfig {
        dense_threshold: 0,
        ..LocalSolverConfig::default()
    };
    PreconditionerConfig::Schwarz(Schwarz { local_solver })
}

#[derive(Clone, Copy)]
enum Shape {
    Signed,
    Uniform,
    Shared,
}

#[rstest]
#[case::signed_dense(Shape::Signed, additive())]
#[case::signed_sampled(Shape::Signed, never_dense())]
#[case::uniform(Shape::Uniform, additive())]
#[case::shared(Shape::Shared, additive())]
fn preconditioner_round_trips(#[case] shape: Shape, #[case] config: PreconditionerConfig) {
    let (f, g, z, y) = fixture_problem();
    let effects = || match shape {
        Shape::Signed => fixture_effects(&f, &g, &z),
        Shape::Uniform => vec![
            Effect::new(&f, true, []).expect("first intercept"),
            Effect::new(&g, true, []).expect("second intercept"),
        ],
        Shape::Shared => vec![
            Effect::new(&f, true, [&z[..]]).expect("first slope"),
            Effect::new(&g, true, [&z[..]]).expect("second slope"),
        ],
    };
    let solver1 = Solver::new(effects(), None, config.clone(), quiet()).expect("build solver");
    let r1 = common::solve_one(&solver1, &y, &LsmrOptions::default());
    let original = solver1.preconditioner().expect("has preconditioner");
    let bytes = postcard::to_stdvec(original).expect("serialize");
    let restored: Preconditioner = postcard::from_bytes(&bytes).expect("deserialize");
    assert_eq!(restored.config(), config);
    assert_eq!(restored.nrows(), original.nrows());
    assert_eq!(restored.ncols(), original.ncols());

    let input: Vec<f64> = (0..original.ncols()).map(|i| i as f64 + 0.25).collect();
    let mut before = vec![0.0; original.nrows()];
    let mut after = vec![0.0; restored.nrows()];
    original.apply(&input, &mut before).expect("original apply");
    restored.apply(&input, &mut after).expect("restored apply");
    assert_eq!(before, after);

    let solver2 = Solver::new(effects(), None, restored, quiet()).expect("solver from round-trip");
    let r2 = common::solve_one(&solver2, &y, &LsmrOptions::default());
    assert!(r1.converged() && r2.converged());
    assert_eq!(r1.x.len(), r2.x.len());
    for (a, b) in r1.x.iter().zip(r2.x.iter()) {
        assert!(
            (a - b).abs() < 1e-12,
            "round-trip coefficient mismatch: {} vs {}",
            a,
            b,
        );
    }
}

/// How-it-works 6.4's panel, `worker + firm[t]`, and a response: the workers are eliminated, so the
/// firms' slopes are kept and Schwarz holds their level blocks.
type Panel = ([u32; 12], [u32; 12], [f64; 12], [f64; 12]);

fn level_panel() -> Panel {
    (
        [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
        [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
        [1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 1.0, 2.0, 2.0, 3.0, 2.0, 3.0],
        [
            0.5, -1.0, 2.0, 1.5, -0.5, 3.0, 1.0, -2.0, 0.25, 1.75, -1.5, 2.5,
        ],
    )
}

fn level_effects<'a>(workers: &'a [u32], firms: &'a [u32], t: &'a [f64]) -> Vec<Effect<'a>> {
    vec![
        Effect::new(workers, true, []).expect("worker effect"),
        Effect::new(firms, true, [t]).expect("firm slope effect"),
    ]
}

/// The level fixture decodes and solves as a fresh build does.
#[test]
fn level_fixture_deserializes_and_solves() {
    let (workers, firms, t, y) = level_panel();
    let prebuilt: Preconditioner =
        postcard::from_bytes(LEVELS_BYTES).expect("deserialize level fixture");
    let solver = Solver::new(level_effects(&workers, &firms, &t), None, prebuilt, quiet())
        .expect("build solver from level fixture");
    let result = common::solve_one(&solver, &y, &LsmrOptions::default());
    let fresh = Solver::new(
        level_effects(&workers, &firms, &t),
        None,
        additive(),
        quiet(),
    )
    .expect("solver");
    let fresh = common::solve_one(&fresh, &y, &LsmrOptions::default());
    assert!(result.converged() && fresh.converged());
    for (a, b) in result.x.iter().zip(&fresh.x) {
        assert!((a - b).abs() < 1e-9, "level fixture vs fresh: {a} vs {b}");
    }
}

#[rstest]
#[case::v26(STORED_WEIGHTS_BYTES)]
#[case::v26_levels(STORED_WEIGHTS_LEVELS_BYTES)]
#[case::v25(PAIRS_ONLY_BYTES)]
#[case::v24(APPROX_CHOL_0_8_BYTES)]
#[case::v23(FULL_SYSTEM_BYTES)]
#[case::v22(PRE_BUMP_BYTES)]
#[case::v21(EARLIER_PRE_BUMP_BYTES)]
#[case::v20(OLDER_PRE_BUMP_BYTES)]
#[case::release_0_3_0(RELEASE_0_3_0_BYTES)]
fn legacy_fixture_no_longer_decodes(#[case] bytes: &[u8]) {
    assert!(postcard::from_bytes::<Preconditioner>(bytes).is_err());
}

/// Generate the wire-format fixtures. Run with `--ignored` to overwrite
/// `crates/within/tests/fixtures/preconditioner_v27.postcard` and `…_v27_levels.postcard`.
/// Intended for intentional wire-format bumps only; CI runs the non-ignored tests above.
#[test]
#[ignore]
fn regenerate_wire_format_fixture() {
    use std::path::PathBuf;

    let write = |name: &str, solver: Solver| {
        let prec = solver
            .preconditioner()
            .expect("Schwarz solver has a preconditioner");
        let bytes = postcard::to_stdvec(prec).expect("serialize");
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("tests/fixtures");
        path.push(name);
        std::fs::write(&path, &bytes).expect("write fixture bytes");
        eprintln!("wrote {} bytes to {}", bytes.len(), path.display());
    };
    let (f, g, z, _) = fixture_problem();
    let solver =
        Solver::new(fixture_effects(&f, &g, &z), None, additive(), quiet()).expect("build solver");
    write("preconditioner_v27.postcard", solver);
    let (workers, firms, t, _) = level_panel();
    let solver = Solver::new(
        level_effects(&workers, &firms, &t),
        None,
        additive(),
        quiet(),
    )
    .expect("build solver");
    write("preconditioner_v27_levels.postcard", solver);
}
