//! Compile-time pinning of [`within::Solver::new`]'s `impl Into<PreconditionerInput>`
//! argument shapes: if any call form below stops compiling, the public surface shifted.

use ndarray::Array2;
use within::config::Staleness;
use within::{solve, Effect, LsmrOptions, PreconditionerConfig, Solver};

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::quiet;

fn cats() -> Array2<u32> {
    Array2::from_shape_vec((4, 2), vec![0u32, 0, 1, 1, 2, 0, 3, 1]).expect("cats")
}

#[test]
fn precond_input_call_shapes_compile() {
    let categories = cats();
    let cfg = PreconditionerConfig::default();

    // Obtain a prebuilt preconditioner through the public path.
    let setup = Solver::new(categories.view(), None, &cfg, quiet()).unwrap();
    let prec = setup
        .preconditioner()
        .expect("solver has a preconditioner")
        .clone();

    // Shape 1: bare `None` — resolves through `From<Option<&PreconditionerConfig>>`.
    let _ = Solver::new(categories.view(), None, None, quiet()).expect("None form");

    // Shape 2: `&PreconditionerConfig` — resolves through `From<&PreconditionerConfig>`.
    let _ = Solver::new(categories.view(), None, &cfg, quiet()).expect("&Cfg form");

    // Shape 3: `Option<&PreconditionerConfig>` — explicit `Some(&cfg)`.
    let _ = Solver::new(categories.view(), None, Some(&cfg), quiet()).expect("Some(&Cfg) form");

    // Shape 4: owned `Preconditioner` — resolves through `From<Preconditioner>`.
    let _ = Solver::new(categories.view(), None, prec.clone(), quiet()).expect("owned Prec form");

    // Shape 5: `&Preconditioner` — resolves through `From<&Preconditioner>` (cheap clone).
    let _ = Solver::new(categories.view(), None, &prec, quiet()).expect("&Prec form");

    // Shape 6: owned `Preconditioner` again, consumed last so `prec` is moved here.
    let _ = Solver::new(categories.view(), None, prec, quiet()).expect("owned Prec form (move)");
}

#[test]
fn precond_input_owned_config_form() {
    // Owned `PreconditionerConfig` resolves through `From<PreconditionerConfig>`.
    // Kept separate so the main shape sweep stays focused on the &/None variants.
    let categories = cats();
    let cfg = PreconditionerConfig::default();
    let _ = Solver::new(categories.view(), None, cfg, quiet()).expect("owned Cfg form");
}

#[test]
fn solve_free_function_precond_call_shapes_compile() {
    let categories = cats();
    let y = vec![0.0; 4];
    let lsmr = LsmrOptions::default();
    let cfg = PreconditionerConfig::default();

    let setup = Solver::new(categories.view(), None, &cfg, quiet()).unwrap();
    let prec = setup
        .preconditioner()
        .expect("solver has a preconditioner")
        .clone();

    let _ = solve(categories.view(), [&y], None, &lsmr, None, quiet()).expect("None form");
    let _ = solve(categories.view(), [&y], None, &lsmr, &cfg, quiet()).expect("&Cfg form");
    let _ =
        solve(categories.view(), [&y], None, &lsmr, Some(&cfg), quiet()).expect("Some(&Cfg) form");
    let _ = solve(categories.view(), [&y], None, &lsmr, prec.clone(), quiet())
        .expect("owned Prec form");
    let _ = solve(categories.view(), [&y], None, &lsmr, &prec, quiet()).expect("&Prec form");
    let _ =
        solve(categories.view(), [&y], None, &lsmr, cfg.clone(), quiet()).expect("owned Cfg form");
}

#[test]
fn design_input_call_shapes_compile() {
    let categories = cats();
    let _ = Solver::new(&categories, None, None, quiet()).expect("&Array2 form");
    let effect = Effect::new(&[0, 1, 1], true, []).expect("effect");
    let _ = Solver::new([effect], None, None, quiet()).expect("[Effect; N] form");
}

#[test]
fn solver_new_weights_call_shapes_compile() {
    let categories = cats();
    let w_vec: Vec<f64> = vec![1.0; 4];

    // Bare `None` infers, because `weights` is the concrete `Option<&[f64]>`.
    let _ = Solver::new(categories.view(), None, None, quiet()).expect("None weights");
    let _ = Solver::new(categories.view(), Some(&w_vec), None, quiet()).expect("borrowed weights");
}

#[test]
fn options_are_optional_and_tuned_additive_builds_from_crate_root() {
    // A tuned Additive preconditioner is constructible from crate-root imports
    // alone — no `within::config::` paths — and LSMR options are optional (#105).
    use within::{
        ApproxCholConfig, ApproxSchurConfig, LocalSolverConfig, PreconditionerConfig, SchurMode,
    };

    let categories = cats();
    let y = vec![0.0; 4];
    let opts = LsmrOptions::default();

    let tuned = PreconditionerConfig::Schwarz(within::Schwarz {
        local_solver: LocalSolverConfig {
            approx_chol: ApproxCholConfig::default(),
            schur: SchurMode::Approximate(ApproxSchurConfig::default()),
            ..Default::default()
        },
    });
    let solver =
        Solver::new(categories.view(), None, tuned, quiet()).expect("tuned Additive builds");

    // `None` accepts the default options; `&opts` still works.
    let _ = solver
        .solve([&y], None, quiet())
        .expect("solve, default options");
    let _ = solver
        .solve([&y], &opts, quiet())
        .expect("solve, explicit options");

    // The free function accepts `None` options too (previously `&LsmrOptions::default()`).
    let _ = solve(categories.view(), [&y], None, None, None, quiet())
        .expect("free solve, None options");
}

/// The one place the default's identity is asserted. Variant lists across the test suite name
/// `Adaptive` explicitly and rely on this to catch a default that moved out from under them.
#[test]
fn library_default_is_the_adaptive_ladder() {
    assert_eq!(
        PreconditionerConfig::default(),
        PreconditionerConfig::Adaptive {
            stall: Staleness::default(),
            schwarz: within::Schwarz::default()
        }
    );
}
