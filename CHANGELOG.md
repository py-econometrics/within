# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## [0.6.0] - Unreleased

### Breaking changes

- Preconditioners saved by 0.5 no longer load; rebuild them (#752).
- Rust: `solve` and `Solver::solve` take one response, `[&y]`, or several, and return a `Solution` for each in `SolveResult::solutions`; `solve_batch` and `BatchSolveResult` are removed (#783).
- Rust: `Solver::new`, `Solver::solve` and `solve` take an inflight `Control` last, which can stop them and hears their `Step`s; pass `Control::default()` for neither (#782). A stopped setup is an error, a stopped solve is not: it returns each response still running at its last iterate, as `Stop::Interrupted` (#575).
- `ApproxCholConfig` defaults to `split_merge=2`, as `LocalSolverConfig` does, so setting only its seed no longer makes the factor sparser. Iterations and, within `tol`, `x` change for such callers; pass `split_merge=None` for the old factor (#827).
- `SolveResult.residual`, and `Solution::residual` in Rust, is `normal_eq_residual`. `History`'s `relative_residual` is another quantity, the fit's (#844).
- Rust: `WithinError::ResponseLengthMismatch` and `InvalidResponse` gain `response`, and a design without terms is the new `BuildError::EmptyDesign`, not `EmptyObservations` (#824).
- Rust: `Solution::converged` is a method, computed from the new `Solution::stop`; write `converged()` (#575).
- Python: `solve_batch` and `BatchSolveResult` are removed; pass the 2-D `Y` to `solve` (#784). `converged`, `iterations` and `normal_eq_residual` (once `residual`) are then arrays, not lists: `if not result.converged` never fired on a list, and raises on an array of several; check `np.all(result.converged)`. `+` and `+=` add up where they joined lists; use `np.concatenate` (#820).
- Python: `CoefficientLayout.n_dofs` and `n_terms` are properties, as on `Design`; drop the parentheses (#822).
- `SolveResult` and Rust's `Solution` lose their `time_*` fields and `Preconditioner` its build duration; read `control.timings` in Python, or pass `Control::listening(&timings)` in Rust (#788).
- Rust, `schwarz-precond`: `Operator::apply_with`, `Operator::apply_adjoint_with` and `LocalSolver::solve_local` take any number of columns, as inflight's `Pack` and `PackMut`, and `scratch` takes that number; run code for one column on each through `Pack::by_column` (#660).
- Rust, `schwarz-precond`: `mlsmr` takes a `Vec<RightHandSide>` and returns one `LsmrResult` for each; pass `tol` and `maxiter` in `MlsmrOptions::new`, a start in `RightHandSide::with_start`, and `Control::default()` last (#771, #761).
- Rust, `schwarz-precond`: `Subdomain { dofs, solver }` replaces `SubdomainEntry`, `SubdomainCore` and `PartitionWeights`; drop your weights, as `SchwarzPreconditioner` now sets them (#752, #775).
- Rust, `schwarz-precond`: `SchwarzPreconditioner::new(subdomains, n_dofs)` replaces `new` and `with_n_dofs`; handle the `BuildError` it returns for subdomains that do not fit, which panicked (#752).
- Rust, `schwarz-precond`: `SchwarzPreconditioner` is no longer `Clone`; share it in an `Arc` (#752).
- Rust, `schwarz-precond`: `BuildError::PartitionWeightLengthMismatch` is removed; drop its match arms (#752).
- Rust, `schwarz-precond`: an indefinite preconditioner is the new `SolveError::IndefinitePreconditioner`, not `InvalidInput` (#814).
- Rust, `schwarz-precond`: `Threads` is inflight 0.9's; update inflight with it (#736).
- Rust: `LocalSolverConfig` has a new field `max_linked`; set it, or end the literal with `..Default::default()` (#668).
- Rust, `schwarz-precond`: `LsmrStopReason::NormalEquationTolerance` and `FalseConvergence` carry the measured backward error, so the enum is no longer `Eq`. `InitialNormalEquationResidualZero` is removed: such a start ends in the tolerance it meets (#575).

### Added

- Python: `control=Control(timeout=...)` stops a call and times its parts; a stopped solve returns its last iterates, with `stop` at `"interrupted"` (#575). Ctrl-C stops a long call, and the `within` logger reports calls: a solve that does not converge now prints a line to stderr unless you configure logging (#787).
- `solve` starts from given coefficients, laid out as `x`: `start=` in Python and `ResponseInput::with_start` in Rust. Those of a solve with other weights save iterations (#575).
- `Design.layout` gives the coefficient layout before a solve, as to build a `start` from another sample's coefficients. On the layout, `slots(term, column)` is a whole column's place in `x` and `labels(term)` its levels, ascending; `Design::layout`, `slots(channel)` and `labels(term)` in Rust (#822).
- Results say why each solve ended, in `stop`, and how far one stopped short is from `tol`, in `backward_error` (#575).
- Python: `Preconditioner.variant_name` is `"Diagonal"` or `"Additive"`, which tells whether an `Adaptive` one has escalated (#821).
- `Control(history=True)` in Python and the `History` listener in Rust keep each response's errors by iteration (#794).
- `LocalSolverConfig(max_linked=...)` sets how many unknowns of linked levels Schwarz solves together, 64 by default; `0` turns it off (#668).
- Rust: `SolveResult::converged()` tells whether every response converged. `solve` and `Solver::new` also take `&Array2<u32>` and an array of `Effect`s (#825).
- Rust, `schwarz-precond`: `mlsmr` solves several right-hand sides in shared Krylov spaces, and `LsmrResult::resume` goes on from one that did not converge (#660, #771).
- Rust, `schwarz-precond`: `mlsmr` takes an inflight `Control`, which can stop it, each column still running at its last iterate as `LsmrStopReason::Interrupted`, and hears its convergence and finished columns (#761).
- Rust, `schwarz-precond`: `Operator::update_with` and `update_scratch` let an operator compute `Y ← f(Y) + A X` in place, which saves LSMR a vector per column (#762).

### Changed

- Python: calls at the same time no longer share threads: on 12 cores, four of them run on 48, and one that the OS refuses its threads raises a `RuntimeError`. To use fewer, pass `threads=` or set `RAYON_NUM_THREADS`. A lone call without `threads=` is up to 1.7× as fast (#842).
- Python: a `CoefficientLayout` compares and hashes by value, not by identity (#822). So do `LsmrOptions`, `ApproxCholConfig`, `ApproxSchurConfig`, `ScalingConfig` and `Schur` (#844).
- Python: `Effect(levels)` has an intercept; pass `intercept=False` for slopes alone (#844).
- Python: integer codes other than `uint32` are still refused, but the error names the cast, `.astype(np.uint32)`, and the range it is safe in (#844).
- Several responses are solved together, up to 7× faster on hard panels and with up to 1.4× the peak memory, or 1.8× where the terms have nearly as many levels as rows. Easy panels can take longer than in 0.5.1, up to 1.9× on 12 threads. A column's result now depends on the others, within `tol`, and a shared iteration counts against each one's `maxiter` (#660, #797, #810).
- Panels under about 500k rows are cut finer, so 4 threads solve one response up to 1.6× faster; `x` changes within `tol` (#797).
- One response takes about a third less peak memory on 1M rows where the terms have nearly as many levels as rows (#810).
- Two terms whose slopes share a covariate, as `worker[year] + firm[year]`, solve about 4 to 5× faster under Schwarz on a sorted panel of 1M rows, for 8 to 20 MB more memory (#760, #798).
- Which of several dependent slopes drops can differ between levels where it did not before; of two proportional ones it is still the smaller. A slope within about 1e-5 of a combination of others drops more often (#809).
- Schwarz no longer takes hundreds of iterations where a term has several slopes and few rows tell it from another term (#775).
- Schwarz solves levels together where their intercepts and slopes nearly cancel, first in small groups and then in the few directions that link groups. Iterations grow little with the number of rows: 2 to 20× faster on hard panels with slopes (#668).
- Rust, `schwarz-precond`: a stop refuted at `maxiter` with restarts left is `LsmrStopReason::MaxIterations`, not `FalseConvergence` (#575).
- Input errors name the response, as in `response 2 at index 17 must be finite`, and the argument of an `Effect` or `Preconditioner.apply` with the wrong dtype. Python's `LsmrOptions` and `ScalingConfig` refuse an invalid tolerance themselves (#824, #826, #835).
- An overflow or an indefinite preconditioner in a solve names the response, as in `right-hand side 2: ...` (#814, #835).
- Schwarz builds up to 4× faster on panels whose factors have few levels (#679).
- `ScalingConfig` defaults to approx-chol 0.11's `tolerance` 3e-5 and `max_iterations` 256; pass 1e-9 and 2048 for the old ones (#736).

### Fixed

- A response that the terms explain down to its last few digits, as one computed in `float32`, no longer ends with `converged=False` where only rounding keeps the backward error above `tol`; `backward_error` then reads above it (#676). Where terms several times its size cancel, it still can: the README's lowest attainable `tol` now covers that case.
- Python: copying the slopes of an existing `Design` releases the GIL (#751).
- Python: `CoefficientLayout`'s methods raise their documented `IndexError` for a negative or too large argument too, not `OverflowError` (#822).
- A solve that misses its tolerance by a little at three checks in a row no longer runs on to a much tighter one, which could double its iterations (#786).
- Weights or slope values that span much of the float range within a level no longer panic under Schwarz (#776, #799).
- A slope that depends on others of its term is dropped whatever their units; beside slopes hundreds of times larger it could be kept, for a wrong fit reported as converged (#807).
- Python: a call without `threads=` raises a `RuntimeError` where the OS refuses its threads, as at a container's thread limit, and later calls work once threads are free; each raised a `PanicException` until the process restarted (#795).
- Python: calls at the same time no longer wait for each other, which could hold one far past its `timeout`, or for as long as new ones came: those with the same `threads=`, and those without it where `y` has several columns (#842).
- A solve that waits while another builds the preconditioner of their `Solver` now hears its own stop, as its `timeout` (#842).

## [0.5.1] - 2026-12-28

### Changed

- A value that stops being finite during a solve is reported as the new `SolveError::NonFinite`, not `InvalidInput`; Python raises `RuntimeError`, not `ValueError` (#720).
- `residual` is NaN where no relative value exists, not an absolute norm or a placeholder 1 (#710).
- The error for an indefinite preconditioner names `M⁻¹`, the operator the check is on (#702).

### Fixed

- Slopes on levels of few rows no longer give a wrong fit reported as converged, or fail to converge; nearly collinear slopes there still can (#764).
- A response the terms leave only rounding to fit in, as one orthogonal to all of them, solves without iterations; it could give a wrong fit reported as converged, or fail to converge (#676, #770).
- A slope whose weighted sum of squares overflows is refused with the new `BuildError::SlopeOverflow` (Python `ValueError`), not dropped (#716, #721).
- Coefficients that overflow in the caller's units fail with `SolveError::NonFinite`, not `converged=True` (#721).
- Decoding a `Preconditioner` whose `n_dofs` is too large returns an error instead of panicking (#717).
- LSMR no longer measures `Aᵀv` a second time where that loses digits or cannot help (#709, #711).
- Python: a forked child no longer hangs when it solves after its parent has (#713).
- Python: a thread pool that a deferred preconditioner build cannot create raises `RuntimeError`, not `ValueError` (#720).
- Python: pickling a `Preconditioner`, building an `Effect` and copying strided responses release the GIL (#718).

## [0.5.0] - 2026-12-13

### Changed

- **BREAKING:** A solve eliminates the term the rows are sorted by exactly and runs LSMR on the rest (#571):
  - `residual` is that reduced system's residual.
  - A `Preconditioner` acts on the reduced system: `nrows` and `apply` cover only the remaining terms' coefficients.
  - Coefficients may differ from 0.4.0's along the intercept degeneracy; `demeaned` agrees within `tol`.
- **BREAKING:** LSMR stops close to `tol`, with 3.4× fewer iterations on 19 benchmark panels and a higher `residual` that still meets `tol` (#621). The default `tol` is therefore `1e-9` (was `1e-8`), which matches 0.4.0's accuracy at `1e-8`; pass `LsmrOptions(tol=1e-8)` for the old default.
- **BREAKING:** Preconditioners saved by 0.4.0 no longer load; rebuild them.
- **BREAKING:** Python 3.10 or newer is required (wheels are `cp310-abi3`), and Rust 1.88 or newer (#662).
- **BREAKING:** `ReductionStrategy` (Python `reduction=`) is removed; overlapping subdomains always sum (#472).
- **BREAKING:** `ApproxSchurConfig`'s `seed` is removed; the Schur sampler uses `ApproxCholConfig`'s.
- **BREAKING:** `ScalingConfig`'s `tolerance` must lie in `[0, 1)`.
- **BREAKING:** An `Adaptive` preconditioner that has not escalated reports `variant_name()` `"Diagonal"`; `config()` still returns `Adaptive` (#427).
- **BREAKING (Rust, `within`):**
  - `PreconditionerConfig::Additive` is `Schwarz(Schwarz { local_solver })`, and `Adaptive` holds `{ stall, schwarz }` (#427).
  - `ApproxSchurConfig::split` is `NonZeroU32` (#426).
  - An invalid response fails with `WithinError::ResponseLengthMismatch` or `InvalidResponse`, not `SolveError::InvalidInput`.
  - `BuildWarning::UnscalableComponent` no longer carries `iterations` (#495), and `Design::new_unsorted` is removed.
- **BREAKING (Rust, `schwarz-precond`):**
  - The `parallel` module and the `testing` feature move to inflight: `fold` is `Threads::fold_tree` over `Blocks::new(input, len)`, `for_each_piece` is `Threads::for_each_item`, and `Pieces::into_items` is `into_inner`.
  - `Operator` implementors write `apply_with` and `apply_adjoint_with`, on a `MemStack` sized by `scratch()`; `apply` and `apply_adjoint` become provided methods.
  - `LocalSolver::solve_local(x, threads, stack)` solves in place, and `scratch(threads)` replaces `scratch_size()` (#509).
  - `lsmr` is removed; use `mlsmr` with `IdentityOp`. `mlsmr` takes `start: Option<&[f64]>` in place of `MlsmrOptions::warm_start`, `LsmrResult::converged()` is a method, and an escalation on a run's last permitted iteration stops with `MaxIterations`.
  - `SchwarzPreconditioner::new` and `with_n_dofs` no longer take a `ReductionStrategy`.
  - `SubdomainEntry`'s `core`, `is_empty`, `scratch_size` and `apply_weighted_*`, and `SubdomainCore`'s `restrict_weighted` and `prolongate_weighted_add*`, are removed.
  - `PartitionWeights::Uniform` is a unit variant, and `len` and `is_empty` are removed (#425).
  - `SolveError::Synchronization` and `BuildError::ScratchSizeTooSmall` are removed.
- LSMR reports convergence only when the measured residual meets `tol`, so some near-aliased solves at `tol=1e-12` end in `FalseConvergence` (#455, #572).
- In `solve_batch` under `Adaptive`, each right-hand side escalates on its own stall.
- `CoefficientLayout` equality also compares which column is the intercept.

### Added

- Python: `solve`, `solve_batch`, `Design`, `Solver` and `Preconditioner.apply` take `threads=`, with the same results at any count (#511).

### Performance

- Against 0.4.0, hard panels (AKM, slopes, ill-conditioned) take 0.2–0.65× the time and 0.1–0.8× the peak memory; easy intercept-only panels can take up to 1.35× longer, a few milliseconds.
- Schwarz adds a subdomain over the level blocks of kept slope terms: 2–4× fewer iterations on AKM panels with slopes (#665).
- Slope designs use partition-of-unity weights: up to 25% fewer iterations with slopes on a kept term (#94).
- Schwarz factors its subdomains with approx-chol 0.9 (#481, #495) and forms them one at a time, halving setup's peak memory (#602).
- Designs not sorted by their dominant term build several times faster (inflight 0.5.0).
- Building a `Solver` with two or more slopes is 10–19% faster, and frees the raw slopes once whitened.

### Fixed

- Solves are bit-identical at any thread count; repeated `Adaptive` solves on one `Solver` may still differ in coefficients, not in `demeaned` (#370, #472).
- Whitened slopes are orthonormal within each level to rounding; a slope whose spread is at rounding level is reported unidentified (#514).
- Long weighted Gram diagonals use compensated sums, and weights near either end of the float range no longer overflow a level's weight sum.
- LSMR audits its tolerance exits in the plain metric, so a stop hidden by a singular preconditioner restarts (#389).
- A Schwarz apply on a stack sized for a smaller pool no longer panics.
- A term without slopes reports a level whose rows all weigh zero in `unidentified`.

## [0.4.0] - 2026-10-09

### Changed

- Python `Effect` lists no longer deep-copy their level and slope buffers during design extraction; the binding borrows them while building off-GIL (#358).
- Categorical `u32` labels need not be zero-based or contiguous: `Design` compacts observed labels to internal positions and `CoefficientLayout`/`CoefficientAddress` translate back, so gaps in sparse label ranges are neither allocated nor solved for (#228, #268).
- **BREAKING:** Rust `Solver::new` takes `weights: Option<&[f64]>` instead of `Option<Vec<f64>>`, retaining only `W^{1/2}` in internal observation order. One-shot `solve`/`solve_batch` weights are unchanged.
- **BREAKING:** `ObservationFrame` (and the `within::observation` module) and `Design::from_frame` are removed; build designs with `Design::new` from `Effect`s (`Effect::new(levels, true, [])` for an intercept-only factor), or `Design::from_categories`. The hidden profiling constructor `Design::from_frame_unsorted` becomes `Design::new_unsorted`, taking `Effect`s.
- **BREAKING:** Python `PreconditionerConfig` is now a tagged union — `Off()`, `Diagonal()`, `Additive(local_solver=..., reduction=...)` — replacing the class-attribute singletons and the `AdditiveSchwarz` class. Variants compare by value and support `match`/`case` on Python ≥3.10.
- **BREAKING:** Python `LocalSolverConfig.approx_chol`, `.schur`, and `.scaling` return the effective configuration instead of `None` when not set.
- **BREAKING:** `schwarz_precond::mlsmr` takes an `MlsmrOptions` in place of its trailing `local_size`.
- **BREAKING:** `LsmrStopReason` gains `WarmStartExact`, `FalseConvergence`, and `Escalated`, and `LsmrResult` gains `true_residual`, breaking exhaustive `match`es and struct literals.
- **BREAKING:** `ScalingConfig::max_sweeps` (Python `max_sweeps=`) is now `max_iterations`, and `BuildWarning::UnscalableComponent` reports `iterations` in place of `sweeps`; the dominance certificate runs reduced CG, not relaxation sweeps.
- **BREAKING:** The serialized `Preconditioner` wire format moved v12 → v19; 0.3.0 bytes no longer decode.
- **BREAKING:** Coefficient addresses use caller-visible `u32` factor labels rather than internal `usize` level positions, affecting `CoefficientAddress::level` and the accepted range of Python coefficient-layout and unidentified-direction levels.
- **BREAKING:** `Solver::solve` and `Solver::solve_batch` return `WithinError` (was `SolveError`), so a deferred preconditioner build surfaces its failure through the solve path (#260).
- **BREAKING:** The default preconditioner is the adaptive diagonal→Schwarz ladder rather than additive Schwarz built up front. Coefficients may sit at a different point of the usual intercept degeneracy than 0.3.0 returned; `demeaned` is unaffected (#301).

### Added

- Persistent designs build once and share across solves: Python adds `Design`, accepted by `Solver`, `solve`, and `solve_batch`; Rust adds `Design::from_categories` and accepts `&Design` in `Solver::new`, keeping weight-dependent preparation solver-local (#269).
- Rust `Preconditioner::config()` and Python `Preconditioner.config` expose a preconditioner's normalized construction configuration.
- Python `Preconditioner.build_duration_seconds` and Rust `Preconditioner::build_duration()` expose the original preconditioner build duration, preserved across serialization and reuse.
- `PreconditionerConfig::Adaptive` starts on the diagonal and escalates to additive Schwarz on a stalled contraction, building the Schwarz factorization only on escalation; `Solver::has_escalated()` reports whether the Schwarz map was built, and until then `Solver::preconditioner()` is the diagonal base carrying the ladder (`config()` is `Adaptive`), which a reusing solver escalates the same way. A thread pool that a deferred build cannot create fails as `BuildError::ThreadPool` (#260).
- Python exposes it as `PreconditionerConfig.Adaptive(local_solver=..., reduction=..., stall=...)`, with `Solver.has_escalated` and `within.config.Staleness(window=..., threshold=...)` (#260).
- `schwarz_precond::mlsmr` accepts a warm start and an escalation policy through `MlsmrOptions`: an `EscalationPolicy` hands each run an `EscalationHandler` that sees every iteration's `Progress`, and `Staleness` is the built-in stall rule. A warm-started stop measures the total solution against the original `b` (with `b = 0`, against `‖b − A x₀‖`); a warm start that already solves the system stops with `WarmStartExact`.
- The configuration types (`PreconditionerConfig`, `LocalSolverConfig`, `ApproxCholConfig`, `ApproxSchurConfig`, `SchurMode`, `ScalingConfig`, `ScalingFailure`) implement serde `Serialize`/`Deserialize`; `PreconditionerConfig` and `LocalSolverConfig` implement `PartialEq`, and `BuildError` implements `Clone`.
- Free-threaded CPython 3.14 (`cp314t`) and PyPy 3.11 wheels are published alongside the abi3 wheel.

### Fixed

- A design carrying varying slopes on two distinct factors could fail preconditioner construction with `matrix is not symmetric`, when rounding left the two triangles of the exact Schur complement unequal (#229).
- A `design` that is neither a 2-D `uint32` array nor a list of `Effect` raised `ValueError` where the documented type is `TypeError` (#248).
- LSMR no longer certifies a false stop: a tolerance stop is checked with one evaluation of `‖b − A x‖`, and a refuted one restarts from its iterate, at most twice, before reporting `LsmrStopReason::FalseConvergence`; a non-finite `α`, `β`, `⟨v, Mv⟩`, `‖b‖`, or `x` fails with `SolveError::InvalidInput` (#290, #297, #303, #362).
- LSMR solves where `‖A‖`, `‖b‖`, `α`, `β`, or `⟨v, Mv⟩` over- or underflow in their squares and products, where it reported `x = 0` converged, missed its stop, or failed with `SolveError::InvalidInput`; preconditioned solves reach `‖A‖ ≈ 1e244`.
- A preconditioned solve with local reorthogonalization (`local_size`) could fail with `SolveError::InvalidInput` ("preconditioner not positive definite") on a positive definite preconditioner, once reorthogonalization cancelled the last Krylov direction to rounding noise; the pair is now recomputed before the check.
- LSMR's residual estimate is its own `‖r_k‖` rather than LSQR's smaller `|φ̄_k|`, which let `ResidualTolerance` fire before the tolerance was met.
- A non-finite or negative `ScalingConfig::tolerance` silently disabled the dominance certificate under both failure policies, since every comparison against it is `>`; it is now rejected as `BuildError::InvalidScalingTolerance`.
- A slope covariate that another term reproduces exactly could converge to a wrong answer, or not at all, when an observation sits at its level's slope mean (#446).
- A slope covariate that other terms reproduce exactly could fail to converge, since its singular slope-pair block was factored as nonsingular; singularity is now read from the observations (#442).

### Performance

- The adjoint scatter of a slope term on an unsorted factor with fewer than 100k levels no longer switches to atomic updates once its combined coefficient block reaches 100k; that path ran up to 7× slower per iteration at 8 threads than the parallel fold it replaces.
- Terms with three slopes take fused gather and scatter kernels instead of the per-column fallback, 13–64% faster per iteration on the measured designs.

### Removed

- `faer` is no longer a dependency of `schwarz-precond`; it is used only by the `custom_local_solver` example and moves to dev-dependencies.

## [0.3.0] - 2026-07-30

### Added

- **Varying slopes:** the `Effect` term type (level codes, an intercept flag, zero or more slope columns) is accepted anywhere a categories matrix is, in Rust and Python (#58–#63).
- `SolveResult` / `BatchSolveResult` report unidentified directions in `unidentified` — Rust `CoefficientAddress`, Python `UnidentifiedDirection`; those coefficient slots hold `0`, never NaN (#69).
- `layout` (`CoefficientLayout`) converts between a coefficient address and its flat `x` index (#99).
- `SolveResult.x` is term-major: coefficient column `c` of `level` sits at `term_offset + c * n_levels + level`. Intercept-only designs keep the 0.2.0 ordering (#71).
- `BatchSolveResult.time_setup` reports the shared per-batch setup time (#194).
- `ScalingConfig` tunes signed-component scaling certification; `Solver::warnings()` returns non-fatal `BuildWarning`s (#61).
- `BuildError::{EmptyEffect, SlopeLengthMismatch, InvalidLoading, UnscalableComponent, DofSpaceExceedsU32}` (#58, #125, #160).
- A `py.typed` marker, so type checkers pick up the shipped stubs (#142).

### Changed

- **BREAKING:** The Python `solve` / `solve_batch` / `Solver` first parameter is renamed `categories` → `design` (#58).
- **BREAKING:** The Python free `solve` / `solve_batch` take `(design, y, weights, options, preconditioner)`; `options` must now be passed by keyword (#101).
- **BREAKING:** The serialized `Preconditioner` wire format changed (v3 → v12); 0.2.0 bytes no longer decode (#72, #98).
- **BREAKING:** `LocalSolverConfig.approx_schur` becomes `schur: SchurMode` (Rust) / `Schur | None` (Python), where `None` means the default (approximate) and exact is `SchurMode::Exact` / `Schur.exact()`. The `within.config.LocalSolverConfig` compatibility subclass is removed, so `LocalSolverConfig` is no longer picklable (#104).
- **BREAKING:** `SolveResult` / `BatchSolveResult` gain `unidentified` and `layout`, breaking struct literals and exhaustive destructuring (#69, #99).
- **BREAKING:** `Design<'a>` / `Solver<'a>` take a lifetime instead of a storage type parameter, borrowing caller columns until a locality sort or `into_owned()` (#68).
- **BREAKING:** `Design::from_store` → `Design::from_frame`, taking an `ObservationFrame` — columnar storage with each column independently borrowed or owned (#68).
- **BREAKING:** `BuildError::ObservationCountMismatch` renames `factor` → `column`; `SingularDiagonal` drops `block` (#68).
- **BREAKING:** `ndarray` 0.16 → 0.17, which appears in the public API as `IntoDesign for ArrayView2<u32>`.
- **BREAKING:** The minimum supported Rust version is 1.85 (#123).
- Python wheels are stable-ABI: one `cp39-abi3` wheel per platform runs on any CPython ≥ 3.9 (#161).
- `approx-chol` 0.2.0 → 0.4.0, speeding up local-solver setup.
- `Design` locality-sorts unsorted observations; results return in caller row order (#68). Together with the new `approx-chol` sampler, this makes coefficients agree with 0.2.0 within solver tolerance rather than bitwise.
- `SolveResult.residual` reports the LSMR recurrence's normal-equation residual estimate instead of recomputing it exactly (#149).
- Rust solve entry points take LSMR options as `impl Into<Option<&LsmrOptions>>`, so `None` selects the default (#105).
- Python raises `RuntimeError` for runtime failures and reserves `ValueError` for invalid input (#179, #180), and `TypeError` naming the expected dtype for wrong-dtype arrays (#100).
- The one-shot Python `solve` / `solve_batch` re-emit build warnings as `UserWarning`s, matching the persistent `Solver` (#103).

### Fixed

- A response with entries above ~1e154 overflowed the LSMR initial norm, silently returning `x = 0` as converged (#164).
- A near-breakdown solve was aborted as a non-positive-definite preconditioner when the M-norm rounded slightly negative (#118).
- Deserializing untrusted `Preconditioner` bytes could panic or scatter out of bounds; the invariants are now validated (#155, #166).
- Python `Preconditioner.apply` releases the GIL around the native apply (#180).
- Python `solve_batch` emitted the F-contiguity `UserWarning` twice.

### Removed

- `scipy` is no longer a runtime dependency of `within-py` — the package never imported it.
- **BREAKING:** The `Store` trait and its `ArrayStore` / `FactorMajorStore` backends, superseded by `ObservationFrame` (#68).
- **BREAKING:** `schwarz_precond::LsmrStopReason::BidiagonalizationBreakdown`; the tolerance test now fires on the same step.

## [0.2.0] - 2026-06-04

Modified LSMR is now the sole iterative solver, replacing CG and GMRES.

### Added

- **Modified LSMR:** preconditioned `mlsmr` on `sqrt(W) D` (no normal-equation formation), optional windowed mGS reorthogonalization via `LsmrOptions.local_size`, and rejection of non-finite input with `SolveError::InvalidInput` (was silent NaN propagation).
- `PreconditionerConfig::Off` variant — explicit identity preconditioner.
- `PreconditionerConfig::Diagonal` variant — diagonal/Jacobi preconditioner (`M⁻¹ = diag(DᵀWD)⁻¹`), exposed in Python as `PreconditionerConfig.Diagonal`. A zero diagonal (an unobserved or fully zero-weighted level — an unidentified DOF) takes the pseudo-inverse (`inv = 0`), pinning that coordinate to 0 like the unpreconditioned path; only a non-finite reciprocal is rejected with `BuildError::SingularDiagonal`.
- Python `within.config` submodule: `AdditiveSchwarz`, `LocalSolverConfig`, `ApproxCholConfig`, `ApproxSchurConfig`, `ReductionStrategy`.
- Python `Solver` / `solve` / `solve_batch` accept a 5-form preconditioner: `None`, `PreconditionerConfig.{Off, Additive, Diagonal}`, `AdditiveSchwarz(...)`, or a pre-built `Preconditioner` (reuse path).
- `From<&Preconditioner> for PreconditionerInput`: `Solver::new(.., &precond)` now works alongside the owned form. Cloning a `Preconditioner` is O(1) (refcount-only), so this is a cheap reuse path.
- `BuildError::PreconditionerDimensionMismatch { expected, actual_rows, actual_cols }`: `Solver::new` fails fast when a reused preconditioner's shape does not match the design's DOF count, instead of bubbling up an opaque error from inside the iterative solver.

### Changed

- **BREAKING:** Renamed (Rust + Python): `SolverParams` → `LsmrOptions`, `Preconditioner` config enum → `PreconditionerConfig`, `FePreconditioner` → `Preconditioner`, `SchurComplement` → `LocalSolverConfig`.
- **BREAKING:** `Preconditioner` is an opaque struct (was an enum); `#[non_exhaustive]` removed; `#[serde(transparent)]` pins the wire format (future variants must be append-only).
- **BREAKING:** The internal `CrossTab` no longer stores or serializes the factor-pair diagonal blocks (`D_q`, `D_r`) — they are build-time-only inputs, folded into the local factor and dropped after build. This shrinks the serialized `Preconditioner` payload (wire-format fixture bumped v2 → v3).
- **BREAKING:** `within::{domain, operator, orchestrate, solver}` are `pub(crate)`; public items remain re-exported from the crate root.
- **BREAKING:** `LocalSolverConfig::default()` uses `split_merge: Some(2)` (was structural zero).
- **BREAKING:** `Solver::solve` / `solve_batch` reject `y.len() != n_obs` / `Y.shape[0] != n_obs` (was silent truncation in weighted mode).
- **BREAKING:** `PreconditionerConfig` and `schwarz_precond::SolveError` are `#[non_exhaustive]`; `SolveError` gains `InvalidInput { context, message }`.
- **BREAKING:** `LocalSolver::solve_local` takes `allow_inner_parallelism: bool`. `SchwarzPreconditioner` drops its `I: LocalSolveInvoker` type parameter.
- **BREAKING:** `Operator::apply` / `apply_adjoint` return `Result<(), SolveError>`; `ApplyError` removed (variants moved onto `SolveError`). Python `Preconditioner.apply` raises `RuntimeError` instead of returning NaNs (#29).
- **BREAKING:** Error vocabulary collapsed to per-crate `BuildError` / `SolveError`. `LocalSolveError::ApproxCholSolveFailed` → `BackendFailed`; `LocalSolveError` is `#[non_exhaustive]` (#30).
- **BREAKING:** `ObservationStore` → `Store`; `WeightedDesign` → `Design`; `WeightedDesignOperator` → `DesignOperator` (#28).
- **BREAKING:** Observation weights externalized from the store layer. `FactorMajorStore::new` / `ArrayStore::new` drop their weights argument; `Solver::new` and `build_preconditioner` gain weights parameters.
- **BREAKING:** `Solver::new` reshaped to take `impl IntoDesign` + `impl Into<PreconditionerInput>`, accepting raw categories (`ArrayView2<u32>`) or a pre-built `Design`, and any of `None` / `&PreconditionerConfig` / `Some(&PreconditionerConfig)` / owned `PreconditionerConfig` / owned-or-borrowed `Preconditioner`. `LsmrOptions` moved off the constructor onto `Solver::solve` / `solve_batch` (Rust) and `solver.solve(y, options=...)` / `solver.solve_batch(Y, options=...)` (Python); the persistent `Solver` now owns only problem state (design, weights, preconditioner). The legacy `Solver::from_design`, `Solver::from_design_with_preconditioner`, and `Solver::with_preconditioner` constructors are removed; the free `solve` / `solve_batch` Python kwarg was renamed `config=` → `options=`.
- **BREAKING:** `Design` is pure data + layout — `matvec_d`, `rmatvec_dt`, `rmatvec_wdt`, `gramian_diagonal`, `uid_weight` removed; use `DesignOperator::new(&design, weights)` instead.
- `DesignOperator::new` validates `weights.len() == design.n_rows`; weighted `apply` / `apply_adjoint` no longer allocate.
- `build_preconditioner` returns `BuildError::WeightCountMismatch` for wrong-length weights (was OOB panic in `CrossTab`).
- Python: `LocalSolverConfig(approx_schur=None)` requests exact Schur; omitting uses the library default approximate.
- Python: all PyO3 classes report `__module__ == "within._within"` (was `"builtins"`).
- LSMR vector kernels parallelized via Rayon.
- **BREAKING:** `BatchSolveResult` fields are now `pub` (was `pub(crate)` behind accessor methods); only `x(i)` and `demeaned(i)` slicing methods remain.
- **BREAKING:** `Design::n_rows` renamed to `n_obs`; new `Design::n_obs()` / `n_dofs()` accessors.
- **BREAKING:** `Design` fields are `pub(crate)`.
- **BREAKING:** `DesignOperator` is `pub(crate)`.
- **BREAKING:** `SolveResult.final_residual` / `BatchSolveResult.final_residual` renamed to `residual` (Rust + Python).
- **BREAKING:** `SchwarzPreconditioner::new(entries, strategy)` replaces `new(entries, n_dofs)` / `with_strategy(entries, n_dofs, strategy)`; `n_dofs` derived from entries. `resolved_reduction_strategy()` renamed to `reduction_strategy()`; dead `with_reduction_strategy` + configured getter removed. `BuildError::GlobalIndexOutOfBounds` removed.
- **BREAKING (Python):** `ApproxCholConfig.split: int (1=off)` → `split_merge: int | None (None=off)`, matching Rust. Pickle payload shape changed.
- **BREAKING:** weights types now mirror each API's relationship to the data: the persistent `Solver::new` takes owned `weights: Option<Vec<f64>>` (it holds them across solves), while the one-shot `solve` / `solve_batch` take borrowed `weights: Option<&[f64]>`. A bare `None` works for both (no turbofish). `WithinError` is `#[non_exhaustive]`.
- Free `solve()` / `solve_batch()` accept `impl Into<PreconditionerInput>` (same shapes as `Solver::new`).
- `Solver` and `Preconditioner` implement `Debug`.
- `approx-chol` bumped `0.1` → `0.2` (now published on crates.io); the new upstream sampler may produce slightly different fill edges in the Schur complement.

### Fixed

- `SchwarzPreconditioner::apply` rejects `r.len() != n_dofs` or `z.len() != n_dofs` with `SolveError::InvalidInput` (was an unchecked out-of-bounds path).
- `BufferPool` no longer recycles a partially-written atomic-scatter buffer when the preceding apply returned an error — the buffer is dropped so the next caller starts from a freshly-zeroed allocation rather than inheriting stale atomic state.
- Python `Solver.solve_batch` accepts `Y` as a keyword argument again — the Rust impl exposed it as `y_matrix=` while the stub advertised `Y=`, so `solver.solve_batch(Y=...)` failed at runtime.
- Python `Solver.solve_batch` now validates `Y.shape[0]` against the solver's `n_obs` up front (parity with the free `solve_batch`); previously an empty batch with the wrong row count silently returned a success.
- `ArrayStore::factor_column` falls back to safe per-element access for negative-column-stride numpy views (e.g. `cats[:, ::-1]`), closing an out-of-bounds read reachable from Python.
- CSR index construction (Schur + cross-tab) uses checked `usize`→`u32` conversions that panic above `u32::MAX` nonzeros instead of silently truncating.
- Negative or non-finite observation weights are rejected up front with `BuildError::InvalidWeight { index, value }` — the operator applies `W^{1/2}`, so a bad weight previously took `sqrt` of a NaN/negative and silently corrupted the solution.
- The Schur fill-edge reduction is order-independent: duplicate edge weights are summed in a total `(lo, hi, weight)` order, so the assembled Schur complement is bit-for-bit reproducible across runs and thread counts (parallel summation order no longer depends on thread scheduling).
- Modified LSMR returns `SolveError::InvalidInput` for a non-positive-definite preconditioner (`⟨v, Mv⟩ < 0`) instead of silently converging to a wrong solution.
- Additive-Schwarz `apply` preserves the original solve error (no longer masked by a buffer-pool error) and zeroes its output on the reduction error path.
- Python `solve_batch` raises `ValueError` instead of an opaque `PanicException` on an internal shape-invariant violation.

### Removed

- **BREAKING:** `schwarz_precond::SparseMatrix` removed from the public surface (it was renamed `CsrMatrix` earlier this cycle), along with its `From<faer::SparseRowMatRef>` conversion. The reduced Schur / Laplacian CSR representation is now internal to `within`'s `block_elim` module; `schwarz-precond`'s public API narrows to its `Operator` / `LocalSolver` traits and solvers (#52).
- **BREAKING:** Top-level Rust re-exports: `within::Operator` (use `schwarz_precond::Operator`), `within::DEFAULT_DENSE_SCHUR_THRESHOLD`, `within::Subdomain`, `within::domain::{PartitionWeights, SubdomainCore}`.
- **BREAKING:** `LocalSolverConfig::solver_default()` (the single `default()` now serves both paths).
- **BREAKING:** CG, GMRES, multiplicative Schwarz, iterative refinement, and support types: `KrylovMethod`, `OperatorRepr`, `Multiplicative` variants, `SolverParams.max_refinements`, Python `CG` / `GMRES` / `MultiplicativeSchwarz`, `ResidualUpdater`, `OperatorResidualUpdater`, `IdentityOperator`.
- **BREAKING:** `Gramian`, `GramianOperator`, the previous bare `DesignOperator`, `build_schwarz`, `FeSchwarz`, `WithinError::Overflow` from the `within` public surface.
- **BREAKING (Rust + Python):** `Preconditioner::n_subdomains` and `Preconditioner::subdomain_inner_parallel_work` (and their Python `@property` counterparts) — internal diagnostics, not part of the stable surface.
- **BREAKING:** `schwarz_precond::solve::{cg, gmres}` and the `solve` module; `schwarz_precond::schwarz::{additive, multiplicative}` flattened into `schwarz_precond::schwarz`.
- **BREAKING:** `AdditiveSchwarzDiagnostics` and related accessors (#34).
- **BREAKING:** `ObservationWeights` enum; `Store::weight` and `Store::is_unweighted` (#28).
- **BREAKING:** `WithinResult` type alias.

## [0.1.0] - 2026-03-12

Initial release of `within`, a high-performance fixed-effects solver for
econometric panel data.

### Added

- **Iterative solvers:** Left-preconditioned CG and right-preconditioned
  GMRES(m) with restarts, stagnation detection, and lucky breakdown handling.
- **Schwarz preconditioners:** Additive (CG-compatible, symmetric) and
  multiplicative (sequential sweep with sparse residual update). Additive
  variant auto-selects between atomic scatter and parallel reduction strategies.
- **Domain decomposition:** Bipartite factor-pair subdomains with connected
  component splitting and partition-of-unity weights.
- **Schur complement reduction:** Exact dense path for small subdomains,
  exact sparse path, and approximate path via GKS clique-tree spectral
  sparsification.
- **Approximate Cholesky local solver** via the `approx-chol` crate, with
  block elimination exploiting bipartite Gramian structure.
- **Dual operator representations:** Explicit CSR Gramian (fused sortless
  assembly from pair blocks) and implicit D^T W D (three-pass, no matrix
  stored).
- **Iterative refinement** with adaptive inner tolerance for observation-space
  accuracy.
- **Batch solve** with Rayon parallelism over RHS vectors, sharing the
  precomputed preconditioner.
- **Persistent `Solver` class** for amortizing preconditioner construction
  across multiple solves.
- **Weighted least squares** support via observation weights.
- **Preconditioner serialization** via `postcard` for Python pickle support.
- **Python API** via PyO3/maturin: `solve()`, `solve_batch()`, `Solver`,
  with full type stubs and GIL release during computation.
- **Zero-copy Python boundary** for F-contiguous category arrays and
  contiguous response vectors.
- **Three Rust crates:** `schwarz-precond` (generic, reusable),
  `within` (FE domain), `within-py` (thin PyO3 bridge).
- Benchmark infrastructure: Criterion micro-benchmarks (Rust) and 18-suite
  Python benchmark framework with setup/solve/accuracy measurement.
- CI/CD: Multi-platform testing (Linux, macOS, Windows), clippy with
  `-D warnings`, `#![deny(missing_docs)]` on library crates, and
  multi-architecture wheel builds with build attestation.

### Performance

- Adaptive additive Schwarz reduction scheduling with `Auto`, `AtomicScatter`,
  and `ParallelReduction` backends.
- Worker-local reusable reduction buffers for additive parallel reduction.
- Fused Schur right-hand-side assembly and related reduced-system kernel
  cleanup.

### Fixed

- Nested Rayon deadlocks in additive `ParallelReduction` when local solves
  spawn inner parallel work.
