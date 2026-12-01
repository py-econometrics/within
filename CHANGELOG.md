# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

- Schwarz forms its pair blocks one at a time, largest first, each factoring in the background while the next forms, so only one block's forming transients are held at once. Setup's peak on a 3-FE panel at 40M rows falls from 54.3 to 28.7 B/obs (approx; exact 52.7 → 28.2, 2-2 64.2 → 38.6). With approx-chol 0.9's parallel complement setup, setup at 160M rows takes 4.73 → 3.89 s (approx), 5.64 → 4.61 s (2-2) and 4.67 → 5.02 s (exact, which loses its overlap across pairs) on 4 threads, bit-identical at any thread count (#602).
- A design whose rows are not sorted by its dominant term reads that term's levels off where each of its levels starts instead of gathering them: design 1.19 → 0.93 s at 160M rows on a shuffled 3-FE panel (4 threads), bit-identical at any thread count.
- Such a design carries its other terms' levels through inflight's grouping instead of gathering them after, and a solve scatters its responses back in parallel: design 0.93 → 0.56 s and the solve's scatter 0.70 → 0.24 s at 160M rows on a shuffled 3-FE panel (4 threads), bit-identical at any thread count; the design's peak rises from 36.8 to 48.9 B/obs, below setup's 90.8. Requires inflight 0.5.0.
- A design whose rows are not sorted by its dominant term gathers every other term's levels in its new row order in parallel, and so does a solve its responses: design −38% and solve −17% at 160M rows on a shuffled 3-FE panel, bit-identical at any thread count.
- Grouping rows by a term's levels runs in parallel on inflight's `Places`. At 160M rows on a shuffled 3-FE panel, grouping takes 0.19 s against 2.2 s and design 0.97 s against 3.0 s (12 threads), bit-identical at any thread count. A design with a fine unsorted term, which groups its own rows, holds 7.2 B/obs more at its peak while it does (8 B/obs per such term grouped at once; 16 past `u32::MAX` rows).
- Long weighted Gram diagonals use compensated accumulation.
- Weights near either end of the float range are scaled by a power of four, so a level's weight sum and its reciprocal stay finite.

### Added

- `PreconditionerConfig::Coarse { local_solver }` (Python `PreconditionerConfig.Coarse(local_solver=...)`): additive Schwarz with the rigid coarse correction, built at construction. Where the design has no rigid coarse space it runs one-level Schwarz and reports `BuildWarning::CoarseDeclined` with a `CoarseDecline` reason. A built `Coarse` map does not serialize yet (#574). `Solver::rung()` reports the map a solve starts on as a `Rung` (#626).
- Python: `solve`, `solve_batch`, `Design`, `Solver`, `Solver.solve`, `Solver.solve_batch` and `Preconditioner.apply` take `threads=`: the call runs on a pool of that many threads, at most the available parallelism, built on first use and reused by later calls with the same count. Results are the same at any count (#511).

### Changed

- Slope designs get the partition-of-unity weights `1/√c` too, in place of uniform weights. On the reduced system, slopes only on the eliminated term give every kept channel the same overlap, so iterations are unchanged; slopes on a kept term converge in the same or fewer iterations: 0.75–0.88× with firm slopes on fixest-style panels, 0.80–1.01× on AKM panels with worker and firm slopes (seeds 1–5, up to 1M rows). The uniform weights were set for the full system (#94).
- **BREAKING:** approx-chol 0.8 → 0.9, whose persisted factors are a new format: a Schwarz preconditioner saved (pickled or serialized) by an earlier version no longer loads; rebuild it. The wire-format fixture moves v24 → v25 (#602).
- The default `Adaptive` ladder climbs one rung further: on Schwarz's own stall (the same `Staleness`) it builds Schwarz's rigid coarse correction, reusing the Schwarz map, where the design has an anchor term. On #607's four stalled low-mobility panels a solve takes 47–194 iterations in place of 582–19,063; a solve that never stalls on Schwarz is unchanged. The coarse rung is built at Schwarz's stall before LSMR stops, so where the coarse space declines LSMR goes on on Schwarz without a restart or a warning. A built coarse rung does not serialize yet (#574) (#627).
- **BREAKING:** `schwarz_precond::EscalationPolicy::handler` returns `Box<dyn EscalationHandler + '_>`, so a handler may borrow its policy; `mlsmr` no longer asks the handler on the last permitted iteration, where nothing is left to hand off (#627).
- **BREAKING:** Rust `ApproxSchurConfig::split` is now `NonZeroU32`, so a zero split factor cannot be constructed or deserialized. Python keeps its integer API and `ValueError` for zero; positive serialized values are unchanged (#426).
- **BREAKING:** Python 3.9 is no longer supported; wheels are `cp310-abi3`.
- **BREAKING:** schwarz-precond's `parallel` module is removed; its primitives come from inflight's `parallel` (its `rayon` feature) under new names: `fold(input, len, leaf, combine)` is `Threads::fold_tree(Blocks::new(input, len), leaf, combine)`, `for_each_piece` and `try_for_each_piece` are `Threads::for_each_item` and `try_for_each_item`, `Split` also needs `type Item` and `into_item`, and `Pieces`, generic over what it cuts, ends in `into_inner` in place of `into_items`. `schwarz_precond::Threads` is inflight's `Threads`. Its `testing` feature is gone: inflight's `testing` feature holds the pool helpers.
- **BREAKING:** a solve eliminates the term the rows are sorted by exactly, level by level, and LSMR iterates on the system of the remaining terms. `SolveResult::residual` is that system's normal-equation residual, and the diagonal and Schwarz preconditioners act on its coefficients only, so a map serialized before is refused with `PreconditionerDimensionMismatch`. The wire-format fixture moves v23 → v24 (#571).
- **BREAKING:** the hidden `Design::new_unsorted` is removed: every design sorts its rows by its dominant term. Designs above `u32::MAX` rows are sorted too, and their unsorted terms split their scatter by level like smaller ones; row indices are 4 bytes while every row fits `u32`.
- LSMR stops closer to the tolerance asked: 73,264 → 21,776 iterations on 19 benchmark panels under the default ladder and fixed Schwarz. `SolveResult::residual`, estimated in the preconditioner's metric, reads higher at these earlier stops (up to 2.4e-6 at tol 1e-8), while the audited backward error still meets `tol` (#621).
- A `Design` fixes each term's scatter split once: solvers built from one design under different weights (IRLS) no longer re-sort its unsorted terms.
- `CoefficientLayout` equality also compares which of a term's columns is the intercept.
- A solver releases a design's raw slopes once it has whitened them, unless the caller still shares the design: 77 MB less peak memory at 5M rows with two slopes.
- Slope whitening's row passes run in parallel within a term, bit-identical at any thread count: per-level sums, the design adjoint included, combine in one fixed tree set by the data, with row-split leaves of `4·L` rows whatever the state size (#515).
- LSMR reports convergence only when the measured `‖Aᵀr‖ / (L‖r‖)` or `‖r‖ / ‖b‖` meets `tol`, with `L ≤ ‖A‖₂` from the new `Operator::norm_floor` (#455, #572). Some near-aliased solves at `tol = 1e-12` now end in `FalseConvergence` (#544).
- **BREAKING:** `schwarz_precond::lsmr` is removed; `mlsmr` with `IdentityOp` runs unpreconditioned LSMR.
- **BREAKING:** `schwarz_precond::mlsmr` takes its start as a `start: Option<&[f64]>` argument after `maxiter`, in place of `MlsmrOptions::warm_start`; `maxiter` caps this run alone.
- **BREAKING:** `LsmrResult::converged` is a method derived from `stop_reason`, no longer a field.
- **BREAKING:** an escalation that fires on a run's last permitted iteration stops with `MaxIterations`, not `Escalated`: no budget is left to hand on.
- In `solve_batch` under `Adaptive`, each right-hand side moves to the rung above on its own stall instead of waiting for the others; the first to stall builds it. Results are bit-identical.
- **BREAKING:** `schwarz_precond::PartitionWeights::Uniform` is a unit variant; `PartitionWeights::len` and `is_empty` are removed. Uniform weights take their shape from `SubdomainCore::n_local`; only explicit weights carry a length. The serialized uniform variant no longer carries a count; the wire-format fixture moves v20 → v22; v21, v20 and v12 remain rejected-payload controls. The fixture number is not a runtime serialization envelope (#425).
- Schwarz subdomains are factored by approx-chol 0.8 from each channel pair's factor-width-2 Gram factor `V`, one column per observation: sign folding, dominance scaling, floating detection and the Schur complement move into approx-chol (#481). Each channel pair is one subdomain whose local solve is approx-chol's block-diagonal approximate inverse over the pair's components; a local solve uses nested threads whenever it reports work (#495).
- **BREAKING:** `BuildWarning::UnscalableComponent` no longer carries `iterations` (#495).
- **BREAKING:** `ApproxSchurConfig::seed` (Python `seed=`) is removed; the Schur sampler draws from `ApproxCholConfig::seed`.
- **BREAKING:** `ScalingConfig::tolerance` must lie in `[0, 1)`, else `BuildError::InvalidScalingTolerance`.
- **BREAKING:** `ReductionStrategy` is removed: the `reduction` field of `PreconditionerConfig::Additive` and `::Adaptive`, Python's `reduction=` argument and `within.config.ReductionStrategy`, and the strategy argument of `SchwarzPreconditioner::new`/`with_n_dofs` with its `reduction_strategy()` getter. Overlapping subdomain outputs always sum in subdomain order (#472).
- **BREAKING:** `schwarz_precond::LocalSolver::solve_local(x, threads, stack)` solves in place under a thread budget `Threads` (replacing `allow_inner_parallelism: bool`) with scratch from a caller-owned `MemStack`, and the required `scratch(threads) -> StackReq` replaces `scratch_size()`; `schwarz_precond` re-exports dyn-stack's `MemBuffer`, `MemStack` and `StackReq` (#509). `SubdomainEntry::{core, is_empty, scratch_size, apply_weighted_into_with_scratch, apply_weighted_into_atomic}`, `SubdomainCore::{restrict_weighted, prolongate_weighted_add, prolongate_weighted_add_atomic}`, `BuildError::ScratchSizeTooSmall` and `SolveError::Synchronization` are removed.
- **BREAKING:** The serialized `Preconditioner` wire format moved v19 → v20; 0.4.0 bytes no longer decode.
- **BREAKING:** A `Preconditioner` is a built map plus the configuration whose ladder it belongs to: `variant_name()` names the map, so an unescalated `Adaptive` handle reports `"Diagonal"`, and `config()` of an escalated one returns its `Adaptive` configuration. Reusing either resumes its ladder as before. The wire-format fixture moves v22 → v23 (#427).
- **BREAKING:** The Schwarz settings are one public type, `Schwarz { local_solver }`: `PreconditionerConfig::Additive { local_solver }` is now `PreconditionerConfig::Schwarz(Schwarz { local_solver })`, and `Adaptive { local_solver, stall }` is `Adaptive { stall, schwarz }`. Python's `PreconditionerConfig.Additive` and `.Adaptive` are unchanged (#427).
- Slope whitening folds a term's slope columns together, four means and six Gram entries per row pass instead of one accumulator each: `Solver::new` is 10–19% faster with two or more slopes, bit-identical.
- **BREAKING:** an invalid response is `WithinError::ResponseLengthMismatch { expected, got }` or `WithinError::InvalidResponse { index, value }`, like the weight errors, instead of `SolveError::InvalidInput` with a message naming `Solver::solve`. Python still raises `ValueError`.

### Fixed

- A Schwarz apply on a stack sized in a smaller Rayon pool runs fewer tasks at once instead of panicking.
- A solve returns bitwise-identical coefficients, demeaned response, residual and iteration count at any thread count, run after run: LSMR inner products, the Schwarz prolongation and the design adjoint sum in an order fixed by the data, never by Rayon's split. Repeated `Adaptive` solves on one `Solver` may still differ (#370) (#472).
- Whitened slopes are orthonormal within each level to rounding: slopes are centred on a double-word level mean and whitened twice (CholeskyQR2), removing errors of order eps·|mean|/sd and eps·κ(G). A slope whose within-level spread sits at its mean's rounding is now reported unidentified (#514).
- LSMR now audits normal-equation tolerance exits in the plain metric. Stops hidden by singular or deflating preconditioners restart and may end in `FalseConvergence` (#389; addresses part of #455).
- A term without slopes reports the intercept of a level whose rows all weigh zero in `unidentified`, as slope terms already did.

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
