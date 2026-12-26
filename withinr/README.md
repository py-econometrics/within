# withinr

R bindings for the [within](https://github.com/py-econometrics/within) Rust
fixed-effects solver, built with [extendr](https://extendr.rs/). The API
mirrors the Python package `within` — same objects, same arguments, same
defaults — with R conventions where they differ (1-based indices, `$` access,
data frames, factors, warnings).

## Build

The package follows the standard [rextendr](https://extendr.github.io/rextendr/)
layout and everything needed to build it is committed: the scaffold written by
`rextendr::use_extendr()` (`configure`, `tools/`, `src/Makevars*.in`,
`src/entrypoint.c`, `src/rust/document.rs`), the `.Call` wrappers extendr
generates in `R/extendr-wrappers.R`, and roxygen2's `NAMESPACE` and `man/`. A
plain checkout installs with `R CMD INSTALL`, `devtools::install()`, or from
r-universe; no preparation step is needed.

Prerequisites: R >= 4.2 with build tools (Rtools on Windows) and Rust/cargo >=
1.88 on `PATH` (in this repo `pixi` provides one: `export
PATH="$PWD/.pixi/envs/default/bin:$PATH"`). Run the commands below from the
repository root.

On Windows, build with Rust 1.100 for now. Rust 1.101 turned on native
thread-local storage for the `windows-gnu` target
([rust#159021](https://github.com/rust-lang/rust/pull/159021)), which needs
Binutils 2.44 or newer. Linked by Rtools 45, the package builds, and R exits at
the first call into it.

```sh
R CMD INSTALL withinr        # release build; cargo downloads the dependencies
```

Development loop:

```sh
Rscript -e 'pkgload::load_all("withinr"); source("withinr/tests/run_tests.R")'
cargo fmt --manifest-path withinr/src/rust/Cargo.toml -- --check
cargo clippy --locked --manifest-path withinr/src/rust/Cargo.toml -- -D warnings
```

After changing an `#[extendr]` signature or roxygen comments, regenerate and
commit the wrappers and docs. Compiling the crate runs the `document` binary,
which rewrites `R/extendr-wrappers.R`; roxygen2 then writes `NAMESPACE` and
`man/`:

```sh
Rscript -e 'roxygen2::roxygenise("withinr")'   # or devtools::document("withinr")
```

`load_all()` builds in debug mode and reuses `src/rust/target/debug`;
`R CMD INSTALL` builds in release mode and removes the target directory
afterwards unless `DEBUG` is set.

### The Rust core

`src/rust/Cargo.toml` depends on the `within` crate as released on crates.io
(`within = "0.5"`), so the package builds from its own directory; `Cargo.lock`
holds the exact version. To move to a newer release, refresh the lockfile and
the license note. Run the second command in a UTF-8 locale, or author names
lose their non-ASCII characters:

```sh
cargo update --manifest-path withinr/src/rust/Cargo.toml -p within
Rscript -e 'rextendr::write_license_note("withinr")'
```

To build the adapter against the checkout's `crates/within` instead (for core
changes that are not released yet), make the dependency in
`withinr/src/rust/Cargo.toml` a path:

```toml
within = { path = "../../../crates/within" }
```

Cargo then rewrites `Cargo.lock`; commit neither change. A `[patch.crates-io]`
entry does not do it: Cargo ignores a patch whose version differs from the
dependency's, as the checkout's does once main is ahead of the last release. CI
builds this way for the R-against-Python parity test (`pixi run -e r test-r`),
which needs both bindings on one core. The `r` pixi environment brings its own R, rpy2 and C
compiler, and the task installs withinr into that R first, so the test needs
nothing installed outside pixi.

### Releasing to CRAN

CRAN builds offline, so the dependencies are vendored first. Neither output is
committed.

```sh
Rscript -e 'rextendr::vendor_crates("withinr")'   # src/rust/vendor.tar.xz
R CMD build --no-build-vignettes withinr
CARGO_NET_OFFLINE=true R CMD check --as-cran --no-manual withinr_0.4.0.tar.gz
```

Leave `NOT_CRAN` unset for the check: `tools/config.R` then builds as CRAN does,
offline with two cargo jobs.

### Where the package departs from plain extendr

Everything else is what rextendr 0.5.0 and extendr 0.9 generate. Each departure
is documented where it lives.

| Departure | Where | Why extendr does not cover it |
|---|---|---|
| `-lsynchronization` in `PKG_LIBS` | `src/Makevars.win.in` | Needed on Windows with Rust >= 1.100. rextendr added it after 0.5.0 ([rextendr#579](https://github.com/extendr/rextendr/pull/579)); drop it when the scaffold is regenerated. |
| `result_list` feature for errors | `src/rust/src/convert.rs`, `R/errors.R` | extendr's default turns an `Err` into a plain R error with a message only. The feature is extendr's own way to return structured errors, used here for the `within_input_error` / `within_runtime_error` classes. |
| `Robj` arguments, converted by hand | `src/rust/src/convert.rs` | extendr's typed arguments report "Expected Doubles got Integers" without the argument name, reject integer vectors for doubles, and cannot express "matrix, list of `Effect`, or `Design`". |
| Classes assembled in R | `R/solver.R`, `R/design.R`, `R/solve.R` | `#[extendr] impl` methods are bare `.Call`s without defaults, coercion, active bindings or S3 methods. |
| Thread pools | `src/rust/src/budget.rs` | extendr has no threading model. |

## API

| Python (`within`)                                   | R (`withinr`)                                        |
|-----------------------------------------------------|------------------------------------------------------|
| `solve(design, y, weights, options, preconditioner, threads)` | `within_solve(design, y, weights, options, preconditioner, threads)` |
| `solve_batch(design, Y, ...)`                       | `within_solve_batch(design, Y, ...)`                 |
| `Effect(levels, intercept, slopes)`                 | `Effect(levels, intercept = TRUE, slopes = NULL)`    |
| `Design(design, threads)`, `.n_obs`, `.n_dofs`      | `Design(design, threads)`, `$n_obs`, `$n_dofs`       |
| `Solver(design, weights, preconditioner, threads)`  | `Solver(design, weights, preconditioner, threads)`   |
| `solver.solve(y, options, threads)`, `.solve_batch(Y, options, threads)` | `solver$solve(y, options, threads)`, `$solve_batch(Y, options, threads)` |
| `solver.preconditioner`, `.has_escalated`           | `solver$preconditioner`, `$has_escalated`            |
| `LsmrOptions(tol, maxiter, local_size)`             | `LsmrOptions(tol, maxiter, local_size)`              |
| `PreconditionerConfig.Off()` / `.Diagonal()`        | `PreconditionerConfig$Off()` / `$Diagonal()`, or `"off"` / `"diagonal"` |
| `PreconditionerConfig.Additive(local_solver)`       | `PreconditionerConfig$Additive(local_solver)`, or `"additive"` |
| `PreconditionerConfig.Adaptive(local_solver, stall)` | `PreconditionerConfig$Adaptive(local_solver, stall)`, or `"adaptive"` |
| `config.Staleness(window, threshold)`               | `Staleness(window, threshold)`                       |
| `config.LocalSolverConfig(approx_chol, schur, dense_threshold, scaling)` | `LocalSolverConfig(...)`, same arguments |
| `config.ApproxCholConfig(seed, split_merge)`        | `ApproxCholConfig(seed, split_merge)`                |
| `config.ApproxSchurConfig(split)`                   | `ApproxSchurConfig(split)`                           |
| `config.Schur.approximate(cfg)` / `.exact()`        | `Schur$approximate(cfg)` / `Schur$exact()`           |
| `config.ScalingConfig(tolerance, max_iterations, on_failure)` | `ScalingConfig(...)`, `on_failure = "warn"` or `"error"` |
| `Preconditioner(bytes)`, pickling                   | not available: a built preconditioner lives in its R session |
| `p.apply(x, threads)`, `.nrows`, `.ncols`, `.config`, `.build_duration_seconds` | `p$apply(x, threads)`, `$nrows`, `$ncols`, `$config`, `$build_duration_seconds` |
| `result.layout.index(term, level, column)`, `.address(i)` | `result$layout$index(term, level, column)` (vectorized), `$address(i)` (data frame) |
| `result.unidentified` (list of records)             | `result$unidentified` (data frame `term`, `level`, `column`) |
| build warnings as `UserWarning`                     | warnings of class `within_build_warning`             |
| `ValueError` / `TypeError`                          | errors of class `within_input_error`                 |
| `RuntimeError`                                      | errors of class `within_runtime_error`               |

Like Python, every config is checked when constructed and holds its effective
values (`LocalSolverConfig()$approx_chol$split_merge` is `2`); equal configs are
`identical()`, and `Preconditioner$config` round-trips
(`identical(p$config, PreconditionerConfig$Additive())`). Constructors accept
what Python's accept (`LsmrOptions(maxiter = 0)` is fine; a negative `tol` fails
when used), except that counts must fit R integers (`.Machine$integer.max`),
seeds must be whole numbers up to 2^53, and labels at most
`.Machine$integer.max`. Both error classes inherit from `within_error`.

R conventions:

* **Designs** may be a matrix or data frame of factor labels (one column per
  factor), a single vector for a one-way design, a list of `Effect()` terms,
  or a `Design()`. Labels are non-negative whole numbers, used as given (gaps
  are fine), or a factor, whose level codes are used. Text is an error: its
  codes would follow the session's collation order, so pass `factor(x)` and
  read the codes off `levels()`.
* **Numbers** (responses, weights, slopes, labels) are integer or double
  vectors without a class; `I(x)` is read as `x`. Other classed input is an
  error instead of a guess:
  `bit64::integer64`, which `data.table::fread()` returns for large whole
  numbers, stores integers in the memory of doubles. Convert with
  `as.double()` or `factor()`.
* **Indices** — term, column, and positions in `x` — are 1-based, in results
  and in error and warning messages. Levels are your labels. Columns of a term
  are the intercept (if any), then its slopes.
* **Results** are classed lists with `print`, `coef()` (= `x`), and
  `residuals()` (= `demeaned`) methods. Batch results keep `colnames(Y)`.
* **Handles** (`Design`, `Solver`, `Preconditioner`, layouts) are external
  pointers: they do not survive `saveRDS()` or a trip to another process
  (`parallel::mclapply()`, a `future`). Rebuild them there. To keep a
  result's layout, store it as a table first:
  `fit$layout$address(seq_len(fit$layout$n_dofs()))` has one row per
  coefficient (`term`, `level`, `column`), in the order of `x`.

```r
library(withinr)

set.seed(1)
n <- 1000
firm <- sample(50, n, TRUE); year <- sample(10, n, TRUE)
tenure <- rnorm(n); y <- 2 * tenure + rnorm(n)

# Two-way fixed effects
fit <- within_solve(cbind(firm, year), y)
fit$demeaned

# Absorb fixed effects from y and regressors at once
batch <- within_solve_batch(data.frame(firm, year), cbind(y = y, tenure = tenure))

# Varying slopes: firm intercepts plus firm-specific tenure slopes, and year FE
slopes <- list(Effect(firm, slopes = tenure), Effect(year))
fit <- within_solve(slopes, y)
fit$x[fit$layout$index(term = 1, level = 7, column = 2)]  # firm 7's slope

# Reuse: one design, one solver, its built preconditioner
solver <- Solver(Design(slopes), preconditioner = PreconditionerConfig$Additive(
  LocalSolverConfig(schur = Schur$exact())
))
solver$solve(y, LsmrOptions(tol = 1e-10))
within_solve(slopes, y, preconditioner = solver$preconditioner)$converged
```

The default `PreconditionerConfig$Adaptive()` starts on the diagonal and builds
additive Schwarz only when the contraction stalls; a solver's `$preconditioner`
is the diagonal until then, which escalates when reused, and the Schwarz map after.
Reuse a built preconditioner only with the same design and weights.

Every heavy call takes `threads`, the size of the pool it runs on; results are
the same at any count. Unlike Python, whose default is all cores, the default
is one thread (an adaptive build may add a second), keeping default use within
CRAN's two-core limit; `Sys.setenv(WITHINR_NUM_THREADS = "8")` changes that
default. Only Rust computation runs on the workers; R allocations stay on the R
thread, and a forked child (`parallel::mclapply()`) builds pools of its own.

Known limitations:

* A built preconditioner cannot be saved or restored from bytes; Python's
  pickling has no counterpart yet.
* If R runs out of memory while a result is copied into R vectors, R's error
  skips the native cleanup: the native copy of that result (8 bytes per
  observation and response) is not freed, and the call's arguments stay
  referenced, until the session ends. Restart a session in which a solve
  failed with "cannot allocate".
* A handle is trusted to be the package's own. extendr 0.9 does not verify
  that an external pointer is one of its own, so a pointer from another
  package placed in a forged handle (`structure(list(ptr = other), class =
  "within_design")`) is read as native memory.

The tests compare weighted and varying-slope residuals with base R least
squares, and cover every config object, batches, persistent handles,
gappy labels, unidentified directions, adaptive escalation, and
invalid inputs. `benchmarks/benchmark_fixest_demean.R` compares against
`fixest::demean()`.
