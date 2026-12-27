# Persistent solvers and built preconditioners. Both are locked environments
# holding a native handle, mirroring the Python classes' methods and
# read-only properties.
#
# Deviation from extendr's `#[extendr] impl` classes
# (https://docs.rs/extendr-api/0.9.0/extendr_api/attr.extendr.html): an `impl`
# block would generate these classes, but its methods are bare `.Call`s. They
# carry no default arguments, no coercion of factors, data frames or string
# shorthands, no active bindings and no S3 methods, which is what this layer
# adds over within-py. The wrappers below would be needed either way, so the
# Rust side exposes plain functions and the classes are assembled here. The
# same holds for `Design()` (R/design.R) and the coefficient layout (R/solve.R).

#' Persistent solver with a cached preconditioner
#'
#' Build once for a design and weights, then call `$solve()` or
#' `$solve_batch()` repeatedly with different responses. The preconditioner is
#' built once: at construction or, under `PreconditionerConfig$Adaptive()`, at
#' the first escalation.
#'
#' @inheritParams within_solve
#' @return A `within_solver` object with
#'   * `$solve(y, options = NULL, threads = NULL)` and
#'     `$solve_batch(Y, options = NULL, threads = NULL)`, which return the same
#'     results as [within_solve()] and [within_solve_batch()];
#'   * `$preconditioner`: the [built preconditioner][within_preconditioner]
#'     in use (`NULL` when unpreconditioned), for reuse. Under `Adaptive` it is
#'     the Schwarz map once built and, before that, the diagonal, which
#'     escalates when reused;
#'   * `$has_escalated`: whether an `Adaptive` solve has handed off to Schwarz;
#'   * `$n_dofs` and `$n_obs`.
#'
#'   A reused preconditioner must come from the same design and weights.
#'   Native handles do not survive `saveRDS()`; rebuild them in a new session.
#' @examples
#' groups <- cbind(c(1, 1, 2, 2, 3, 3), c(1, 2, 1, 2, 1, 2))
#' solver <- Solver(groups, weights = c(1, 2, 1, 2, 1, 2))
#' solver$solve(c(1, 3, 4, 8, 2, 5))$converged
#' solver$solve_batch(cbind(c(1, 3, 4, 8, 2, 5), c(2, 5, 1, 7, 3, 3)))$iterations
#' solver$has_escalated
#' @export
Solver <- function(design, weights = NULL, preconditioner = NULL, threads = NULL) {
  built <- native(solver_new_impl(
    as_design(design), as_weights(weights), as_preconditioner(preconditioner), threads
  ))
  emit_build_warnings(built$warnings)
  new_solver(built$ptr, built$n_obs, built$n_dofs)
}

# Assembled in a frame of its own. The methods are closures: defined inside
# `Solver()` they would keep its `design` and `weights` alive as long as the
# solver, next to the native copies.
new_solver <- function(ptr, n_obs, n_dofs) {
  solver <- new.env(parent = emptyenv())
  solver$ptr <- ptr
  solver$n_dofs <- n_dofs
  solver$n_obs <- n_obs
  solver$solve <- function(y, options = NULL, threads = NULL) {
    solve_result(native(solver_solve_impl(ptr, as_response(y), options, threads)))
  }
  solver$solve_batch <- function(Y, options = NULL, threads = NULL) {
    Y <- as_response_matrix(Y)
    batch_result(native(solver_solve_batch_impl(ptr, Y, options, threads)), Y)
  }
  makeActiveBinding("preconditioner", function() {
    handle <- native(solver_preconditioner_impl(ptr))
    if (is.null(handle)) NULL else new_preconditioner(handle)
  }, solver)
  makeActiveBinding("has_escalated", function() native(solver_has_escalated_impl(ptr)), solver)
  lockEnvironment(solver, bindings = TRUE)
  structure(solver, class = "within_solver")
}

#' @export
print.within_solver <- function(x, ...) {
  cat(sprintf("<within_solver: n_obs=%d, n_dofs=%d>\n", x$n_obs, x$n_dofs))
  invisible(x)
}

new_preconditioner <- function(ptr) {
  info <- native(preconditioner_info_impl(ptr))
  preconditioner <- new.env(parent = emptyenv())
  preconditioner$ptr <- ptr
  preconditioner$nrows <- info$nrows
  preconditioner$ncols <- info$ncols
  preconditioner$variant <- info$variant
  preconditioner$config <- info$config
  preconditioner$build_duration_seconds <- info$build_duration_seconds
  preconditioner$apply <- function(x, threads = NULL) {
    native(preconditioner_apply_impl(ptr, as_response(x, "x"), threads))
  }
  lockEnvironment(preconditioner, bindings = TRUE)
  structure(preconditioner, class = "within_preconditioner")
}

#' Built fixed-effects preconditioner
#'
#' A preconditioner is built once per design and weights. Take it from
#' `Solver()$preconditioner` and pass it as the `preconditioner` argument of
#' [within_solve()], [within_solve_batch()] or [Solver()] to skip the
#' factorization.
#'
#' It lives in the R session that built it: it cannot be saved with
#' `saveRDS()` or sent to another process. Rebuild it there.
#'
#' @return A `within_preconditioner` object has
#'   * `$apply(x, threads = NULL)`: \eqn{y = M^{-1} x};
#'   * `$nrows`, `$ncols` (the coefficients it acts on: those of the system
#'     LSMR iterates on, the largest term partialled out), `$variant` (the
#'     built map, `"Diagonal"` or `"Additive"`), `$config` (the
#'     [PreconditionerConfig] whose ladder the map belongs to), and
#'     `$build_duration_seconds`.
#' @examples
#' groups <- cbind(c(1, 1, 2, 2, 3, 3), c(1, 2, 1, 2, 1, 2))
#' p <- Solver(groups, preconditioner = "additive")$preconditioner
#' p$variant
#' within_solve(groups, c(1, 3, 4, 8, 2, 5), preconditioner = p)$converged
#' @name within_preconditioner
NULL

#' @export
print.within_preconditioner <- function(x, ...) {
  cat(sprintf("Preconditioner(%s, n=%d)\n", x$variant, x$nrows))
  invisible(x)
}
