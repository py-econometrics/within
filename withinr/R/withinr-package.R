#' withinr: high-performance fixed-effects solver
#'
#' R bindings to the `within` Rust crate, mirroring the Python package
#' `within`. Start with [within_solve()]; see [Effect()] for varying slopes,
#' [Solver()] for repeated solves, and [PreconditionerConfig] for tuning.
#'
#' @section Known limitations:
#' * Designs, solvers, built preconditioners and coefficient layouts are
#'   handles to native memory. They do not survive `saveRDS()` or a trip to
#'   another process; rebuild them there. [within_solve()] shows how to keep
#'   a layout as a table.
#' * If R runs out of memory while a result is copied into R vectors, the
#'   native copy of that result (8 bytes per observation and response) is
#'   not freed, and the call's arguments stay referenced, until the session
#'   ends. Restart a session in which a solve failed with R's
#'   "cannot allocate" error.
#'
#' @keywords internal
"_PACKAGE"
