# Designs: `Effect()` terms, persistent `Design()` handles, and the coercion
# of R-native inputs (factors, data frames, numeric matrices) to the integer
# labels the native library reads.

# The only data the package reads: integer or double storage without a class
# attribute. A class can mean the stored numbers are not the values (bit64's
# integer64 keeps 64-bit integers in doubles), so classed input is refused
# instead of read; a factor is the one class understood, as labels. `I()`
# only marks a value "as is" and is read like the value under it: model
# frames carry it (fixest passes `I(x^2)` slopes that way).
is_plain_number <- function(x) {
  (is.integer(x) || is.double(x)) && (!is.object(x) || identical(oldClass(x), "AsIs"))
}

# What an error message calls a refused value.
describe <- function(x) {
  if (is.object(x)) {
    return(sprintf("<%s>", paste(class(x), collapse = "/")))
  }
  if (!is.null(dim(x))) "a matrix or array" else typeof(x)
}

# Factor labels: a factor gives its level codes (1..K); plain numbers are
# non-negative whole numbers, passed through unchanged. Text is refused: its
# codes would follow the session's collation order.
as_labels <- function(x, name, nrow = NULL) {
  if (is.factor(x)) {
    return(as.integer(x))
  }
  if (!is_plain_number(x)) {
    abort(sprintf(
      "`%s` must hold whole numbers or be a factor; got %s. Convert it with factor()",
      name, describe(x)
    ))
  }
  if (is.integer(x)) {
    return(x) # NA and negative labels are rejected natively.
  }
  # NA passes through as NA_integer_, which the native side reports by
  # position; every other bad value is reported here.
  bad <- which(!is.na(x) & (!is.finite(x) | x != trunc(x) | x < 0 |
                              x > .Machine$integer.max))
  if (length(bad)) {
    at <- bad[[1L]]
    where <- if (is.null(nrow)) {
      sprintf("position %d", at)
    } else {
      sprintf("row %d, column %d", (at - 1L) %% nrow + 1L, (at - 1L) %/% nrow + 1L)
    }
    abort(sprintf(
      "`%s` labels must be non-negative whole numbers; found %s at %s",
      name, format(x[[at]]), where
    ))
  }
  as.integer(x)
}

as_slopes <- function(slopes) {
  if (is.null(slopes)) {
    return(list())
  }
  if (is.data.frame(slopes)) {
    slopes <- as.list(slopes)
  } else if (is.matrix(slopes) && is_plain_number(slopes)) {
    slopes <- stats::setNames(
      lapply(seq_len(ncol(slopes)), function(j) slopes[, j]),
      colnames(slopes)
    )
  } else if (is.atomic(slopes)) {
    slopes <- list(slopes)
  } else if (!is.list(slopes)) {
    abort("`slopes` must be NULL, a numeric vector, a matrix, a data frame, or a list")
  }
  lapply(seq_along(slopes), function(j) {
    as_response(slopes[[j]], sprintf("slope %d", j))
  }) |> stats::setNames(names(slopes))
}

#' One fixed-effect term, with optional varying slopes
#'
#' A term pairs a factor with the columns its levels carry: an optional
#' per-level intercept and zero or more per-level slopes on covariates. For
#' example, `Effect(firm, intercept = TRUE, slopes = tenure)` absorbs a firm
#' fixed effect and a firm-specific slope on `tenure`.
#'
#' @param levels Factor labels, one per observation: a factor (its level
#'   codes are used) or non-negative whole numbers (used as the labels, which
#'   need not be contiguous). Text is not accepted; pass `factor(x)`.
#' @param intercept Whether to include the per-level intercept.
#' @param slopes Slope covariates: `NULL`, a numeric vector, a numeric matrix
#'   or data frame (one slope per column), or a list of numeric vectors. Each
#'   slope has one finite value per observation.
#' @return A `within_effect` object. A list of these is a design, accepted by
#'   [within_solve()], [within_solve_batch()], [Design()], and [Solver()].
#' @examples
#' firm <- c(1, 1, 2, 2, 3, 3)
#' year <- c(1, 2, 1, 2, 1, 2)
#' tenure <- c(1, 2, 1, 3, 2, 5)
#' design <- list(Effect(firm, slopes = tenure), Effect(year))
#' within_solve(design, c(1, 2, 3, 5, 4, 8))$demeaned
#' @export
Effect <- function(levels, intercept = TRUE, slopes = NULL) {
  effect <- structure(
    list(levels = as_labels(levels, "levels"), intercept = intercept,
         slopes = as_slopes(slopes)),
    class = "within_effect"
  )
  # The native `Effect` constructor checks slope lengths and finiteness, and
  # that the term has an intercept or a slope, as Python's `Effect` does.
  native(effect_validate_impl(effect))
  effect
}

#' @export
print.within_effect <- function(x, ...) {
  cat(sprintf(
    "<within_effect: %d obs, %d levels, intercept=%s, %d slope(s)>\n",
    length(x$levels), length(unique(x$levels)), x$intercept, length(x$slopes)
  ))
  invisible(x)
}

# Coerce any accepted design form to what the native library reads: a
# `Design()` handle, an integer matrix, or a list of `Effect()`s.
as_design <- function(design) {
  if (inherits(design, "within_design")) {
    return(design)
  }
  if (inherits(design, "within_effect")) {
    return(list(design))
  }
  if (is.data.frame(design)) {
    # Each column gets its own level codes, as each column is its own factor.
    n_columns <- length(design)
    if (n_columns == 0L) abort("`design` has no factor columns")
    columns <- lapply(seq_len(n_columns), function(j) {
      as_labels(design[[j]], sprintf("design column %d", j))
    })
    return(matrix(unlist(columns, use.names = FALSE), ncol = n_columns))
  }
  if (is.matrix(design)) {
    if (ncol(design) == 0L) abort("`design` has no factor columns")
    if (is.integer(design) && !is.object(design)) return(design)
    labels <- as_labels(design, "design", nrow = nrow(design))
    return(matrix(labels, nrow = nrow(design), ncol = ncol(design)))
  }
  if (is.list(design)) {
    if (!length(design) || !all(vapply(design, inherits, logical(1), "within_effect"))) {
      abort("a list `design` must contain only Effect() terms")
    }
    return(design)
  }
  if (is.atomic(design) && is.null(dim(design))) {
    return(matrix(as_labels(design, "design"), ncol = 1L))
  }
  abort(
    "`design` must be a Design(), a matrix or data frame of factor labels, ",
    "or a list of Effect() terms"
  )
}

#' Persistent fixed-effects design
#'
#' Builds and owns the native observation storage once, so several solvers
#' (for example with different weights) share the preprocessing. The handle
#' is independent of later changes to the R inputs.
#'
#' @param design A matrix or data frame of factor labels with one column per
#'   factor (see [within_solve()] for the accepted labels), a list of
#'   [Effect()] terms, or an existing `Design()`.
#' @param threads Thread count; see [within_solve()].
#' @return A `within_design` object with fields `n_obs` and `n_dofs`, accepted
#'   wherever a design is. Native handles do not survive `saveRDS()`; rebuild
#'   them in a new session.
#' @examples
#' design <- Design(data.frame(firm = factor(c("a", "a", "b", "b")), year = c(1, 2, 1, 2)))
#' design$n_dofs
#' @export
Design <- function(design, threads = NULL) {
  design <- as_design(design)
  if (inherits(design, "within_design")) {
    return(design)
  }
  structure(native(design_new_impl(design, threads)), class = "within_design")
}

#' @export
print.within_design <- function(x, ...) {
  cat(sprintf("<within_design: n_obs=%d, n_dofs=%d>\n", x$n_obs, x$n_dofs))
  invisible(x)
}
