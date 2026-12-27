# Errors are conditions of class `within_error`, refined as
# `within_input_error` (invalid input: Python's ValueError/TypeError) or
# `within_runtime_error` (a failure on valid input: Python's RuntimeError).

abort <- function(..., kind = "input") {
  stop(errorCondition(
    paste0(...),
    class = c(paste0("within_", kind, "_error"), "within_error"),
    call = NULL
  ))
}

# The value of a native call. Every `#[extendr]` function returns a Rust
# `Result`, which extendr's `result_list` feature delivers as
# `list(ok = value, err = NULL)` or, on failure, as
# `list(ok = NULL, err = list(kind, message))`; see `BridgeError` in
# src/rust/src/convert.rs. A Rust panic is not a `Result`: extendr raises it
# as a plain R error.
native <- function(result) {
  if (is.null(result$err)) {
    return(result$ok)
  }
  abort(result$err$message, kind = result$err$kind)
}
