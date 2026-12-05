## Local validation

Tested on macOS arm64, R 4.6.1, Rust/cargo 1.100.0, on a source package built
after `rextendr::vendor_crates()`:

`CARGO_NET_OFFLINE=true R CMD check --as-cran --no-manual withinr_0.2.0.tar.gz`

0 errors, 1 warning, 0 notes. The warning is environmental: `checkbashisms`
was not installed on the test machine. Installation, documentation, examples,
and all tests passed. The numerical tests compare weighted and varying-slope
residuals with base R least squares.

The repository CI runs the same check on Linux, macOS, and Windows, plus Rust
1.85 on Linux, and fails unless the install log shows the offline two-job
build (`cargo build -j 2 --offline`). Before submission, record those results
here and run the full manual check on a machine with LaTeX.

The check reports an installed size of 15.8 Mb, all of it the compiled Rust
library in `libs`. Compilation takes two to three minutes: the release profile
uses link-time optimization with one codegen unit, as the rextendr template
sets it.

## Bundled Rust sources

The source tarball is approximately 3.1 MB because it includes the locked Rust
dependencies in `src/rust/vendor.tar.xz`, written by `rextendr::vendor_crates()`.
Compilation is offline; no code is downloaded during installation. The within
core is a pinned git dependency and is vendored with the other crates.
Authorship and licenses are listed in `LICENSE.note`, written by
`rextendr::write_license_note()`, with the original notices preserved in the
vendored sources.

The build scaffold, routine registration, C entrypoint, and R wrappers are the
ones rextendr 0.5.0 and extendr 0.9 generate; `README.md` lists the few
departures. Compilation uses at most two jobs. Unless the caller passes
`threads`, the native worker pool has one thread; a deferred adaptive build may
create a second worker.
