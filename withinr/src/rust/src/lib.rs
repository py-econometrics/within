// Extendr bridge exposing the `within` Rust crate to R as the `withinr` package.
//
// The bridge mirrors the Python binding (`crates/within-py`) in both shape and
// module layout, so core API changes port mechanically between the two:
//
// - `budget`  — a call's thread budget: the rayon pool it runs on
// - `config`  — R config objects → native `within` config conversions, plus
//               the built-preconditioner handle
// - `convert` — shared R ↔ Rust coercion helpers, error plumbing, and `Effect` validation

use extendr_api::prelude::*;

mod budget;
mod config;
mod convert;

extendr_module! {
    mod withinr;
    use config;
    use convert;
}
