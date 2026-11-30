#![deny(missing_docs)]
//! Fixed-effects normal-equation solver. Solves `G x = D^T W y` (with
//! `G = D^T W D`) for a sparse categorical design `D` via modified LSMR,
//! preconditioned by default with a diagonal that escalates to additive
//! Schwarz over factor-pair subdomains on a stalled contraction.
//!
//! ```
//! use ndarray::Array2;
//! use within::{solve, LsmrOptions};
//!
//! let categories = Array2::<u32>::zeros((10_000, 2));
//! let y = vec![0.0; 10_000];
//! let r = solve(categories.view(), &y, None, &LsmrOptions::default(), None).unwrap();
//! assert!(r.converged);
//! ```
//!
//! # Reproducibility
//!
//! A solve returns the same bits at any Rayon width, run after run: every parallel
//! sum is split where the data says, every parallel build is put back in a fixed order,
//! and the width only decides how many pieces run at once.
//!
//! [`PreconditionerConfig::Adaptive`] reproduces raw coefficients per solve, not
//! across solves; fitted values agree.

/// Screening hooks for the factory prototype (aai-institute/inflight#54), behind the `probe`
/// feature: a probe binary registers them to read phase times. Never in a default build.
#[cfg(feature = "probe")]
#[doc(hidden)]
pub mod probe {
    use std::sync::OnceLock;
    use std::time::Instant;

    /// What a probe binary does at each mark and with each timed step.
    pub struct Hooks {
        /// A phase boundary.
        pub mark: fn(&'static str),
        /// A step's name, a size or index tag, and its seconds.
        pub note: fn(&'static str, usize, f64),
    }

    /// Set once by the probe binary.
    pub static HOOKS: OnceLock<Hooks> = OnceLock::new();

    /// A phase boundary.
    pub fn mark(name: &'static str) {
        if let Some(h) = HOOKS.get() {
            (h.mark)(name);
        }
    }

    /// `f`, timed under `name` and `tag`.
    pub fn timed<R>(name: &'static str, tag: usize, f: impl FnOnce() -> R) -> R {
        let t0 = Instant::now();
        let r = f();
        if let Some(h) = HOOKS.get() {
            (h.note)(name, tag, t0.elapsed().as_secs_f64());
        }
        r
    }
}

/// A phase boundary for the `probe` feature; nothing without it.
macro_rules! probe_mark {
    ($name:literal) => {
        #[cfg(feature = "probe")]
        crate::probe::mark($name);
    };
}

/// `$e`, timed for the `probe` feature; `$e` alone without it.
macro_rules! probe_timed {
    ($name:literal, $tag:expr, $e:expr) => {{
        #[cfg(feature = "probe")]
        let r = crate::probe::timed($name, $tag, || $e);
        #[cfg(not(feature = "probe"))]
        let r = $e;
        r
    }};
}

pub mod config;
pub mod error;

pub(crate) mod design;
pub(crate) mod linalg;
pub(crate) mod precond;
pub(crate) mod solver;
pub(crate) mod system;

pub use config::{
    ApproxCholConfig, ApproxSchurConfig, LocalSolverConfig, LsmrOptions, PreconditionerConfig,
    ScalingConfig, ScalingFailure, SchurMode, Schwarz, Staleness, StalenessError,
};
pub use design::{Channel, ChannelPair, CoefficientAddress, CoefficientLayout, Design, Effect};
pub use error::{BuildError, BuildWarning, SolveError, WithinError};
pub use precond::Preconditioner;
pub use schwarz_precond::{MemBuffer, MemStack, StackReq};
pub use solver::{
    solve, solve_batch, BatchSolveResult, IntoDesign, PreconditionerInput, SolveResult, Solver,
};

/// Rows from which a sweep over observations runs in parallel.
pub(crate) const PAR_THRESHOLD: usize = 10_000;
