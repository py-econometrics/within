//! Solver and preconditioner configuration types.
//!
//! Stability policy: enums that may gain variants (the preconditioner strategy
//! set) stay `#[non_exhaustive]`, so adding a variant is non-breaking — external
//! `match` sites already carry a wildcard arm. Option structs commit to public
//! fields and literal construction; adding a field is a deliberate breaking
//! change, caught mechanically by the cargo-semver-checks CI gate rather than
//! slipping through silently.

use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};

pub use schwarz_precond::{Staleness, StalenessError};

/// Default block dimension at or below which a block is factored exactly.
pub(crate) const DEFAULT_DENSE_SCHUR_THRESHOLD: usize = 24;

/// Default size of a set of linked levels.
pub(crate) const DEFAULT_MAX_LINKED: usize = 64;

/// Configuration for approximate Cholesky factorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct ApproxCholConfig {
    /// Random seed for the factorization sampler.
    pub seed: u64,
    /// Copies each edge is split into (default 2). More copies give a denser, more accurate factor;
    /// `None` disables splitting.
    pub split_merge: Option<u32>,
}

impl Default for ApproxCholConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            split_merge: Some(2),
        }
    }
}

/// Schur reduction mode: sampled bounds per-subdomain cost, exact trades speed for fidelity.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SchurMode {
    /// Approximate Schur via clique-tree sampling.
    Approximate(ApproxSchurConfig),
    /// Exact Schur complement.
    Exact,
}

impl Default for SchurMode {
    fn default() -> Self {
        SchurMode::Approximate(ApproxSchurConfig::default())
    }
}

/// Local solver configuration for Schwarz subdomains.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalSolverConfig {
    /// ApproxChol config for the reduced system.
    pub approx_chol: ApproxCholConfig,
    /// Schur-complement reduction mode (default: approximate).
    pub schur: SchurMode,
    /// Largest component of a pair block factored by exact dense Cholesky, counted by the levels on its kept side;
    /// `0` disables. A frustrated component above it goes through its Gremban cover, of twice its kept side.
    pub dense_threshold: usize,
    /// Certification policy for the diagonal scaling of signed components.
    pub scaling: ScalingConfig,
    /// Where intercepts and slopes of several levels nearly cancel, Schwarz solves these together: whole levels,
    /// an eighth as many as this, and then up to this many unknowns of these; `0` disables. With several
    /// slopes per term more can save iterations, for a setup whose time grows with its square, and
    /// for memory of about 8 bytes times this for each unknown at most.
    pub max_linked: usize,
}

impl Default for LocalSolverConfig {
    fn default() -> Self {
        Self {
            approx_chol: ApproxCholConfig::default(),
            schur: SchurMode::default(),
            dense_threshold: DEFAULT_DENSE_SCHUR_THRESHOLD,
            scaling: ScalingConfig::default(),
            max_linked: DEFAULT_MAX_LINKED,
        }
    }
}

/// Certification policy for the diagonal scaling of signed components.
///
/// It governs only the dominance certificate. A frustrated component is not an error: it is factored
/// as [`LocalSolverConfig::dense_threshold`] says.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScalingConfig {
    /// Relative tolerance for weak dominance, in `[0, 1)`; PSD-boundary designs hover at ≈ 1e-12.
    pub tolerance: f64,
    /// Scaling iteration budget per component.
    pub max_iterations: usize,
    /// Disposition when certification fails.
    pub on_failure: ScalingFailure,
}

/// What to do when a component's dominance scaling cannot be certified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScalingFailure {
    /// Clamp residual deficits and record a [`BuildWarning`](crate::BuildWarning).
    Warn,
    /// Fail with [`BuildError::UnscalableComponent`](crate::BuildError::UnscalableComponent).
    Error,
}

impl Default for ScalingConfig {
    /// approx-chol's own [`ScalingPolicy`](approx_chol::ScalingPolicy) default, which holds the
    /// tolerance and iteration budget once; a failure warns.
    fn default() -> Self {
        let policy = approx_chol::ScalingPolicy::default();
        Self {
            tolerance: policy.tolerance(),
            max_iterations: policy.max_iterations(),
            on_failure: ScalingFailure::Warn,
        }
    }
}

/// Approximate Schur via GKS 2023 Algorithm 3, drawing from [`ApproxCholConfig::seed`].
///
/// The split factor is nonzero in Rust as well as Python:
///
/// ```
/// use std::num::NonZeroU32;
/// use within::ApproxSchurConfig;
///
/// let config = ApproxSchurConfig {
///     split: NonZeroU32::new(2).unwrap(),
/// };
/// let _ = config;
/// ```
///
/// ```compile_fail
/// use std::num::NonZeroU32;
/// use within::ApproxSchurConfig;
///
/// let config = ApproxSchurConfig {
///     split: 0,
/// };
/// let _ = config;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ApproxSchurConfig {
    /// Star-edge split factor: `1` is standard, `k > 1` a denser approximation at more fill-in.
    pub split: NonZeroU32,
}

impl Default for ApproxSchurConfig {
    fn default() -> Self {
        Self {
            split: NonZeroU32::MIN,
        }
    }
}

/// Preconditioner variant. `#[non_exhaustive]`, so external `match` sites need a wildcard arm.
// Append only: postcard encodes by declaration order and every `Preconditioner` carries one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PreconditionerConfig {
    /// Identity preconditioner. Solves the unpreconditioned normal equations.
    Off,
    /// Schwarz from construction on.
    Schwarz(Schwarz),
    /// Diagonal/Jacobi; a zero diagonal takes the pseudo-inverse, pinning that coordinate to 0.
    Diagonal,
    /// Diagonal first; Schwarz is built at, and used from, the first `stall`: in a batch once every
    /// column has stalled or ended.
    Adaptive {
        /// The contraction stall on the diagonal that hands the solve to Schwarz.
        stall: Staleness,
        /// The Schwarz the solve moves to.
        schwarz: Schwarz,
    },
}

/// One-level additive Schwarz over channel-pair subdomains.
// Append only: postcard encodes fields in declaration order and every `Preconditioner` carries one.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Schwarz {
    /// Local solver configuration applied inside each subdomain.
    pub local_solver: LocalSolverConfig,
}

impl Default for PreconditionerConfig {
    fn default() -> Self {
        Self::Adaptive {
            stall: Staleness::default(),
            schwarz: Schwarz::default(),
        }
    }
}

impl PreconditionerConfig {
    /// The rungs a solve climbs, in order, each with the stall that hands a solve to the next.
    pub(crate) fn rungs(&self) -> impl Iterator<Item = (Rung<'_>, Option<&Staleness>)> {
        let (first, second) = match self {
            Self::Off => (None, None),
            Self::Diagonal => (Some((Rung::Diagonal, None)), None),
            Self::Schwarz(schwarz) => (Some((Rung::Schwarz(schwarz), None)), None),
            Self::Adaptive { stall, schwarz } => (
                Some((Rung::Diagonal, Some(stall))),
                Some((Rung::Schwarz(schwarz), None)),
            ),
        };
        first.into_iter().chain(second)
    }
}

/// The map one rung of a ladder builds.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Rung<'c> {
    Diagonal,
    Schwarz(&'c Schwarz),
}

/// LSMR solver configuration: tolerances and reorthogonalization window.
#[derive(Debug, Clone, PartialEq)]
pub struct LsmrOptions {
    /// Relative residual convergence tolerance.
    pub tol: f64,
    /// Maximum LSMR iterations before declaring non-convergence.
    pub maxiter: usize,
    /// Window of past `v` vectors for windowed MGS, or of blocks of them where columns of a batch are
    /// solved together; `None` disables. Costs up to `2 · local_size` doubles per kept unknown and
    /// column, preconditioned or not.
    pub local_size: Option<usize>,
}

impl Default for LsmrOptions {
    fn default() -> Self {
        Self {
            tol: 1e-9,
            maxiter: 1000,
            local_size: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ApproxCholConfig, ApproxSchurConfig};
    use rstest::rstest;
    use serde::de::value::{Error, MapDeserializer};
    use serde::Deserialize;
    use std::num::NonZeroU32;

    #[derive(serde::Serialize)]
    struct LegacyApproxSchurConfig {
        split: u32,
    }

    #[test]
    fn a_config_read_with_only_a_seed_keeps_the_other_defaults() {
        let only_seed = MapDeserializer::<_, Error>::new([("seed", 1u64)].into_iter());
        let read = ApproxCholConfig::deserialize(only_seed).expect("a config");
        let defaults = ApproxCholConfig::default();
        assert_eq!(
            read,
            ApproxCholConfig {
                seed: 1,
                ..defaults
            }
        );
    }

    #[test]
    fn approximate_schur_default_is_standard_sampling() {
        let config = ApproxSchurConfig::default();
        assert_eq!(config.split.get(), 1);
    }

    #[rstest]
    fn approximate_schur_positive_wire_bytes_are_unchanged(#[values(1, 2, u32::MAX)] split: u32) {
        let legacy = LegacyApproxSchurConfig { split };
        let config = ApproxSchurConfig {
            split: NonZeroU32::new(split).unwrap(),
        };
        let bytes = postcard::to_stdvec(&legacy).expect("serialize legacy fields");
        assert_eq!(postcard::to_stdvec(&config).unwrap(), bytes);
        assert_eq!(
            postcard::from_bytes::<ApproxSchurConfig>(&bytes).unwrap(),
            config
        );
    }

    #[test]
    fn approximate_schur_rejects_zero_on_deserialization() {
        let bytes = postcard::to_stdvec(&LegacyApproxSchurConfig { split: 0 })
            .expect("serialize legacy zero split");
        assert!(postcard::from_bytes::<ApproxSchurConfig>(&bytes).is_err());
    }
}
