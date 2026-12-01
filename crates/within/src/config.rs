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

use crate::error::BuildError;

pub use schwarz_precond::{Staleness, StalenessError};

/// Default block dimension at or below which a block is factored exactly.
pub(crate) const DEFAULT_DENSE_SCHUR_THRESHOLD: usize = 24;

/// Configuration for approximate Cholesky factorization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApproxCholConfig {
    /// Random seed for the factorization sampler.
    pub seed: u64,
    /// Optional split/merge count for denser AC2-style factorizations.
    pub split_merge: Option<u32>,
}

/// Schur reduction mode: sampled bounds per-subdomain cost, exact trades speed for fidelity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Largest Cholesky dimension factored exactly, a signed block's two cover sheets counted; `0` disables.
    pub dense_threshold: usize,
    /// Certification policy for the diagonal scaling of signed components.
    pub scaling: ScalingConfig,
}

impl LocalSolverConfig {
    /// Separate from any build so a deferred escalation can reject the config at construction.
    pub(crate) fn validate(&self) -> Result<(), BuildError> {
        self.scaling_policy().map(|_| ())
    }

    pub(crate) fn scaling_policy(&self) -> Result<approx_chol::ScalingPolicy, BuildError> {
        let ScalingConfig {
            tolerance,
            max_iterations,
            ..
        } = self.scaling;
        approx_chol::ScalingPolicy::new(tolerance, max_iterations)
            .ok_or(BuildError::InvalidScalingTolerance { value: tolerance })
    }

    pub(crate) fn factor_config(&self) -> approx_chol::Config {
        // `split_merge: None` and a split of `1` are standard AC; a count above one is AC2.
        let sampling = |copies: Option<NonZeroU32>| approx_chol::Sampling::CliqueTree {
            copies: copies.unwrap_or(NonZeroU32::MIN),
        };
        approx_chol::Config {
            seed: self.approx_chol.seed,
            sampling: sampling(self.approx_chol.split_merge.and_then(NonZeroU32::new)),
            exact_max_dim: self.dense_threshold,
            complement: match self.schur {
                SchurMode::Approximate(ApproxSchurConfig { split }) => {
                    approx_chol::SchurMode::Approximate {
                        sampling: sampling(Some(split)),
                    }
                }
                SchurMode::Exact => approx_chol::SchurMode::Exact,
            },
            ..Default::default()
        }
    }
}

impl Default for LocalSolverConfig {
    fn default() -> Self {
        Self {
            approx_chol: ApproxCholConfig {
                seed: 0,
                split_merge: Some(2),
            },
            schur: SchurMode::default(),
            dense_threshold: DEFAULT_DENSE_SCHUR_THRESHOLD,
            scaling: ScalingConfig::default(),
        }
    }
}

/// Frustration is always a hard error; this governs only the dominance certificate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScalingConfig {
    /// Relative slack for weak dominance, in `[0, 1)`; PSD-boundary designs hover at ≈ 1e-12.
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
    /// Fail with [`BuildError::UnscalableComponent`].
    Error,
}

impl Default for ScalingConfig {
    fn default() -> Self {
        Self {
            tolerance: 1e-9,
            max_iterations: 2048,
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Diagonal first; Schwarz is built at, and used from, the first `stall`, and Schwarz's rigid
    /// coarse correction at Schwarz's own first `stall`, where the system has an anchor term. A
    /// stall hands the solve on only once the rung above has a map: where the coarse space
    /// declines, LSMR goes on on Schwarz. A built coarse map does not serialize yet (#574).
    Adaptive {
        /// The contraction stall that hands the solve up a rung, on the diagonal and on Schwarz.
        stall: Staleness,
        /// The Schwarz the solve moves to, and the coarse correction corrects.
        schwarz: Schwarz,
    },
    /// Schwarz with the rigid coarse correction, from construction on: exact on the space of
    /// rigid components' gauges. Where the system has none, one-level Schwarz and a
    /// [`BuildWarning::CoarseDeclined`](crate::BuildWarning::CoarseDeclined). Its built map does
    /// not serialize yet (#574).
    Coarse {
        /// Local solver configuration of the Schwarz it corrects.
        local_solver: LocalSolverConfig,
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
    pub(crate) fn rungs(&self) -> impl Iterator<Item = (RungConfig<'_>, Option<&Staleness>)> {
        let rungs = match self {
            Self::Off => [None, None, None],
            Self::Diagonal => [Some((RungConfig::Diagonal, None)), None, None],
            Self::Schwarz(schwarz) => [Some((RungConfig::Schwarz(schwarz), None)), None, None],
            Self::Adaptive { stall, schwarz } => [
                Some((RungConfig::Diagonal, Some(stall))),
                Some((RungConfig::Schwarz(schwarz), Some(stall))),
                Some((RungConfig::CoarseAbove, None)),
            ],
            Self::Coarse { local_solver } => {
                [Some((RungConfig::Coarse(local_solver), None)), None, None]
            }
        };
        rungs.into_iter().flatten()
    }

    pub(crate) fn validate(&self) -> Result<(), BuildError> {
        self.rungs().try_for_each(|(rung, _)| rung.validate())
    }
}

/// The map one rung of a ladder builds.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RungConfig<'c> {
    Diagonal,
    Schwarz(&'c Schwarz),
    Coarse(&'c LocalSolverConfig),
    /// `Adaptive`'s coarse rung: the Schwarz map below, which it reuses, with the coarse correction.
    CoarseAbove,
}

impl RungConfig<'_> {
    /// Separate from any build so a deferred rung can reject its config at construction.
    fn validate(&self) -> Result<(), BuildError> {
        match *self {
            Self::Diagonal | Self::CoarseAbove => Ok(()),
            Self::Schwarz(Schwarz { local_solver }) | Self::Coarse(local_solver) => {
                local_solver.validate()
            }
        }
    }
}

/// LSMR solver configuration: tolerances and reorthogonalization window.
#[derive(Debug, Clone)]
pub struct LsmrOptions {
    /// Relative residual convergence tolerance.
    pub tol: f64,
    /// Maximum LSMR iterations before declaring non-convergence.
    pub maxiter: usize,
    /// Window of past `v` vectors for windowed MGS; `None` disables. Costs `local_size · n`.
    pub local_size: Option<usize>,
}

impl Default for LsmrOptions {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            maxiter: 1000,
            local_size: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ApproxSchurConfig;
    use rstest::rstest;
    use std::num::NonZeroU32;

    #[derive(serde::Serialize)]
    struct LegacyApproxSchurConfig {
        split: u32,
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
