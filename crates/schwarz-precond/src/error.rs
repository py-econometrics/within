//! Error types for the `schwarz-precond` crate.
//!
//! Errors are partitioned by lifecycle phase:
//!
//! - **Build** ([`BuildError`]) — caught during construction, before any
//!   solve begins. Covers partition-weight validation, subdomain DOF
//!   contracts, and preconditioner-wide index checks.
//! - **Solve** ([`SolveError`]) — runtime failures during a solve, including
//!   operator/preconditioner application (e.g. a local solver diverges) and
//!   iterative-solver input validation.
//!
//! [`crate::error::LocalSolveError`] is the narrow trait contract returned by
//! [`crate::LocalSolver::solve_local`]. The Schwarz apply lifts it into
//! [`SolveError::LocalSolveFailed`] at the one apply site that knows the
//! subdomain index, so there is no `From` chain between the two.

use thiserror::Error;

/// Construction-time validation errors for the Schwarz building blocks.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum BuildError {
    /// Partition-of-unity weight vector length does not match index count.
    #[error("partition weight count ({weight_count}) does not match index count ({index_count})")]
    PartitionWeightLengthMismatch {
        /// Number of global indices in the subdomain core.
        index_count: usize,
        /// Number of partition weights in the subdomain core.
        weight_count: usize,
    },
    /// Local solver `n_local` does not match the subdomain index count.
    #[error("index count ({index_count}) does not match solver n_local ({solver_n_local})")]
    LocalDofCountMismatch {
        /// Number of global indices in the subdomain core.
        index_count: usize,
        /// Local DOF count reported by the solver implementation.
        solver_n_local: usize,
    },
}

/// Local-solver failure; backends report a free-form site and message, not typed modes.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum LocalSolveError {
    /// The backend implementation reported a failure during a local solve.
    #[error("{context}: {message}")]
    BackendFailed {
        /// Context string identifying where the failure occurred.
        context: &'static str,
        /// Backend error text.
        message: String,
    },
}

/// Runtime failure while executing a solve.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SolveError {
    /// A local subdomain solve failed during a preconditioner apply.
    #[error("subdomain {subdomain} local solve failed: {source}")]
    LocalSolveFailed {
        /// Index of the failing subdomain entry in the preconditioner.
        subdomain: usize,
        /// Local solver error.
        #[source]
        source: LocalSolveError,
    },
    /// Solver input was invalid: refused before the bidiagonalization starts, or, for a
    /// preconditioner whose `M⁻¹` turns out indefinite, when a start's or an iteration's
    /// `⟨p̃, M⁻¹p̃⟩` shows it (context `mlsmr`), which may be mid-solve.
    #[error("invalid solver input at {context}: {message}")]
    InvalidInput {
        /// Context string identifying the validation site.
        context: &'static str,
        /// Validation failure details.
        message: String,
    },
    /// The run was interrupted at a safe point, by its [`ControlRef`](inflight::ControlRef).
    #[error("interrupted by {0}")]
    Interrupted(inflight::Interruption),
}

impl From<inflight::Interruption> for SolveError {
    fn from(reason: inflight::Interruption) -> Self {
        Self::Interrupted(reason)
    }
}

impl inflight::Interrupting for SolveError {
    fn interruption(&self) -> Option<inflight::Interruption> {
        match self {
            Self::Interrupted(reason) => Some(*reason),
            _ => None,
        }
    }
}
