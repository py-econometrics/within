//! Error types for the `within` crate.

use inflight::{InterruptingError, Interruption};
use thiserror::Error;

use crate::design::ChannelPair;

pub use schwarz_precond::SolveError;

/// Errors produced while validating inputs or building solver components.
#[derive(Debug, Clone, Error)]
#[non_exhaustive]
pub enum BuildError {
    /// No observations provided.
    #[error("no observations provided")]
    EmptyObservations,
    /// A design without a term.
    #[error("no terms provided: a design needs at least one factor or effect")]
    EmptyDesign,
    /// One effect does not match the first effect's observation count.
    #[error("column {column} has {got} observations, expected {expected}")]
    ObservationCountMismatch {
        /// Index of the mismatched effect.
        column: usize,
        /// Expected number of observations.
        expected: usize,
        /// Actual number of observations in this effect.
        got: usize,
    },
    /// An effect with neither an intercept nor a slope.
    #[error("an effect must have an intercept or at least one slope")]
    EmptyEffect,
    /// A slope covariate's length does not match the observation count.
    #[error("slope {slope} has {got} values, expected {expected}")]
    SlopeLengthMismatch {
        /// Index of the slope covariate within its effect.
        slope: usize,
        /// Expected length (the observation count — one value per row).
        expected: usize,
        /// Actual length.
        got: usize,
    },
    /// Non-finite makes the level-Gram diagonal non-finite, so the column is silently dropped.
    #[error("slope {slope} loading at index {index} must be finite, got {value}")]
    InvalidLoading {
        /// Index of the offending slope covariate within its effect.
        slope: usize,
        /// Index of the offending loading value.
        index: usize,
        /// The offending value.
        value: f64,
    },
    /// A slope whose weighted sum of squares overflows in some level; it cannot be told apart from
    /// one the data do not identify.
    #[error("slope {slope} of term {term} is too large: its weighted sum of squares overflows; rescale it")]
    SlopeOverflow {
        /// Index of the term.
        term: usize,
        /// Index of the slope covariate within its effect.
        slope: usize,
    },
    /// Weight vector does not match the number of observations.
    #[error("weights has length {got}, expected {expected}")]
    WeightCountMismatch {
        /// Expected number of weights.
        expected: usize,
        /// Actual weight vector length.
        got: usize,
    },
    /// The operator applies `W^{1/2}`, so a negative or non-finite weight corrupts the solution.
    #[error("weight at index {index} must be finite and non-negative, got {value}")]
    InvalidWeight {
        /// Index of the offending weight.
        index: usize,
        /// The offending value.
        value: f64,
    },
    /// A signed component could not be certified as diagonally scalable to an SDDM operator.
    #[error("signed component between {pair} is not diagonally scalable to SDDM form")]
    UnscalableComponent {
        /// The offending channel pair.
        pair: ChannelPair,
    },
    /// A zero (or non-finite-reciprocal) diagonal was encountered while building a preconditioner.
    #[error("zero diagonal in preconditioner at index {index}")]
    SingularDiagonal {
        /// Row/column index of the degenerate entry.
        index: usize,
    },
    /// Local solver construction failed.
    #[error("local solver build failed: {0}")]
    LocalSolverBuild(String),
    /// The thread pool a deferred preconditioner build runs on could not be created.
    #[error("thread pool build failed: {0}")]
    ThreadPool(String),
    /// Schwarz preconditioner structural validation failed.
    #[error("preconditioner build failed: {0}")]
    Preconditioner(#[source] schwarz_precond::BuildError),
    /// A pre-built preconditioner's shape does not match the design's kept unknowns.
    #[error(
        "prebuilt preconditioner shape ({actual_rows}x{actual_cols}) does not match \
         {expected} kept unknowns of the design"
    )]
    PreconditionerDimensionMismatch {
        /// Expected number of rows and columns: the unknowns left after the largest term is
        /// eliminated, fewer than the design's `n_dofs`.
        expected: usize,
        /// Actual row count of the supplied preconditioner.
        actual_rows: usize,
        /// Actual column count of the supplied preconditioner.
        actual_cols: usize,
    },
    /// A scaling tolerance outside `[0, 1)`.
    #[error("scaling tolerance must lie in [0, 1), got {value}")]
    InvalidScalingTolerance {
        /// The offending value.
        value: f64,
    },
    /// The compact coefficient space exceeds the internal `u32` index width.
    #[error("design has {n_dofs} degrees of freedom, exceeding the u32 column-index limit")]
    DofSpaceExceedsU32 {
        /// Total degrees of freedom implied by the design.
        n_dofs: usize,
    },
    /// Stopped by the call's [`Control`](crate::Control).
    #[error("interrupted by {0}")]
    Interrupted(#[from] Interruption),
}

impl InterruptingError for BuildError {}

impl From<Interruption> for WithinError {
    fn from(reason: Interruption) -> Self {
        Self::Solve(reason.into())
    }
}

impl InterruptingError for WithinError {}

/// A non-fatal solver-build event.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum BuildWarning {
    /// Residual deficits were clamped, degrading only preconditioner quality.
    UnscalableComponent {
        /// The offending channel pair.
        pair: ChannelPair,
        /// Largest relative dominance violation, clamped away.
        violation: f64,
    },
}

impl std::fmt::Display for BuildWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnscalableComponent { pair, violation } => write!(
                f,
                "signed component between {pair}: dominance scaling uncertified (max relative \
                 violation {violation:.2e}); deficits clamped, preconditioner quality may degrade"
            ),
        }
    }
}

/// Top-level error type returned by [`crate::solve`].
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum WithinError {
    /// Build-time failure.
    #[error(transparent)]
    Build(#[from] BuildError),
    /// Solve-time failure.
    #[error(transparent)]
    Solve(#[from] SolveError),
    /// Response vector does not match the number of observations.
    #[error("response {response} has length {got}, expected {expected}")]
    ResponseLengthMismatch {
        /// Index of the response in its call.
        response: usize,
        /// Expected number of observations.
        expected: usize,
        /// Actual response length.
        got: usize,
    },
    /// A non-finite response value.
    #[error("response {response} at index {index} must be finite, got {value}")]
    InvalidResponse {
        /// Index of the response in its call.
        response: usize,
        /// Index of the offending value.
        index: usize,
        /// The offending value.
        value: f64,
    },
    /// A start does not have one value for each coefficient.
    #[error("start of response {response} has length {got}, expected {expected}")]
    StartLengthMismatch {
        /// Index of the response in its call.
        response: usize,
        /// The design's `n_dofs`.
        expected: usize,
        /// Actual length of the start.
        got: usize,
    },
    /// A non-finite value in a start.
    #[error("start of response {response} at index {index} must be finite, got {value}")]
    InvalidStart {
        /// Index of the response in its call.
        response: usize,
        /// Index of the offending value.
        index: usize,
        /// The offending value.
        value: f64,
    },
}
