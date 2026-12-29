//! What a call's [`Control`](inflight::Control) hears.

use std::fmt;

use inflight::{Nests, Reports};
use schwarz_precond::{Iteration, LsmrScope};

/// A part of a call. Parts nest: `Setup` holds a `Preconditioner`, and `Solve` its `Lsmr` runs and
/// the `Preconditioner` a stalled one builds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    /// [`Solver::new`](crate::Solver::new).
    Setup,
    /// The build of one preconditioner.
    Preconditioner,
    /// [`Solver::solve`](crate::Solver::solve).
    Solve,
    /// A run of LSMR under one preconditioner.
    Lsmr,
}

/// What happens in a [`Step`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum StepEvent {
    /// LSMR ends an iteration on a response.
    Iterated(Iteration),
    /// A [`Step::Solve`] ends.
    #[non_exhaustive]
    Solved {
        /// The responses that converged.
        converged: usize,
        /// All of them.
        responses: usize,
    },
}

impl fmt::Display for StepEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Iterated(at) => write!(
                f,
                "response {}, iteration {}: relative residual {:.1e}, backward error {:.1e}",
                at.response, at.iteration, at.relative_residual, at.backward_error
            ),
            Self::Solved {
                converged,
                responses,
            } => write!(f, "{converged} of {responses} responses converged"),
        }
    }
}

impl Reports for Step {
    type Event = StepEvent;

    fn name(&self) -> &'static str {
        match self {
            Self::Setup => "setup",
            Self::Preconditioner => "preconditioner",
            Self::Solve => "solve",
            Self::Lsmr => "lsmr",
        }
    }
}

impl fmt::Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl Nests<LsmrScope> for Step {
    fn scope(_: &LsmrScope) -> Self {
        Self::Lsmr
    }
    fn event(event: &Iteration) -> StepEvent {
        StepEvent::Iterated(*event)
    }
}
