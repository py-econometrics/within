//! What a call's [`Control`](inflight::Control) hears.

use std::fmt;
use std::sync::{Mutex, PoisonError};

use inflight::{Level, Listen, Nests, Reports};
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
    /// LSMR ends an iteration on a response, told at [`Level::Trace`].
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

/// Keeps each [`Iteration`] of the solves it hears: how each response converged. LSMR's `b` is the
/// response weighted by `W^½`, with one term partialled out.
///
/// ```
/// use within::{solve, Control, History};
///
/// let categories = ndarray::array![[0u32, 0], [1, 0], [0, 1], [2, 1], [2, 2]];
/// let (y, history) = ([1.0, 2.0, 3.0, 5.0, 4.0], History::new());
/// let result = solve(categories.view(), [&y], None, None, None, Control::listening(&history))?;
/// assert_eq!(history.records().len(), result.solutions[0].iterations);
/// # Ok::<(), within::WithinError>(())
/// ```
#[derive(Debug, Default)]
pub struct History(Mutex<Vec<Iteration>>);

impl History {
    /// Nothing heard yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The iterations so far, by response, each one's in the order they ran. Those of a later solve
    /// follow, so give each its own history to tell them apart.
    pub fn records(&self) -> Vec<Iteration> {
        let mut records = self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        // Responses that run at once interleave.
        records.sort_by_key(|at| at.response);
        records
    }
}

impl Listen<Step> for History {
    fn hears(&self, _: Level) -> bool {
        true
    }
    fn event(&self, _: Level, event: &StepEvent) {
        if let StepEvent::Iterated(iteration) = event {
            let mut records = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            records.push(*iteration);
        }
    }
}
