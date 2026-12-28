//! What a within call reports to inflight: its scopes and events, worded for a log, with the
//! scopes and events of approx-chol's builds and schwarz-precond's LSMR runs nested at trace.

use std::fmt;

use inflight::{Convergence, Level, Listen, Nests, Opened, Reports, Work};
use schwarz_precond::{Lsmr, LsmrEvent, LsmrStopReason};

use crate::design::ChannelPair;

/// A part of a within call.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// A one-shot [`solve`](crate::solve) or [`solve_batch`](crate::solve_batch): a setup, then a
    /// solve.
    Call,
    /// [`Solver::new`](crate::Solver::new): the design reduced and its first rung built.
    Setup,
    /// The design built from the caller's columns; no time where the caller hands over a built one.
    Design,
    /// A rung's build, named by its kind.
    Rung {
        /// `"diagonal"` or `"schwarz"`.
        kind: &'static str,
    },
    /// A channel pair's Schwarz subdomain, factored.
    Domain {
        /// Its two channels.
        pair: ChannelPair,
    },
    /// The Schwarz subdomain over a covariate that the slopes of two terms share, factored.
    Shared {
        /// The two terms.
        terms: [usize; 2],
    },
    /// The rung above, built when a solve stalled.
    Escalation {
        /// The iteration the solve stalled at, the latest of its columns'.
        iteration: usize,
    },
    /// A solve of `columns` right-hand sides.
    Solve {
        /// Right-hand sides.
        columns: usize,
        /// LSMR's tolerance.
        tol: f64,
        /// LSMR's budget per column.
        maxiter: usize,
    },
    /// One column of a batch.
    Column {
        /// Its position in the batch.
        index: usize,
    },
    /// Columns of a batch solved together, in Krylov spaces they share.
    Block {
        /// How many.
        columns: usize,
    },
    /// Right-hand sides checked, weighted and reduced to the system LSMR iterates on: at trace.
    Rhs {
        /// How many.
        columns: usize,
    },
    /// The LSMR run of `columns` right-hand sides, which reports as the scope around it: at trace.
    Iterations {
        /// How many.
        columns: usize,
    },
    /// Coefficients and demeaned responses read off LSMR's solutions: at trace.
    Fit {
        /// How many.
        columns: usize,
    },
    /// A factorization's stage, approx-chol's: at trace.
    Build(approx_chol::Build),
}

/// What a within call reports inside its scopes.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Note {
    /// A line of the log, built only where something hears it.
    Line(String),
    /// An LSMR run's event, its column the position in the batch and its iterations over every rung.
    Lsmr(LsmrEvent),
    /// A factorization's event.
    Build(approx_chol::BuildEvent),
}

impl Reports for Step {
    type Event = Note;

    fn name(&self) -> &'static str {
        match self {
            Self::Call => "within",
            Self::Setup => "setup",
            Self::Design => "design",
            Self::Rung { kind } => kind,
            Self::Domain { .. } => "domain",
            Self::Shared { .. } => "shared",
            Self::Escalation { .. } => "escalation",
            Self::Solve { .. } => "solve",
            Self::Column { .. } => "column",
            Self::Block { .. } => "block",
            Self::Rhs { .. } => "rhs",
            Self::Iterations { .. } => "lsmr",
            Self::Fit { .. } => "fit",
            Self::Build(build) => build.name(),
        }
    }

    fn level(&self) -> Level {
        match self {
            Self::Call | Self::Setup | Self::Escalation { .. } | Self::Solve { .. } => Level::Info,
            // Where a batch's time goes.
            Self::Block { .. } => Level::Info,
            // The long build of the two: a diagonal takes no time worth a line.
            Self::Rung { kind: "schwarz" } => Level::Info,
            Self::Design
            | Self::Rung { .. }
            | Self::Domain { .. }
            | Self::Shared { .. }
            | Self::Column { .. } => Level::Debug,
            Self::Rhs { .. } | Self::Iterations { .. } | Self::Fit { .. } | Self::Build(_) => {
                Level::Trace
            }
        }
    }
}

impl Nests<Lsmr> for Step {
    fn scope(inner: &Lsmr) -> Self {
        let columns = inner.columns;
        Self::Iterations { columns }
    }
    fn event(inner: &LsmrEvent) -> Note {
        Note::Lsmr(inner.clone())
    }
    fn event_level(_: Level) -> Level {
        Level::Trace
    }
}

impl Nests<approx_chol::Build> for Step {
    fn scope(inner: &approx_chol::Build) -> Self {
        Self::Build(*inner)
    }
    fn event(inner: &approx_chol::BuildEvent) -> Note {
        Note::Build(*inner)
    }
    fn event_level(_: Level) -> Level {
        Level::Trace
    }
}

/// `1 column`, `2 columns`.
struct Columns(usize);

impl fmt::Display for Columns {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} column{}", self.0, if self.0 == 1 { "" } else { "s" })
    }
}

impl fmt::Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Call => f.write_str("within"),
            Self::Setup => f.write_str("setup"),
            Self::Design => f.write_str("design build"),
            Self::Rung { kind } => write!(f, "{kind} rung"),
            Self::Domain { pair } => write!(f, "domain {pair}"),
            Self::Shared { terms: [a, b] } => {
                write!(f, "domain of terms {a} and {b} over a shared covariate")
            }
            Self::Escalation { iteration } => {
                write!(f, "escalation: stalled at iteration {iteration}")
            }
            Self::Solve {
                columns,
                tol,
                maxiter,
            } => write!(
                f,
                "solve: {}, tol = {tol:.0e}, maxiter = {maxiter}",
                Columns(*columns)
            ),
            Self::Column { index } => write!(f, "column {index}"),
            Self::Block { columns } => write!(f, "{columns} columns together"),
            Self::Rhs { columns } => write!(f, "right-hand sides of {}", Columns(*columns)),
            Self::Iterations { columns } => write!(f, "LSMR on {}", Columns(*columns)),
            Self::Fit { columns } => write!(f, "fit of {}", Columns(*columns)),
            Self::Build(build) => build.fmt(f),
        }
    }
}

impl fmt::Display for Note {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Line(line) => f.write_str(line),
            Self::Lsmr(event) => event.fmt(f),
            Self::Build(event) => event.fmt(f),
        }
    }
}

/// Passes on what an LSMR run reports, its columns at their `places` in the batch.
pub(crate) struct Numbered<'r, L> {
    pub(crate) places: &'r [usize],
    pub(crate) inner: L,
}

impl<L: Listen<Lsmr>> Listen<Lsmr> for Numbered<'_, L> {
    fn open(&self, scope: &Lsmr) -> Opened<'_, Lsmr> {
        let places = self.places;
        match self.inner.open(scope) {
            Opened::With(inner) => Opened::With(Box::new(Numbered { places, inner })),
            same_or_skip => same_or_skip,
        }
    }
    fn converge(&self, convergence: Convergence) {
        self.inner.converge(convergence);
    }
    fn hears(&self, level: Level) -> bool {
        self.inner.hears(level)
    }
    fn event(&self, level: Level, event: &LsmrEvent) {
        let mut event = event.clone();
        match &mut event {
            LsmrEvent::Audit { column, .. } | LsmrEvent::Stopped { column, .. } => {
                *column = self.places[*column];
            }
            _ => {}
        }
        self.inner.event(level, &event);
    }
}

/// Counts in a batch's work, if any, each column an LSMR run ends, one that goes on a rung above not.
pub(crate) struct Finished<'w>(pub(crate) Option<&'w Work<'w, Step>>);

impl Listen<Lsmr> for Finished<'_> {
    fn open(&self, _: &Lsmr) -> Opened<'_, Lsmr> {
        match self.0 {
            Some(_) => Opened::Same,
            None => Opened::Skip,
        }
    }
    fn hears(&self, level: Level) -> bool {
        level == Level::Info
    }
    fn event(&self, _: Level, event: &LsmrEvent) {
        if let (Some(work), LsmrEvent::Stopped { reason, .. }) = (self.0, event) {
            work.advance(usize::from(*reason != LsmrStopReason::Escalated));
        }
    }
}

/// Runs `body` in a scope nothing hears and nothing interrupts: for a part called outside a
/// within call, such as a test of it.
#[cfg(test)]
pub(crate) fn unheard<R, E: inflight::Interrupting>(
    body: impl FnOnce(&inflight::Scope<'_, Step>) -> Result<R, E>,
) -> Result<R, E> {
    inflight::try_run(inflight::Control::default(), Step::Setup, body)
}
