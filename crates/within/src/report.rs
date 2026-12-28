//! What a within call reports to inflight: its scopes and events, worded for a log, with the
//! scopes and events of approx-chol's builds and schwarz-precond's LSMR runs nested at trace.

use std::fmt;

use inflight::{Closed, Convergence, Level, Listen, Nests, Opened, Progress, Reports, Scope};
use schwarz_precond::{Iteration, Lsmr, LsmrEvent, LsmrStopReason};

use crate::design::{ChannelPair, CoefficientAddress};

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
    /// The rung above, built when a solve stalled.
    Escalation {
        /// The iteration the solve stalled at.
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
    /// An LSMR run, schwarz-precond's: at trace.
    Lsmr(Lsmr),
    /// A factorization's stage, approx-chol's: at trace.
    Build(approx_chol::Build),
}

/// What a within call reports inside its scopes.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum Note {
    /// The design: observations, terms, coefficients, whether weighted.
    Design {
        /// Observations.
        observations: usize,
        /// Terms.
        terms: usize,
        /// Coefficients.
        coefficients: usize,
        /// Whether weighted.
        weighted: bool,
    },
    /// One term of the design.
    Term {
        /// Its position.
        term: usize,
        /// Its name, where the caller gave one.
        name: Option<std::sync::Arc<str>>,
        /// Its levels.
        levels: usize,
        /// Whether it has an intercept.
        intercept: bool,
        /// Its slopes.
        slopes: usize,
        /// Whether the system eliminates it.
        eliminated: bool,
    },
    /// Directions the data cannot identify: erased levels' intercepts and dropped slopes.
    Unidentified {
        /// How many.
        count: usize,
    },
    /// One unidentified direction: at debug.
    Direction(CoefficientAddress),
    /// The preconditioner's rungs, and the rule that climbs them.
    Ladder(String),
    /// A diagonal rung built.
    Diagonal {
        /// Coordinates with a zero diagonal, pinned to zero.
        pinned: usize,
    },
    /// A Schwarz rung built.
    Schwarz {
        /// Pair subdomains.
        pairs: usize,
        /// Whether a level subdomain was built.
        levels: bool,
        /// Entries of the pair factors.
        nnz: usize,
        /// Bytes the pair factors hold.
        bytes: usize,
    },
    /// A pair's factor.
    Factor {
        /// Its vertices.
        vertices: usize,
        /// Its components.
        components: usize,
        /// Its entries.
        nnz: usize,
        /// Its bytes.
        bytes: usize,
    },
    /// A pair's component clamped to dominance: at warn.
    Clamp {
        /// The pair.
        pair: ChannelPair,
        /// How far from dominance.
        violation: f64,
    },
    /// A column finished.
    Column {
        /// Its position in the batch.
        index: usize,
        /// Why LSMR stopped last.
        reason: LsmrStopReason,
        /// Iterations over every rung.
        iterations: usize,
        /// Relative normal-equation residual, the metric's, usually estimated.
        residual: f64,
        /// Rungs climbed.
        climbed: usize,
    },
    /// How many columns of a batch stopped for `reason`: at debug.
    Stops {
        /// The reason.
        reason: LsmrStopReason,
        /// How many.
        count: usize,
    },
    /// A column that did not converge: at warn.
    NotConverged {
        /// Its position in the batch.
        index: usize,
        /// Why it stopped.
        reason: LsmrStopReason,
    },
    /// The solve's summary.
    Solved {
        /// Columns that converged.
        converged: usize,
        /// Columns.
        columns: usize,
        /// Iterations: fewest, median, most.
        iterations: [usize; 3],
        /// The largest relative normal-equation residual among the columns that have one; NaN
        /// where none has.
        residual: f64,
        /// The columns without one (LSMR reports NaN where no meaningful value exists).
        unavailable: usize,
    },
    /// A column finished an LSMR iteration: at trace, and in no log of within's own (see
    /// [`Quiet`]).
    Iteration {
        /// `"none"`, `"diagonal"` or `"schwarz"`.
        preconditioner: &'static str,
        /// The column's state. Its `column` is the position in the batch and its `iteration` counts
        /// over every rung. Its `x` is on the kept unknowns the
        /// [`Preconditioner`](crate::Preconditioner) acts on, not the caller's coefficients.
        state: Iteration,
    },
    /// An LSMR run's other events, columns and iterations numbered as in
    /// [`Iteration`](Self::Iteration).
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
            Self::Escalation { .. } => "escalation",
            Self::Solve { .. } => "solve",
            Self::Column { .. } => "column",
            Self::Block { .. } => "block",
            Self::Rhs { .. } => "rhs",
            Self::Iterations { .. } => "lsmr",
            Self::Fit { .. } => "fit",
            Self::Lsmr(lsmr) => lsmr.name(),
            Self::Build(build) => build.name(),
        }
    }

    fn level(&self) -> Level {
        match self {
            Self::Call | Self::Setup | Self::Escalation { .. } | Self::Solve { .. } => Level::Info,
            // The hard columns of a batch, where its time goes.
            Self::Block { .. } => Level::Info,
            // The long build of the two: a diagonal takes no time worth a line.
            Self::Rung { kind: "schwarz" } => Level::Info,
            Self::Design | Self::Rung { .. } | Self::Domain { .. } | Self::Column { .. } => {
                Level::Debug
            }
            Self::Rhs { .. } | Self::Iterations { .. } | Self::Fit { .. } => Level::Trace,
            Self::Lsmr(_) | Self::Build(_) => Level::Trace,
        }
    }
}

impl Nests<Lsmr> for Step {
    fn scope(inner: &Lsmr) -> Self {
        Self::Lsmr(*inner)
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
            Self::Lsmr(lsmr) => lsmr.fmt(f),
            Self::Build(build) => build.fmt(f),
        }
    }
}

impl fmt::Display for Note {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Design {
                observations,
                terms,
                coefficients,
                weighted,
            } => write!(
                f,
                "design: {observations} observations, {terms} terms, {coefficients} coefficients, {}",
                if *weighted { "weighted" } else { "unweighted" }
            ),
            Self::Term {
                term,
                name,
                levels,
                intercept,
                slopes,
                eliminated,
            } => {
                match name {
                    Some(name) => write!(f, "term {term} ({name}): {levels} levels")?,
                    None => write!(f, "term {term}: {levels} levels")?,
                }
                if *intercept {
                    f.write_str(", intercept")?;
                }
                if *slopes > 0 {
                    write!(f, ", {slopes} slope{}", if *slopes == 1 { "" } else { "s" })?;
                }
                if *eliminated {
                    f.write_str(", eliminated")?;
                }
                Ok(())
            }
            Self::Unidentified { count } => write!(f, "{count} unidentified directions"),
            Self::Direction(address) => write!(f, "unidentified: {address}"),
            Self::Ladder(ladder) => write!(f, "preconditioner: {ladder}"),
            Self::Diagonal { pinned } => write!(f, "diagonal: {pinned} coordinates pinned"),
            Self::Schwarz {
                pairs,
                levels,
                nnz,
                bytes,
            } => write!(
                f,
                "schwarz: {pairs} pair domains{}, factors nnz = {nnz}, {}",
                if *levels { " and a level domain" } else { "" },
                inflight::log::Bytes(*bytes)
            ),
            Self::Factor {
                vertices,
                components,
                nnz,
                bytes,
            } => write!(
                f,
                "{vertices} vertices, {components} components, nnz = {nnz}, {}",
                inflight::log::Bytes(*bytes)
            ),
            Self::Clamp { pair, violation } => write!(
                f,
                "domain {pair}: a component clamped to dominance, violation {violation:.2e}"
            ),
            Self::Column {
                index,
                reason,
                iterations,
                residual,
                climbed,
            } => write!(
                f,
                "column {index}: {reason} after {iterations} iterations, normal-eq residual (metric, estimate) {residual:.2e}, {climbed} rungs climbed"
            ),
            Self::Stops { reason, count } => write!(f, "{count} columns stopped: {reason}"),
            Self::NotConverged { index, reason } => {
                write!(f, "column {index} did not converge: {reason}")
            }
            Self::Solved {
                converged,
                columns,
                iterations: [least, median, most],
                residual,
                unavailable,
            } => {
                write!(f, "converged {converged} of {columns}, ")?;
                match columns {
                    1 => write!(f, "{least} iterations")?,
                    _ => write!(f, "iterations {least} / {median} / {most}")?,
                }
                match (unavailable, columns) {
                    (0, _) => write!(
                        f,
                        ", largest normal-eq residual (metric, estimate) {residual:.2e}"
                    ),
                    (_, 1) => write!(f, ", no normal-eq residual available"),
                    _ if *unavailable == *columns => {
                        write!(f, ", no column has a normal-eq residual")
                    }
                    _ => write!(
                        f,
                        ", largest normal-eq residual (metric, estimate) {residual:.2e}, \
                         {unavailable} columns without one"
                    ),
                }
            }
            Self::Iteration {
                preconditioner,
                state,
            } => write!(f, "{}, {preconditioner}", LsmrEvent::Iteration(state.clone())),
            Self::Lsmr(event) => event.fmt(f),
            Self::Build(event) => event.fmt(f),
        }
    }
}

/// Hears what `L` does but [`Note::Iteration`], a line per iteration and column: a log's listener.
pub struct Quiet<L>(pub L);

impl<L: Listen<Step>> Listen<Step> for Quiet<L> {
    fn open(&self, scope: &Step) -> Opened<'_, Step> {
        match self.0.open(scope) {
            Opened::With(inner) => Opened::With(Box::new(Quiet(inner))),
            same_or_skip => same_or_skip,
        }
    }
    fn progress(&self, progress: Progress) {
        self.0.progress(progress);
    }
    fn converge(&self, convergence: Convergence) {
        self.0.converge(convergence);
    }
    fn hears(&self, level: Level) -> bool {
        self.0.hears(level)
    }
    fn event(&self, level: Level, event: &Note) {
        if !matches!(event, Note::Iteration { .. }) {
            self.0.event(level, event);
        }
    }
    fn closed(&self, closed: Closed) {
        self.0.closed(closed);
    }
}

/// Who an LSMR run's columns are to the caller, whom its events reach in `scope`.
pub(crate) struct Run<'r> {
    pub(crate) scope: &'r Scope<'r, Step>,
    pub(crate) preconditioner: &'static str,
    /// Each column's position in the batch, and its iterations before the run.
    pub(crate) columns: Vec<(usize, usize)>,
}

/// Passes on what an LSMR run reports, its columns and iterations as the caller counts them.
pub(crate) struct Numbered<'r, L> {
    pub(crate) run: &'r Run<'r>,
    pub(crate) inner: L,
}

impl<L: Listen<Lsmr>> Listen<Lsmr> for Numbered<'_, L> {
    fn open(&self, scope: &Lsmr) -> Opened<'_, Lsmr> {
        let run = self.run;
        match self.inner.open(scope) {
            Opened::With(inner) => Opened::With(Box::new(Numbered { run, inner })),
            same_or_skip => same_or_skip,
        }
    }
    fn progress(&self, progress: Progress) {
        self.inner.progress(progress);
    }
    fn converge(&self, convergence: Convergence) {
        self.inner.converge(convergence);
    }
    fn hears(&self, level: Level) -> bool {
        self.inner.hears(level)
    }
    fn event(&self, level: Level, event: &LsmrEvent) {
        let mut event = event.clone();
        let number = |column: &mut usize, iterations: &mut usize| {
            let (index, before) = self.run.columns[*column];
            *column = index;
            *iterations += before;
        };
        match &mut event {
            LsmrEvent::Iteration(state) => number(&mut state.column, &mut state.iteration),
            LsmrEvent::Audit {
                column, iteration, ..
            } => number(column, iteration),
            LsmrEvent::Stopped {
                column, iterations, ..
            } => number(column, iterations),
            // Of a run of one column.
            LsmrEvent::HandOff { iteration } => number(&mut 0, iteration),
            _ => {}
        }
        match event {
            LsmrEvent::Iteration(state) => self.run.scope.event(Level::Trace, || Note::Iteration {
                preconditioner: self.run.preconditioner,
                state,
            }),
            event => self.inner.event(level, &event),
        }
    }
    fn closed(&self, closed: Closed) {
        self.inner.closed(closed);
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

#[cfg(test)]
mod tests {
    use super::Note;

    fn solved(residual: f64, unavailable: usize, columns: usize) -> String {
        let iterations = [5, 5, 5];
        let (converged, residual) = (columns, residual);
        Note::Solved {
            converged,
            columns,
            iterations,
            residual,
            unavailable,
        }
        .to_string()
    }

    #[test]
    fn an_unidentified_direction_reads_as_its_term_column_and_level() {
        let address = crate::CoefficientAddress {
            channel: crate::Channel { term: 2, column: 1 },
            level: 17,
        };
        assert_eq!(
            Note::Direction(address).to_string(),
            "unidentified: term 2 column 1, level 17"
        );
    }

    #[test]
    fn a_column_without_a_residual_never_reads_as_zero() {
        assert!(solved(f64::NAN, 1, 1).ends_with("no normal-eq residual available"));
        assert!(solved(f64::NAN, 3, 3).ends_with("no column has a normal-eq residual"));
        assert!(solved(3e-8, 1, 3).ends_with("3.00e-8, 1 columns without one"));
    }
}
