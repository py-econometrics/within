//! Each column's way to convergence, heard over a call's [`Control`](inflight::Control).

use std::sync::{Mutex, MutexGuard, PoisonError};

use inflight::{Level, Listen, Opened};
use schwarz_precond::LsmrEvent;

use crate::{Note, Step};

/// One LSMR iteration of one column.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    /// Which of the solves the [`Recorder`] heard, in the order they started.
    pub solve: usize,
    /// The column's position in the batch.
    pub column: usize,
    /// The column's iterations so far in this solve, this one included. Two rare exits break the
    /// count, as [`Iteration::iteration`](crate::Iteration::iteration) says.
    pub iteration: usize,
    /// `"none"`, `"diagonal"` or `"schwarz"`.
    pub preconditioner: &'static str,
    /// The estimated backward error, which the solve stops on at `tol`. It and `normal_eq` are in
    /// the preconditioner's metric, so they jump where the preconditioner changes; an audit can also rescale this one.
    pub backward_error: f64,
    /// The estimated relative normal-equation residual: what
    /// [`SolveResult::residual`](crate::SolveResult::residual) usually reports of the last.
    pub normal_eq: f64,
    /// `‖r‖` of the weighted system: measured where `audited`, else estimated.
    pub residual_norm: f64,
    /// Whether an audit measured this iterate. One that is not the column's last did not stop it.
    pub audited: bool,
}

/// A [`Control`](inflight::Control)'s listener that keeps a [`Record`] per column and iteration.
/// Its [`history`](Self::history) can be read at any time, a call still running or stopped included.
///
/// ```
/// use within::{solve_with, LsmrOptions, Recorder};
///
/// let categories = ndarray::array![[0u32, 0], [1, 0], [0, 1], [2, 1], [2, 2]];
/// let recorder = Recorder::default();
/// let control = inflight::Control::listening(&recorder);
/// let y = [1.0, 2.0, 3.0, 5.0, 4.0];
/// let result = solve_with(categories.view(), &y, None, &LsmrOptions::default(), None, control)?;
/// assert_eq!(recorder.history().len(), result.iterations);
/// # Ok::<(), within::WithinError>(())
/// ```
#[derive(Debug, Default)]
pub struct Recorder(Mutex<Recorded>);

#[derive(Debug, Default)]
struct Recorded {
    solves: usize,
    /// Columns that run at once interleave.
    records: Vec<Record>,
}

impl Recorder {
    fn recorded(&self) -> MutexGuard<'_, Recorded> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The records so far, by solve, column and iteration.
    pub fn history(&self) -> Vec<Record> {
        let mut records = self.recorded().records.clone();
        records.sort_by_key(|r| (r.solve, r.column, r.iteration));
        records
    }
}

impl Listen<Step> for Recorder {
    fn open(&self, scope: &Step) -> Opened<'_, Step> {
        match scope {
            Step::Setup => Opened::Skip,
            Step::Solve { .. } => {
                let mut recorded = self.recorded();
                recorded.solves += 1;
                Opened::With(Box::new(Solve {
                    recorder: self,
                    solve: recorded.solves - 1,
                }))
            }
            _ => Opened::Same,
        }
    }
}

struct Solve<'r> {
    recorder: &'r Recorder,
    solve: usize,
}

impl Listen<Step> for Solve<'_> {
    fn open(&self, scope: &Step) -> Opened<'_, Step> {
        match scope {
            Step::Escalation { .. } => Opened::Skip,
            _ => Opened::Same,
        }
    }

    fn hears(&self, level: Level) -> bool {
        level == Level::Trace
    }

    fn event(&self, _: Level, event: &Note) {
        let solve = self.solve;
        match *event {
            Note::Iteration {
                preconditioner,
                ref state,
            } => self.recorder.recorded().records.push(Record {
                solve,
                column: state.column,
                iteration: state.iteration,
                preconditioner,
                backward_error: state.backward_error,
                normal_eq: state.normal_eq,
                residual_norm: state.residual_norm,
                audited: false,
            }),
            Note::Lsmr(LsmrEvent::Audit {
                column,
                iteration,
                residual_norm,
                ..
            }) => {
                let mut recorded = self.recorder.recorded();
                let at = (solve, column, iteration);
                let mut latest = recorded.records.iter_mut().rev();
                if let Some(record) = latest.find(|r| (r.solve, r.column, r.iteration) == at) {
                    (record.residual_norm, record.audited) = (residual_norm, true);
                }
            }
            _ => {}
        }
    }
}
