//! PROTOTYPE(#660) Q3: `PROBE_PSEUDO=1` climbs every column as today's batch does, each on its own
//! thread, its `A`, `Aᵀ` and `M⁻¹` applies meeting at a rendezvous: once every running column waits
//! on one, the waiting applies of each operator and side run as one block apply of at most
//! [`MAX_WIDTH`] columns, each column with the bits of its own apply. So each column keeps its bits
//! as in today's batch, whatever the grouping. The column threads are plain threads off the pool;
//! their applies and vector work run on the global rayon pool. A column's `x` and `y` travel to the
//! leader and back by value, its two buffers reused across its applies.

use std::collections::HashMap;
use std::sync::{Condvar, Mutex};

use rayon::prelude::*;
use schwarz_precond::block::MAX_WIDTH;
use schwarz_precond::{mlsmr, IdentityOp, MemBuffer, MemStack, Operator, SolveError, StackReq};

use super::{RhsSolution, Solver};
use crate::config::LsmrOptions;
use crate::precond::{Current, Preconditioner};
use crate::system::SystemMatrix;
use crate::WithinError;

/// `PROBE_PSEUDO` set.
pub(super) fn enabled() -> bool {
    std::env::var_os("PROBE_PSEUDO").is_some()
}

/// An operator the hub holds: the system matrix, a rung's map, or `I` for a rung without one.
#[derive(Clone, Copy)]
enum Op<'h> {
    A,
    Map(&'h Preconditioner),
    Identity,
}

impl Op<'_> {
    /// Same operator: maps by address.
    fn key(&self) -> usize {
        match self {
            Op::A => 0,
            Op::Identity => 1,
            Op::Map(m) => *m as *const Preconditioner as usize,
        }
    }
}

/// One waiting apply, its column's `x` and the buffer for `y` moved in.
struct Request<'h> {
    ticket: u64,
    op: Op<'h>,
    adjoint: bool,
    x: Vec<f64>,
    y: Vec<f64>,
}

type Done = Result<(Vec<f64>, Vec<f64>), SolveError>;

struct State<'h> {
    /// Columns still climbing.
    live: usize,
    pending: Vec<Request<'h>>,
    done: HashMap<u64, Done>,
    next: u64,
    /// A leader is running a round.
    leading: bool,
}

/// The leader's buffers, reused across rounds: a stack per operator and width, the gathered sides.
type Scratch = (HashMap<(usize, usize), MemBuffer>, Vec<f64>, Vec<f64>);

/// The rendezvous of the column threads' applies, and the operators they share.
struct Hub<'h> {
    a: SystemMatrix<'h>,
    identity: IdentityOp,
    state: Mutex<State<'h>>,
    turn: Condvar,
    scratch: Mutex<Scratch>,
}

impl<'h> Hub<'h> {
    fn operator(&self, op: Op<'h>) -> &dyn Operator {
        match op {
            Op::A => &self.a,
            Op::Map(m) => m,
            Op::Identity => &self.identity,
        }
    }

    /// A column stopped climbing; the waiting ones may now be all that run.
    fn leave(&self) {
        self.state.lock().expect("hub").live -= 1;
        self.turn.notify_all();
    }

    /// `y = op x` (`opᵀ` if `adjoint`), in the round that finds every live column waiting.
    fn apply(&self, op: Op<'h>, adjoint: bool, x: Vec<f64>, y: Vec<f64>) -> Done {
        let mut state = self.state.lock().expect("hub");
        let ticket = state.next;
        state.next += 1;
        state.pending.push(Request {
            ticket,
            op,
            adjoint,
            x,
            y,
        });
        loop {
            if let Some(done) = state.done.remove(&ticket) {
                return done;
            }
            if !state.leading && !state.pending.is_empty() && state.pending.len() == state.live {
                state.leading = true;
                let round = std::mem::take(&mut state.pending);
                drop(state);
                let results = self.run(round);
                state = self.state.lock().expect("hub");
                state.done.extend(results);
                state.leading = false;
                self.turn.notify_all();
                continue;
            }
            state = self.turn.wait(state).expect("hub");
        }
    }

    /// Runs a round: the requests grouped by operator and side in arrival order, each group in
    /// blocks of at most `MAX_WIDTH`.
    fn run(&self, round: Vec<Request<'h>>) -> Vec<(u64, Done)> {
        let mut groups: Vec<((usize, bool), Vec<Request<'h>>)> = Vec::new();
        for request in round {
            let key = (request.op.key(), request.adjoint);
            match groups.iter_mut().find(|(k, _)| *k == key) {
                Some((_, group)) => group.push(request),
                None => groups.push((key, vec![request])),
            }
        }
        let mut scratch = self.scratch.lock().expect("leader scratch");
        let (stacks, xs, ys) = &mut *scratch;
        let mut results = Vec::new();
        for ((key, adjoint), mut group) in groups {
            while !group.is_empty() {
                let rest = group.split_off(group.len().min(MAX_WIDTH));
                let mut block = std::mem::replace(&mut group, rest);
                let op = self.operator(block[0].op);
                let k = block.len();
                let buffer = stacks.entry((key, k)).or_insert_with(|| {
                    MemBuffer::new(if k == 1 {
                        op.scratch()
                    } else {
                        op.block_scratch(k)
                    })
                });
                let stack = MemStack::new(buffer);
                let result = if k == 1 {
                    let r = &mut block[0];
                    if adjoint {
                        op.apply_adjoint_with(&r.x, &mut r.y, stack)
                    } else {
                        op.apply_with(&r.x, &mut r.y, stack)
                    }
                } else {
                    let (n_in, n_out) = (block[0].x.len(), block[0].y.len());
                    xs.resize(n_in * k, 0.0);
                    ys.resize(n_out * k, 0.0);
                    let columns: Vec<&[f64]> = block.iter().map(|r| &r.x[..]).collect();
                    xs.par_chunks_mut(k * 4096)
                        .enumerate()
                        .for_each(|(chunk, rows)| {
                            for (i, row) in rows.chunks_exact_mut(k).enumerate() {
                                let at = chunk * 4096 + i;
                                for (c, v) in row.iter_mut().enumerate() {
                                    *v = columns[c][at];
                                }
                            }
                        });
                    let result = if adjoint {
                        op.apply_adjoint_block_with(k, xs, ys, stack)
                    } else {
                        op.apply_block_with(k, xs, ys, stack)
                    };
                    let ys = &*ys;
                    block.par_iter_mut().enumerate().for_each(|(c, r)| {
                        for (i, y) in r.y.iter_mut().enumerate() {
                            *y = ys[i * k + c];
                        }
                    });
                    result
                };
                for r in block {
                    let done = result.clone().map(|()| (r.x, r.y));
                    results.push((r.ticket, done));
                }
            }
        }
        results
    }
}

/// An operator whose applies go through the hub; `buffers` carry its column's `x` and `y`.
struct Joined<'a, 'h> {
    op: Op<'h>,
    hub: &'a Hub<'h>,
    buffers: Mutex<(Vec<f64>, Vec<f64>)>,
}

impl<'a, 'h> Joined<'a, 'h> {
    fn new(op: Op<'h>, hub: &'a Hub<'h>) -> Self {
        Self {
            op,
            hub,
            buffers: Mutex::new((Vec::new(), Vec::new())),
        }
    }

    fn call(&self, adjoint: bool, x: &[f64], y: &mut [f64]) -> Result<(), SolveError> {
        let (mut xb, mut yb) = std::mem::take(&mut *self.buffers.lock().expect("buffers"));
        xb.clear();
        xb.extend_from_slice(x);
        yb.resize(y.len(), 0.0);
        let (xb, yb) = self.hub.apply(self.op, adjoint, xb, yb)?;
        y.copy_from_slice(&yb);
        *self.buffers.lock().expect("buffers") = (xb, yb);
        Ok(())
    }
}

impl Operator for Joined<'_, '_> {
    fn nrows(&self) -> usize {
        self.hub.operator(self.op).nrows()
    }

    fn ncols(&self) -> usize {
        self.hub.operator(self.op).ncols()
    }

    /// The leader applies on its own stacks.
    fn scratch(&self) -> StackReq {
        StackReq::EMPTY
    }

    fn norm_floor(&self) -> Result<f64, SolveError> {
        self.hub.operator(self.op).norm_floor()
    }

    fn apply_with(&self, x: &[f64], y: &mut [f64], _: &mut MemStack) -> Result<(), SolveError> {
        self.call(false, x, y)
    }

    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        _: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.call(true, x, y)
    }
}

/// Leaves the hub however its column's climb ends, a panic included.
struct Leave<'a, 'h>(&'a Hub<'h>);

impl Drop for Leave<'_, '_> {
    fn drop(&mut self) {
        self.0.leave();
    }
}

impl Solver<'_> {
    pub(super) fn solve_pseudo<'s>(
        &'s self,
        start: Current<'s>,
        ys: &[&[f64]],
        lsmr: &LsmrOptions,
    ) -> Result<Vec<RhsSolution>, WithinError> {
        let a = SystemMatrix::new(&self.design);
        let hub: Hub<'s> = Hub {
            identity: IdentityOp { n: a.ncols() },
            a,
            state: Mutex::new(State {
                live: ys.len(),
                pending: Vec::new(),
                done: HashMap::new(),
                next: 0,
                leading: false,
            }),
            turn: Condvar::new(),
            scratch: Mutex::new((HashMap::new(), Vec::new(), Vec::new())),
        };
        let hub = &hub;
        let run = |rung: &Current<'s>,
                   _: &SystemMatrix<'_>,
                   b: &[f64],
                   lsmr: &LsmrOptions,
                   spent: usize,
                   x: Option<&[f64]>| {
            let m = match rung.map() {
                Some(map) => Op::Map(map),
                None => Op::Identity,
            };
            let (a, m) = (Joined::new(Op::A, hub), Joined::new(m, hub));
            let options = rung.options(lsmr);
            mlsmr(&a, b, &m, lsmr.tol, lsmr.maxiter - spent, x, options)
        };
        std::thread::scope(|s| {
            let columns: Vec<_> = (ys.iter())
                .map(|&y| {
                    s.spawn(move || {
                        let _leave = Leave(hub);
                        self.climb_by(start, y, lsmr, &run)
                    })
                })
                .collect();
            (columns.into_iter())
                .map(|c| c.join().expect("column thread"))
                .collect()
        })
    }
}
