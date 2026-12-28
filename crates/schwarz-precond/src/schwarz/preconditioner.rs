//! [`SchwarzPreconditioner`]: each DOF sums its subdomains' local outputs in subdomain order.

use dyn_stack::{MemStack, StackReq};

use crate::error::{BuildError, SolveError};
use crate::local_solve::{LocalSolver, Subdomain};
use crate::overlap::Overlap;
use crate::{Operator, Pack, PackMut};
use inflight::pack::{with_width, DEFAULT_MAX_WIDTH};
use inflight::parallel::{Pieces, Threads, Workspaces};

/// The columns an apply runs at once: each pack's first one, and how many.
fn packs(width: usize) -> impl Iterator<Item = (usize, usize)> {
    let firsts = (0..width).step_by(DEFAULT_MAX_WIDTH);
    firsts.map(move |first| (first, DEFAULT_MAX_WIDTH.min(width - first)))
}

/// One-level additive Schwarz preconditioner.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "Wire<S>"))]
pub struct SchwarzPreconditioner<S: LocalSolver> {
    subdomains: Vec<Subdomain<S>>,
    /// Counts the DOFs in no subdomain too.
    n_dofs: usize,
    /// Subdomain `i` owns slots `slot_starts[i]..slot_starts[i + 1]` of the stacked local vector.
    #[cfg_attr(feature = "serde", serde(skip))]
    slot_starts: Vec<usize>,
    #[cfg_attr(feature = "serde", serde(skip))]
    overlap: Overlap,
    /// Total over largest subdomain work: below `OUTER_CAPACITY_TARGET` of the pool, the
    /// subdomains cannot fill it, so each local solve gets every thread.
    #[cfg_attr(feature = "serde", serde(skip))]
    outer_capacity: f64,
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct Wire<S> {
    subdomains: Vec<Subdomain<S>>,
    n_dofs: usize,
}

#[cfg(feature = "serde")]
impl<S: LocalSolver> TryFrom<Wire<S>> for SchwarzPreconditioner<S> {
    type Error = BuildError;
    fn try_from(wire: Wire<S>) -> Result<Self, BuildError> {
        Self::new(wire.subdomains, wire.n_dofs)
    }
}

impl<S: LocalSolver> SchwarzPreconditioner<S> {
    const OUTER_CAPACITY_TARGET: f64 = 0.75;

    /// Additive Schwarz on `n_dofs` unknowns, one in no subdomain getting `0`.
    ///
    /// Each subdomain's correction has one weight, `ωᵢ`. They add up to at most 1 on each unknown, and
    /// are the max-min fair ones: the least is as large as it can be, then the next. Where each unknown
    /// is in `c` subdomains, all are `1/c`.
    pub fn new(subdomains: Vec<Subdomain<S>>, n_dofs: usize) -> Result<Self, BuildError> {
        let mut slot_starts = vec![0];
        let mut n_slots = 0;
        for Subdomain { dofs, solver } in &subdomains {
            let (index_count, solver_n_local) = (dofs.len(), solver.n_local());
            if index_count != solver_n_local {
                return Err(BuildError::LocalDofCountMismatch {
                    index_count,
                    solver_n_local,
                });
            }
            n_slots += index_count;
            slot_starts.push(n_slots);
        }
        let overlap = Overlap::new(subdomains.iter().map(|s| &s.dofs[..]), n_dofs)?;
        Ok(Self {
            outer_capacity: Self::outer_capacity(&subdomains),
            overlap,
            slot_starts,
            n_dofs,
            subdomains,
        })
    }

    /// Total over largest subdomain work; infinite when no subdomain merits inner parallelism.
    fn outer_capacity(subdomains: &[Subdomain<S>]) -> f64 {
        let mut total = 0usize;
        let mut largest = 0;
        for subdomain in subdomains {
            let work = subdomain.solver.inner_parallelism_work_estimate();
            total = total.saturating_add(work);
            largest = largest.max(work);
        }
        if largest == 0 {
            return f64::INFINITY;
        }
        total as f64 / largest as f64
    }

    /// The subdomains, in the order their outputs are summed.
    pub fn subdomains(&self) -> &[Subdomain<S>] {
        &self.subdomains
    }

    fn n_slots(&self) -> usize {
        self.slot_starts[self.subdomains.len()]
    }

    fn check_len(&self, name: &str, len: usize) -> Result<(), SolveError> {
        let n_dofs = self.n_dofs;
        if len == n_dofs {
            return Ok(());
        }
        Err(SolveError::InvalidInput {
            context: "SchwarzPreconditioner::apply",
            message: format!("{name}.len() ({len}) != n_dofs ({n_dofs})"),
        })
    }

    /// Each local solve's budget in this pool: every thread, unless the subdomains alone already
    /// fill the pool.
    fn local_budget(&self) -> Threads {
        let threads = Threads::All.tasks();
        if self.outer_capacity < threads as f64 * Self::OUTER_CAPACITY_TARGET {
            Threads::All
        } else {
            Threads::ONE
        }
    }

    /// Each local solve's workspace for `width` columns at `threads`.
    fn workspaces(&self, width: usize, threads: Threads) -> Workspaces {
        let solvers = self.subdomains.iter().map(|s| &s.solver);
        Workspaces::new(solvers.map(|s| s.scratch(width, threads)))
    }
}

impl<S: LocalSolver> std::fmt::Debug for SchwarzPreconditioner<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SchwarzPreconditioner")
            .field("n_subdomains", &self.subdomains.len())
            .finish()
    }
}

impl<S: LocalSolver> Operator for SchwarzPreconditioner<S> {
    fn nrows(&self) -> usize {
        self.n_dofs
    }

    fn ncols(&self) -> usize {
        self.n_dofs
    }

    /// The stacked local outputs, then every local solve's workspace at the budget this pool
    /// gives it; a stack sized in any pool serves, a smaller one runs fewer tasks at once.
    fn scratch(&self, width: usize) -> StackReq {
        let pack = |(_, k)| {
            let workspaces = self.workspaces(k, self.local_budget());
            StackReq::new::<f64>(self.n_slots() * k).and(workspaces.scratch())
        };
        packs(width).map(pack).fold(StackReq::EMPTY, StackReq::or)
    }

    fn apply_with(&self, r: Pack, mut z: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        self.check_len("r", r.rows())?;
        self.check_len("z", z.rows())?;
        assert_eq!(r.width(), z.width(), "one width on both sides");
        packs(r.width()).try_for_each(
            |(first, k)| with_width!(k, K => self.apply_columns::<K>(r, z.rb_mut(), first, stack)),
        )
    }

    fn apply_adjoint_with(
        &self,
        r: Pack,
        z: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_with(r, z, stack)
    }
}

impl<S: LocalSolver> SchwarzPreconditioner<S> {
    /// `z = M⁻¹ r` on columns `first..first + K`: each subdomain writes only its own outputs and
    /// workspace.
    fn apply_columns<const K: usize>(
        &self,
        r: Pack,
        z: PackMut,
        first: usize,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let (mut outputs, stack) = stack.make_with(self.n_slots(), |_| [0.0; K]);
        let threads = self.local_budget();
        let mut workspaces = self.workspaces(K, threads);
        if !stack.can_hold(workspaces.scratch()) {
            workspaces = self.workspaces(K, Threads::ONE);
        }
        let parts = (
            Pieces::new(&mut outputs[..], &self.slot_starts),
            workspaces.carve(stack),
        );
        Threads::All.try_for_each_item(parts, |i, (out, workspace)| {
            let Subdomain { dofs, solver } = &self.subdomains[i];
            if dofs.is_empty() {
                return Ok(());
            }
            self.overlap.restrict(i, dofs, r, first, out);
            solver
                .solve_local(out.into(), threads, MemStack::new(workspace))
                .map_err(|source| SolveError::LocalSolveFailed {
                    subdomain: i,
                    source,
                })
        })?;
        self.overlap.prolongate(&outputs, z, first);
        Ok(())
    }
}
