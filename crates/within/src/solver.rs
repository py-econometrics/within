//! The solve API: the persistent [`Solver`] (caches the preconditioner across
//! multiple solves on the same design) and the one-shot [`solve`] / [`solve_batch`]
//! convenience wrappers built on top of it.

use std::time::Instant;

use ndarray::ArrayView2;
use rayon::prelude::*;
use schwarz_precond::{LsmrResult, LsmrStopReason, Operator, SolveError};

use crate::config::{LsmrOptions, PreconditionerConfig};
use crate::design::{CoefficientAddress, CoefficientLayout};
use crate::design::{Design, Effect};
use crate::precond::Preconditioner;
use crate::system::{Fit, ReducedDesign, SystemMatrix};
use crate::{BuildError, BuildWarning, WithinError};

#[cfg(test)]
mod tests;

use crate::precond::{Current, Ladder};

/// Fallible conversion into a [`Design`] for [`Solver::new`]: a categories
/// matrix (`ArrayView2<u32>`), a list of [`Effect`] terms, a pass-through
/// [`Design`], or a `&Design` whose storage the solver then shares.
pub trait IntoDesign<'a> {
    /// Build the [`Design`], validating inputs along the way.
    fn into_design(self) -> Result<Design<'a>, BuildError>;
}

impl<'a> IntoDesign<'a> for ArrayView2<'a, u32> {
    fn into_design(self) -> Result<Design<'a>, BuildError> {
        Design::from_categories(self)
    }
}

impl<'a> IntoDesign<'a> for Design<'a> {
    fn into_design(self) -> Result<Design<'a>, BuildError> {
        Ok(self)
    }
}

impl<'a> IntoDesign<'a> for &Design<'a> {
    fn into_design(self) -> Result<Design<'a>, BuildError> {
        Ok(self.clone())
    }
}

impl<'a> IntoDesign<'a> for Vec<Effect<'a>> {
    fn into_design(self) -> Result<Design<'a>, BuildError> {
        Design::new(self)
    }
}

/// Preconditioner input for [`Solver::new`].
///
/// Constructed implicitly via `From`/`Into` from any of:
/// - bare `None` — build the library default preconditioner
/// - `&PreconditionerConfig` or `Some(&PreconditionerConfig)` — build from a tuned config
/// - `PreconditionerConfig` (owned) — same as above
/// - [`Preconditioner`] (owned or `&`) — reuse a previously built (or deserialized) preconditioner
///
/// `None` resolves unambiguously because there is exactly one `From<Option<X>>`
/// impl (with `X = &PreconditionerConfig`).
pub enum PreconditionerInput {
    /// Library default: diagonal, escalating to additive Schwarz on a stall or a refuted stop.
    Default,
    /// Build from this config (`PreconditionerConfig::Off` ⇒ unpreconditioned).
    Config(PreconditionerConfig),
    /// Reuse this pre-built preconditioner (e.g. deserialized or pulled off a previous solver).
    Prebuilt(Preconditioner),
}

impl From<PreconditionerConfig> for PreconditionerInput {
    fn from(c: PreconditionerConfig) -> Self {
        Self::Config(c)
    }
}

impl From<&PreconditionerConfig> for PreconditionerInput {
    fn from(c: &PreconditionerConfig) -> Self {
        Self::Config(c.clone())
    }
}

impl From<Option<&PreconditionerConfig>> for PreconditionerInput {
    fn from(opt: Option<&PreconditionerConfig>) -> Self {
        opt.map_or(Self::Default, |c| Self::Config(c.clone()))
    }
}

impl From<Preconditioner> for PreconditionerInput {
    fn from(p: Preconditioner) -> Self {
        Self::Prebuilt(p)
    }
}

impl From<&Preconditioner> for PreconditionerInput {
    /// Reuse by reference; clone is O(1).
    fn from(p: &Preconditioner) -> Self {
        Self::Prebuilt(p.clone())
    }
}

/// Common solve output for all orchestration entry points.
#[derive(Debug, Clone)]
#[must_use]
pub struct SolveResult {
    /// Fixed-effect coefficients (length = total DOFs across all factors).
    ///
    /// Term-major by compact level position `p`: coefficient column `c` sits at
    /// `term_offset + c * n_levels + p`, with columns ordered
    /// `[intercept?, slopes…]`. Use [`SolveResult::layout`] to translate caller
    /// labels to these slots. Slots for unidentified directions hold the
    /// minimal-norm value `0`, never NaN; see [`SolveResult::unidentified`].
    pub x: Vec<f64>,
    /// Per-level directions the data cannot identify.
    pub unidentified: Vec<CoefficientAddress>,
    /// Non-fatal build warnings (see [`Solver::warnings`]).
    pub warnings: Vec<BuildWarning>,
    /// Address ↔ flat-`x`-index translation for this design's coefficients.
    pub layout: CoefficientLayout,
    /// Demeaned response: `y - D x` (length = n_obs), in caller order.
    ///
    /// Invariant: any per-observation field added here must be translated
    /// back from internal order via `RowOrder::permute_out` before being
    /// stored, or it leaks the locality-sorted row order to the caller.
    pub demeaned: Vec<f64>,
    /// Whether the solve stopped certified: a measured `‖r‖ ≤ tol·‖b‖`, or a measured backward
    /// error `‖A_rᵀr‖ / (ν‖r‖) ≤ tol` with `ν ≤ ‖A_r‖₂` (how-it-works 5.3); or it had nothing to
    /// do (a zero right-hand side, or a start its audit certifies). `false` at `maxiter` and on a
    /// stop its audits refuted, however small [`residual`](Self::residual) reads.
    pub converged: bool,
    /// Number of LSMR iterations used (summed across both rungs when escalated).
    pub iterations: usize,
    /// Relative normal-equation residual `‖Âᵀr‖ / ‖Âᵀb‖` of the system LSMR iterates on, the
    /// largest term partialled out (see the glossary's system matrix), with `Â = A_r (M⁻¹)^{1/2}`
    /// under a preconditioner: usually the LSMR recurrence's estimate (Fong & Saunders), free at
    /// every iteration; after a final refuted audit, that quantity measured; at a start with no
    /// gradient in the metric, the unpreconditioned `‖A_rᵀr‖ / ‖A_rᵀb‖`, measured. NaN where no
    /// relative value exists (a measured `‖r‖` not finite, or a zero `A_rᵀb` there). It is not the certified quantity and bounds it in neither
    /// direction; in the `M⁻¹` metric it can differ from the unpreconditioned value by large
    /// factors (how-it-works 5.1, 5.6). [`converged`](Self::converged) says
    /// whether the tolerance was met.
    pub residual: f64,
    /// Wall-clock time for the entire solve (setup + LSMR), in seconds.
    pub time_total: f64,
    /// Setup seconds in this call: RHS gather, deferred Adaptive build, `Solver::new` via [`solve`].
    pub time_setup: f64,
    /// Wall-clock time for the LSMR solve phase, in seconds.
    pub time_solve: f64,
}

/// Result of a batch solve across multiple RHS vectors.
#[derive(Debug, Clone)]
pub struct BatchSolveResult {
    /// All coefficient vectors concatenated (length = n_dofs * n_rhs), each
    /// block laid out as in [`SolveResult::x`].
    ///
    /// Slots for unidentified directions hold the minimal-norm value `0`,
    /// never NaN; see [`BatchSolveResult::unidentified`].
    pub x: Vec<f64>,
    /// Per-level directions the data cannot identify, shared across all RHS:
    /// identification depends only on the design and weights, never on `y`.
    pub unidentified: Vec<CoefficientAddress>,
    /// Non-fatal build warnings, shared across all RHS; see [`SolveResult::warnings`].
    pub warnings: Vec<BuildWarning>,
    /// Address ↔ flat-`x`-index translation for this design's coefficients.
    pub layout: CoefficientLayout,
    /// All demeaned responses concatenated (length = n_obs * n_rhs).
    pub demeaned: Vec<f64>,
    /// Per-RHS certified stops; see [`SolveResult::converged`].
    pub converged: Vec<bool>,
    /// Per-RHS iteration counts.
    pub iterations: Vec<usize>,
    /// Per-RHS relative normal-equation residual, usually the recurrence's estimate; see
    /// [`SolveResult::residual`] for the exits that report a measured value.
    pub residual: Vec<f64>,
    /// Per-RHS solve times in seconds.
    pub time_solve: Vec<f64>,
    /// Setup seconds in this call: deferred Adaptive build, `Solver::new` via [`solve_batch`]; else 0.
    pub time_setup: f64,
    /// Total wall-clock time for the entire batch (setup + all solves), in seconds.
    pub time_total: f64,
    /// Number of coefficients per RHS (columns of the underlying design).
    pub n_dofs: usize,
    /// Number of observations (rows of the underlying design).
    pub n_obs: usize,
}

impl BatchSolveResult {
    /// Coefficient vector for the `i`-th RHS.
    pub fn x(&self, i: usize) -> &[f64] {
        &self.x[i * self.n_dofs..(i + 1) * self.n_dofs]
    }
    /// Demeaned response for the `i`-th RHS.
    pub fn demeaned(&self, i: usize) -> &[f64] {
        &self.demeaned[i * self.n_obs..(i + 1) * self.n_obs]
    }
}

/// Persistent solver that owns its preconditioner for reuse across multiple solves.
///
/// Build once with [`Solver::new`], then call [`Solver::solve`] or
/// [`Solver::solve_batch`] repeatedly with different RHS vectors. The expensive
/// preconditioner factorization happens at construction time, except under
/// [`PreconditionerConfig::Adaptive`], which defers it to the first solve that climbs;
/// LSMR tuning ([`LsmrOptions`]) is supplied per call.
///
/// Ownership: each observation column is borrowed or owned independently
/// (`Cow`); a solver that outlives its inputs — e.g. one returned across the
/// Python boundary — uses owned columns.
pub struct Solver<'a> {
    /// `D̃ = D·R` for this solver's weights, `e` eliminated.
    design: ReducedDesign<'a>,
    ladder: Ladder,
}

impl std::fmt::Debug for Solver<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Solver")
            .field("n_obs", &self.design.n_obs())
            .field("n_dofs", &self.design.layout().n_dofs())
            .field("has_weights", &self.design.is_weighted())
            .field("has_preconditioner", &self.preconditioner().is_some())
            .field("has_escalated", &self.has_escalated())
            .finish()
    }
}

/// Seconds one RHS spent being prepared, building rungs it was first to climb to, and in LSMR.
#[derive(Clone, Copy, Default)]
struct Seconds {
    /// Validation, gather and weighting recur per solve, so they count as setup.
    prepare: f64,
    build: f64,
    lsmr: f64,
}

/// Per-RHS output shared by [`Solver::solve`] and [`Solver::solve_batch`].
///
/// The shared fields (`layout`, `warnings`, `unidentified`) are identical
/// across RHS, so the batch path attaches them once instead of cloning them per
/// RHS as it would if each worker returned a full [`SolveResult`].
struct RhsSolution {
    fit: Fit,
    converged: bool,
    iterations: usize,
    residual: f64,
    seconds: Seconds,
}

/// `‖Aᵀr‖ / ‖b‖` measured at `r = b − A x`; `∞` where it is not finite, so any other iterate beats it.
/// `‖r‖` cannot rank two refuted iterates: rounding can take it below the optimum's.
fn measured_gradient(
    a: &SystemMatrix<'_>,
    b: &[f64],
    result: &LsmrResult,
) -> Result<f64, SolveError> {
    let mut r = vec![0.0; b.len()];
    a.apply(&result.x, &mut r)?;
    // The adjoint wants a vector near unit norm.
    let scale = match result.residual_norm {
        norm if norm > 0.0 && norm.is_finite() => norm,
        _ => 1.0,
    };
    for (r, b) in r.iter_mut().zip(b) {
        *r = (b - *r) / scale;
    }
    let mut gradient = vec![0.0; result.x.len()];
    a.apply_adjoint(&r, &mut gradient)?;
    // `hypot`: under tiny weights the squares would underflow.
    let norm = |v: &[f64]| v.iter().fold(0.0, |norm: f64, v| norm.hypot(*v));
    let measured = norm(&gradient) * (scale / norm(b));
    Ok(if measured.is_finite() {
        measured
    } else {
        f64::INFINITY
    })
}

impl<'a> Solver<'a> {
    /// One RHS up the ladder from `rung`: a stall resumes it from its iterate on the rung above, a
    /// refuted stop starts it cold there.
    fn climb<'s>(
        &'s self,
        mut rung: Current<'s>,
        y: &[f64],
        lsmr: &LsmrOptions,
    ) -> Result<RhsSolution, WithinError> {
        let started = Instant::now();
        let rhs = self.design.response(y)?;
        let mut seconds = Seconds {
            prepare: started.elapsed().as_secs_f64(),
            ..Seconds::default()
        };
        // The whole ladder shares the caller's budget.
        let mut x: Option<Vec<f64>> = None;
        let mut refuted: Option<LsmrResult> = None;
        let mut spent = 0;
        let a = SystemMatrix::new(&self.design);
        let result = loop {
            let started = Instant::now();
            let result = rung.run(&a, rhs.rhs(), lsmr, spent, x.as_deref())?;
            seconds.lsmr += started.elapsed().as_secs_f64();
            spent += result.iterations;
            let stalled = result.stop_reason == LsmrStopReason::Escalated;
            let is_refuted = result.stop_reason == LsmrStopReason::FalseConvergence
                && rung.hands_off()
                && spent < lsmr.maxiter;
            if !stalled && !is_refuted {
                break result;
            }
            let (above, built) = self.ladder.above(&self.design, &rung)?;
            seconds.build += built.as_secs_f64();
            // Schwarz found nothing to act on: a cold rerun would only repeat the refuted stop.
            if is_refuted && above.is_on_rung_of(&rung) {
                break result;
            }
            rung = above;
            if stalled {
                x = Some(result.x);
            } else {
                // LSMR's own restarts from a refuted iterate already failed: start over instead.
                x = None;
                refuted = Some(result);
            }
        };
        // Neither certified: a rung cut off by `maxiter` may be worse than the one below it.
        let result = match refuted {
            Some(below) if !result.converged() => {
                let started = Instant::now();
                let improves = measured_gradient(&a, rhs.rhs(), &result)?
                    <= measured_gradient(&a, rhs.rhs(), &below)?;
                seconds.lsmr += started.elapsed().as_secs_f64();
                if improves {
                    result
                } else {
                    below
                }
            }
            _ => result,
        };
        let converged = result.converged();
        let LsmrResult {
            x,
            true_residual,
            normal_eq_residual,
            ..
        } = result;
        Ok(RhsSolution {
            fit: rhs.fit(x, true_residual),
            converged,
            iterations: spent,
            // Usually the recurrence's estimate, at no extra cost; a measured value on the
            // `α₁ = 0` and final refuted-audit exits, NaN without one. See
            // `SolveResult::residual`.
            residual: normal_eq_residual,
            seconds,
        })
    }

    /// Every RHS climbs on its own from the rung the call starts on; each rung is built once.
    fn solve_all(
        &self,
        ys: &[&[f64]],
        lsmr: &LsmrOptions,
    ) -> Result<Vec<RhsSolution>, WithinError> {
        // Read once: a column must not start on a rung a sibling built during this call.
        let start = self.ladder.current()?;
        ys.par_iter().map(|&y| self.climb(start, y, lsmr)).collect()
    }

    /// Construct a solver.
    ///
    /// `design` accepts raw categories (`ArrayView2<u32>`), a pre-built
    /// [`Design`], or `&Design` to share one design across solvers (its levels
    /// are shared; owned slope columns are copied). `preconditioner` accepts:
    /// - `None` — build the library default preconditioner
    /// - `&PreconditionerConfig` / `Some(&PreconditionerConfig)` — build from a
    ///   [`PreconditionerConfig`] variant
    /// - [`Preconditioner`] or `&Preconditioner` — reuse a previously built one
    ///
    /// `weights` is `None` for an unweighted solve. Supplied weights are validated
    /// in caller observation order, then retained internally only as `√w` in the
    /// design's internal observation order.
    ///
    /// LSMR tuning ([`LsmrOptions`]) is supplied per call to [`Solver::solve`] /
    /// [`Solver::solve_batch`], not at construction; preconditioner factorization
    /// state is the only expensive thing built here.
    pub fn new(
        design: impl IntoDesign<'a>,
        weights: Option<&[f64]>,
        preconditioner: impl Into<PreconditionerInput>,
    ) -> Result<Self, BuildError> {
        // Orthogonalize the slope columns (if any) and eliminate `e` before the preconditioner
        // reads them.
        let design = design.into_design()?.reduce(weights)?;
        let ladder = match preconditioner.into() {
            PreconditionerInput::Default => Ladder::new(&design, PreconditionerConfig::default())?,
            PreconditionerInput::Config(c) => Ladder::new(&design, c)?,
            PreconditionerInput::Prebuilt(p) => Ladder::resume(&design, p)?,
        };
        Ok(Self { design, ladder })
    }

    /// Non-fatal events from the preconditioner build; a reused pre-built preconditioner
    /// contributes none (its own were reported when built). An Adaptive solver reports its
    /// deferred build's once a solve escalates.
    pub fn warnings(&self) -> &[BuildWarning] {
        self.ladder.warnings()
    }

    /// Whether an [`Adaptive`](crate::PreconditionerConfig::Adaptive) solve has built Schwarz.
    pub fn has_escalated(&self) -> bool {
        self.ladder.has_escalated()
    }

    /// Per-level directions the data cannot identify, shared across all RHS:
    /// identification depends only on the design and weights, never on `y`.
    fn unidentified(&self) -> Vec<CoefficientAddress> {
        self.design
            .unidentified()
            .map(|position| self.design.layout().caller_address(position))
            .collect()
    }

    /// Solve for a single RHS vector with the given LSMR tuning.
    pub fn solve<'o>(
        &self,
        y: &[f64],
        lsmr: impl Into<Option<&'o LsmrOptions>>,
    ) -> Result<SolveResult, WithinError> {
        let default = LsmrOptions::default();
        let lsmr = lsmr.into().unwrap_or(&default);

        let t_start = Instant::now();
        let solutions = self.solve_all(&[y], lsmr)?;
        let solution = solutions
            .into_iter()
            .next()
            .expect("one RHS yields one solution");

        Ok(SolveResult {
            x: solution.fit.x,
            unidentified: self.unidentified(),
            // Read after solving so a deferred Adaptive build's warnings are included.
            warnings: self.warnings().to_vec(),
            layout: self.design.layout().clone(),
            demeaned: solution.fit.demeaned,
            converged: solution.converged,
            iterations: solution.iterations,
            residual: solution.residual,
            time_total: t_start.elapsed().as_secs_f64(),
            // A deferred Schwarz build happens between two runs: it is setup, not solve.
            time_setup: solution.seconds.prepare + solution.seconds.build,
            time_solve: solution.seconds.lsmr,
        })
    }

    /// Solve for multiple RHS vectors in parallel.
    pub fn solve_batch<'o>(
        &self,
        ys: &[&[f64]],
        lsmr: impl Into<Option<&'o LsmrOptions>>,
    ) -> Result<BatchSolveResult, WithinError> {
        let t_start = Instant::now();
        let default = LsmrOptions::default();
        let lsmr = lsmr.into().unwrap_or(&default);
        let n_rhs = ys.len();

        let solutions = self.solve_all(ys, lsmr)?;
        let build_secs = solutions.iter().map(|s| s.seconds.build).sum();

        let mut x = Vec::with_capacity(self.design.layout().n_dofs() * n_rhs);
        let mut demeaned = Vec::with_capacity(self.design.n_obs() * n_rhs);
        let mut converged = Vec::with_capacity(n_rhs);
        let mut iterations = Vec::with_capacity(n_rhs);
        let mut residual = Vec::with_capacity(n_rhs);
        let mut time_solve = Vec::with_capacity(n_rhs);

        for solution in solutions {
            x.extend_from_slice(&solution.fit.x);
            demeaned.extend_from_slice(&solution.fit.demeaned);
            converged.push(solution.converged);
            iterations.push(solution.iterations);
            residual.push(solution.residual);
            time_solve.push(solution.seconds.lsmr);
        }

        Ok(BatchSolveResult {
            x,
            unidentified: self.unidentified(),
            // Read after solving so a deferred Adaptive build's warnings are included.
            warnings: self.warnings().to_vec(),
            layout: self.design.layout().clone(),
            demeaned,
            converged,
            iterations,
            residual,
            time_solve,
            // The deferred build is the batch's only setup, so this is zero when it built nothing.
            time_setup: build_secs,
            time_total: t_start.elapsed().as_secs_f64(),
            n_dofs: self.design.layout().n_dofs(),
            n_obs: self.design.n_obs(),
        })
    }

    /// Access the preconditioner (for serialization or reuse across solvers).
    /// Under Adaptive: the Schwarz map once built, otherwise the diagonal, which escalates when reused.
    pub fn preconditioner(&self) -> Option<&Preconditioner> {
        self.ladder.preconditioner()
    }

    /// Number of DOFs (coefficients).
    pub fn n_dofs(&self) -> usize {
        self.design.layout().n_dofs()
    }

    /// Number of observations.
    pub fn n_obs(&self) -> usize {
        self.design.n_obs()
    }
}

/// Solve fixed-effects least squares for a design input.
///
/// `design` is anything implementing [`IntoDesign`]: an observation-major
/// `(n_obs, n_factors)` categories array (arbitrary `u32` labels per factor,
/// compacted internally), a list of [`Effect`] terms, or an owned or borrowed
/// [`Design`].
/// `y` is the response vector (length = n_obs).
///
/// Zero-copy for F-order category arrays with labels `0..n_levels` whose dominant
/// factor is already sorted. Label compaction copies a factor's column at ingest;
/// the locality sort copies every column once more.
///
/// `preconditioner` accepts the same input shapes as [`Solver::new`]:
/// `None`, a [`crate::PreconditionerConfig`] by reference or value, an owned
/// [`crate::Preconditioner`], or a `&Preconditioner` for amortized reuse.
///
/// This is a convenience wrapper around [`Solver::new`] + [`Solver::solve`].
pub fn solve<'a, 'o>(
    design: impl IntoDesign<'a>,
    y: &[f64],
    weights: Option<&[f64]>,
    lsmr: impl Into<Option<&'o LsmrOptions>>,
    preconditioner: impl Into<PreconditionerInput>,
) -> Result<SolveResult, WithinError> {
    let t_start = Instant::now();
    let solver = Solver::new(design, weights, preconditioner)?;
    let time_setup = t_start.elapsed().as_secs_f64();
    let mut result = solver.solve(y, lsmr)?;
    // Include solver construction (preconditioner build) in setup time
    result.time_setup += time_setup;
    result.time_total = t_start.elapsed().as_secs_f64();
    Ok(result)
}

/// Solve fixed-effects least squares for multiple response vectors.
///
/// Same as [`solve`] but solves all RHS vectors in parallel (via rayon),
/// reusing the preconditioner across all solves.
pub fn solve_batch<'a, 'o>(
    design: impl IntoDesign<'a>,
    ys: &[&[f64]],
    weights: Option<&[f64]>,
    lsmr: impl Into<Option<&'o LsmrOptions>>,
    preconditioner: impl Into<PreconditionerInput>,
) -> Result<BatchSolveResult, WithinError> {
    let t_start = Instant::now();
    let solver = Solver::new(design, weights, preconditioner)?;
    let time_setup = t_start.elapsed().as_secs_f64();
    let mut result = solver.solve_batch(ys, lsmr)?;
    result.time_setup += time_setup;
    result.time_total = t_start.elapsed().as_secs_f64();
    Ok(result)
}
