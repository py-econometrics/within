//! Free `#[pyfunction]`s exposed via `within._within`: [`solve`] and
//! [`solve_batch`].

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray};
use pyo3::prelude::*;

use inflight::Control;
use within::{
    BatchSolveResult, BuildError, BuildWarning, Design, Effect, IntoDesign, PreconditionerInput,
    SolveResult, Solver, Step, WithinError,
};

use crate::budget::ThreadBudget;
use crate::config::{resolve_lsmr_config, resolve_precond_input, PyPreconditioner};
use crate::convert::{
    coerce_to_slice, column_refs, extract_columns, readonly_f64_1d, readonly_f64_2d,
    readonly_u32_2d, value_err, warn_c_contiguous,
};
use crate::results::{
    emit_build_warnings, run_batch, run_batch_with_warnings, run_logged, run_solve,
    run_solve_with_warnings, PyBatchSolveResult, PySolveResult,
};

/// A result whose setup and total times a one-shot call sets.
trait Timed {
    fn timed(&mut self, setup: f64, total: f64);
}

impl Timed for SolveResult {
    fn timed(&mut self, setup: f64, total: f64) {
        self.time_setup += setup;
        self.time_total = total;
    }
}

impl Timed for BatchSolveResult {
    fn timed(&mut self, setup: f64, total: f64) {
        self.time_setup += setup;
        self.time_total = total;
    }
}

/// A one-shot call as [`within::solve_with`] makes it, one `within` call with its setup and its
/// solve inside, handing back the build warnings for the caller to re-emit.
fn build_and_solve<'a, R: Timed>(
    design: impl IntoDesign<'a>,
    weights: Option<&[f64]>,
    precond: impl Into<PreconditionerInput>,
    control: Control<'_, Step>,
    solve: impl FnOnce(&Solver<'a>, Control<'_, Step>) -> Result<R, WithinError>,
) -> Result<(R, Vec<BuildWarning>), WithinError> {
    let t_start = Instant::now();
    inflight::try_run(control, Step::Call, |call| {
        let solver = call.nest(|control| Solver::new_with(design, weights, precond, control))?;
        let time_setup = t_start.elapsed().as_secs_f64();
        let mut result = call.nest(|control| solve(&solver, control))?;
        result.timed(time_setup, t_start.elapsed().as_secs_f64());
        Ok((result, solver.warnings().to_vec()))
    })
}

#[pyfunction]
#[pyo3(signature = (design, y, weights=None, options=None, preconditioner=None, threads=None, timeout=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "one per argument of the Python call"
)]
pub fn solve<'py>(
    py: Python<'py>,
    design: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyAny>>,
    preconditioner: Option<&Bound<'py, PyAny>>,
    threads: Option<isize>,
    timeout: Option<f64>,
) -> PyResult<PySolveResult> {
    let budget = ThreadBudget::new(threads)?;
    let params = resolve_lsmr_config(options)?;
    let precond = resolve_precond_input(preconditioner)?;
    let y = readonly_f64_1d("y", y)?;
    let weights = weights.map(|w| readonly_f64_1d("weights", w)).transpose()?;

    // Defer slice coercion into the released closures, so the F-contiguous path copies nothing.
    let y_arr = y.as_array();
    let w_view = weights.as_ref().map(|w| w.as_array());
    let values = y_arr.len();

    match extract_design(py, design)? {
        DesignSource::Persistent(design) => {
            run_solve_with_warnings(py, budget, timeout, values, move |control| {
                let y_cow = coerce_to_slice(&y_arr);
                let w_cow = w_view.as_ref().map(coerce_to_slice);
                build_and_solve(
                    design,
                    w_cow.as_deref(),
                    precond,
                    control,
                    |solver, control| solver.solve_with(&y_cow, &params, control),
                )
            })
        }
        DesignSource::Categories(categories) => {
            let cats = categories.as_array();
            run_solve_with_warnings(py, budget, timeout, values, move |control| {
                let y_cow = coerce_to_slice(&y_arr);
                let w_cow = w_view.as_ref().map(coerce_to_slice);
                build_and_solve(
                    cats,
                    w_cow.as_deref(),
                    precond,
                    control,
                    |solver, control| solver.solve_with(&y_cow, &params, control),
                )
            })
        }
        DesignSource::Effects(terms) => {
            run_solve_with_warnings(py, budget, timeout, values, move |control| {
                let effects: Vec<_> = terms.iter().map(|term| term.get().as_effect()).collect();
                let y_cow = coerce_to_slice(&y_arr);
                let w_cow = w_view.as_ref().map(coerce_to_slice);
                build_and_solve(
                    effects,
                    w_cow.as_deref(),
                    precond,
                    control,
                    |solver, control| solver.solve_with(&y_cow, &params, control),
                )
            })
        }
    }
}

#[pyfunction]
#[pyo3(signature = (design, Y, weights=None, options=None, preconditioner=None, threads=None, timeout=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "one per argument of the Python call"
)]
pub fn solve_batch<'py>(
    py: Python<'py>,
    design: &Bound<'py, PyAny>,
    #[allow(non_snake_case)] Y: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyAny>>,
    preconditioner: Option<&Bound<'py, PyAny>>,
    threads: Option<isize>,
    timeout: Option<f64>,
) -> PyResult<PyBatchSolveResult> {
    let budget = ThreadBudget::new(threads)?;
    let params = resolve_lsmr_config(options)?;
    let precond = resolve_precond_input(preconditioner)?;
    let y = readonly_f64_2d("Y", Y)?;
    let weights = weights.map(|w| readonly_f64_1d("weights", w)).transpose()?;

    let y_arr = y.as_array();
    let w_view = weights.as_ref().map(|w| w.as_array());
    let values = y_arr.len();

    match extract_design(py, design)? {
        DesignSource::Persistent(design) => {
            validate_batch_rows(y_arr.nrows(), design.n_obs())?;
            run_batch_with_warnings(py, budget, timeout, values, move |control| {
                let columns = extract_columns(&y_arr);
                let col_refs = column_refs(&columns);
                let w_cow = w_view.as_ref().map(coerce_to_slice);
                build_and_solve(
                    design,
                    w_cow.as_deref(),
                    precond,
                    control,
                    |solver, control| solver.solve_batch_with(&col_refs, &params, control),
                )
            })
        }
        DesignSource::Categories(categories) => {
            let cats = categories.as_array();
            validate_batch_rows(y_arr.nrows(), cats.nrows())?;
            run_batch_with_warnings(py, budget, timeout, values, move |control| {
                let columns = extract_columns(&y_arr);
                let col_refs = column_refs(&columns);
                let w_cow = w_view.as_ref().map(coerce_to_slice);
                build_and_solve(
                    cats,
                    w_cow.as_deref(),
                    precond,
                    control,
                    |solver, control| solver.solve_batch_with(&col_refs, &params, control),
                )
            })
        }
        DesignSource::Effects(terms) => {
            if let Some(first) = terms.first() {
                validate_batch_rows(y_arr.nrows(), first.get().levels.len())?;
            }
            run_batch_with_warnings(py, budget, timeout, values, move |control| {
                let effects: Vec<_> = terms.iter().map(|term| term.get().as_effect()).collect();
                let columns = extract_columns(&y_arr);
                let col_refs = column_refs(&columns);
                let w_cow = w_view.as_ref().map(coerce_to_slice);
                build_and_solve(
                    effects,
                    w_cow.as_deref(),
                    precond,
                    control,
                    |solver, control| solver.solve_batch_with(&col_refs, &params, control),
                )
            })
        }
    }
}

/// An empty batch would otherwise silently skip the per-column length check in `solve`.
fn validate_batch_rows(y_rows: usize, n_obs: usize) -> PyResult<()> {
    if y_rows != n_obs {
        return Err(value_err(format!(
            "Y has {y_rows} rows but the design has {n_obs} observations"
        )));
    }
    Ok(())
}

/// Holds its columns natively so the borrowed [`Effect`] can be rebuilt off-GIL.
#[pyclass(frozen, skip_from_py_object, module = "within._within")]
#[pyo3(name = "Effect")]
pub struct PyEffect {
    levels: Vec<u32>,
    intercept: bool,
    slopes: Vec<Vec<f64>>,
    name: Option<std::sync::Arc<str>>,
}

#[pymethods]
impl PyEffect {
    #[new]
    #[pyo3(signature = (levels, intercept, slopes=None, name=None))]
    fn new<'py>(
        py: Python<'py>,
        levels: PyReadonlyArray1<'py, u32>,
        intercept: bool,
        slopes: Option<Vec<PyReadonlyArray1<'py, f64>>>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let level_view = levels.as_array();
        let slopes = slopes.unwrap_or_default();
        let slope_views: Vec<_> = slopes.iter().map(|s| s.as_array()).collect();
        py.detach(|| -> Result<Self, BuildError> {
            let levels = level_view.to_vec();
            let slopes: Vec<Vec<f64>> = slope_views.iter().map(|s| s.to_vec()).collect();
            // Validate through the native constructor so the rules live in one place.
            Effect::new(&levels, intercept, slopes.iter().map(Vec::as_slice))?;
            Ok(Self {
                levels,
                intercept,
                slopes,
                name: name.map(Into::into),
            })
        })
        .map_err(value_err)
    }
}

impl PyEffect {
    /// Infallible: `PyEffect::new` already validated these exact columns.
    fn as_effect(&self) -> Effect<'_> {
        let effect = Effect::new(
            &self.levels,
            self.intercept,
            self.slopes.iter().map(Vec::as_slice),
        )
        .expect("PyEffect columns were validated at construction");
        match &self.name {
            Some(name) => effect.named(std::sync::Arc::clone(name)),
            None => effect,
        }
    }
}

/// A native, categorical, or effect-based design supplied at the Python boundary.
enum DesignSource<'py> {
    /// A cheap native clone of an existing persistent Python [`PyDesign`].
    Persistent(Design<'static>),
    /// An `(n_obs, n_factors)` categories matrix, borrowed from numpy.
    Categories(PyReadonlyArray2<'py, u32>),
    /// Python-owned effect terms, retained so their native buffers can be borrowed off-GIL.
    Effects(Vec<Py<PyEffect>>),
}

fn extract_design<'py>(py: Python<'_>, design: &Bound<'py, PyAny>) -> PyResult<DesignSource<'py>> {
    if let Ok(design) = design.cast::<PyDesign>() {
        return Ok(DesignSource::Persistent(design.get().as_design().clone()));
    }
    if design.cast::<PyUntypedArray>().is_ok() {
        let categories = readonly_u32_2d("design", design)?;
        warn_c_contiguous(py, &categories.as_array())?;
        return Ok(DesignSource::Categories(categories));
    }
    let effects: Vec<Py<PyEffect>> = design.extract().map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "design must be a Design, a 2-D uint32 array, or a list of Effect",
        )
    })?;
    Ok(DesignSource::Effects(effects))
}

fn extract_owned_design(
    py: Python<'_>,
    design: &Bound<'_, PyAny>,
    budget: ThreadBudget,
) -> PyResult<Design<'static>> {
    match extract_design(py, design)? {
        DesignSource::Persistent(design) => Ok(design),
        DesignSource::Categories(categories) => {
            let categories = categories.as_array();
            budget
                .run(py, || {
                    Design::from_categories(categories).map(Design::into_owned)
                })
                .map_err(value_err)
        }
        DesignSource::Effects(terms) => budget
            .run(py, || {
                let effects: Vec<_> = terms.iter().map(|term| term.get().as_effect()).collect();
                Design::new(effects).map(Design::into_owned)
            })
            .map_err(value_err),
    }
}

/// Persistent fixed-effects design with owned observation storage.
#[pyclass(frozen, skip_from_py_object, module = "within._within")]
#[pyo3(name = "Design")]
pub struct PyDesign {
    design: Design<'static>,
}

#[pymethods]
impl PyDesign {
    #[new]
    #[pyo3(signature = (design, threads=None))]
    fn new(py: Python<'_>, design: &Bound<'_, PyAny>, threads: Option<isize>) -> PyResult<Self> {
        Ok(Self {
            design: extract_owned_design(py, design, ThreadBudget::new(threads)?)?,
        })
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.design.n_obs()
    }

    #[getter]
    fn n_dofs(&self) -> usize {
        self.design.n_dofs()
    }
}

impl PyDesign {
    fn as_design(&self) -> &Design<'static> {
        &self.design
    }
}

/// Persistent solver reusing preconditioners; the factorization happens once, at construction
/// or, under `Adaptive`, at escalation.
#[pyclass(frozen, module = "within._within")]
#[pyo3(name = "Solver")]
pub struct PySolver {
    solver: Solver<'static>,
    /// How many of `solver.warnings()` have been handed to Python.
    reported_warnings: AtomicUsize,
}

#[pymethods]
impl PySolver {
    #[new]
    #[pyo3(signature = (design, weights=None, preconditioner=None, threads=None, timeout=None))]
    fn new<'py>(
        py: Python<'py>,
        design: &Bound<'py, PyAny>,
        weights: Option<&Bound<'py, PyAny>>,
        preconditioner: Option<&Bound<'py, PyAny>>,
        threads: Option<isize>,
        timeout: Option<f64>,
    ) -> PyResult<Self> {
        let budget = ThreadBudget::new(threads)?;
        let weights = weights.map(|w| readonly_f64_1d("weights", w)).transpose()?;
        let w_view = weights.as_ref().map(|w| w.as_array());
        let precond = resolve_precond_input(preconditioner)?;

        let design = extract_owned_design(py, design, budget)?;

        // Its setup reads each row once.
        let rows = design.n_obs();
        let solver = run_logged(py, budget, timeout, rows, move |control| {
            let w_cow = w_view.as_ref().map(coerce_to_slice);
            Solver::new_with(design, w_cow.as_deref(), precond, control).map_err(WithinError::from)
        })?;

        emit_build_warnings(py, solver.warnings())?;
        Ok(Self {
            reported_warnings: AtomicUsize::new(solver.warnings().len()),
            solver,
        })
    }

    /// Solve for a single response vector with the given LSMR tuning.
    #[pyo3(name = "solve", signature = (y, options=None, threads=None, timeout=None))]
    fn solve_py<'py>(
        &self,
        py: Python<'py>,
        y: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyAny>>,
        threads: Option<isize>,
        timeout: Option<f64>,
    ) -> PyResult<PySolveResult> {
        let budget = ThreadBudget::new(threads)?;
        let y = readonly_f64_1d("y", y)?;
        let y_arr = y.as_array();
        let params = resolve_lsmr_config(options)?;

        let result = run_solve(py, budget, timeout, y_arr.len(), |control| {
            self.solver
                .solve_with(&coerce_to_slice(&y_arr), &params, control)
        })?;
        self.emit_deferred_warnings(py)?;
        Ok(result)
    }

    /// `Y` is `(n_obs, k)` with one response per column.
    #[pyo3(name = "solve_batch", signature = (Y, options=None, threads=None, timeout=None))]
    fn solve_batch_py<'py>(
        &self,
        py: Python<'py>,
        #[allow(non_snake_case)] Y: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyAny>>,
        threads: Option<isize>,
        timeout: Option<f64>,
    ) -> PyResult<PyBatchSolveResult> {
        let budget = ThreadBudget::new(threads)?;
        let y = readonly_f64_2d("Y", Y)?;
        let y_arr = y.as_array();

        let n_obs = self.solver.n_obs();
        if y_arr.nrows() != n_obs {
            return Err(value_err(format!(
                "Y has {} rows but solver has {} observations",
                y_arr.nrows(),
                n_obs
            )));
        }

        let params = resolve_lsmr_config(options)?;

        let result = run_batch(py, budget, timeout, y_arr.len(), |control| {
            let columns = extract_columns(&y_arr);
            self.solver
                .solve_batch_with(&column_refs(&columns), &params, control)
        })?;
        self.emit_deferred_warnings(py)?;
        Ok(result)
    }

    /// The preconditioner in use, or ``None`` if unconfigured; picklable and reusable. Under
    /// ``Adaptive`` it is the Schwarz map once built, else the diagonal, which escalates when reused.
    #[getter]
    #[pyo3(name = "preconditioner")]
    fn preconditioner_py(&self) -> PyResult<Option<PyPreconditioner>> {
        match self.solver.preconditioner() {
            None => Ok(None),
            Some(p) => Ok(Some(PyPreconditioner::from(p.clone()))),
        }
    }

    /// Number of DOFs (coefficients) in the model.
    #[getter]
    fn n_dofs(&self) -> usize {
        self.solver.n_dofs()
    }

    /// Number of observations.
    #[getter]
    fn n_obs(&self) -> usize {
        self.solver.n_obs()
    }

    /// Whether an ``Adaptive`` solve has handed off to Schwarz; always ``False`` otherwise.
    #[getter]
    fn has_escalated(&self) -> bool {
        self.solver.has_escalated()
    }
}

impl PySolver {
    /// The Schwarz rung is built mid-solve, so the cursor hands each new warning to one caller.
    fn emit_deferred_warnings(&self, py: Python<'_>) -> PyResult<()> {
        let warnings = self.solver.warnings();
        let claimed_from = self
            .reported_warnings
            .fetch_max(warnings.len(), Ordering::AcqRel);
        if claimed_from < warnings.len() {
            emit_build_warnings(py, &warnings[claimed_from..])?;
        }
        Ok(())
    }
}
