//! Free `#[pyfunction]`s exposed via `within._within`: [`solve`] and
//! [`solve_batch`].

use std::sync::atomic::{AtomicUsize, Ordering};

use numpy::ndarray::ArrayView2;
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray};
use pyo3::prelude::*;

use within::{BuildError, Check, Design, Effect, IntoDesign, Solver, WithinError};

use crate::budget::ThreadBudget;
use crate::config::{resolve_lsmr_config, resolve_precond_input, PyPreconditioner};
use crate::control::PyControl;
use crate::convert::{
    coerce_to_slice, column_refs, extract_columns, readonly_f64_1d, readonly_f64_2d,
    readonly_u32_2d, value_err, warn_c_contiguous,
};
use crate::results::{
    emit_build_warnings, into_py_batch_result, into_py_result, run_logged, solve_size,
    PyBatchSolveResult, PySolveResult,
};

#[pyfunction]
#[pyo3(signature = (design, y, weights=None, options=None, preconditioner=None, threads=None, control=None))]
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
    control: Option<&Bound<'py, PyControl>>,
) -> PyResult<PySolveResult> {
    let budget = ThreadBudget::new(threads)?;
    let params = resolve_lsmr_config(options)?;
    let precond = resolve_precond_input(preconditioner)?;
    let y = readonly_f64_1d("y", y)?;
    let weights = weights.map(|w| readonly_f64_1d("weights", w)).transpose()?;

    // Defer slice coercion into the released closure, so the F-contiguous path copies nothing.
    let y_arr = y.as_array();
    let w_view = weights.as_ref().map(|w| w.as_array());
    let source = extract_design(py, design)?;
    let design = source.input();
    let result = run_logged(
        py,
        budget,
        control.map(Bound::get),
        solve_size(y_arr.len(), params.maxiter),
        move |control| {
            let w_cow = w_view.as_ref().map(coerce_to_slice);
            within::solve_with(
                design,
                &coerce_to_slice(&y_arr),
                w_cow.as_deref(),
                &params,
                precond,
                control,
            )
        },
    )?;
    emit_build_warnings(py, &result.warnings)?;
    Ok(into_py_result(py, result))
}

#[pyfunction]
#[pyo3(signature = (design, Y, weights=None, options=None, preconditioner=None, threads=None, control=None))]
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
    control: Option<&Bound<'py, PyControl>>,
) -> PyResult<PyBatchSolveResult> {
    let budget = ThreadBudget::new(threads)?;
    let params = resolve_lsmr_config(options)?;
    let precond = resolve_precond_input(preconditioner)?;
    let y = readonly_f64_2d("Y", Y)?;
    let weights = weights.map(|w| readonly_f64_1d("weights", w)).transpose()?;

    let y_arr = y.as_array();
    let w_view = weights.as_ref().map(|w| w.as_array());
    let values = y_arr.len();

    let source = extract_design(py, design)?;
    let design = source.input();
    if let Some(n_obs) = design.n_obs() {
        validate_batch_rows(y_arr.nrows(), n_obs)?;
    }
    let result = run_logged(
        py,
        budget,
        control.map(Bound::get),
        solve_size(values, params.maxiter),
        move |control| {
            let columns = extract_columns(&y_arr);
            let w_cow = w_view.as_ref().map(coerce_to_slice);
            within::solve_batch_with(
                design,
                &column_refs(&columns),
                w_cow.as_deref(),
                &params,
                precond,
                control,
            )
        },
    )?;
    emit_build_warnings(py, &result.warnings)?;
    into_py_batch_result(py, result)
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
#[pyclass(frozen, module = "within._within")]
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
    /// An existing design, referenced because a native clone copies its slopes.
    Persistent(Py<PyDesign>),
    /// An `(n_obs, n_factors)` categories matrix, borrowed from numpy.
    Categories(PyReadonlyArray2<'py, u32>),
    /// Python-owned effect terms, retained so their native buffers can be borrowed off-GIL.
    Effects(Vec<Py<PyEffect>>),
}

/// A [`DesignSource`] borrowed for a call detached from the interpreter.
enum DesignInput<'a> {
    Persistent(&'a Design<'static>),
    Categories(ArrayView2<'a, u32>),
    Effects(&'a [Py<PyEffect>]),
}

impl DesignSource<'_> {
    fn input(&self) -> DesignInput<'_> {
        match self {
            Self::Persistent(design) => DesignInput::Persistent(design.get().as_design()),
            Self::Categories(categories) => DesignInput::Categories(categories.as_array()),
            Self::Effects(terms) => DesignInput::Effects(terms),
        }
    }
}

impl DesignInput<'_> {
    /// `None` without a term, which the build refuses.
    fn n_obs(&self) -> Option<usize> {
        match self {
            Self::Persistent(design) => Some(design.n_obs()),
            Self::Categories(categories) => Some(categories.nrows()),
            Self::Effects(terms) => terms.first().map(|term| term.get().levels.len()),
        }
    }
}

impl<'a> IntoDesign<'a> for DesignInput<'a> {
    fn into_design(self, check: Check<'_>) -> Result<Design<'a>, BuildError> {
        match self {
            Self::Persistent(design) => Ok(design.clone()),
            Self::Categories(categories) => categories.into_design(check),
            Self::Effects(terms) => {
                let effects = terms.iter().map(|term| term.get().as_effect());
                effects.collect::<Vec<_>>().into_design(check)
            }
        }
    }
}

/// The design with storage of its own, which outlives the call.
struct Owned<'a>(DesignInput<'a>);

impl IntoDesign<'static> for Owned<'_> {
    fn into_design(self, check: Check<'_>) -> Result<Design<'static>, BuildError> {
        match self.0 {
            // Shares its levels, which `into_owned` would copy.
            DesignInput::Persistent(design) => Ok(design.clone()),
            design => {
                let design = design.into_design(check)?;
                check()?;
                Ok(design.into_owned())
            }
        }
    }
}

fn extract_design<'py>(py: Python<'_>, design: &Bound<'py, PyAny>) -> PyResult<DesignSource<'py>> {
    if let Ok(design) = design.cast::<PyDesign>() {
        return Ok(DesignSource::Persistent(design.clone().unbind()));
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
    let source = extract_design(py, design)?;
    let design = source.input();
    budget
        .run(py, || Owned(design).into_design(&|| Ok(())))
        .map_err(value_err)
}

/// Persistent fixed-effects design with owned observation storage.
#[pyclass(frozen, module = "within._within")]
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
    #[pyo3(signature = (design, weights=None, preconditioner=None, threads=None, control=None))]
    fn new<'py>(
        py: Python<'py>,
        design: &Bound<'py, PyAny>,
        weights: Option<&Bound<'py, PyAny>>,
        preconditioner: Option<&Bound<'py, PyAny>>,
        threads: Option<isize>,
        control: Option<&Bound<'py, PyControl>>,
    ) -> PyResult<Self> {
        let budget = ThreadBudget::new(threads)?;
        let weights = weights.map(|w| readonly_f64_1d("weights", w)).transpose()?;
        let w_view = weights.as_ref().map(|w| w.as_array());
        let precond = resolve_precond_input(preconditioner)?;

        let source = extract_design(py, design)?;
        let design = source.input();

        // Its setup reads each row once.
        let rows = design.n_obs().unwrap_or(0);
        let solver = run_logged(py, budget, control.map(Bound::get), rows, move |control| {
            let w_cow = w_view.as_ref().map(coerce_to_slice);
            Solver::new_with(Owned(design), w_cow.as_deref(), precond, control)
                .map_err(WithinError::from)
        })?;

        emit_build_warnings(py, solver.warnings())?;
        Ok(Self {
            reported_warnings: AtomicUsize::new(solver.warnings().len()),
            solver,
        })
    }

    /// Solve for a single response vector with the given LSMR tuning.
    #[pyo3(name = "solve", signature = (y, options=None, threads=None, control=None))]
    fn solve_py<'py>(
        &self,
        py: Python<'py>,
        y: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyAny>>,
        threads: Option<isize>,
        control: Option<&Bound<'py, PyControl>>,
    ) -> PyResult<PySolveResult> {
        let budget = ThreadBudget::new(threads)?;
        let y = readonly_f64_1d("y", y)?;
        let y_arr = y.as_array();
        let params = resolve_lsmr_config(options)?;

        let result = run_logged(
            py,
            budget,
            control.map(Bound::get),
            solve_size(y_arr.len(), params.maxiter),
            |control| {
                self.solver
                    .solve_with(&coerce_to_slice(&y_arr), &params, control)
            },
        )?;
        self.emit_deferred_warnings(py)?;
        Ok(into_py_result(py, result))
    }

    /// `Y` is `(n_obs, k)` with one response per column.
    #[pyo3(name = "solve_batch", signature = (Y, options=None, threads=None, control=None))]
    fn solve_batch_py<'py>(
        &self,
        py: Python<'py>,
        #[allow(non_snake_case)] Y: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyAny>>,
        threads: Option<isize>,
        control: Option<&Bound<'py, PyControl>>,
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

        let result = run_logged(
            py,
            budget,
            control.map(Bound::get),
            solve_size(y_arr.len(), params.maxiter),
            |control| {
                let columns = extract_columns(&y_arr);
                self.solver
                    .solve_batch_with(&column_refs(&columns), &params, control)
            },
        )?;
        self.emit_deferred_warnings(py)?;
        into_py_batch_result(py, result)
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
