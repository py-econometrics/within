//! PyO3 result wrapper classes and native-to-Python result conversions.

use std::ffi::CString;

use numpy::ndarray::{Array2, ShapeBuilder};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyIndexError, PyUserWarning};
use pyo3::prelude::*;

use within::{
    BatchSolveResult, BuildWarning, Channel, CoefficientAddress, CoefficientLayout, SolveResult,
};

use crate::budget::ThreadBudget;
use crate::convert::{value_err, IntoPyErr};

#[pyclass(module = "within._within")]
#[pyo3(name = "SolveResult")]
pub struct PySolveResult {
    #[pyo3(get)]
    pub x: Py<numpy::PyArray1<f64>>,
    #[pyo3(get)]
    pub unidentified: Vec<PyUnidentifiedDirection>,
    #[pyo3(get)]
    pub layout: PyCoefficientLayout,
    #[pyo3(get)]
    pub demeaned: Py<numpy::PyArray1<f64>>,
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub iterations: usize,
    #[pyo3(get)]
    pub residual: f64,
    #[pyo3(get)]
    pub time_total: f64,
    #[pyo3(get)]
    pub time_setup: f64,
    #[pyo3(get)]
    pub time_solve: f64,
}

#[pyclass(module = "within._within")]
#[pyo3(name = "BatchSolveResult")]
pub struct PyBatchSolveResult {
    #[pyo3(get)]
    pub x: Py<numpy::PyArray2<f64>>,
    #[pyo3(get)]
    pub unidentified: Vec<PyUnidentifiedDirection>,
    #[pyo3(get)]
    pub layout: PyCoefficientLayout,
    #[pyo3(get)]
    pub demeaned: Py<numpy::PyArray2<f64>>,
    #[pyo3(get)]
    pub converged: Vec<bool>,
    #[pyo3(get)]
    pub iterations: Vec<usize>,
    #[pyo3(get)]
    pub residual: Vec<f64>,
    #[pyo3(get)]
    pub time_solve: Vec<f64>,
    #[pyo3(get)]
    pub time_setup: f64,
    #[pyo3(get)]
    pub time_total: f64,
}

/// A per-level design direction the data cannot identify.
#[pyclass(frozen, eq, hash, skip_from_py_object, module = "within._within")]
#[pyo3(name = "UnidentifiedDirection")]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyUnidentifiedDirection {
    #[pyo3(get)]
    pub term: usize,
    #[pyo3(get)]
    pub level: u32,
    #[pyo3(get)]
    pub column: usize,
}

#[pymethods]
impl PyUnidentifiedDirection {
    fn __repr__(&self) -> String {
        format!(
            "UnidentifiedDirection(term={}, level={}, column={})",
            self.term, self.level, self.column
        )
    }
}

/// Translates a ``(term, level, column)`` address to its flat ``SolveResult.x`` index.
#[pyclass(frozen, skip_from_py_object, module = "within._within")]
#[pyo3(name = "CoefficientLayout")]
#[derive(Clone)]
pub struct PyCoefficientLayout {
    inner: CoefficientLayout,
}

#[pymethods]
impl PyCoefficientLayout {
    fn n_dofs(&self) -> usize {
        self.inner.n_dofs()
    }

    fn n_terms(&self) -> usize {
        self.inner.n_terms()
    }

    fn n_levels(&self, term: usize) -> PyResult<usize> {
        self.inner.n_levels(term).ok_or_else(|| self.term_oob(term))
    }

    fn n_columns(&self, term: usize) -> PyResult<usize> {
        self.inner
            .n_columns(term)
            .ok_or_else(|| self.term_oob(term))
    }

    fn index(&self, term: usize, level: u32, column: usize) -> PyResult<usize> {
        let at = CoefficientAddress {
            channel: Channel { term, column },
            level,
        };
        self.inner.index(at).ok_or_else(|| {
            PyIndexError::new_err(format!(
                "coefficient address (term={term}, level={level}, column={column}) out of range"
            ))
        })
    }

    fn address(&self, index: usize) -> PyResult<(usize, u32, usize)> {
        self.inner
            .address(index)
            .map(|at| (at.channel.term, at.level, at.channel.column))
            .ok_or_else(|| {
                PyIndexError::new_err(format!(
                    "x index {index} out of range (n_dofs={})",
                    self.inner.n_dofs()
                ))
            })
    }

    fn __repr__(&self) -> String {
        format!(
            "CoefficientLayout(n_terms={}, n_dofs={})",
            self.inner.n_terms(),
            self.inner.n_dofs()
        )
    }
}

impl PyCoefficientLayout {
    fn term_oob(&self, term: usize) -> PyErr {
        PyIndexError::new_err(format!(
            "term {term} out of range (n_terms={})",
            self.inner.n_terms()
        ))
    }
}

pub(crate) fn into_py_result(py: Python<'_>, result: SolveResult) -> PySolveResult {
    PySolveResult {
        x: result.x.into_pyarray(py).unbind(),
        unidentified: result
            .unidentified
            .iter()
            .map(|u| PyUnidentifiedDirection {
                term: u.channel.term,
                level: u.level,
                column: u.channel.column,
            })
            .collect(),
        layout: PyCoefficientLayout {
            inner: result.layout,
        },
        demeaned: result.demeaned.into_pyarray(py).unbind(),
        converged: result.converged,
        iterations: result.iterations,
        residual: result.residual,
        time_total: result.time_total,
        time_setup: result.time_setup,
        time_solve: result.time_solve,
    }
}

pub(crate) fn into_py_batch_result(
    py: Python<'_>,
    result: within::BatchSolveResult,
) -> PyResult<PyBatchSolveResult> {
    let n_rhs = result.converged.len();

    // Source dimensions from the result, so empty batches stay well-shaped at `(n_dofs, 0)`.
    let x = Array2::from_shape_vec((result.n_dofs, n_rhs).f(), result.x).map_err(value_err)?;
    let demeaned =
        Array2::from_shape_vec((result.n_obs, n_rhs).f(), result.demeaned).map_err(value_err)?;

    Ok(PyBatchSolveResult {
        x: x.into_pyarray(py).unbind(),
        unidentified: result
            .unidentified
            .iter()
            .map(|u| PyUnidentifiedDirection {
                term: u.channel.term,
                level: u.level,
                column: u.channel.column,
            })
            .collect(),
        layout: PyCoefficientLayout {
            inner: result.layout,
        },
        demeaned: demeaned.into_pyarray(py).unbind(),
        converged: result.converged,
        iterations: result.iterations,
        residual: result.residual,
        time_solve: result.time_solve,
        time_setup: result.time_setup,
        time_total: result.time_total,
    })
}

/// Response values (rows × columns) past which a call runs beside the main thread, where a signal
/// interrupts it. Measured, two terms, one column, one thread: that thread costs 25–30 µs a call,
/// 50% of a call at 1000 rows, 1.6% at 30,000, 0.5% at 100,000; below this, a signal waits for the
/// call's end.
const BESIDE_ABOVE: usize = 1 << 15;

/// Run native work on `values` response values with the GIL released, on the call's thread budget.
/// The log goes to the `within` logger at its level, with bars at INFO on a console; a `timeout`
/// interrupts the work at its next check, and, past [`BESIDE_ABOVE`] values, a signal too.
pub(crate) fn run_logged<T, E, F>(
    py: Python<'_>,
    budget: ThreadBudget,
    timeout: Option<f64>,
    values: usize,
    work: F,
) -> PyResult<T>
where
    T: Send,
    E: IntoPyErr + Send,
    F: Send + FnOnce(inflight::ControlRef<'_, within::Step>) -> Result<T, E>,
{
    if values <= BESIDE_ABOVE {
        return inflight::logged_here(py, "within", timeout, |control| {
            py.detach(|| budget.run(move || work(control)))
                .map_err(IntoPyErr::into_py_err)
        });
    }
    inflight::logged(py, "within", timeout, |control| {
        budget
            .run(move || work(control))
            .map_err(IntoPyErr::into_py_err)
    })
}

/// [`run_logged`] for a single-response solve.
pub(crate) fn run_solve<E, F>(
    py: Python<'_>,
    budget: ThreadBudget,
    timeout: Option<f64>,
    values: usize,
    solve: F,
) -> PyResult<PySolveResult>
where
    E: IntoPyErr + Send,
    F: Send + FnOnce(inflight::ControlRef<'_, within::Step>) -> Result<SolveResult, E>,
{
    let result = run_logged(py, budget, timeout, values, solve)?;
    Ok(into_py_result(py, result))
}

/// [`run_logged`] for a batch solve; the conversion itself is fallible.
pub(crate) fn run_batch<E, F>(
    py: Python<'_>,
    budget: ThreadBudget,
    timeout: Option<f64>,
    values: usize,
    solve: F,
) -> PyResult<PyBatchSolveResult>
where
    E: IntoPyErr + Send,
    F: Send + FnOnce(inflight::ControlRef<'_, within::Step>) -> Result<BatchSolveResult, E>,
{
    let result = run_logged(py, budget, timeout, values, solve)?;
    into_py_batch_result(py, result)
}

/// Re-emit build-time warnings as Python `UserWarning`s.
pub(crate) fn emit_build_warnings(py: Python<'_>, warnings: &[BuildWarning]) -> PyResult<()> {
    for warning in warnings {
        let message =
            CString::new(warning.to_string()).expect("warning messages contain no NUL bytes");
        PyErr::warn(py, &py.get_type::<PyUserWarning>(), &message, 1)?;
    }
    Ok(())
}

/// [`run_solve`] for the one-shot path, whose closure also returns warnings to re-emit.
pub(crate) fn run_solve_with_warnings<E, F>(
    py: Python<'_>,
    budget: ThreadBudget,
    timeout: Option<f64>,
    values: usize,
    solve: F,
) -> PyResult<PySolveResult>
where
    E: IntoPyErr + Send,
    F: Send
        + FnOnce(
            inflight::ControlRef<'_, within::Step>,
        ) -> Result<(SolveResult, Vec<BuildWarning>), E>,
{
    let (result, warnings) = run_logged(py, budget, timeout, values, solve)?;
    emit_build_warnings(py, &warnings)?;
    Ok(into_py_result(py, result))
}

/// Batch counterpart to [`run_solve_with_warnings`].
pub(crate) fn run_batch_with_warnings<E, F>(
    py: Python<'_>,
    budget: ThreadBudget,
    timeout: Option<f64>,
    values: usize,
    solve: F,
) -> PyResult<PyBatchSolveResult>
where
    E: IntoPyErr + Send,
    F: Send
        + FnOnce(
            inflight::ControlRef<'_, within::Step>,
        ) -> Result<(BatchSolveResult, Vec<BuildWarning>), E>,
{
    let (result, warnings) = run_logged(py, budget, timeout, values, solve)?;
    emit_build_warnings(py, &warnings)?;
    into_py_batch_result(py, result)
}
