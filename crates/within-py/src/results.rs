//! PyO3 result wrapper classes and native-to-Python result conversions.

use std::ffi::CString;

use numpy::ndarray::{Array2, ShapeBuilder};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyIndexError, PyUserWarning};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::budget::ThreadBudget;
use crate::convert::IntoPyErr;
use crate::timings::Timings;

use within::{BuildWarning, Channel, CoefficientAddress, CoefficientLayout, SolveResult};

use crate::convert::value_err;

#[pyclass(get_all, module = "within._within")]
#[pyo3(name = "SolveResult")]
pub struct PySolveResult {
    pub x: Py<numpy::PyArray1<f64>>,
    pub unidentified: Vec<PyUnidentifiedDirection>,
    pub layout: PyCoefficientLayout,
    pub demeaned: Py<numpy::PyArray1<f64>>,
    pub converged: bool,
    pub iterations: usize,
    pub residual: f64,
    pub time_total: f64,
    pub time_setup: f64,
    pub time_solve: f64,
    pub timings: Py<PyDict>,
}

#[pyclass(get_all, module = "within._within")]
#[pyo3(name = "BatchSolveResult")]
pub struct PyBatchSolveResult {
    pub x: Py<numpy::PyArray2<f64>>,
    pub unidentified: Vec<PyUnidentifiedDirection>,
    pub layout: PyCoefficientLayout,
    pub demeaned: Py<numpy::PyArray2<f64>>,
    pub converged: Vec<bool>,
    pub iterations: Vec<usize>,
    pub residual: Vec<f64>,
    pub time_solve: Vec<f64>,
    pub time_setup: f64,
    pub time_total: f64,
    pub timings: Py<PyDict>,
}

/// A per-level design direction the data cannot identify.
#[pyclass(frozen, get_all, eq, hash, module = "within._within")]
#[pyo3(name = "UnidentifiedDirection")]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyUnidentifiedDirection {
    pub term: usize,
    pub level: u32,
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
#[pyclass(frozen, module = "within._within")]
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

fn directions(unidentified: &[CoefficientAddress]) -> Vec<PyUnidentifiedDirection> {
    let direction = |u: &CoefficientAddress| PyUnidentifiedDirection {
        term: u.channel.term,
        level: u.level,
        column: u.channel.column,
    };
    unidentified.iter().map(direction).collect()
}

pub(crate) fn into_py_result(
    py: Python<'_>,
    (result, timings): (SolveResult, Timings),
) -> PyResult<PySolveResult> {
    Ok(PySolveResult {
        x: result.x.into_pyarray(py).unbind(),
        unidentified: directions(&result.unidentified),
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
        timings: timings.into_dict(py)?,
    })
}

pub(crate) fn into_py_batch_result(
    py: Python<'_>,
    (result, timings): (within::BatchSolveResult, Timings),
) -> PyResult<PyBatchSolveResult> {
    let n_rhs = result.converged.len();

    // Source dimensions from the result, so empty batches stay well-shaped at `(n_dofs, 0)`.
    let x = Array2::from_shape_vec((result.n_dofs, n_rhs).f(), result.x).map_err(value_err)?;
    let demeaned =
        Array2::from_shape_vec((result.n_obs, n_rhs).f(), result.demeaned).map_err(value_err)?;

    Ok(PyBatchSolveResult {
        x: x.into_pyarray(py).unbind(),
        unidentified: directions(&result.unidentified),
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
        timings: timings.into_dict(py)?,
    })
}

/// Response values (rows × columns) past which a call runs beside the main thread, where a signal
/// interrupts it. Measured, two terms, one column, one thread: that thread costs 25–30 µs a call,
/// 50% of a call at 1000 rows, 1.6% at 30,000, 0.5% at 100,000; below this, a signal waits for the
/// call's end.
const BESIDE_ABOVE: usize = 1 << 15;

/// Run native work on `values` response values with the GIL released, on the call's thread budget.
/// The log goes to the `within` logger at its level, with bars at INFO on a console; a `timeout`
/// interrupts the work at its next check, and, past [`BESIDE_ABOVE`] values, a signal too. The
/// times of the call's parts come back with its result.
pub(crate) fn run_logged<T, E, F>(
    py: Python<'_>,
    budget: ThreadBudget,
    timeout: Option<f64>,
    values: usize,
    work: F,
) -> PyResult<(T, Timings)>
where
    T: Send,
    E: IntoPyErr + Send,
    F: Send + FnOnce(inflight::Control<'_, within::Step>) -> Result<T, E>,
{
    let timings = Timings::default();
    let work = |control: inflight::Control<'_, within::Step>| {
        let listen = (control.listen(), &timings);
        work(inflight::Control::new(control.interrupt(), &listen))
    };
    let result = if values <= BESIDE_ABOVE {
        inflight::logged_here(py, "within", timeout, |control| {
            budget
                .run(py, move || work(control))
                .map_err(IntoPyErr::into_py_err)
        })
    } else {
        inflight::logged(py, "within", timeout, |control| {
            budget
                .install(move || work(control))
                .map_err(IntoPyErr::into_py_err)
        })
    }?;
    Ok((result, timings))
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
