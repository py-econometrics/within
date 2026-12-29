//! PyO3 result wrapper classes and native-to-Python result conversions.

use std::ffi::CString;

use numpy::ndarray::{Array2, ShapeBuilder};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyIndexError, PyUserWarning};
use pyo3::prelude::*;

use within::{BuildWarning, Channel, CoefficientAddress, CoefficientLayout, Solution, SolveResult};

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

pub(crate) fn into_py_result(py: Python<'_>, mut result: SolveResult) -> PySolveResult {
    let solution = result.solutions.pop().expect("one response, one solution");
    PySolveResult {
        x: solution.x.into_pyarray(py).unbind(),
        unidentified: directions(&result.unidentified),
        layout: PyCoefficientLayout {
            inner: result.layout,
        },
        demeaned: solution.demeaned.into_pyarray(py).unbind(),
        converged: solution.converged,
        iterations: solution.iterations,
        residual: solution.residual,
        time_total: result.time_total,
        time_setup: result.time_setup,
        time_solve: solution.time_solve,
    }
}

/// `n_obs` keeps an empty batch well-shaped at `(n_obs, 0)`.
pub(crate) fn into_py_batch_result(
    py: Python<'_>,
    result: SolveResult,
    n_obs: usize,
) -> PyResult<PyBatchSolveResult> {
    let (n_dofs, n_rhs) = (result.layout.n_dofs(), result.solutions.len());
    let each = |f: fn(&Solution) -> f64| result.solutions.iter().map(f).collect();
    let (residual, time_solve) = (each(|s| s.residual), each(|s| s.time_solve));
    let converged = result.solutions.iter().map(|s| s.converged).collect();
    let iterations = result.solutions.iter().map(|s| s.iterations).collect();
    let (x, demeaned) = py.detach(|| {
        let mut x = Vec::with_capacity(n_dofs * n_rhs);
        let mut demeaned = Vec::with_capacity(n_obs * n_rhs);
        for solution in result.solutions {
            x.extend(solution.x);
            demeaned.extend(solution.demeaned);
        }
        (x, demeaned)
    });
    let x = Array2::from_shape_vec((n_dofs, n_rhs).f(), x).map_err(value_err)?;
    let demeaned = Array2::from_shape_vec((n_obs, n_rhs).f(), demeaned).map_err(value_err)?;

    Ok(PyBatchSolveResult {
        x: x.into_pyarray(py).unbind(),
        unidentified: directions(&result.unidentified),
        layout: PyCoefficientLayout {
            inner: result.layout,
        },
        demeaned: demeaned.into_pyarray(py).unbind(),
        converged,
        iterations,
        residual,
        time_solve,
        time_setup: result.time_setup,
        time_total: result.time_total,
    })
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
