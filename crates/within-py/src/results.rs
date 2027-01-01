//! PyO3 result wrapper classes and native-to-Python result conversions.

use std::ffi::CString;

use numpy::ndarray::{ArrayD, ShapeBuilder};
use numpy::{get_array_module, IntoPyArray, PyArray1};
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyUserWarning};
use pyo3::prelude::*;
use pyo3::types::PySlice;
use pyo3::IntoPyObjectExt;

use within::{
    BuildWarning, Certificate, Channel, CoefficientAddress, CoefficientLayout, Solution,
    SolveResult, Stop,
};

use crate::convert::value_err;

#[pyclass(get_all, module = "within._within")]
#[pyo3(name = "SolveResult")]
pub struct PySolveResult {
    pub x: Py<numpy::PyArrayDyn<f64>>,
    pub unidentified: Vec<PyUnidentifiedDirection>,
    pub layout: PyCoefficientLayout,
    pub demeaned: Py<numpy::PyArrayDyn<f64>>,
    pub stop: Py<PyAny>,
    pub backward_error: Py<PyAny>,
    pub converged: Py<PyAny>,
    pub iterations: Py<PyAny>,
    pub residual: Py<PyAny>,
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

/// An integer that `T` cannot hold, as a negative one, is out of range like any other: an
/// `IndexError`, where the plain conversion raises `OverflowError`.
fn coordinate<'py, T: FromPyObjectOwned<'py>>(value: &Bound<'py, PyAny>) -> PyResult<T> {
    value.extract::<T>().map_err(|error| {
        let error: PyErr = error.into();
        if error.is_instance_of::<PyOverflowError>(value.py()) {
            PyIndexError::new_err(format!("{value} is out of range"))
        } else {
            error
        }
    })
}

/// Where each coefficient sits along the first axis of ``SolveResult.x``, and of a ``start``.
#[pyclass(frozen, eq, hash, module = "within._within")]
#[pyo3(name = "CoefficientLayout")]
#[derive(Clone, PartialEq, Hash)]
pub struct PyCoefficientLayout {
    pub(crate) inner: CoefficientLayout,
}

#[pymethods]
impl PyCoefficientLayout {
    #[getter]
    fn n_dofs(&self) -> usize {
        self.inner.n_dofs()
    }

    #[getter]
    fn n_terms(&self) -> usize {
        self.inner.n_terms()
    }

    fn n_levels(&self, #[pyo3(from_py_with = coordinate)] term: usize) -> PyResult<usize> {
        self.inner.n_levels(term).ok_or_else(|| self.term_oob(term))
    }

    fn n_columns(&self, #[pyo3(from_py_with = coordinate)] term: usize) -> PyResult<usize> {
        self.inner
            .n_columns(term)
            .ok_or_else(|| self.term_oob(term))
    }

    /// The labels of the term's levels, ascending.
    fn labels<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = coordinate)] term: usize,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let labels = self.inner.labels(term).ok_or_else(|| self.term_oob(term))?;
        Ok(PyArray1::from_iter(py, labels))
    }

    /// The column's slice of ``x``, one entry for each of ``labels(term)``.
    fn slots<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = coordinate)] term: usize,
        #[pyo3(from_py_with = coordinate)] column: usize,
    ) -> PyResult<Bound<'py, PySlice>> {
        let slots = self.inner.slots(Channel { term, column }).ok_or_else(|| {
            PyIndexError::new_err(format!(
                "coefficient column (term={term}, column={column}) out of range"
            ))
        })?;
        Ok(PySlice::new(
            py,
            slots.start as isize,
            slots.end as isize,
            1,
        ))
    }

    /// The index of one coefficient; ``level`` is the caller's label.
    fn index(
        &self,
        #[pyo3(from_py_with = coordinate)] term: usize,
        #[pyo3(from_py_with = coordinate)] level: u32,
        #[pyo3(from_py_with = coordinate)] column: usize,
    ) -> PyResult<usize> {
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

    /// The ``(term, level, column)`` at an index, the inverse of ``index``.
    fn address(
        &self,
        #[pyo3(from_py_with = coordinate)] index: usize,
    ) -> PyResult<(usize, u32, usize)> {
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

/// The one that decided the stop, NaN where none did.
fn backward_error(stop: Stop) -> f64 {
    match stop {
        Stop::Converged(Certificate::BackwardError(error)) => error,
        Stop::Floor { backward_error } => backward_error.unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

/// A value for the one response of a 1-D `y`, an array of `dtype` with an entry for each column of a 2-D
/// one: a list would be true whatever it holds.
fn each<'py, T: IntoPyObject<'py>>(
    py: Python<'py>,
    of: &[Solution],
    one: bool,
    dtype: &str,
    value: fn(&Solution) -> T,
) -> PyResult<Py<PyAny>> {
    match of {
        [solution] if one => value(solution).into_py_any(py),
        _ => {
            let values: Vec<T> = of.iter().map(value).collect();
            let array = get_array_module(py)?.call_method1("array", (values, dtype))?;
            Ok(array.unbind())
        }
    }
}

/// `shape` is that of `y`: `x` and `demeaned` have its columns, a value for each response its rank.
pub(crate) fn into_py_result(
    py: Python<'_>,
    result: SolveResult,
    shape: &[usize],
) -> PyResult<PySolveResult> {
    let (of, one) = (&result.solutions[..], shape.len() == 1);
    let stop = each(py, of, one, "U", |s| s.stop.name())?;
    let backward_error = each(py, of, one, "f8", |s| backward_error(s.stop))?;
    let converged = each(py, of, one, "?", Solution::converged)?;
    let iterations = each(py, of, one, "i8", |s| s.iterations)?;
    let residual = each(py, of, one, "f8", |s| s.residual)?;
    let n_rhs = result.solutions.len();
    let (n_dofs, n_obs) = (result.layout.n_dofs(), shape[0]);
    let (x, demeaned) = match <[Solution; 1]>::try_from(result.solutions) {
        // One response has nothing to copy, and taking the GIL back can wait for another thread.
        Ok([only]) => (only.x, only.demeaned),
        Err(solutions) => py.detach(|| {
            let mut x = Vec::with_capacity(n_dofs * n_rhs);
            let mut demeaned = Vec::with_capacity(n_obs * n_rhs);
            for solution in solutions {
                x.extend(solution.x);
                demeaned.extend(solution.demeaned);
            }
            (x, demeaned)
        }),
    };
    let array = |rows: usize, values: Vec<f64>| {
        let shape = [&[rows], &shape[1..]].concat();
        let array = ArrayD::from_shape_vec(shape.f(), values).map_err(value_err)?;
        PyResult::Ok(array.into_pyarray(py).unbind())
    };
    Ok(PySolveResult {
        x: array(n_dofs, x)?,
        unidentified: directions(&result.unidentified),
        layout: PyCoefficientLayout {
            inner: result.layout,
        },
        demeaned: array(n_obs, demeaned)?,
        stop,
        backward_error,
        converged,
        iterations,
        residual,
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
