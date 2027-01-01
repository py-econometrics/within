//! PyO3 result wrapper classes and native-to-Python result conversions.

use std::ffi::CString;

use numpy::ndarray::{ArrayD, ShapeBuilder};
use numpy::{Element, IntoPyArray, PyArray1, PyFixedUnicode};
use pyo3::exceptions::{PyIndexError, PyUserWarning};
use pyo3::prelude::*;

use within::{
    BuildWarning, Certificate, Channel, CoefficientAddress, CoefficientLayout, Solution,
    SolveResult, Stop,
};

use crate::convert::value_err;

/// A value for the one response of a 1-D `y`, an array with an entry for each column of a 2-D one: a
/// list would be true whatever it holds.
#[derive(IntoPyObjectRef)]
pub enum PerResponse<T> {
    One(T),
    Each(Py<PyAny>),
}

#[pyclass(get_all, module = "within._within")]
#[pyo3(name = "SolveResult")]
pub struct PySolveResult {
    pub x: Py<numpy::PyArrayDyn<f64>>,
    pub unidentified: Vec<PyUnidentifiedDirection>,
    pub layout: PyCoefficientLayout,
    pub demeaned: Py<numpy::PyArrayDyn<f64>>,
    pub stop: PerResponse<&'static str>,
    pub backward_error: PerResponse<Option<f64>>,
    pub converged: PerResponse<bool>,
    pub iterations: PerResponse<usize>,
    pub residual: PerResponse<f64>,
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

/// Translates a ``(term, level, column)`` address to its index along ``SolveResult.x``'s first axis.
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

/// The one that decided the stop.
fn backward_error(stop: Stop) -> Option<f64> {
    match stop {
        Stop::Converged(Certificate::BackwardError(error)) => Some(error),
        Stop::Floor { backward_error } => backward_error,
        _ => None,
    }
}

/// A stop's name as an array holds it, at the length of the longest.
fn fixed(name: &str) -> PyFixedUnicode<15> {
    let mut text = [0; 15];
    for (at, letter) in name.chars().enumerate() {
        text[at] = letter.into();
    }
    text.into()
}

/// `shape` is that of `y`: `x` and `demeaned` have its columns, a value for each response its rank.
pub(crate) fn into_py_result(
    py: Python<'_>,
    result: SolveResult,
    shape: &[usize],
) -> PyResult<PySolveResult> {
    /// `entry` is a value as an array holds it.
    fn each<T, E: Element>(
        py: Python<'_>,
        of: &[Solution],
        one: bool,
        value: fn(&Solution) -> T,
        entry: fn(T) -> E,
    ) -> PerResponse<T> {
        match of {
            [solution] if one => PerResponse::One(value(solution)),
            _ => {
                let entries = of.iter().map(|solution| entry(value(solution)));
                PerResponse::Each(PyArray1::from_iter(py, entries).into_any().unbind())
            }
        }
    }
    let (of, one) = (&result.solutions[..], shape.len() == 1);
    let stop = each(py, of, one, |s| s.stop.name(), fixed);
    let error = |error: Option<f64>| error.unwrap_or(f64::NAN);
    let backward_error = each(py, of, one, |s| backward_error(s.stop), error);
    let converged = each(py, of, one, Solution::converged, |c| c);
    let iterations = each(py, of, one, |s| s.iterations, |n| n as i64);
    let residual = each(py, of, one, |s| s.residual, |r| r);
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
