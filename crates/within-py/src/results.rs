//! PyO3 result wrapper classes and native-to-Python result conversions.

use std::ffi::CString;

use numpy::ndarray::{ArrayD, ShapeBuilder};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyIndexError, PyUserWarning};
use pyo3::prelude::*;

use within::{BuildWarning, Channel, CoefficientAddress, CoefficientLayout, Solution, SolveResult};

use crate::convert::value_err;

/// A value for the one response of a 1-D `y`, a list with one for each column of a 2-D one.
#[derive(IntoPyObjectRef)]
pub enum PerResponse<T> {
    One(T),
    Each(Vec<T>),
}

#[pyclass(get_all, module = "within._within")]
#[pyo3(name = "SolveResult")]
pub struct PySolveResult {
    pub x: Py<numpy::PyArrayDyn<f64>>,
    pub unidentified: Vec<PyUnidentifiedDirection>,
    pub layout: PyCoefficientLayout,
    pub demeaned: Py<numpy::PyArrayDyn<f64>>,
    pub converged: PerResponse<bool>,
    pub iterations: PerResponse<usize>,
    pub residual: PerResponse<f64>,
    pub time_total: f64,
    pub time_setup: f64,
    pub time_solve: PerResponse<f64>,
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

/// `shape` is that of `y`: `x` and `demeaned` have its columns, a value for each response its rank.
pub(crate) fn into_py_result(
    py: Python<'_>,
    result: SolveResult,
    shape: &[usize],
) -> PyResult<PySolveResult> {
    fn each<T>(of: &[Solution], one: bool, value: fn(&Solution) -> T) -> PerResponse<T> {
        match of {
            [solution] if one => PerResponse::One(value(solution)),
            _ => PerResponse::Each(of.iter().map(value).collect()),
        }
    }
    let one = shape.len() == 1;
    let converged = each(&result.solutions, one, |s| s.converged);
    let iterations = each(&result.solutions, one, |s| s.iterations);
    let residual = each(&result.solutions, one, |s| s.residual);
    let time_solve = each(&result.solutions, one, |s| s.time_solve);
    let n_rhs = result.solutions.len();
    let (n_dofs, n_obs) = (result.layout.n_dofs(), shape[0]);
    let join = || {
        let mut solutions = result.solutions.into_iter();
        // The first solution's buffers take the others, so a single one is not copied.
        let first = solutions.next().map(|s| (s.x, s.demeaned));
        let (mut x, mut demeaned) = first.unwrap_or_default();
        x.reserve_exact(n_dofs * n_rhs - x.len());
        demeaned.reserve_exact(n_obs * n_rhs - demeaned.len());
        for solution in solutions {
            x.extend(solution.x);
            demeaned.extend(solution.demeaned);
        }
        (x, demeaned)
    };
    // One response has nothing to copy, and taking the GIL back can wait for another thread.
    let (x, demeaned) = if n_rhs > 1 { py.detach(join) } else { join() };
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
        converged,
        iterations,
        residual,
        time_total: result.time_total,
        time_setup: result.time_setup,
        time_solve,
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
