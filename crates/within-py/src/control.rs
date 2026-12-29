//! What a caller hands a call beside its data: what stops it, and what hears it.

use inflight::{Limits, Listen};
use numpy::PyArray1;
use pyo3::prelude::*;
use within::{Control, History, Iteration, Step, Timings, WithinError};

use crate::budget::ThreadBudget;
use crate::convert::IntoPyErr;

#[pyclass(frozen, module = "within._within")]
#[pyo3(name = "Control")]
pub struct PyControl {
    timeout: Option<f64>,
    timings: Timings,
    history: Option<History>,
}

/// Seconds each part of the calls took.
#[pyclass(frozen, get_all, module = "within._within")]
#[pyo3(name = "Timings")]
pub struct PyTimings {
    setup: f64,
    preconditioner: f64,
    solve: f64,
    lsmr: f64,
}

/// One entry for each iteration of each response.
#[pyclass(frozen, get_all, module = "within._within")]
#[pyo3(name = "History")]
pub struct PyHistory {
    response: Py<PyArray1<i64>>,
    iteration: Py<PyArray1<i64>>,
    relative_residual: Py<PyArray1<f64>>,
    backward_error: Py<PyArray1<f64>>,
}

#[pymethods]
impl PyControl {
    #[new]
    #[pyo3(signature = (timeout=None, history=false))]
    fn new(timeout: Option<f64>, history: bool) -> PyResult<Self> {
        // Refused here, not at the first call.
        Limits::new(timeout)?;
        Ok(Self {
            timeout,
            timings: Timings::new(),
            history: history.then(History::new),
        })
    }

    #[getter]
    fn timings(&self) -> PyTimings {
        let totals = self.timings.totals();
        let part = |name| totals.get(name).map_or(0.0, |spent| spent.as_secs_f64());
        PyTimings {
            setup: part("setup"),
            preconditioner: part("preconditioner"),
            solve: part("solve"),
            lsmr: part("lsmr"),
        }
    }

    #[getter]
    fn history(&self, py: Python<'_>) -> Option<PyHistory> {
        let records = self.history.as_ref()?.records();
        let counts = |of: fn(&Iteration) -> usize| {
            PyArray1::from_iter(py, records.iter().map(|at| of(at) as i64)).unbind()
        };
        let errors =
            |of: fn(&Iteration) -> f64| PyArray1::from_iter(py, records.iter().map(of)).unbind();
        Some(PyHistory {
            response: counts(|at| at.response),
            iteration: counts(|at| at.iteration),
            relative_residual: errors(|at| at.relative_residual),
            backward_error: errors(|at| at.backward_error),
        })
    }
}

#[pymethods]
impl PyTimings {
    fn __repr__(&self) -> String {
        format!(
            "Timings(setup={}, preconditioner={}, solve={}, lsmr={})",
            self.setup, self.preconditioner, self.solve, self.lsmr
        )
    }
}

/// Response values from which a call runs beside the main thread, where Ctrl-C reaches it. The
/// thread costs 20 to 30 µs.
const BESIDE_FROM: usize = 1 << 15;

/// Runs `work` on `values` response values, detached from the interpreter: its log goes to the
/// `within` logger, and `control` can stop it and hears it.
pub(crate) fn run<T: Send>(
    py: Python<'_>,
    budget: ThreadBudget,
    control: Option<&PyControl>,
    values: usize,
    work: impl FnOnce(Control<'_, Step>) -> Result<T, WithinError> + Send,
) -> PyResult<T> {
    let timeout = control.and_then(|control| control.timeout);
    let work = |inner: Control<'_, Step>| {
        let timings: &dyn Listen<Step> = control.map_or(&(), |control| &control.timings);
        let history = control.and_then(|control| control.history.as_ref());
        let history: &dyn Listen<Step> = history.map_or(&(), |history| history);
        let heard = (inner.listen(), (timings, history));
        work(Control::new(inner.interrupt(), &heard)).map_err(IntoPyErr::into_py_err)
    };
    if values < BESIDE_FROM {
        inflight::logged_here(py, "within", timeout, |c| budget.run(py, || work(c)))
    } else {
        inflight::logged(py, "within", timeout, |c| budget.install(|| work(c)))
    }
}
