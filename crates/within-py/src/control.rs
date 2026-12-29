//! What a caller hands a call beside its data: what stops it, and what hears it.

use inflight::{Interrupting, Limits, Listen};
use pyo3::prelude::*;
use within::{Control, Step, Timings, WithinError};

use crate::budget::ThreadBudget;
use crate::convert::IntoPyErr;

#[pyclass(frozen, module = "within._within")]
#[pyo3(name = "Control")]
pub struct PyControl {
    timeout: Option<f64>,
    timings: Timings,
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

#[pymethods]
impl PyControl {
    #[new]
    #[pyo3(signature = (timeout=None))]
    fn new(timeout: Option<f64>) -> PyResult<Self> {
        // Refused here, not at the first call.
        Limits::new(timeout)?;
        Ok(Self {
            timeout,
            timings: Timings::new(),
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
/// `within` logger, and `control` can stop it and times it.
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
        work(Control::new(inner.interrupt(), &(inner.listen(), timings)))
    };
    let done = if values < BESIDE_FROM {
        inflight::logged_here(py, "within", timeout, |c| Ok(budget.run(py, || work(c))))
    } else {
        inflight::logged(py, "within", timeout, |c| Ok(budget.install(|| work(c))))
    };
    done?.map_err(|e| match e.interruption() {
        Some(reason) => reason.into(),
        None => e.into_py_err(),
    })
}
