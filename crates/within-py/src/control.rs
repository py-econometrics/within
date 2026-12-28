//! What a caller hands a call beside its data: what stops it, and what hears it.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyType};
use within::Timer;

/// `frozen` and shared: a call reads it off the interpreter, others may read it meanwhile.
#[pyclass(frozen, module = "within._within")]
#[pyo3(name = "Control")]
pub struct PyControl {
    pub(crate) timeout: Option<f64>,
    pub(crate) timer: Timer,
}

#[pymethods]
impl PyControl {
    #[new]
    #[pyo3(signature = (timeout=None))]
    fn new(timeout: Option<f64>) -> PyResult<Self> {
        // Refused here, not at the first call.
        inflight::Limits::new(timeout)?;
        Ok(Self {
            timeout,
            timer: Timer::default(),
        })
    }

    #[getter]
    fn timeout(&self) -> Option<f64> {
        self.timeout
    }

    /// A `within.Timings`, a Python dataclass.
    #[getter]
    fn timings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        static CLASS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
        let timings = self.timer.timings();
        let parts = PyDict::new(py);
        for (name, spent) in [
            ("total", timings.total),
            ("setup", timings.setup),
            ("design", timings.design),
            ("diagonal", timings.diagonal),
            ("schwarz", timings.schwarz),
            ("solve", timings.solve),
            ("rhs", timings.rhs),
            ("lsmr", timings.lsmr),
            ("fit", timings.fit),
            ("escalation", timings.escalation),
        ] {
            parts.set_item(name, spent.as_secs_f64())?;
        }
        let class = CLASS.import(py, "within._timings", "Timings")?;
        class.call((), Some(&parts))
    }
}
