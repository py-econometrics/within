//! What a caller hands a call beside its data: what stops it, and what hears it.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use within::Timings;

/// `frozen` and shared: a call reads it off the interpreter, others may read it meanwhile.
#[pyclass(frozen, module = "within._within")]
#[pyo3(name = "Control")]
pub struct PyControl {
    pub(crate) timeout: Option<f64>,
    pub(crate) timings: Timings,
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
            timings: Timings::default(),
        })
    }

    #[getter]
    fn timeout(&self) -> Option<f64> {
        self.timeout
    }

    #[getter]
    fn timings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (name, spent) in self.timings.totals() {
            dict.set_item(name, spent.as_secs_f64())?;
        }
        Ok(dict)
    }
}
