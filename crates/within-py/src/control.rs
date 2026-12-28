//! What a caller hands a call beside its data: what stops it, and what hears it.

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyType};
use within::{Record, Recorder, Timer};

/// `frozen` and shared: a call reads it off the interpreter, others may read it meanwhile.
#[pyclass(frozen, module = "within._within")]
#[pyo3(name = "Control")]
pub struct PyControl {
    pub(crate) timeout: Option<f64>,
    pub(crate) timer: Timer,
    pub(crate) recorder: Option<Recorder>,
}

#[pymethods]
impl PyControl {
    #[new]
    #[pyo3(signature = (timeout=None, history=false))]
    fn new(timeout: Option<f64>, history: bool) -> PyResult<Self> {
        // Refused here, not at the first call.
        inflight::Limits::new(timeout)?;
        Ok(Self {
            timeout,
            timer: Timer::default(),
            recorder: history.then(Recorder::default),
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
        let class = CLASS.import(py, "within._control", "Timings")?;
        class.call((), Some(&parts))
    }

    /// A `within.History`, a Python dataclass of arrays.
    #[getter]
    fn history<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        static CLASS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
        let Some(recorder) = &self.recorder else {
            return Ok(None);
        };
        // Detached: a running call holds the lock while it records.
        let records = py.detach(|| recorder.history());
        let fields = PyDict::new(py);
        fields.set_item("solve", array(py, &records, |r| r.solve as i64))?;
        fields.set_item("column", array(py, &records, |r| r.column as i64))?;
        fields.set_item("iteration", array(py, &records, |r| r.iteration as i64))?;
        let names: Vec<_> = records.iter().map(|r| r.preconditioner).collect();
        let names = py.import("numpy")?.call_method1("array", (names, "U8"))?;
        fields.set_item("preconditioner", names)?;
        fields.set_item("backward_error", array(py, &records, |r| r.backward_error))?;
        fields.set_item("normal_eq", array(py, &records, |r| r.normal_eq))?;
        fields.set_item("residual", array(py, &records, |r| r.residual))?;
        fields.set_item("audited", array(py, &records, |r| r.audited))?;
        let class = CLASS.import(py, "within._control", "History")?;
        class.call((), Some(&fields)).map(Some)
    }
}

/// One field of every record.
fn array<'py, T: numpy::Element>(
    py: Python<'py>,
    records: &[Record],
    field: impl Fn(&Record) -> T,
) -> Bound<'py, PyArray1<T>> {
    PyArray1::from_iter(py, records.iter().map(field))
}
