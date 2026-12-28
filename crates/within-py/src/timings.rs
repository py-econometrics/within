//! A call's time per part, read off its scopes.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use inflight::{Closed, Listen, Opened, Reports};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use within::Step;

/// Per scope name, in the order they first start, the time at least one scope of that name ran:
/// columns that run at once count once, so no part exceeds the call. A factorization's own stages
/// are left out: their names are approx-chol's.
#[derive(Default)]
pub(crate) struct Timings(Mutex<Vec<Part>>);

struct Part {
    name: &'static str,
    running: usize,
    since: Instant,
    spent: Duration,
}

impl Timings {
    fn parts(&self) -> MutexGuard<'_, Vec<Part>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `{name: seconds}`.
    pub(crate) fn into_dict(self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        for part in &*self.parts() {
            dict.set_item(part.name, part.spent.as_secs_f64())?;
        }
        Ok(dict.unbind())
    }
}

impl Listen<Step> for Timings {
    fn open(&self, scope: &Step) -> Opened<'_, Step> {
        if matches!(scope, Step::Build(_)) {
            return Opened::Skip;
        }
        let (name, mut parts) = (scope.name(), self.parts());
        let now = Instant::now();
        match parts.iter_mut().find(|part| part.name == name) {
            Some(part) => {
                if part.running == 0 {
                    part.since = now;
                }
                part.running += 1;
            }
            None => parts.push(Part {
                name,
                running: 1,
                since: now,
                spent: Duration::ZERO,
            }),
        }
        Opened::Same
    }

    fn closed(&self, closed: Closed) {
        let mut parts = self.parts();
        if let Some(part) = parts.iter_mut().find(|part| part.name == closed.name) {
            part.running -= 1;
            if part.running == 0 {
                part.spent += part.since.elapsed();
            }
        }
    }
}
