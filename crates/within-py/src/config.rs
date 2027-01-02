//! PyO3 config wrapper classes exposed via `within._within`.
//!
//! These mirror the native [`within::config`] types and host the
//! Python→native config conversions (`to_native`, `resolve_precond_input`,
//! `resolve_lsmr_config`). The low-level classes are exposed for benchmark tuning.

// `#[pyclass(from_py_object)]` expands to `.clone()` on the `Copy` config classes.
#![allow(clippy::clone_on_copy)]

use std::hash::{Hash, Hasher};
use std::num::NonZeroU32;

use pyo3::prelude::*;
use std::sync::Mutex;

use within::config::{
    ApproxCholConfig, ApproxSchurConfig, LocalSolverConfig, LsmrOptions, PreconditionerConfig,
    ScalingConfig, ScalingFailure, SchurMode, Staleness,
};
use within::{BuildError, MemBuffer, MemStack, Preconditioner, PreconditionerInput, Schwarz};

use crate::budget::ThreadBudget;
use crate::convert::{readonly_f64_1d, runtime_err, value_err, IntoPyErr};

/// What a float hashes by: equal ones alike, so `-0.0` as `0.0`.
fn float_key(x: f64) -> u64 {
    (x + 0.0).to_bits()
}

#[pyclass(frozen, eq, hash, module = "within._within")]
#[pyo3(name = "ApproxCholConfig")]
#[derive(PartialEq, Hash)]
pub struct PyApproxCholConfig(ApproxCholConfig);

#[pymethods]
impl PyApproxCholConfig {
    #[new]
    #[pyo3(signature = (seed=0, split_merge=2))]
    fn new(seed: u64, split_merge: Option<u32>) -> Self {
        Self(ApproxCholConfig { seed, split_merge })
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.0.seed
    }

    #[getter]
    fn split_merge(&self) -> Option<u32> {
        self.0.split_merge
    }
}

#[pyclass(frozen, eq, hash, module = "within._within")]
#[pyo3(name = "ApproxSchurConfig")]
#[derive(PartialEq, Hash)]
pub struct PyApproxSchurConfig(ApproxSchurConfig);

#[pymethods]
impl PyApproxSchurConfig {
    #[new]
    #[pyo3(signature = (split=1))]
    fn new(split: u32) -> PyResult<Self> {
        let split = NonZeroU32::new(split)
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("split must be >= 1"))?;
        Ok(Self(ApproxSchurConfig { split }))
    }

    #[getter]
    fn split(&self) -> u32 {
        self.0.split.get()
    }
}

/// Schur reduction mode: approximate (the library default) or exact.
#[pyclass(frozen, eq, hash, module = "within._within")]
#[pyo3(name = "Schur")]
#[derive(Clone, PartialEq, Hash)]
pub struct PySchur(SchurMode);

#[pymethods]
impl PySchur {
    /// Approximate Schur via clique-tree sampling; `config` tunes the sampler.
    #[staticmethod]
    #[pyo3(signature = (config=None))]
    fn approximate(config: Option<&Bound<'_, PyApproxSchurConfig>>) -> Self {
        Self(SchurMode::Approximate(
            config.map_or_else(Default::default, |c| c.get().0),
        ))
    }

    /// Exact Schur complement (higher fidelity, slower per subdomain).
    #[staticmethod]
    fn exact() -> Self {
        Self(SchurMode::Exact)
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            SchurMode::Approximate(cfg) => {
                format!("Schur.approximate(split={})", cfg.split)
            }
            SchurMode::Exact => "Schur.exact()".to_string(),
        }
    }
}

/// Certification policy for the diagonal scaling of signed components.
#[pyclass(frozen, eq, hash, module = "within._within")]
#[pyo3(name = "ScalingConfig")]
#[derive(PartialEq)]
pub struct PyScalingConfig(ScalingConfig);

impl Hash for PyScalingConfig {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let tolerance = float_key(self.0.tolerance);
        (tolerance, self.0.max_iterations, self.on_failure_str()).hash(state);
    }
}

#[pymethods]
impl PyScalingConfig {
    #[new]
    #[pyo3(signature = (tolerance=None, max_iterations=None, on_failure=None))]
    fn new(
        tolerance: Option<f64>,
        max_iterations: Option<usize>,
        on_failure: Option<&str>,
    ) -> PyResult<Self> {
        let default = ScalingConfig::default();
        if let Some(value) = tolerance.filter(|t| !(0.0..1.0).contains(t)) {
            return Err(value_err(BuildError::InvalidScalingTolerance { value }));
        }
        let on_failure = match on_failure {
            None => default.on_failure,
            Some("warn") => ScalingFailure::Warn,
            Some("error") => ScalingFailure::Error,
            Some(other) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "on_failure must be 'warn' or 'error', got {other:?}"
                )))
            }
        };
        Ok(Self(ScalingConfig {
            tolerance: tolerance.unwrap_or(default.tolerance),
            max_iterations: max_iterations.unwrap_or(default.max_iterations),
            on_failure,
        }))
    }

    #[getter]
    fn tolerance(&self) -> f64 {
        self.0.tolerance
    }

    #[getter]
    fn max_iterations(&self) -> usize {
        self.0.max_iterations
    }

    #[getter(on_failure)]
    fn on_failure_str(&self) -> &'static str {
        match self.0.on_failure {
            ScalingFailure::Warn => "warn",
            ScalingFailure::Error => "error",
        }
    }
}

/// Construction configuration for a preconditioner, mirroring the native enum.
///
/// Complex enum: each variant is a Python-visible subclass supporting ``match``
/// and per-field getters. Unit variants are spelled ``Off()`` / ``Diagonal()``.
#[pyclass(frozen, eq, module = "within._within")]
#[pyo3(name = "PreconditionerConfig")]
#[derive(PartialEq)]
pub enum PyPreconditionerConfig {
    Off(),
    #[pyo3(constructor = (local_solver=PyLocalSolverConfig::default()))]
    Additive {
        local_solver: PyLocalSolverConfig,
    },
    Diagonal(),
    #[pyo3(constructor = (
        local_solver=PyLocalSolverConfig::default(),
        stall=PyStaleness::default()
    ))]
    Adaptive {
        local_solver: PyLocalSolverConfig,
        stall: PyStaleness,
    },
}

impl PyPreconditionerConfig {
    pub(crate) fn to_native(&self) -> PreconditionerConfig {
        match self {
            Self::Off() => PreconditionerConfig::Off,
            Self::Diagonal() => PreconditionerConfig::Diagonal,
            Self::Additive { local_solver } => PreconditionerConfig::Schwarz(Schwarz {
                local_solver: local_solver.0.clone(),
            }),
            Self::Adaptive {
                local_solver,
                stall,
            } => PreconditionerConfig::Adaptive {
                stall: stall.0,
                schwarz: Schwarz {
                    local_solver: local_solver.0.clone(),
                },
            },
        }
    }

    pub(crate) fn from_native(config: &PreconditionerConfig) -> PyResult<Self> {
        Ok(match config {
            PreconditionerConfig::Off => Self::Off(),
            PreconditionerConfig::Diagonal => Self::Diagonal(),
            PreconditionerConfig::Schwarz(schwarz) => Self::Additive {
                local_solver: PyLocalSolverConfig(schwarz.local_solver.clone()),
            },
            PreconditionerConfig::Adaptive { stall, schwarz } => Self::Adaptive {
                local_solver: PyLocalSolverConfig(schwarz.local_solver.clone()),
                stall: PyStaleness(*stall),
            },
            _ => {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "unsupported preconditioner configuration",
                ))
            }
        })
    }
}

/// Contraction-stall condition that triggers an `Adaptive` escalation.
#[pyclass(frozen, eq, from_py_object, module = "within._within")]
#[pyo3(name = "Staleness")]
#[derive(Clone, Copy, Default, PartialEq)]
pub struct PyStaleness(Staleness);

#[pymethods]
impl PyStaleness {
    #[new]
    #[pyo3(signature = (window=None, threshold=None))]
    fn new(window: Option<usize>, threshold: Option<f64>) -> PyResult<Self> {
        let defaults = Staleness::default();
        let window = window.unwrap_or(defaults.window());
        let threshold = threshold.unwrap_or(defaults.threshold());
        Staleness::try_new(window, threshold)
            .map(Self)
            .map_err(value_err)
    }

    #[getter]
    fn window(&self) -> usize {
        self.0.window()
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.0.threshold()
    }

    fn __repr__(&self) -> String {
        format!(
            "Staleness(window={}, threshold={})",
            self.0.window(),
            self.0.threshold()
        )
    }
}

#[pyclass(frozen, eq, from_py_object, module = "within._within")]
#[pyo3(name = "LocalSolverConfig")]
#[derive(Clone, Default, PartialEq)]
pub struct PyLocalSolverConfig(LocalSolverConfig);

#[pymethods]
impl PyLocalSolverConfig {
    #[new]
    #[pyo3(signature = (approx_chol=None, schur=None, dense_threshold=None, scaling=None, max_linked=None))]
    fn new(
        approx_chol: Option<&Bound<'_, PyApproxCholConfig>>,
        schur: Option<&Bound<'_, PySchur>>,
        dense_threshold: Option<usize>,
        scaling: Option<&Bound<'_, PyScalingConfig>>,
        max_linked: Option<usize>,
    ) -> Self {
        let defaults = LocalSolverConfig::default();
        Self(LocalSolverConfig {
            approx_chol: approx_chol.map_or(defaults.approx_chol, |c| c.get().0),
            schur: schur.map_or(defaults.schur, |c| c.get().0.clone()),
            dense_threshold: dense_threshold.unwrap_or(defaults.dense_threshold),
            scaling: scaling.map_or(defaults.scaling, |c| c.get().0),
            max_linked: max_linked.unwrap_or(defaults.max_linked),
        })
    }

    #[getter]
    fn approx_chol(&self) -> PyApproxCholConfig {
        PyApproxCholConfig(self.0.approx_chol)
    }

    #[getter]
    fn schur(&self) -> PySchur {
        PySchur(self.0.schur.clone())
    }

    #[getter]
    fn dense_threshold(&self) -> usize {
        self.0.dense_threshold
    }

    #[getter]
    fn scaling(&self) -> PyScalingConfig {
        PyScalingConfig(self.0.scaling)
    }

    #[getter]
    fn max_linked(&self) -> usize {
        self.0.max_linked
    }
}

#[pyclass(frozen, eq, hash, module = "within._within")]
#[pyo3(name = "LsmrOptions")]
#[derive(PartialEq)]
pub struct PyLsmrOptions(LsmrOptions);

impl Hash for PyLsmrOptions {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (float_key(self.0.tol), self.0.maxiter, self.0.local_size).hash(state);
    }
}

#[pymethods]
impl PyLsmrOptions {
    #[new]
    #[pyo3(signature = (tol=1e-9, maxiter=1000, local_size=None))]
    fn new(tol: f64, maxiter: usize, local_size: Option<usize>) -> PyResult<Self> {
        if !(tol.is_finite() && tol >= 0.0) {
            return Err(value_err(format!(
                "tol must be finite and nonnegative, got {tol}"
            )));
        }
        Ok(Self(LsmrOptions {
            tol,
            maxiter,
            local_size,
        }))
    }

    #[getter]
    fn tol(&self) -> f64 {
        self.0.tol
    }

    #[getter]
    fn maxiter(&self) -> usize {
        self.0.maxiter
    }

    #[getter]
    fn local_size(&self) -> Option<usize> {
        self.0.local_size
    }
}

/// A pre-built preconditioner; pass it back to skip the factorisation.
#[pyclass(frozen, module = "within._within")]
#[pyo3(name = "Preconditioner")]
pub struct PyPreconditioner {
    pub(crate) inner: Preconditioner,
    /// The last apply's stack, for the next; an apply that finds it taken allocates its own.
    stack: Mutex<Option<MemBuffer>>,
}

impl From<Preconditioner> for PyPreconditioner {
    fn from(inner: Preconditioner) -> Self {
        Self {
            inner,
            stack: Mutex::default(),
        }
    }
}

#[pymethods]
impl PyPreconditioner {
    /// Apply the preconditioner: ``y = M⁻¹ x``.
    #[pyo3(signature = (x, threads=None))]
    fn apply<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        threads: Option<isize>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let budget = ThreadBudget::new(threads)?;
        let x = readonly_f64_1d("x", x)?;
        let x_slice = x
            .as_slice()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("x must be contiguous"))?;
        if x_slice.len() != self.inner.ncols() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "x has length {} but preconditioner expects {}",
                x_slice.len(),
                self.inner.ncols()
            )));
        }
        let y = budget
            .run(py, || {
                let mut y = vec![0.0; self.inner.nrows()];
                let Ok(mut kept) = self.stack.try_lock() else {
                    return self.inner.apply(x_slice, &mut y).map(|()| y);
                };
                // Schwarz sizes its scratch for the pool it runs on.
                let req = self.inner.scratch();
                let buffer = kept.get_or_insert_with(|| MemBuffer::new(req));
                if !MemStack::new(buffer).can_hold(req) {
                    *buffer = MemBuffer::new(req);
                }
                self.inner
                    .apply_with(x_slice, &mut y, MemStack::new(buffer))
                    .map(|()| y)
            })
            .map_err(IntoPyErr::into_py_err)?;
        Ok(numpy::PyArray1::from_vec(py, y))
    }
    /// Number of rows (DOFs).
    #[getter]
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    /// Number of columns (DOFs).
    #[getter]
    fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    fn __repr__(&self) -> String {
        format!(
            "Preconditioner({}, n={})",
            self.inner.variant_name(),
            self.inner.nrows()
        )
    }

    /// Pickle support: serialize to ``(bytes,)`` constructor arg.
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, pyo3::types::PyBytes>,))> {
        let bytes = py
            .detach(|| postcard::to_stdvec(&self.inner))
            .map_err(runtime_err)?;
        let cls = py.get_type::<Self>();
        let py_bytes = pyo3::types::PyBytes::new(py, &bytes);
        Ok((cls.into_any(), (py_bytes,)))
    }

    /// Construct from serialised bytes (used by pickle and for manual persistence).
    #[new]
    fn new(py: Python<'_>, data: &[u8]) -> PyResult<Self> {
        // Decoding sizes Schwarz's scratch for the pool it runs on.
        let inner: Preconditioner = ThreadBudget::new(None)?
            .run(py, || postcard::from_bytes(data))
            .map_err(|e| value_err(format!("failed to deserialize preconditioner: {e}")))?;
        Ok(Self::from(inner))
    }

    /// The map that was built: ``"Diagonal"`` or ``"Additive"``.
    #[getter]
    fn variant_name(&self) -> &'static str {
        self.inner.variant_name()
    }

    /// The configuration whose ladder this map belongs to.
    #[getter]
    fn config(&self) -> PyResult<PyPreconditionerConfig> {
        PyPreconditionerConfig::from_native(&self.inner.config())
    }
}

/// The result is all-native, so it can move into a released closure.
pub(crate) fn resolve_precond_input(
    preconditioner: Option<&Bound<'_, PyAny>>,
) -> PyResult<PreconditionerInput> {
    let Some(obj) = preconditioner else {
        return Ok(PreconditionerInput::Default);
    };
    if let Ok(built) = obj.cast::<PyPreconditioner>() {
        return Ok(PreconditionerInput::Prebuilt(built.get().inner.clone()));
    }
    if let Ok(config) = obj.cast::<PyPreconditionerConfig>() {
        return Ok(PreconditionerInput::Config(config.get().to_native()));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "preconditioner must be PreconditionerConfig.Off(), PreconditionerConfig.Diagonal(), \
         PreconditionerConfig.Additive(...), PreconditionerConfig.Adaptive(...), a pre-built \
         Preconditioner, or None",
    ))
}

pub(crate) fn resolve_lsmr_config(config: Option<&Bound<'_, PyAny>>) -> PyResult<LsmrOptions> {
    let Some(c) = config else {
        return Ok(LsmrOptions::default());
    };
    if let Ok(lsmr) = c.cast::<PyLsmrOptions>() {
        return Ok(lsmr.get().0.clone());
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "options must be LsmrOptions",
    ))
}
