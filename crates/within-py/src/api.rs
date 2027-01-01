//! The free `#[pyfunction]` exposed via `within._within`: [`solve`].

use std::sync::atomic::{AtomicUsize, Ordering};

use numpy::ndarray::{ArrayView2, ArrayViewD};
use numpy::{PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;

use within::{BuildError, Design, Effect, IntoDesign, ResponseInput, Solver};

use crate::budget::ThreadBudget;
use crate::config::{resolve_lsmr_config, resolve_precond_input, PyPreconditioner};
use crate::control::{run, PyControl};
use crate::convert::{
    coerce_to_slice, extract_columns, readonly_f64_1d, readonly_f64_1d_or_2d, readonly_u32_1d,
    readonly_u32_2d, value_err, warn_c_contiguous,
};
use crate::results::{emit_build_warnings, into_py_result, PyCoefficientLayout, PySolveResult};

#[pyfunction]
#[pyo3(signature = (design, y, weights=None, options=None, preconditioner=None, threads=None, *, start=None, control=None))]
#[allow(clippy::too_many_arguments, reason = "one per Python argument")]
pub fn solve<'py>(
    py: Python<'py>,
    design: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyAny>>,
    preconditioner: Option<&Bound<'py, PyAny>>,
    threads: Option<isize>,
    start: Option<&Bound<'py, PyAny>>,
    control: Option<&PyControl>,
) -> PyResult<PySolveResult> {
    let budget = ThreadBudget::new(threads)?;
    let params = resolve_lsmr_config(options)?;
    let precond = resolve_precond_input(preconditioner)?;
    let y = readonly_f64_1d_or_2d("y", y)?;
    let start = extract_start(start, y.shape())?;
    let weights = weights.map(|w| readonly_f64_1d("weights", w)).transpose()?;

    let y_arr = y.as_array();
    let start_arr = start.as_ref().map(|x| x.as_array());
    let w_view = weights.as_ref().map(|w| w.as_array());
    let source = extract_design(py, design)?;
    let design = source.input();
    if let Some(n_obs) = design.n_obs() {
        validate_rows(y.shape()[0], n_obs)?;
    }
    let result = run(py, budget, control, y_arr.len(), move |control| {
        let responses = responses(&y_arr, start_arr.as_ref());
        let w = w_view.map(coerce_to_slice);
        within::solve(design, responses, w.as_deref(), &params, precond, control)
    })?;
    emit_build_warnings(py, &result.warnings)?;
    into_py_result(py, result, y.shape())
}

/// Without a column, nothing in the solve would check the rows.
fn validate_rows(y_rows: usize, n_obs: usize) -> PyResult<()> {
    if y_rows != n_obs {
        return Err(value_err(format!(
            "y has {y_rows} rows but the design has {n_obs} observations"
        )));
    }
    Ok(())
}

/// `start` as an array with a column for each of `y`'s, whose shape is given.
fn extract_start<'py>(
    start: Option<&Bound<'py, PyAny>>,
    y: &[usize],
) -> PyResult<Option<PyReadonlyArrayDyn<'py, f64>>> {
    let Some(start) = start else { return Ok(None) };
    let start = readonly_f64_1d_or_2d("start", start)?;
    if start.shape()[1..] != y[1..] {
        return Err(value_err(format!(
            "start has shape {:?} but y has shape {y:?}: both need the same columns",
            start.shape()
        )));
    }
    Ok(Some(start))
}

/// Each column of `y`, with its start.
fn responses<'a>(
    y: &'a ArrayViewD<'_, f64>,
    start: Option<&'a ArrayViewD<'_, f64>>,
) -> Vec<ResponseInput<'a>> {
    let responses = extract_columns(y).into_iter().map(ResponseInput::new);
    match start.map(extract_columns) {
        None => responses.collect(),
        Some(start) => (responses.zip(start))
            .map(|(response, x)| response.with_start(x))
            .collect(),
    }
}

/// Holds its columns natively so the borrowed [`Effect`] can be rebuilt off-GIL.
#[pyclass(frozen, module = "within._within")]
#[pyo3(name = "Effect")]
pub struct PyEffect {
    levels: Vec<u32>,
    intercept: bool,
    slopes: Vec<Vec<f64>>,
}

#[pymethods]
impl PyEffect {
    #[new]
    #[pyo3(signature = (levels, intercept=true, slopes=None))]
    fn new<'py>(
        py: Python<'py>,
        levels: &Bound<'py, PyAny>,
        intercept: bool,
        slopes: Option<Vec<Bound<'py, PyAny>>>,
    ) -> PyResult<Self> {
        let levels = readonly_u32_1d("levels", levels)?;
        let level_view = levels.as_array();
        let slopes = (slopes.iter().flatten().enumerate())
            .map(|(j, z)| readonly_f64_1d(&format!("slopes[{j}]"), z))
            .collect::<PyResult<Vec<_>>>()?;
        let slope_views: Vec<_> = slopes.iter().map(|s| s.as_array()).collect();
        py.detach(|| -> Result<Self, BuildError> {
            let levels = level_view.to_vec();
            let slopes: Vec<Vec<f64>> = slope_views.iter().map(|s| s.to_vec()).collect();
            // Validate through the native constructor so the rules live in one place.
            Effect::new(&levels, intercept, slopes.iter().map(Vec::as_slice))?;
            Ok(Self {
                levels,
                intercept,
                slopes,
            })
        })
        .map_err(value_err)
    }
}

impl PyEffect {
    /// Infallible: `PyEffect::new` already validated these exact columns.
    fn as_effect(&self) -> Effect<'_> {
        Effect::new(
            &self.levels,
            self.intercept,
            self.slopes.iter().map(Vec::as_slice),
        )
        .expect("PyEffect columns were validated at construction")
    }
}

/// A native, categorical, or effect-based design supplied at the Python boundary.
enum DesignSource<'py> {
    /// An existing design, referenced because a native clone copies its slopes.
    Persistent(Py<PyDesign>),
    /// An `(n_obs, n_factors)` categories matrix, borrowed from numpy.
    Categories(PyReadonlyArray2<'py, u32>),
    /// Python-owned effect terms, retained so their native buffers can be borrowed off-GIL.
    Effects(Vec<Py<PyEffect>>),
}

/// A [`DesignSource`] borrowed for a call detached from the interpreter.
enum DesignInput<'a> {
    Persistent(&'a Design<'static>),
    Categories(ArrayView2<'a, u32>),
    Effects(&'a [Py<PyEffect>]),
}

impl DesignSource<'_> {
    fn input(&self) -> DesignInput<'_> {
        match self {
            Self::Persistent(design) => DesignInput::Persistent(design.get().as_design()),
            Self::Categories(categories) => DesignInput::Categories(categories.as_array()),
            Self::Effects(terms) => DesignInput::Effects(terms),
        }
    }
}

impl DesignInput<'_> {
    /// `None` for terms the build refuses: none at all, or of different lengths.
    fn n_obs(&self) -> Option<usize> {
        match self {
            Self::Persistent(design) => Some(design.n_obs()),
            Self::Categories(categories) => (categories.ncols() > 0).then(|| categories.nrows()),
            Self::Effects(terms) => {
                let mut lens = terms.iter().map(|term| term.get().levels.len());
                let n_obs = lens.next()?;
                lens.all(|len| len == n_obs).then_some(n_obs)
            }
        }
    }
}

impl<'a> IntoDesign<'a> for DesignInput<'a> {
    fn into_design(self) -> Result<Design<'a>, BuildError> {
        match self {
            Self::Persistent(design) => Ok(design.clone()),
            Self::Categories(categories) => Design::from_categories(categories),
            Self::Effects(terms) => Design::new(terms.iter().map(|term| term.get().as_effect())),
        }
    }
}

/// The design with storage of its own, for a solver that outlives the call.
struct Owned<'a>(DesignInput<'a>);

impl IntoDesign<'static> for Owned<'_> {
    fn into_design(self) -> Result<Design<'static>, BuildError> {
        match self.0 {
            // Shares its levels, which `into_owned` would copy.
            DesignInput::Persistent(design) => Ok(design.clone()),
            design => design.into_design().map(Design::into_owned),
        }
    }
}

fn extract_design<'py>(py: Python<'_>, design: &Bound<'py, PyAny>) -> PyResult<DesignSource<'py>> {
    if let Ok(design) = design.cast::<PyDesign>() {
        return Ok(DesignSource::Persistent(design.clone().unbind()));
    }
    if design.cast::<PyUntypedArray>().is_ok() {
        let categories = readonly_u32_2d("design", design)?;
        warn_c_contiguous(py, &categories.as_array())?;
        return Ok(DesignSource::Categories(categories));
    }
    let effects: Vec<Py<PyEffect>> = design.extract().map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "design must be a Design, a 2-D uint32 array, or a list of Effect",
        )
    })?;
    Ok(DesignSource::Effects(effects))
}

/// Persistent fixed-effects design with owned observation storage.
#[pyclass(frozen, module = "within._within")]
#[pyo3(name = "Design")]
pub struct PyDesign {
    design: Design<'static>,
}

#[pymethods]
impl PyDesign {
    #[new]
    #[pyo3(signature = (design, threads=None))]
    fn new(py: Python<'_>, design: &Bound<'_, PyAny>, threads: Option<isize>) -> PyResult<Self> {
        let budget = ThreadBudget::new(threads)?;
        let source = extract_design(py, design)?;
        let design = Owned(source.input());
        let design = budget.run(py, || design.into_design()).map_err(value_err)?;
        Ok(Self { design })
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.design.n_obs()
    }

    #[getter]
    fn n_dofs(&self) -> usize {
        self.design.n_dofs()
    }

    /// The layout of every solve's ``x`` on this design, and of its ``start``.
    #[getter]
    fn layout(&self) -> PyCoefficientLayout {
        PyCoefficientLayout {
            inner: self.design.layout().clone(),
        }
    }
}

impl PyDesign {
    fn as_design(&self) -> &Design<'static> {
        &self.design
    }
}

/// Persistent solver reusing preconditioners; the factorization happens once, at construction
/// or, under `Adaptive`, at escalation.
#[pyclass(frozen, module = "within._within")]
#[pyo3(name = "Solver")]
pub struct PySolver {
    solver: Solver<'static>,
    /// How many of `solver.warnings()` have been handed to Python.
    reported_warnings: AtomicUsize,
}

#[pymethods]
impl PySolver {
    #[new]
    #[pyo3(signature = (design, weights=None, preconditioner=None, threads=None, *, control=None))]
    fn new<'py>(
        py: Python<'py>,
        design: &Bound<'py, PyAny>,
        weights: Option<&Bound<'py, PyAny>>,
        preconditioner: Option<&Bound<'py, PyAny>>,
        threads: Option<isize>,
        control: Option<&PyControl>,
    ) -> PyResult<Self> {
        let budget = ThreadBudget::new(threads)?;
        let weights = weights.map(|w| readonly_f64_1d("weights", w)).transpose()?;
        let w_view = weights.as_ref().map(|w| w.as_array());
        let precond = resolve_precond_input(preconditioner)?;

        let source = extract_design(py, design)?;
        let design = source.input();
        let rows = design.n_obs().unwrap_or(0);
        let solver = run(py, budget, control, rows, move |control| {
            let w = w_view.map(coerce_to_slice);
            Ok(Solver::new(Owned(design), w.as_deref(), precond, control)?)
        })?;

        emit_build_warnings(py, solver.warnings())?;
        Ok(Self {
            reported_warnings: AtomicUsize::new(solver.warnings().len()),
            solver,
        })
    }

    /// `y` is `(n_obs,)`, or `(n_obs, k)` with one response per column.
    #[pyo3(name = "solve", signature = (y, options=None, threads=None, *, start=None, control=None))]
    fn solve_py<'py>(
        &self,
        py: Python<'py>,
        y: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyAny>>,
        threads: Option<isize>,
        start: Option<&Bound<'py, PyAny>>,
        control: Option<&PyControl>,
    ) -> PyResult<PySolveResult> {
        let budget = ThreadBudget::new(threads)?;
        let y = readonly_f64_1d_or_2d("y", y)?;
        let start = extract_start(start, y.shape())?;
        let (y_arr, start_arr) = (y.as_array(), start.as_ref().map(|x| x.as_array()));
        validate_rows(y.shape()[0], self.solver.n_obs())?;
        let params = resolve_lsmr_config(options)?;

        let result = run(py, budget, control, y_arr.len(), |control| {
            let responses = responses(&y_arr, start_arr.as_ref());
            self.solver.solve(responses, &params, control)
        })?;
        self.emit_deferred_warnings(py)?;
        into_py_result(py, result, y.shape())
    }

    /// The preconditioner in use, or ``None`` if unconfigured; picklable and reusable. Under
    /// ``Adaptive`` it is the Schwarz map once built, else the diagonal, which escalates when reused.
    #[getter]
    #[pyo3(name = "preconditioner")]
    fn preconditioner_py(&self) -> PyResult<Option<PyPreconditioner>> {
        match self.solver.preconditioner() {
            None => Ok(None),
            Some(p) => Ok(Some(PyPreconditioner::from(p.clone()))),
        }
    }

    /// Number of DOFs (coefficients) in the model.
    #[getter]
    fn n_dofs(&self) -> usize {
        self.solver.n_dofs()
    }

    /// Number of observations.
    #[getter]
    fn n_obs(&self) -> usize {
        self.solver.n_obs()
    }

    /// Whether an ``Adaptive`` solve has handed off to Schwarz; always ``False`` otherwise.
    #[getter]
    fn has_escalated(&self) -> bool {
        self.solver.has_escalated()
    }
}

impl PySolver {
    /// The Schwarz rung is built mid-solve, so the cursor hands each new warning to one caller.
    fn emit_deferred_warnings(&self, py: Python<'_>) -> PyResult<()> {
        let warnings = self.solver.warnings();
        let claimed_from = self
            .reported_warnings
            .fetch_max(warnings.len(), Ordering::AcqRel);
        if claimed_from < warnings.len() {
            emit_build_warnings(py, &warnings[claimed_from..])?;
        }
        Ok(())
    }
}
