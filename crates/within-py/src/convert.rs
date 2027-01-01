//! Shared numpy/Python coercion helpers bridging array and error types to the
//! native [`within`] API.

use std::borrow::Cow;

use numpy::ndarray::{ArrayView1, ArrayViewD, Axis};
use numpy::{
    Element, PyArrayDescrMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use within::{BuildError, SolveError, WithinError};

/// Convert a numpy array view to a contiguous slice, copying only if non-contiguous.
pub(crate) fn coerce_to_slice(arr: ArrayView1<'_, f64>) -> Cow<'_, [f64]> {
    match arr.to_slice() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(arr.to_vec()),
    }
}

/// Wrap a display-able error as a `PyValueError`.
pub(crate) fn value_err(e: impl std::fmt::Display) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string())
}

/// Wrap a display-able error as a `PyRuntimeError`.
pub(crate) fn runtime_err(e: impl std::fmt::Display) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string())
}

/// Input-validation failures become `ValueError`, runtime failures `RuntimeError`, and stops the
/// exception of their reason.
pub(crate) trait IntoPyErr {
    fn into_py_err(self) -> PyErr;
}

impl IntoPyErr for SolveError {
    fn into_py_err(self) -> PyErr {
        match self {
            SolveError::InvalidInput { .. } | SolveError::IndefinitePreconditioner { .. } => {
                value_err(self)
            }
            SolveError::Interrupted(reason) => reason.into(),
            _ => runtime_err(self),
        }
    }
}

impl IntoPyErr for WithinError {
    fn into_py_err(self) -> PyErr {
        match self {
            WithinError::Solve(e) => e.into_py_err(),
            WithinError::Build(BuildError::ThreadPool(_)) => runtime_err(self),
            WithinError::Build(BuildError::Interrupted(reason)) => reason.into(),
            _ => value_err(self),
        }
    }
}

/// The opaque PyO3 extraction failure names neither the expected array nor the actual one.
fn dtype_err<T: Element>(name: &str, dims: &str, obj: &Bound<'_, PyAny>) -> PyErr {
    let expected = numpy::dtype::<T>(obj.py());
    let got = match obj.cast::<PyUntypedArray>() {
        Ok(array) => {
            let (ndim, dtype) = (array.ndim(), array.dtype());
            // `np.unique` and `pandas.factorize` give int64 codes. The cast wraps others silently.
            let codes = expected.kind() == b'u'
                && matches!(dtype.kind(), b'i' | b'u')
                && !dtype.is_equiv_to(&expected);
            let hint = match codes {
                true => "; cast codes in [0, 2**32) with .astype(np.uint32)",
                false => "",
            };
            format!("a {ndim}-D array of dtype {dtype}{hint}")
        }
        Err(_) => obj.get_type().to_string(),
    };
    PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
        "{name} must be a {dims} {expected} array, got {got}"
    ))
}

/// Extract a `uint32` 1-D array, or raise a `TypeError` naming what came instead.
pub(crate) fn readonly_u32_1d<'py>(
    name: &str,
    obj: &Bound<'py, PyAny>,
) -> PyResult<PyReadonlyArray1<'py, u32>> {
    obj.extract()
        .map_err(|_| dtype_err::<u32>(name, "1-D", obj))
}

/// Extract a `float64` 1-D array, or raise a `TypeError` naming what came instead.
pub(crate) fn readonly_f64_1d<'py>(
    name: &str,
    obj: &Bound<'py, PyAny>,
) -> PyResult<PyReadonlyArray1<'py, f64>> {
    obj.extract()
        .map_err(|_| dtype_err::<f64>(name, "1-D", obj))
}

/// Extract a `float64` 1-D or 2-D array, or raise a `TypeError` naming what came instead.
pub(crate) fn readonly_f64_1d_or_2d<'py>(
    name: &str,
    obj: &Bound<'py, PyAny>,
) -> PyResult<PyReadonlyArrayDyn<'py, f64>> {
    let array = obj.extract::<PyReadonlyArrayDyn<'py, f64>>();
    (array.ok().filter(|array| matches!(array.ndim(), 1 | 2)))
        .ok_or_else(|| dtype_err::<f64>(name, "1-D or 2-D", obj))
}

/// Extract a `uint32` 2-D array, or raise a `TypeError` naming what came instead.
pub(crate) fn readonly_u32_2d<'py>(
    name: &str,
    obj: &Bound<'py, PyAny>,
) -> PyResult<PyReadonlyArray2<'py, u32>> {
    obj.extract()
        .map_err(|_| dtype_err::<u32>(name, "2-D", obj))
}

/// The one response of a 1-D `y`, or each column of a 2-D one; only a strided one is copied.
pub(crate) fn extract_columns<'a>(y: &'a ArrayViewD<'_, f64>) -> Vec<Cow<'a, [f64]>> {
    y.lanes(Axis(0)).into_iter().map(coerce_to_slice).collect()
}

pub(crate) fn warn_c_contiguous(
    py: Python<'_>,
    cats: &numpy::ndarray::ArrayView2<'_, u32>,
) -> PyResult<()> {
    // Warn only when row stride != 1, i.e. exactly when ingest must copy.
    let strides = cats.strides();
    if cats.nrows() > 1 && strides[0] != 1 {
        PyErr::warn(
            py,
            &py.get_type::<pyo3::exceptions::PyUserWarning>(),
            c"categories array is not F-contiguous (column-major). If the data \
             is already sorted by the largest factor, np.asfortranarray(categories) \
             gives faster solves; unsorted input is copied internally either way.",
            1,
        )?;
    }
    Ok(())
}
