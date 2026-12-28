// `__reduce__` methods return noisy PyO3 tuple types; allow the lint crate-wide.
#![allow(clippy::type_complexity)]

//! Thin PyO3 bridge exposing the [`within`] crate to Python as `within._within`.
//! Converts Python/numpy types to the native API and delegates all computation
//! to [`within`]; every heavy call detaches from the interpreter via [`Python::detach`].
//! Usage docs live in `python/within/` and the `within._within.pyi` stub.
//!
//! `gil_used = false`: no `&mut self`, no global state but the thread pools in [`budget`];
//! numpy inputs are read in place.
//! Callers must not mutate an array from another thread while a call reads it.

use pyo3::prelude::*;

mod api;
mod budget;
mod config;
mod control;
mod convert;
mod results;

use api::{solve, solve_batch, PyDesign, PyEffect, PySolver};
use config::{
    PyApproxCholConfig, PyApproxSchurConfig, PyLocalSolverConfig, PyLsmrOptions, PyPreconditioner,
    PyPreconditionerConfig, PyScalingConfig, PySchur, PyStaleness,
};
use control::PyControl;
use results::{PyBatchSolveResult, PyCoefficientLayout, PySolveResult, PyUnidentifiedDirection};

#[pymodule(gil_used = false)]
fn _within(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The logger's finest lines say `TRACE`, and `setLevel("TRACE")` works.
    inflight::name_trace_level(m.py())?;
    budget::register_fork_hook(m)?;
    m.add_class::<PySolveResult>()?;
    m.add_class::<PyBatchSolveResult>()?;
    m.add_class::<PyUnidentifiedDirection>()?;
    m.add_class::<PyCoefficientLayout>()?;
    m.add_class::<PyControl>()?;
    m.add_class::<PyLsmrOptions>()?;
    m.add_class::<PyStaleness>()?;
    m.add_class::<PyPreconditionerConfig>()?;
    m.add_class::<PyApproxCholConfig>()?;
    m.add_class::<PyApproxSchurConfig>()?;
    m.add_class::<PyLocalSolverConfig>()?;
    m.add_class::<PyScalingConfig>()?;
    m.add_class::<PySchur>()?;
    m.add_class::<PyPreconditioner>()?;
    m.add_class::<PySolver>()?;
    m.add_class::<PyDesign>()?;
    m.add_class::<PyEffect>()?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(solve_batch, m)?)?;
    Ok(())
}
