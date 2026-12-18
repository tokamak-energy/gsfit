//! The Python exception of an analytic equilibrium's error.

use gsfit::analytic_grad_shafranov::AnalyticEquilibriumError;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// The Python exception of an analytic equilibrium's error: a `ValueError` for what the method was given, a `RuntimeError` for what it
/// could not calculate
pub fn to_py_err(error: AnalyticEquilibriumError) -> PyErr {
    match error {
        AnalyticEquilibriumError::Input(message) => PyValueError::new_err(message),
        AnalyticEquilibriumError::Calculation(message) => PyRuntimeError::new_err(message),
    }
}
