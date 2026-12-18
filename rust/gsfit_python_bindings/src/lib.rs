//! The Python bindings of `gsfit`: the extension module `gsfit_rs`, which the Python package `gsfit_rs` re-exports.
//!
//! `gsfit` does the calculation. This crate does only what is Python's: it converts numpy arrays and Python objects, raises Python's
//! exceptions and emits its warnings, pickles, prints with `__repr__`, and reads through paths.

// Load for use in this file
use pyo3::prelude::*;

// Load modules
mod analytic_grad_shafranov;
mod circuit_equations;
mod circuit_equations_results_paths;
mod grad_shafranov;
mod greens;
mod greens_tables_paths;
mod plasma_current_components;
mod source_functions;

// Load structs and functions
use analytic_grad_shafranov::{PyBuxtonProkopyszyn, PyGuazzottoFreidberg};
use circuit_equations::PyCircuitEquations;
use circuit_equations_results_paths::{CIRCUIT_EQUATIONS_RESULTS_ROOT, PyCircuitEquationsResults};
use grad_shafranov::{PyGradShafranov, solve_grad_shafranov};
use greens::{
    greens_d_psi_d_r, greens_d_psi_d_z, greens_d2_psi_d_r_d_z, greens_d2_psi_d_r2, greens_d2_psi_d_z2, greens_d3_psi_d_r_d_z2, greens_d3_psi_d_r2_d_z,
    greens_d3_psi_d_z3, greens_py,
};
use greens_tables_paths::{GREENS_TABLES_ROOT, PyGreensTables};
use plasma_current_components::{PyPlasmaCurrentComponent, PyPlasmaCurrentComponents, calculate_plasma_current_components};
use source_functions::{PyEfitPolynomial, PyTensionedCubicBSpline};

/// A Python module implemented in Rust; bindings added here
#[pymodule]
fn gsfit_rs(py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Expose functions
    m.add_function(wrap_pyfunction!(greens_py, m)?)?;
    m.add_function(wrap_pyfunction!(greens_d_psi_d_r, m)?)?;
    m.add_function(wrap_pyfunction!(greens_d_psi_d_z, m)?)?;
    m.add_function(wrap_pyfunction!(greens_d2_psi_d_r2, m)?)?;
    m.add_function(wrap_pyfunction!(greens_d2_psi_d_r_d_z, m)?)?;
    m.add_function(wrap_pyfunction!(greens_d2_psi_d_z2, m)?)?;
    m.add_function(wrap_pyfunction!(greens_d3_psi_d_r_d_z2, m)?)?;
    m.add_function(wrap_pyfunction!(greens_d3_psi_d_r2_d_z, m)?)?;
    m.add_function(wrap_pyfunction!(greens_d3_psi_d_z3, m)?)?;
    m.add_function(wrap_pyfunction!(solve_grad_shafranov, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_plasma_current_components, m)?)?;

    // Expose current source classes
    m.add_class::<PyPlasmaCurrentComponents>()?;
    m.add_class::<PyPlasmaCurrentComponent>()?;
    m.add_class::<PyGradShafranov>()?;

    // Expose the circuit equations of the PF coils and the passive conductors
    m.add_class::<PyCircuitEquations>()?;

    // Expose source functions
    m.add_class::<PyEfitPolynomial>()?;
    m.add_class::<PyTensionedCubicBSpline>()?;

    // Expose analytic equilibria
    m.add_class::<PyGuazzottoFreidberg>()?;
    m.add_class::<PyBuxtonProkopyszyn>()?;

    // Expose the IMAS data dictionary as the `gsfit_rs.imas` submodule.
    // The classes themselves live in the `imas_python_bindings` crate, the Python bindings of the `imas` crate's structs;
    // this crate only mounts them, because it is the crate that builds the `cdylib`.
    let imas: Bound<'_, PyModule> = PyModule::new(py, "imas")?;
    imas_python_bindings::register(&imas)?;
    // GSFit's own structures, which are read through paths as the IDSs are, are mounted beside them, sharing their `Path`:
    // `GradShafranov.greens_tables` is a `GreensTables`, read with `gsfit_rs.imas.greens_tables_paths`, and `CircuitEquations.results` is a
    // `CircuitEquationsResults`, read with `gsfit_rs.imas.circuit_equations_results_paths`
    imas.add_class::<PyGreensTables>()?;
    imas.add(
        "greens_tables_paths",
        imas_python_bindings::PyPath::at_root(&GREENS_TABLES_ROOT).into_pyobject(py)?,
    )?;
    imas.add_class::<PyCircuitEquationsResults>()?;
    imas.add(
        "circuit_equations_results_paths",
        imas_python_bindings::PyPath::at_root(&CIRCUIT_EQUATIONS_RESULTS_ROOT).into_pyobject(py)?,
    )?;
    m.add_submodule(&imas)?;
    // `add_submodule` only sets the attribute; registering in `sys.modules` is what makes
    // `from gsfit_rs.imas import equilibrium_paths` work.
    py.import("sys")?.getattr("modules")?.set_item("gsfit_rs.imas", &imas)?;

    // Expose the data dictionary structures which are not IDSs, e.g. `ParametersInput`, as the
    // `gsfit_rs.dd_support` submodule, in the same way
    let dd_support: Bound<'_, PyModule> = PyModule::new(py, "dd_support")?;
    imas_python_bindings::register_dd_support(&dd_support)?;
    m.add_submodule(&dd_support)?;
    py.import("sys")?.getattr("modules")?.set_item("gsfit_rs.dd_support", &dd_support)?;

    Ok(())
}
