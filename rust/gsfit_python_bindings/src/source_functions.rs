//! The Python classes of the source functions, `EfitPolynomial` and `TensionedCubicBSpline`, holding `gsfit`'s.

use gsfit::source_functions::{EfitPolynomial, SourceFunctionTraits, TensionedCubicBSpline};
use ndarray::{Array1, Array2};
use numpy::PyArray1;
use numpy::PyArrayMethods; // used in to convert python data into ndarray
use numpy::borrow::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// An EFIT polynomial source function; see `gsfit::source_functions::EfitPolynomial`
#[pyclass(module = "gsfit_rs", name = "EfitPolynomial")]
pub struct PyEfitPolynomial {
    pub inner: EfitPolynomial,
}

/// Python accessible methods
#[pymethods]
impl PyEfitPolynomial {
    /// Create a new EfitPolynomial; see `gsfit::source_functions::EfitPolynomial::new` for the arguments
    ///
    /// # Errors
    /// A `ValueError` when `exact` is `true`, but `coefficients` does not have `n_dof` values
    #[new]
    #[pyo3(signature = (n_dof, regularisations, exact=false, coefficients=None))]
    pub fn new(n_dof: usize, regularisations: PyReadonlyArray2<f64>, exact: bool, coefficients: Option<PyReadonlyArray1<f64>>) -> PyResult<Self> {
        // Change Python types into Rust types
        let regularisations_ndarray: Array2<f64> = regularisations.to_owned_array();
        let polynomial_coefficients_ndarray: Array1<f64> = match coefficients {
            Some(coefficients) => coefficients.to_owned_array(),
            None => Array1::zeros(0),
        };

        // Call the Rust constructor
        let inner: EfitPolynomial =
            EfitPolynomial::new(n_dof, regularisations_ndarray, exact, polynomial_coefficients_ndarray).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// Print to screen, to be used within Python
    fn __repr__(&self) -> String {
        let version: &str = env!("CARGO_PKG_VERSION");

        let mut string_output = String::from("╔═════════════════════════════════════════════════════════════════════════════╗\n");
        string_output += &format!("║ {:<75} ║\n", " <gsfit_rs.EfitPolynomial>");
        string_output += &format!("║  {:<74} ║\n", version);

        let n_dof: usize = self.inner.n_dof;
        string_output += &format!("║ {:<75} ║\n", format!(" n_dof = {}", n_dof.to_string()));
        string_output += &format!("║ {:<75} ║\n", format!(" exact = {}", self.inner.exact));
        if self.inner.exact {
            string_output += &format!("║ {:<75} ║\n", format!(" coefficients = {}", self.inner.dof_values));
        }

        string_output.push_str("╚═════════════════════════════════════════════════════════════════════════════╝");

        string_output
    }
}

/// A tensioned cubic B-spline source function; see `gsfit::source_functions::TensionedCubicBSpline`
#[pyclass(module = "gsfit_rs", name = "TensionedCubicBSpline")]
pub struct PyTensionedCubicBSpline {
    pub inner: TensionedCubicBSpline,
}

/// Python accessible methods
#[pymethods]
impl PyTensionedCubicBSpline {
    /// Create a new TensionedCubicBSpline
    #[new]
    pub fn new(regularisations: PyReadonlyArray2<f64>, interior_knots: PyReadonlyArray1<f64>, interval_tensions: PyReadonlyArray1<f64>) -> Self {
        // Change Python types into Rust types
        let regularisations_ndarray: Array2<f64> = regularisations.to_owned_array();
        let interior_knots_ndarray: Array1<f64> = interior_knots.to_owned_array();
        let interval_tensions_ndarray: Array1<f64> = interval_tensions.to_owned_array();

        // Call the Rust constructor
        Self {
            inner: TensionedCubicBSpline::new(regularisations_ndarray, interior_knots_ndarray, interval_tensions_ndarray),
        }
    }

    /// Print to screen, to be used within Python
    fn __repr__(&self) -> String {
        let version: &str = env!("CARGO_PKG_VERSION");

        let mut string_output = String::from("╔═════════════════════════════════════════════════════════════════════════════╗\n");
        string_output += &format!("║ {:<75} ║\n", " <gsfit_rs.TensionedCubicBSpline>");
        string_output += &format!("║  {:<74} ║\n", version);

        let n_dof: usize = self.inner.n_dof;
        string_output += &format!("║ {:<75} ║\n", format!(" n_dof = {}", n_dof.to_string()));

        string_output.push_str("╚═════════════════════════════════════════════════════════════════════════════╝");

        string_output
    }

    pub fn phi2_python(&self, j_index: usize, x_val: f64) -> f64 {
        self.inner.phi2(j_index, x_val)
    }

    pub fn psi2_python(&self, j_index: usize, x_val: f64) -> f64 {
        self.inner.psi2(j_index, x_val)
    }

    pub fn gamma4_python(&self, x_val: f64, rho: f64, delta: f64, hyperbolic_upper_cutoff: f64, hyperbolic_lower_cutoff: f64, delta_cutoff: f64) -> f64 {
        TensionedCubicBSpline::gamma4(x_val, rho, delta, hyperbolic_upper_cutoff, hyperbolic_lower_cutoff, delta_cutoff)
    }

    pub fn gamma3_python(&self, x_val: f64, rho: f64, delta: f64, hyperbolic_upper_cutoff: f64, hyperbolic_lower_cutoff: f64, delta_cutoff: f64) -> f64 {
        TensionedCubicBSpline::gamma3(x_val, rho, delta, hyperbolic_upper_cutoff, hyperbolic_lower_cutoff, delta_cutoff)
    }

    pub fn gamma2_python(&self, rho: f64, delta: f64, hyperbolic_upper_cutoff: f64, hyperbolic_lower_cutoff: f64, delta_cutoff: f64) -> f64 {
        TensionedCubicBSpline::gamma2(rho, delta, hyperbolic_upper_cutoff, hyperbolic_lower_cutoff, delta_cutoff)
    }

    pub fn source_function_value_single_dof_python(&self, psi_norm: f64, i_dof: usize) -> f64 {
        // convert single value to array of length 1 to reuse existing function
        let psi_norm_array: Array1<f64> = Array1::from_elem(1, psi_norm);
        self.inner.source_function_value_single_dof(&psi_norm_array, i_dof)[0]
    }

    pub fn source_function_integral_single_dof_python(&self, psi_norm: f64, i_dof: usize) -> f64 {
        // convert single value to array of length 1 to reuse existing function
        let psi_norm_array: Array1<f64> = Array1::from_elem(1, psi_norm);
        self.inner.source_function_integral_single_dof(&psi_norm_array, i_dof)[0]
    }

    pub fn get_array1<'py>(&self, py: Python<'py>, keys: Vec<String>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        // This class stores a flat set of named arrays (there is no nested data-tree), so we
        // resolve the leaf name from the final key. Accepting `Vec<String>` keeps the signature
        // consistent with the derive-macro `get_array1` used by the other `gsfit_rs` classes
        // (and with the `gsfit_rs.pyi` stub), so Python callers pass e.g. `["sigma1_array"]`.
        let name: &str = keys.last().map(String::as_str).unwrap_or("");
        match name {
            "interior_knots" => Ok(PyArray1::from_array(py, &self.inner.interior_knots)),
            "knots" => Ok(PyArray1::from_array(py, &self.inner.knots)),
            "interval_tensions" => Ok(PyArray1::from_array(py, &self.inner.interval_tensions)),
            "tensions" => Ok(PyArray1::from_array(py, &self.inner.tensions)),
            "delta_knots" => Ok(PyArray1::from_array(py, &self.inner.delta_knots)),
            "gamma2_array" => Ok(PyArray1::from_array(py, &self.inner.gamma2_array)),
            "gamma3_array" => Ok(PyArray1::from_array(py, &self.inner.gamma3_array)),
            "gamma4_array" => Ok(PyArray1::from_array(py, &self.inner.gamma4_array)),
            "sigma1_array" => Ok(PyArray1::from_array(py, &self.inner.sigma1_array)),
            "sigma2_array" => Ok(PyArray1::from_array(py, &self.inner.sigma2_array)),
            "tstar_array" => Ok(PyArray1::from_array(py, &self.inner.tstar_array)),
            _ => Err(PyValueError::new_err(format!("Unknown Array1 attribute: {:?}", keys))),
        }
    }
}
