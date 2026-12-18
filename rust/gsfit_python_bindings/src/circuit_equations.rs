//! The Python class of the circuit equations of the PF coils and the passive conductors, `CircuitEquations`, holding `gsfit`'s.

use crate::circuit_equations_results_paths::PyCircuitEquationsResults;
use gsfit::circuit_equations::CircuitEquations;
use gsfit::greens::ConductorModel;
use imas_python_bindings::{PyPath, PyPfActive, PyPfPassive, read_path};
use ndarray::Array1;
use numpy::PyArrayMethods;
use numpy::borrow::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The circuit equations of the PF coils and the passive conductors: the currents which flow in them over time; see
/// `gsfit::circuit_equations::CircuitEquations`.
///
/// `solve` keeps the currents in `results`, a structure of GSFit's own, read with `get` and a path from
/// `gsfit_rs.imas.circuit_equations_results_paths`.
#[pyclass(module = "gsfit_rs", name = "CircuitEquations")]
pub struct PyCircuitEquations {
    pub inner: CircuitEquations,
}

/// Python accessible methods
#[pymethods]
impl PyCircuitEquations {
    /// Make the circuit model of the PF coils and the passive conductors: their self and mutual inductances, and their resistances.
    ///
    /// # Arguments
    /// * `pf_active` - The pf_active IDS, `gsfit_rs.imas.PfActive`: the PF coils, each with its current prescribed, or its voltage when it has
    ///   one (`coil(i1)/voltage`)
    /// * `pf_passive` - The pf_passive IDS, `gsfit_rs.imas.PfPassive`: the passive conductors, whose filaments, `loop(i1)/element(i2)`,
    ///   carry eddy currents
    /// * `conductor_model` - How each conductor is modelled when the mutual inductances are calculated, as
    ///   `equilibrium_settings/numerics/greens/conductor_model` says for the equilibrium: `point` or `finite_size`
    /// * `n_elliptic`, `n_thin_ring`, `n_multipole`, `relative_tolerance`, `n_subdivision_max` - The orders and the accuracy of the
    ///   finite size conductors' series, as `equilibrium_settings/numerics/greens/finite_size` says for the equilibrium; needed for
    ///   `finite_size` only
    ///
    /// # Errors
    /// `ValueError` if `conductor_model` is not recognized, or is `finite_size` without its orders and accuracy, if `relative_tolerance` is
    /// not greater than 0 and at most 1, or if the circuit model cannot be made; see `gsfit::circuit_equations::CircuitEquations::new`
    #[new]
    #[pyo3(signature = (pf_active, pf_passive, conductor_model, n_elliptic=None, n_thin_ring=None, n_multipole=None, relative_tolerance=None, n_subdivision_max=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pf_active: PyRef<PyPfActive>,
        pf_passive: PyRef<PyPfPassive>,
        conductor_model: &str,
        n_elliptic: Option<usize>,
        n_thin_ring: Option<usize>,
        n_multipole: Option<usize>,
        relative_tolerance: Option<f64>,
        n_subdivision_max: Option<usize>,
    ) -> PyResult<Self> {
        let selected_conductor_model: ConductorModel =
            ConductorModel::from_name(conductor_model, n_elliptic, n_thin_ring, n_multipole, relative_tolerance, n_subdivision_max)
                .map_err(PyValueError::new_err)?;
        let inner: CircuitEquations = CircuitEquations::new(&pf_active.inner, &pf_passive.inner, &selected_conductor_model).map_err(PyValueError::new_err)?;

        Ok(Self { inner })
    }

    /// Integrate the circuit equations from the first of `times_to_solve` to the last, and keep the currents in `results`, replacing any
    /// already there; see `gsfit::circuit_equations::CircuitEquations::solve`.
    ///
    /// # Arguments
    /// * `times_to_solve` - Times to solve the circuit equations at, increasing, [second]
    /// * `adaptive_time_stepping` - Whether the currents are kept at the times the integration stepped to, rather than interpolated
    ///   onto `times_to_solve`
    ///
    /// # Errors
    /// `ValueError` if the circuit equations cannot be integrated, with the reason
    pub fn solve(&mut self, times_to_solve: PyReadonlyArray1<f64>, adaptive_time_stepping: bool) -> PyResult<()> {
        let times_to_solve_ndarray: Array1<f64> = times_to_solve.to_owned_array();
        self.inner.solve(&times_to_solve_ndarray, adaptive_time_stepping).map_err(PyValueError::new_err)
    }

    /// Read the data at `path`, a path from `gsfit_rs.imas.circuit_equations_results_paths`, straight out of `results`.
    fn get<'py>(&self, py: Python<'py>, path: &PyPath) -> PyResult<Bound<'py, PyAny>> {
        read_path(py, &self.inner.results, "circuit_equations_results", path)
    }

    /// A copy of `results`, for reading with `gsfit_rs.imas.circuit_equations_results_paths`, or for pickling.
    ///
    /// Read the data with `get` instead. This copies the results on every access.
    #[getter]
    fn results(&self) -> PyCircuitEquationsResults {
        PyCircuitEquationsResults::new(self.inner.results.clone())
    }

    /// Print to screen, to be used within Python
    fn __repr__(&self) -> String {
        let version: &str = env!("CARGO_PKG_VERSION");

        let mut string_output = String::from("╔═════════════════════════════════════════════════════════════════════════════╗\n");
        string_output += &format!("║  {:<74} ║\n", "<gsfit_rs.CircuitEquations>");
        string_output += &format!("║  {:<74} ║\n", version);

        let n_pf: usize = self.inner.model.pf_active_coil_names.len();
        string_output += &format!(
            "║  {:<74} ║\n",
            format!(" PF coils = {n_pf}; with their voltage prescribed = {}", self.inner.model.n_voltage_prescribed)
        );
        let n_loop: usize = self.inner.model.pf_passive_loop_names.len();
        let n_element: usize = self.inner.model.pf_passive_loop_n_elements.iter().sum();
        string_output += &format!("║  {:<74} ║\n", format!(" passive conductors = {n_loop}; elements = {n_element}"));

        let time: &Array1<f64> = &self.inner.results.time;
        let n_time: usize = time.len();
        if n_time == 0 {
            string_output += &format!("║  {:<74} ║\n", " not solved yet");
        } else {
            string_output += &format!(
                "║  {:<74} ║\n",
                format!(" solved at {n_time} time(s), from {} to {} second", time[0], time[n_time - 1])
            );
        }

        string_output.push_str("╚═════════════════════════════════════════════════════════════════════════════╝");

        string_output
    }
}
