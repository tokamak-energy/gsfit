//! The plasma current's components from Python: `calculate_plasma_current_components`, which calculates every component from the IDSs, and
//! the classes it returns them in, `PlasmaCurrentComponents` and `PlasmaCurrentComponent`.

use crate::grad_shafranov::PyGradShafranov;
use gsfit::plasma_current_sources::{
    PlasmaCurrentComponent, PlasmaCurrentComponentRows, PlasmaCurrentComponents, PlasmaCurrentComponentsGrid, PlasmaCurrentComponentsTimeSlice,
};
use imas_python_bindings::{PyCoreProfiles, PyCoreSources};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Calculate the components of the toroidal plasma current on every time-slice of the equilibrium, from the IDSs; see
/// `gsfit::plasma_current_sources::calculate_plasma_current_components`.
///
/// # Arguments
/// * `equilibrium` - the post-processed equilibrium; only its Equilibrium IDS is read
/// * `core_profiles` - the core_profiles IDS, `gsfit_rs.imas.CoreProfiles`: the kinetic profiles, which the electron collisionality is written
///   into
/// * `core_sources` - the core_sources IDS, `gsfit_rs.imas.CoreSources`: the plasma's sources, which the bootstrap and ohmic currents are
///   written into, and which may hold the neutral beams' source
///
/// # Returns
/// The components, `PlasmaCurrentComponents`
///
/// # Errors
/// A `ValueError` when a component or the electron collisionality cannot be calculated, with the reason; `core_profiles` and `core_sources`
/// are not changed then.
#[pyfunction]
pub fn calculate_plasma_current_components(
    equilibrium: PyRef<'_, PyGradShafranov>,
    mut core_profiles: PyRefMut<'_, PyCoreProfiles>,
    mut core_sources: PyRefMut<'_, PyCoreSources>,
) -> PyResult<PyPlasmaCurrentComponents> {
    let inner: PlasmaCurrentComponents = gsfit::plasma_current_sources::calculate_plasma_current_components(
        &equilibrium.inner.equilibrium_ids,
        &mut core_profiles.inner,
        &mut core_sources.inner,
    )
    .map_err(PyValueError::new_err)?;

    Ok(PyPlasmaCurrentComponents { inner })
}

/// The toroidal plasma current, split into its components, on the flux surfaces of each equilibrium time-slice, as
/// `calculate_plasma_current_components` makes it.
///
/// Every quantity is an array of shape [n_time, n_psi_norm], one row per equilibrium time-slice, on its flux surfaces, `psi_norm`. A
/// component which was not calculated, e.g. the beam-driven current without the neutral beams' source, is NaN.
#[pyclass(module = "gsfit_rs", name = "PlasmaCurrentComponents")]
pub struct PyPlasmaCurrentComponents {
    pub inner: PlasmaCurrentComponents,
}

/// One component of the toroidal plasma current, on the flux surfaces of each equilibrium time-slice.
#[pyclass(module = "gsfit_rs", name = "PlasmaCurrentComponent")]
pub struct PyPlasmaCurrentComponent {
    /// The component's name, e.g. "bootstrap"
    name: String,
    /// The component's quantities, one row per time-slice
    rows: PlasmaCurrentComponentRows,
}

/// Python accessible methods
#[pymethods]
impl PyPlasmaCurrentComponents {
    /// The equilibrium time-slices' times, shape = [n_time] [second]
    #[getter]
    fn time<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.time().into_pyarray(py)
    }

    /// The poloidal flux of each flux surface, the equilibrium's `profiles_1d/psi`, shape = [n_time, n_psi_norm] [weber]
    #[getter]
    fn psi<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .grid_rows("psi", |grid: &PlasmaCurrentComponentsGrid| &grid.psi)
            .map_err(PyValueError::new_err)?
            .into_pyarray(py))
    }

    /// The normalised poloidal flux of each flux surface, the equilibrium's `profiles_1d/psi_norm`, shape = [n_time, n_psi_norm]
    /// [dimensionless]
    #[getter]
    fn psi_norm<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .grid_rows("psi_norm", |grid: &PlasmaCurrentComponentsGrid| &grid.psi_norm)
            .map_err(PyValueError::new_err)?
            .into_pyarray(py))
    }

    /// The normalised toroidal flux coordinate of each flux surface, the equilibrium's `profiles_1d/rho_tor_norm`,
    /// shape = [n_time, n_psi_norm] [dimensionless]
    #[getter]
    fn rho_tor_norm<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .grid_rows("rho_tor_norm", |grid: &PlasmaCurrentComponentsGrid| &grid.rho_tor_norm)
            .map_err(PyValueError::new_err)?
            .into_pyarray(py))
    }

    /// The poloidal cross-section inside each flux surface, the equilibrium's `profiles_1d/area`, shape = [n_time, n_psi_norm] [metre ** 2]
    #[getter]
    fn area<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .grid_rows("area", |grid: &PlasmaCurrentComponentsGrid| &grid.area)
            .map_err(PyValueError::new_err)?
            .into_pyarray(py))
    }

    /// The beam-driven current: the neutral beams' fast ions' current, shielded by the electrons
    #[getter]
    fn beam_driven(&self) -> PyResult<PyPlasmaCurrentComponent> {
        self.component("beam_driven", |time_slice: &PlasmaCurrentComponentsTimeSlice| &time_slice.beam_driven)
    }

    /// The bootstrap current
    #[getter]
    fn bootstrap(&self) -> PyResult<PyPlasmaCurrentComponent> {
        self.component("bootstrap", |time_slice: &PlasmaCurrentComponentsTimeSlice| &time_slice.bootstrap)
    }

    /// The diamagnetic current
    #[getter]
    fn diamagnetic(&self) -> PyResult<PyPlasmaCurrentComponent> {
        self.component("diamagnetic", |time_slice: &PlasmaCurrentComponentsTimeSlice| &time_slice.diamagnetic)
    }

    /// The ohmic current
    #[getter]
    fn ohmic(&self) -> PyResult<PyPlasmaCurrentComponent> {
        self.component("ohmic", |time_slice: &PlasmaCurrentComponentsTimeSlice| &time_slice.ohmic)
    }

    /// The Pfirsch-Schlüter current
    #[getter]
    fn pfirsch_schluter(&self) -> PyResult<PyPlasmaCurrentComponent> {
        self.component("pfirsch_schluter", |time_slice: &PlasmaCurrentComponentsTimeSlice| &time_slice.pfirsch_schluter)
    }

    /// Print to screen, to be used within Python
    fn __repr__(&self) -> String {
        let n_time: usize = self.inner.time_slice.len();

        let mut string_output = String::from("╔═════════════════════════════════════════════════════════════════════════════╗\n");
        string_output += &format!("║  {:<74} ║\n", "<gsfit_rs.PlasmaCurrentComponents>");
        if n_time == 0 {
            string_output += &format!("║  {:<74} ║\n", " no time-slice");
        } else {
            string_output += &format!(
                "║  {:<74} ║\n",
                format!(
                    " {n_time} time-slice(s), time = [{}, {}] second",
                    self.inner.time_slice[0].time,
                    self.inner.time_slice[n_time - 1].time
                )
            );
            // Which components were calculated, on any time-slice
            let mut component_names: Vec<&str> = Vec::new();
            let mut with_beam_driven: bool = false;
            let mut with_bootstrap: bool = false;
            let mut with_diamagnetic: bool = false;
            let mut with_ohmic: bool = false;
            let mut with_pfirsch_schluter: bool = false;
            for i_time in 0..n_time {
                let time_slice: &PlasmaCurrentComponentsTimeSlice = &self.inner.time_slice[i_time];
                with_beam_driven = with_beam_driven || !time_slice.beam_driven.j_phi.is_empty();
                with_bootstrap = with_bootstrap || !time_slice.bootstrap.j_phi.is_empty();
                with_diamagnetic = with_diamagnetic || !time_slice.diamagnetic.j_phi.is_empty();
                with_ohmic = with_ohmic || !time_slice.ohmic.j_phi.is_empty();
                with_pfirsch_schluter = with_pfirsch_schluter || !time_slice.pfirsch_schluter.j_phi.is_empty();
            }
            if with_beam_driven {
                component_names.push("beam_driven");
            }
            if with_bootstrap {
                component_names.push("bootstrap");
            }
            if with_diamagnetic {
                component_names.push("diamagnetic");
            }
            if with_ohmic {
                component_names.push("ohmic");
            }
            if with_pfirsch_schluter {
                component_names.push("pfirsch_schluter");
            }
            string_output += &format!("║  {:<74} ║\n", format!(" calculated = [{}]", component_names.join(", ")));
        }
        string_output.push_str("╚═════════════════════════════════════════════════════════════════════════════╝");

        string_output
    }
}

/// Rust only methods
impl PyPlasmaCurrentComponents {
    /// A component, one row per time-slice.
    ///
    /// # Arguments
    /// * `name` - the component's name
    /// * `component_of` - the component, of a time-slice
    ///
    /// # Errors
    /// A `ValueError` when the time-slices' flux surfaces cannot be the rows of one array
    fn component(&self, name: &str, component_of: fn(&PlasmaCurrentComponentsTimeSlice) -> &PlasmaCurrentComponent) -> PyResult<PyPlasmaCurrentComponent> {
        Ok(PyPlasmaCurrentComponent {
            name: name.to_string(),
            rows: self.inner.component_rows(name, component_of).map_err(PyValueError::new_err)?,
        })
    }
}

/// Python accessible methods
#[pymethods]
impl PyPlasmaCurrentComponent {
    /// The toroidal current density on each flux surface, `<j_phi / R> / <1 / R>`, as the data dictionary defines
    /// `core_profiles/profiles_1d/j_phi`, so that its integral over the cross-section is the toroidal current, shape = [n_time, n_psi_norm]
    /// [ampere / metre ** 2]
    #[getter]
    fn j_phi<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.rows.j_phi.clone().into_pyarray(py)
    }

    /// The toroidal current inside each flux surface, the integral of `j_phi` over the cross-section, by the trapezium rule in `area`,
    /// shape = [n_time, n_psi_norm] [ampere]
    #[getter]
    fn current_phi_inside<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.rows.current_phi_inside.clone().into_pyarray(py)
    }

    /// The flux-surface averaged parallel current on each flux surface, `<J . B> / B0`, with `B0` the equilibrium's
    /// `vacuum_toroidal_field/b0`, as the data dictionary defines `core_profiles/profiles_1d/j_total`; zero for the diamagnetic and
    /// Pfirsch-Schlüter currents, shape = [n_time, n_psi_norm] [ampere / metre ** 2]
    #[getter]
    fn j_parallel<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.rows.j_parallel.clone().into_pyarray(py)
    }

    /// Print to screen, to be used within Python
    fn __repr__(&self) -> String {
        let (n_time, n_psi_norm): (usize, usize) = self.rows.j_phi.dim();
        format!("PlasmaCurrentComponent({}: {n_time} time-slice(s), {n_psi_norm} flux surface(s))", self.name)
    }
}
