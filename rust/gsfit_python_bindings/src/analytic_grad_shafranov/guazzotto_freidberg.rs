//! The Python class of Guazzotto and Freidberg's analytic equilibrium, `GuazzottoFreidberg`, holding `gsfit`'s.

use super::analytic_equilibrium_error::to_py_err;
use gsfit::analytic_grad_shafranov::guazzotto_freidberg::{GuazzottoFreidberg, ModelSurface};
use imas::ids::pf_active::PfActive as PfActiveIds;
use imas_python_bindings::{PyEquilibrium, PyMagnetics, PyParametersInput, PyPfActive, PyWall};
use ndarray::{Array1, Array2};
use numpy::borrow::PyReadonlyArray2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Guazzotto–Freidberg analytic Grad–Shafranov equilibrium.
///
/// Reference: L. Guazzotto & J. P. Freidberg, "Simple, general, realistic, robust,
/// analytic tokamak equilibria. Part 1", J. Plasma Phys. 87 (2021) 905870303.
///
/// The equilibrium is solved analytically by `solve`; `get_pf_active` then produces a pf_active IDS, `gsfit_rs.imas.PfActive`, whose
/// PF-coil currents (placed on the `(R, Z)` grid boundary) reproduce the vacuum field
/// consistent with the analytic solution, and fills the Equilibrium IDS with the free-boundary equilibrium. This yields a
/// self-consistent free-boundary test case that GSFit can be asked to reconstruct.
///
/// # Settings
///
/// It is constructed with its settings, `equilibrium.xml` with each file it links to written in its link's place, as an IMAS
/// `parameters_input`, as GSFit's `GradShafranov` is. Their XML is written to `equilibrium_ids`' `code/parameters`, and read into
/// `guazzotto_freidberg_settings`, whose structs are generated from the settings' XML schema,
/// `python/analytic_grad_shafranov/guazzotto_freidberg/settings_schema/xsd/equilibrium/equilibrium.xsd`.
///
/// # Flux convention
///
/// GF write the flux per radian, `Psi = R * A_phi`. Everything stored here follows the IMAS
/// convention instead, the total poloidal flux `psi = 2 * pi * R * A_phi` [weber], so `psi_0` and the
/// Equilibrium IDS are both `2 * pi` times GF's values, and `dpressure_dpsi` and `f_df_dpsi` are
/// `1 / (2 * pi)` times GF's `p'` and `ff'`.
///
/// # Normalised flux
///
/// GF's normalised flux, `psi_hat = psi / psi_0`, is 1 at `(x, y) = (0, 0)` and 0 on the plasma
/// boundary. It is **not** the IMAS `psi_norm`, which is 0 at the magnetic axis and 1 on the
/// boundary.
///
/// See `gsfit::analytic_grad_shafranov::guazzotto_freidberg::GuazzottoFreidberg`, which this holds.
#[pyclass(module = "gsfit_rs.analytic_grad_shafranov.guazzotto_freidberg", name = "GuazzottoFreidberg")]
pub struct PyGuazzottoFreidberg {
    pub inner: GuazzottoFreidberg,
}

/// Python accessible methods
#[pymethods]
impl PyGuazzottoFreidberg {
    /// Construct the analytic equilibrium from its settings; `solve` solves it.
    ///
    /// The settings are read into `guazzotto_freidberg_settings`, and the analytic problem is resolved from them. Every setting is
    /// described, in GF's notation, in the XML schemas in `python/analytic_grad_shafranov/guazzotto_freidberg/settings_schema/xsd/equilibrium/`.
    ///
    /// # Arguments
    /// * `parameters_input` - the settings, as a `gsfit_rs.dd_support.ParametersInput`, whose XML is `equilibrium.xml` with each file
    ///   it links to written in its link's place; it is written to `equilibrium_ids`' `code/parameters`, and read into
    ///   `guazzotto_freidberg_settings`
    ///
    /// # Errors
    /// A `ValueError` if the XML cannot be read into `guazzotto_freidberg_settings`: it is not well-formed, it is not `equilibrium.xml`,
    /// it holds an element which is not in the XML schema the structs were generated from, or lacks one, or a value cannot be read as
    /// its type. Or when the settings cannot be solved: a model surface GF's construction rejects; `a_minor` not between 0 and `r_geo`;
    /// a non-positive `nu`, `p_0` or `r0`; a zero `b0`; a grid with fewer than 4 points either way, `r_min <= 0`, an empty extent, or
    /// which does not contain the model surface; `n_psi_norm < 3`; or `n_radial_expansion < 1`.
    #[new]
    fn new(parameters_input: &PyParametersInput) -> PyResult<Self> {
        let inner: GuazzottoFreidberg = GuazzottoFreidberg::new(&parameters_input.inner).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    /// Solve the eigenvalue `alpha` and evaluate the analytic flux and plasma mask over the `(R, Z)` grid.
    ///
    /// # Errors
    /// A `RuntimeError` if the matching constraints are singular at the eigenvalue found.
    fn solve(&mut self) -> PyResult<()> {
        self.inner.solve().map_err(to_py_err)
    }

    /// Fit the PF-coil currents on the `(R, Z)` grid boundary so their vacuum field, added to the
    /// plasma's own field, reproduces the analytic flux at the `control_points`. Then store the
    /// resulting free-boundary equilibrium in the Equilibrium IDS, and post-process it. Requires
    /// `solve` first.
    ///
    /// The IDS holds the total flux, plasma plus coils, which is valid in the vacuum as well as
    /// inside the plasma. For a diverted plasma the magnetic axis, the X-points, the boundary flux
    /// and the plasma mask are found in that flux, as the Grad-Shafranov solver finds them; for a
    /// limited one they are the analytic ones. See `build_equilibrium_ids`.
    ///
    /// # Arguments
    /// * `coil_regularisation_weight` - Tikhonov weight `lambda^2` on the coil-current magnitude
    /// * `control_points` - `(n_control_point, 2)` array of `(r, z)` points where the flux is matched [metre]
    /// * `wall` - the wall IDS, `gsfit_rs.imas.Wall`: its limiter is copied into the Equilibrium IDS, where its limiter and vacuum vessel
    ///   bound a diverted plasma, and the post-processor traces the scrape-off layer legs up to it
    ///
    /// # Returns
    /// * `pf_active` - the pf_active IDS, `gsfit_rs.imas.PfActive`: one single-filament PF coil per boundary node, a rectangle of one
    ///   turn, carrying the fitted current, at the settings' `time`
    ///
    /// # Errors
    /// A `ValueError` if `control_points` is not `(n_control_point, 2)`. A `RuntimeError` if `solve` has not run, or if the free-boundary
    /// equilibrium cannot be built: no vacuum vessel in the wall, or no magnetic axis or boundary found in the total flux.
    fn get_pf_active(&mut self, coil_regularisation_weight: f64, control_points: PyReadonlyArray2<f64>, wall: PyRef<PyWall>) -> PyResult<PyPfActive> {
        // Unsolved before the shape of the points, as `gsfit` would say first
        self.inner.solved().map_err(to_py_err)?;
        let control_points_ndarray: Array2<f64> = control_points.to_owned_array();
        if control_points_ndarray.ncols() != 2 {
            return Err(PyValueError::new_err(
                "GuazzottoFreidberg.get_pf_active: control_points must have shape (n_control_point, 2)",
            ));
        }
        let control_r: Array1<f64> = control_points_ndarray.column(0).to_owned();
        let control_z: Array1<f64> = control_points_ndarray.column(1).to_owned();
        let pf_active_ids: PfActiveIds = self
            .inner
            .get_pf_active(coil_regularisation_weight, &control_r, &control_z, &wall.inner)
            .map_err(to_py_err)?;
        Ok(PyPfActive::new(pf_active_ids))
    }

    /// Fill the magnetic sensors' measurements with what the analytic plasma current plus `pf_active` produce at each sensor. Requires
    /// `solve` first. The sensors must already be in `magnetics`, with where they are: each flux loop's `name`, `type/index` = 1,
    /// `poloidal_flux`, and one `position`, and each poloidal field probe's `name`, `position` and `poloidal_angle`. Their measurements are
    /// overwritten.
    ///
    /// Each coil filament carries its coil's current at the first time of its experimental timebase, so each measurement is a signal
    /// with that one time, the first coil's, or the settings' `time` without any coils.
    ///
    /// The values are physical, as GSFit's own Greens tables give them: `magnetics/flux_loop(i1)/flux` is `Greens::psi`
    /// (= `2 pi R A_phi`, weber) at `position(0)`, and `magnetics/b_field_pol_probe(i1)/field` is
    /// `B_r cos(poloidal_angle) + B_z sin(poloidal_angle)` (tesla) at `position`, with GSFit's COCOS 13 `poloidal_angle`.
    ///
    /// # Arguments
    /// * `magnetics` - the magnetics IDS, `gsfit_rs.imas.Magnetics`, with the sensors' geometry already set; their measurements are
    ///   overwritten
    /// * `pf_active` - the pf_active IDS, `gsfit_rs.imas.PfActive`, typically the one `get_pf_active` returned
    ///
    /// # Errors
    /// A `ValueError` if the PF coils cannot be read, as for `GradShafranov.copy_from_pf_active_ids`, or the sensors' geometry cannot be
    /// read, as for `GradShafranov.greens_with_magnetics`. A `RuntimeError` if `solve` has not run, or if the Greens functions between the
    /// sensors and the plasma or the coils cannot be calculated.
    fn get_sensor_values(&self, mut magnetics: PyRefMut<PyMagnetics>, pf_active: PyRef<PyPfActive>) -> PyResult<()> {
        self.inner.get_sensor_values(&mut magnetics.inner, &pf_active.inner).map_err(to_py_err)
    }

    /// GF's model surface, the shape whose position, slope and curvature the analytic boundary is
    /// matched to at the matching points: the red curve in GF's figures. Elsewhere the analytic
    /// boundary is close to the model surface, but not on it. Does not need `solve`.
    ///
    /// The upper half is sampled uniformly in GF's angle-like parameter `theta`, from the outer
    /// midplane over the top to the inner midplane, and the lower half likewise back to the outer
    /// midplane. A half with an X-point is two ellipses, each sampled with half of the half's points.
    ///
    /// # Arguments
    /// * `n_point_per_half` - number of points on each of the upper and lower halves; must be even
    ///
    /// # Returns
    /// * `(r, z)` - the closed outline, anticlockwise from the outer midplane; its last point repeats
    ///   the first, so each is `2 * n_point_per_half + 1` long [metre]
    fn model_surface<'py>(&self, py: Python<'py>, n_point_per_half: usize) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let model_surface: ModelSurface = self.inner.model_surface(n_point_per_half);
        (model_surface.r.into_pyarray(py), model_surface.z.into_pyarray(py))
    }

    /// The eigenvalue [dimensionless]; a `RuntimeError` until `solve` has run
    #[getter]
    fn alpha(&self) -> PyResult<f64> {
        Ok(self.inner.solved().map_err(to_py_err)?.alpha)
    }

    /// Beta at `psi_hat = 1`, `2 * mu_0 * p_0 / B_0 ** 2` (GF Eq. 6.4), with GF's `B_0` the vacuum toroidal field at `r_geo`
    /// [dimensionless]; a `RuntimeError` until `solve` has run
    #[getter]
    fn beta_0(&self) -> PyResult<f64> {
        Ok(self.inner.solved().map_err(to_py_err)?.beta_0)
    }

    /// Diamagnetic change in the toroidal field (GF Eq. 6.4) [tesla]; a `RuntimeError` until `solve` has run
    #[getter]
    fn bt_diamagnetic_shift(&self) -> PyResult<f64> {
        Ok(self.inner.solved().map_err(to_py_err)?.bt_diamagnetic_shift)
    }

    /// Flux normalisation, `psi = psi_0 * psi_hat`: GF's `Psi_0` (Eq. 6.5) times `2 * pi` [weber]; a `RuntimeError` until `solve` has run
    #[getter]
    fn psi_0(&self) -> PyResult<f64> {
        Ok(self.inner.solved().map_err(to_py_err)?.psi_0)
    }

    /// The analytic flux, `psi_0 * psi_hat`, on every grid cell, shape `(n_z, n_r)` [weber]; a `RuntimeError` until `solve` has run.
    ///
    /// Outside the model box the truncated series is unphysical and can diverge; use `mask` to
    /// select the plasma.
    #[getter]
    fn psi_analytic<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.inner.solved().map_err(to_py_err)?.psi_analytic.clone().into_pyarray(py))
    }

    /// 1 inside the analytic plasma and 0 elsewhere, shape `(n_z, n_r)` [dimensionless]; a `RuntimeError` until `solve` has run
    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.inner.solved().map_err(to_py_err)?.mask.clone().into_pyarray(py))
    }

    /// The Equilibrium IDS, for reading with `gsfit_rs.imas.equilibrium_paths`. Only `code/parameters`, the settings, until
    /// `get_pf_active` has run.
    ///
    /// The IDS is copied into the returned object, so it is a snapshot: changes made on the Rust
    /// side afterwards are not seen by it.
    #[getter]
    fn equilibrium_ids(&self) -> PyEquilibrium {
        PyEquilibrium::new(self.inner.equilibrium_ids.clone())
    }
}
