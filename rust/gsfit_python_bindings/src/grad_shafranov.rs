//! The Python class of the free-boundary Grad-Shafranov equation and its solution, `GradShafranov`, holding `gsfit`'s, and the function
//! which solves it, `solve_grad_shafranov`.

use crate::greens_tables_paths::{GREENS_TABLES_ROOT, PyGreensTables};
use gsfit::grad_shafranov::GradShafranov;
use gsfit::greens_storage::GreensTables;
use imas::Equilibrium as EquilibriumIds;
use imas_python_bindings::{
    PickleState, PickleStateError, PyCoreProfiles, PyEquilibrium, PyMagnetics, PyParametersInput, PyPath, PyPfActive, PyPfPassive, PyPulseSchedule, PyTf,
    PyWall, from_pickle_state_through_paths, read_path, to_pickle_state_through_paths,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::time::{SystemTime, SystemTimeError, UNIX_EPOCH};

/// The free-boundary Grad-Shafranov equation, and its solution, the equilibrium, stored as an IMAS `equilibrium` IDS.
///
/// It is built in the Equilibrium IDS the caller makes, `gsfit_rs.imas.Equilibrium`, which holds one time-slice for each time to
/// reconstruct, with its `time`, as which times to reconstruct is the caller's choice, e.g. from a database. Everything else is made
/// from GSFit's settings, `settings_equilibrium`:
/// * `code/parameters` - GSFit's settings, as XML text, which is where IMAS records the parameters of the code which made an IDS
/// * `time_slice(itime)` - on each time-slice, the (R, Z) grid in `profiles_2d(0)`, the normalised poloidal flux grid of the 1D profiles,
///   `profiles_1d/psi_norm`, and the weight of each magnetic sensor in the settings, in `constraints/<sensor>(i1)/weight`
///
/// The Greens tables are GSFit's own, which the data dictionary has no nodes for, so they are held alongside the IDS, in
/// `greens_tables`, whose structs are generated from the XSD schema `greens_storage.xsd`. Those between the grid points,
/// `greens_tables/grid/plasma`, are made from the settings too. The source functions, p' and ff', and the nonlinear solver are not
/// data, so are held alongside the IDS too.
///
/// The other IDSs are then copied in, by `copy_from_wall_ids`, `copy_from_tf_ids`, `copy_from_pf_active_ids`,
/// `copy_from_pf_passive_ids`, `copy_from_pulse_schedule_ids`, `copy_from_magnetics_ids` and `copy_from_core_profiles_ids`, and the Greens
/// tables with the PF coils,
/// the passive conductors and the magnetic sensors are calculated, by `greens_with_pf_active`, `greens_with_pf_passive` and
/// `greens_with_magnetics`, before `solve_grad_shafranov` solves it.
///
/// Read the IDS's data back through `get`, or `equilibrium_ids`, and a path from `gsfit_rs.imas.equilibrium_paths`; there are no
/// bespoke accessors. The Greens tables are read in Rust with their generated accessors, e.g. `greens_tables.flux_loop(name)`, and in
/// Python through the getter `greens_tables`, a copy, and a path from `gsfit_rs.imas.greens_tables_paths`.
///
/// # Settings
///
/// The equilibrium is constructed with GSFit's settings, `equilibrium.xml` with each file it links to written in its link's
/// place, as an IMAS `parameters_input`. They are validated against the XML schema in `parameters_input`, and only their XML is
/// kept: it is written to `code/parameters`, where IMAS records the parameters of the code which made an IDS.
///
/// They are also read into `settings_equilibrium`, whose structs are generated from the XML schema `equilibrium.xsd`, and
/// everything above is built from them. They are kept here, not in the IDS, as the Equilibrium IDS can also be made by another
/// code, whose `code/parameters` would not hold GSFit's settings.
///
/// See `gsfit::grad_shafranov::GradShafranov`, which this holds.
#[pyclass(module = "gsfit_rs", name = "GradShafranov")]
pub struct PyGradShafranov {
    pub inner: GradShafranov,
}

/// Python accessible methods
#[pymethods]
impl PyGradShafranov {
    /// Construct the equilibrium from GSFit's settings, in the Equilibrium IDS the caller made with the times to reconstruct.
    ///
    /// The settings are read into `settings_equilibrium`, and everything else is made from them, on every time-slice of
    /// `equilibrium_ids`: the grid, the normalised poloidal flux grid of the 1D profiles, and the magnetic sensors' weights; and alongside
    /// the IDS, the Greens tables between the grid points, the source functions and the nonlinear solver. See `GradShafranov`.
    ///
    /// # Arguments
    /// * `parameters_input` - GSFit's settings, the Equilibrium IDS is filled from:
    ///   - `parameters_input.parameters_value` = XML data as a string: `equilibrium.xml`, with each file it links to written in its link's place
    ///   - `parameters_input.schema` = XML schema as a string
    ///   - `parameters_input.parameters_default` = default XML values as a string
    /// * `equilibrium_ids` - the Equilibrium IDS to fill, `gsfit_rs.imas.Equilibrium`: one time-slice for each time to reconstruct, holding
    ///   its `time`, in increasing order, and none of what is made here: `code/parameters`, and on each time-slice `profiles_2d`,
    ///   `profiles_1d/psi_norm`, and the constraints which the fit settings make. It is copied: the `GradShafranov` fills and solves its
    ///   own copy, which `get` and `equilibrium_ids` read, and `equilibrium_ids` itself is left as it was
    ///
    /// # Errors:
    /// * `ValueError` if:
    ///   - there is no XSD schema, or it cannot be read
    ///   - there is no XML, or it is not well-formed
    ///   - the XML does not follow the XSD schema
    ///   - the XML cannot be read into `settings_equilibrium` data types, e.g. an integer too large for its type
    ///   - `equilibrium_ids` has no time-slices, a time which is not finite, times which do not increase, or already holds what is made here
    ///   - the settings cannot make an equilibrium, e.g. a radial grid which goes negative
    #[new]
    fn new(parameters_input: &PyParametersInput, equilibrium_ids: PyRef<PyEquilibrium>) -> PyResult<Self> {
        let inner: GradShafranov = GradShafranov::new(&parameters_input.inner, equilibrium_ids.inner.clone()).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// Copy the limiter from the wall IDS into the Equilibrium IDS.
    ///
    /// Copies `wall/description_2d(0)/limiter/unit(i)` into `equilibrium/limiter/unit(i)`, in the
    /// same order, so `unit(0)` is still the vacuum vessel contour. The solver and the post-processor
    /// read the limiter from the Equilibrium IDS, so this has to be called before
    /// `solve_grad_shafranov`.
    ///
    /// Any limiter already in the Equilibrium IDS is replaced, so calling this twice does not repeat
    /// the units.
    ///
    /// # Arguments
    /// * `wall` - the wall IDS, `gsfit_rs.imas.Wall`, as a database reader's `setup_wall` makes it
    ///
    /// # Errors
    /// A `ValueError` when the wall has no `description_2d`, or no limiter units, or a unit's outline is empty or does not have
    /// one `z` for each `r`.
    fn copy_from_wall_ids(&mut self, wall: PyRef<PyWall>) -> PyResult<()> {
        self.inner.copy_from_wall_ids(&wall.inner).map_err(PyValueError::new_err)
    }

    /// Copy the vacuum toroidal field from the tf IDS into the Equilibrium IDS.
    ///
    /// Fills `equilibrium/vacuum_toroidal_field/r0` from `tf/r0`, and `equilibrium/vacuum_toroidal_field/b0`
    /// from `tf/b_field_phi_vacuum_r`. That is on the experimental timebase, so it is interpolated onto the
    /// reconstruction times, which are the times of the time-slices of the Equilibrium IDS, and divided by
    /// `r0`. The solver and the post-processor read the vacuum toroidal field from the Equilibrium IDS, so
    /// this has to be called before `solve_grad_shafranov`.
    ///
    /// `tf/b_field_phi_vacuum_r` is the poloidal-current function in vacuum, which GSFit writes as
    /// `f_vac = R0 * B_phi0 = MU_0 * i_rod / (2 * PI)`. So the rod current is not stored separately: it is
    /// `i_rod = 2 * PI * f_vac / MU_0`, and `solve_grad_shafranov` converts it where it is needed. The data dictionary
    /// has no node for a rod current outside `tf/coil(i)/current`, and one signal cannot disagree with itself.
    ///
    /// Any vacuum toroidal field already in the Equilibrium IDS is replaced.
    ///
    /// # Sign
    ///
    /// `tf/b_field_phi_vacuum_r` is signed: the data dictionary reads "Positive sign means counter-clockwise when
    /// viewed from above". The sign carries through to `f_vac`, and from there into `f`, `q`, `profiles_2d/b_field_phi`
    /// and the diamagnetic flux constraint, so a database reader must supply it signed rather than as a magnitude.
    ///
    /// # Arguments
    /// * `tf` - the tf IDS, `gsfit_rs.imas.Tf`, as a database reader's `setup_tf` makes it
    ///
    /// # Errors
    /// A `ValueError` when `tf/r0` is not a positive major radius, when `tf/b_field_phi_vacuum_r` is unset, does not have
    /// one `data` for each `time`, or has fewer than 2 points, or when it cannot be interpolated onto the reconstruction
    /// times, e.g. because its timebase does not cover them.
    fn copy_from_tf_ids(&mut self, tf: PyRef<PyTf>) -> PyResult<()> {
        self.inner.copy_from_tf_ids(&tf.inner).map_err(PyValueError::new_err)
    }

    /// Copy the PF coil currents from the pf_active IDS onto every time-slice of the Equilibrium IDS.
    ///
    /// Fills, for every coil in `pf_active/coil(i1)`, in the same order, on every time-slice of the Equilibrium IDS:
    /// * `equilibrium/time_slice(itime)/constraints/pf_current(i1)/name` - a custom key: `pf_active/coil(i1)/name`
    /// * `.../measured` - `pf_active/coil(i1)/current`, which is on the experimental timebase, interpolated onto the
    ///   time-slice's time, [ampere]
    /// * `.../source` - `pf_active/coil(i1)/current`, the path the measurement was read from
    /// * `.../time_measurement` - the time-slice's own time, because the current is interpolated rather than taken
    ///   at one of the times it was measured, [second]
    ///
    /// The solver reads the PF coil currents from the Equilibrium IDS, so this has to be called before
    /// `solve_grad_shafranov`. The solver multiplies them by the Greens tables, `greens_tables/grid/pf_active(i1)`, so the coils
    /// have to be in the same order as those, which the solver checks by name.
    ///
    /// Any PF coil currents already on a time-slice are replaced, so calling this twice does not repeat them.
    ///
    /// # Arguments
    /// * `pf_active` - the pf_active IDS, `gsfit_rs.imas.PfActive`, holding the PF coils and their currents, as a database reader's
    ///   `setup_pf_active` makes it
    ///
    /// # Errors
    /// A `ValueError` when the PF coils cannot be read: a coil without a name of its own, or without elements, or without a current with one
    /// value for each time, or with a voltage without one value for each time, or an element which is not a rectangle at a positive major
    /// radius, of a positive width and height, at a finite height. Or when `pf_active/coil` is empty, or when a coil's current cannot be
    /// interpolated onto the reconstruction times, e.g. because its timebase does not cover them.
    fn copy_from_pf_active_ids(&mut self, pf_active: PyRef<PyPfActive>) -> PyResult<()> {
        self.inner.copy_from_pf_active_ids(&pf_active.inner).map_err(PyValueError::new_err)
    }

    /// Make the degrees of freedom the passive conductors' currents are fitted with, from the fit settings and the passive
    /// conductors' filaments, and copy them, with their regularisations, onto every time-slice of the Equilibrium IDS.
    ///
    /// The fit settings, `equilibrium_settings/pf_passive_dof/passive`, say which passive conductors to fit, each found in
    /// `pf_passive/loop` by its `name`, and how. Fills, for each of them, in the order of the fit settings, on every time-slice
    /// of the Equilibrium IDS:
    /// * `equilibrium/time_slice(itime)/constraints/pf_passive_current(i1)/name` - a custom key: the passive conductor's `name`
    /// * `.../dof(i2)` - a custom key: one for each degree of freedom the conductor's current is fitted with, as its
    ///   `current_distribution_type` says:
    ///   - `constant_current_density`: one, `constant_current_density`, whose `current_distribution` is each element's `area`, so that its
    ///     amplitude is the current density
    ///   - `eig`: the conductor's `n_dof` slowest decaying eigenmodes, `eig_01`, `eig_02`, ..., from its mutual inductances and
    ///     resistances, each with its `current_distribution`, 100 times the eigenvector normalised to a length of 1, and its
    ///     `time_constant`, [second]
    /// * `.../regularisations` - a custom key: from the fit settings, shape = (n_regularisations, n_dof)
    /// * `.../regularisations_weight` - a custom key: from the fit settings, [dimensionless]
    ///
    /// `pf_passive_current(i1)` is where the data dictionary puts the current in a passive loop. GSFit does not measure that current:
    /// it fits it, as an amplitude for each of the loop's degrees of freedom, and the regularisations are what constrain the fit. So
    /// `measured`, `source` and `time_measurement` are left unset.
    ///
    /// `greens_with_pf_passive` reads the degrees of freedom, and the solver the regularisations, from the Equilibrium IDS, so this has
    /// to be called before both. The solver fits the amplitudes with the Greens tables, `greens_tables/grid/pf_passive(i1)/dof(i2)`, so the
    /// loops and their degrees of freedom have to be in the same order as those, which the solver checks by name.
    ///
    /// Fit settings with no passive conductors are allowed: the equilibrium then has none. Any passive conductors already on a
    /// time-slice are replaced, so calling this twice does not repeat them.
    ///
    /// Each element's area, which the degrees of freedom need, is calculated from its geometry, `element(i2)/geometry/oblique`, as the Greens
    /// functions take it, so `element(i2)/area` is not read.
    ///
    /// # Arguments
    /// * `pf_passive` - the pf_passive IDS, `gsfit_rs.imas.PfPassive`, holding the passive conductors' filaments, as a database reader's
    ///   `setup_pf_passive` makes it
    ///
    /// # Errors
    /// A `ValueError` when the passive conductors cannot be read, see `check_pf_passive_ids`: a passive conductor without a name of its own, or
    /// without elements, or an element which is not an oblique parallelogram at a positive major radius, with sides of positive length, at a
    /// finite height and with finite angles. Or when a passive conductor in the fit settings is not in the pf_passive IDS, or is in the fit
    /// settings twice, or when its fit settings cannot make its degrees of freedom: an `n_dof` which is not 1 for `constant_current_density`,
    /// or is more than its elements for `eig`, a resistivity which is not positive for `eig`, or regularisations which are not of shape
    /// (n_regularisations, n_dof), with one weight each.
    fn copy_from_pf_passive_ids(&mut self, pf_passive: PyRef<PyPfPassive>) -> PyResult<()> {
        self.inner.copy_from_pf_passive_ids(&pf_passive.inner).map_err(PyValueError::new_err)
    }

    /// Copy the gap definitions from the pulse_schedule IDS onto every time-slice of the Equilibrium IDS.
    ///
    /// Fills `equilibrium/time_slice(itime)/boundary/gap(i)/name`, `.../description`, `.../r`, `.../z` and
    /// `.../angle` from `pulse_schedule/position_control/gap(i)`, in the same order, on every time-slice
    /// of the Equilibrium IDS. `.../value` is left unset, for the equilibrium post-processor to calculate.
    ///
    /// A gap is a reference point and a direction. Its value is the distance from the reference point to the plasma
    /// boundary along that direction. The pulse schedule's reference waveforms, `gap(i)/value`, are not read: GSFit
    /// measures the gaps, it does not control them.
    ///
    /// Every time-slice gets the definitions, including one which does not converge: where the gaps are
    /// measured from is known whether or not the plasma is found, and it keeps the gap array the same
    /// length on every time-slice. Only the value of such a slice is left unset.
    ///
    /// The pulse schedule is optional: without this call, or with a pulse schedule which has no gaps, the
    /// equilibrium has no gaps. Any gaps already on a time-slice are replaced, so calling this twice does
    /// not repeat them.
    ///
    /// # Angle convention
    ///
    /// The data dictionary gives `pulse_schedule/position_control/gap/angle` only as the "angle between the direction
    /// in which the gap is measured (in the poloidal cross-section) and the horizontal axis", without a sense of rotation.
    /// `equilibrium/time_slice/boundary/gap/angle` is explicit: "measured clockwise from radial cylindrical vector
    /// (grad R) to gap vector (pointing away from reference point)".
    ///
    /// GSFit reads the pulse schedule's angle in the equilibrium's convention, and copies it across unchanged, so
    /// that the two IDSs cannot disagree. Clockwise is in the usual plot with `R` to the right and `Z` upwards, the
    /// same sense as `profiles_2d/theta`, so the gap direction is `(cos(angle), -sin(angle))` in `(R, Z)`. A database
    /// reader holding a counter-clockwise angle must convert it.
    ///
    /// # Arguments
    /// * `pulse_schedule` - the pulse_schedule IDS, `gsfit_rs.imas.PulseSchedule`, as a database reader's
    ///   `setup_pulse_schedule` makes it
    ///
    /// # Errors
    /// A `ValueError` when a gap has no `name`, or the `name` of an earlier gap, or when its reference point is not
    /// at a positive major radius `r` and a finite `z`, or its `angle` is not finite.
    fn copy_from_pulse_schedule_ids(&mut self, pulse_schedule: PyRef<PyPulseSchedule>) -> PyResult<()> {
        self.inner.copy_from_pulse_schedule_ids(&pulse_schedule.inner).map_err(PyValueError::new_err)
    }

    /// Copy the magnetic sensors' measurements from the Magnetics IDS onto every time-slice of the Equilibrium IDS.
    ///
    /// Only the sensors in the fit settings, `equilibrium_settings/constraints`, are copied, and each of them has to be in the magnetics
    /// IDS. Each measurement is on the experimental timebase, so it is interpolated onto the time-slice's time. On every time-slice
    /// of the Equilibrium IDS, for every sensor in the fit settings, in the order of the Magnetics IDS:
    /// * `magnetics/b_field_pol_probe(i1)/field` fills `equilibrium/time_slice(itime)/constraints/b_field_pol_probe(i1)`, [tesla]
    /// * `magnetics/flux_loop(i1)/flux` fills `.../constraints/flux_loop(i1)`, [weber]
    /// * `magnetics/rogowski_coil(i1)/current` fills `.../constraints/rogowski_coil(i1)`, a custom key, as the data dictionary has
    ///   no constraint for Rogowski coils, [ampere]
    /// * `magnetics/diamagnetic_flux(0)/data` fills `.../constraints/diamagnetic_flux`, [weber]
    /// * `magnetics/ip(0)/data` fills `.../constraints/ip`, [ampere]
    ///
    /// And the constraints at points which can move, custom keys of both IDSs, each point interpolated onto the time-slice's time; a point
    /// not known at a time-slice, e.g. outside its timebase, is NaN there, and is not fitted:
    /// * `magnetics/isoflux(i1)/position_1` and `/position_2` fill `.../constraints/isoflux(i1)/position_1` and `/position_2`, with
    ///   `measured`, the flux difference between them, zero, [metre]
    /// * `magnetics/isoflux_boundary(i1)/position` fills `.../constraints/isoflux_boundary(i1)/position`, with `measured`, the flux there
    ///   minus that at the boundary, zero, [metre]
    /// * `magnetics/stationary_point(i1)/position` fills `.../constraints/stationary_point(i1)/position`, with the `measured` of
    ///   `d_psi_d_r` and `d_psi_d_z`, zero, [metre]
    ///
    /// Each constraint gets:
    /// * `name` - a custom key: the sensor's `name`, or the `method_name` for `ip`. `diamagnetic_flux` has none, as in the data
    ///   dictionary, because there is only one
    /// * `measured` - the measurement, interpolated onto the time-slice's time
    /// * `source` - the path the measurement was read from, e.g. `magnetics/b_field_pol_probe(i1)/field`
    /// * `time_measurement` - the time-slice's own time, because the measurement is interpolated rather than taken at one of the
    ///   times it was measured, [second]
    ///
    /// `diamagnetic_flux` and `ip` are single constraints. GSFit accepts a single diamagnetic flux, `magnetics/diamagnetic_flux(0)`, so
    /// the signals of several diamagnetic loops are averaged into one before it is added to the Magnetics IDS. It is left unset without
    /// fit settings for it, and is NaN when its fit settings do not include it and the Magnetics IDS has none. The plasma current, which
    /// has no fit settings, is the Magnetics IDS's generally recommended method of
    /// calculating it, the first, and is left unset when the Magnetics IDS has none.
    ///
    /// Each constraint also keeps what `GradShafranov::new` set from the sensor's fit settings, found by the sensor's name, or for the
    /// diamagnetic flux, from its own: its `weight` and `expected_value`, a custom key.
    ///
    /// Any magnetic constraints already on a time-slice are replaced, so calling this twice does not repeat them.
    ///
    /// # Arguments
    /// * `magnetics` - the magnetics IDS, `gsfit_rs.imas.Magnetics`, as a database reader's `setup_magnetics` makes it
    ///
    /// # Errors
    /// A `ValueError` when the magnetics IDS cannot be read: a probe, flux loop or Rogowski coil without a name, or with the name of an
    /// earlier one, or a measurement without at least one time, and one value per time, or a constraint at points which can move whose
    /// time trace cannot be interpolated. Or when a sensor in the fit settings is not in the Magnetics IDS, when the Magnetics IDS holds
    /// more than one diamagnetic flux, or when a measurement cannot be interpolated onto the reconstruction times, e.g. because its
    /// timebase does not cover them. The diamagnetic flux is the exception: a time-slice it cannot be interpolated onto gets a `weight` of
    /// 0 instead.
    fn copy_from_magnetics_ids(&mut self, magnetics: PyRef<PyMagnetics>) -> PyResult<()> {
        self.inner.copy_from_magnetics_ids(&magnetics.inner).map_err(PyValueError::new_err)
    }

    /// Make the pressure constraints from the core_profiles IDS, on every time-slice of the Equilibrium IDS.
    ///
    /// When the fit settings, `equilibrium_settings/constraints/pressure/pressure`, include pressure, there is one constraint for each
    /// point of `core_profiles/profiles_2d(itime)`, which must be on the same irregular (R, Z) grid, `irregular_rz_na`, at every time.
    /// `core_profiles/profiles_2d(itime)/pressure_thermal` is on the experimental timebase, so it is interpolated onto the time-slice's
    /// time. On every time-slice of the Equilibrium IDS, `equilibrium/time_slice(itime)/constraints/pressure(i1)` gets, for point i1:
    /// * `name` - a custom key: `sensor_name_prefix` followed by the point's two-digit number, from 1, e.g. `PRESSURE01`
    /// * `measured` - the thermal pressure, interpolated onto the time-slice's time; NaN when either of the times it is interpolated
    ///   between is NaN, or the time-slice is outside the times of `core_profiles/profiles_2d`. The solver does not fit a NaN
    /// * `position/r`, `position/z` - the point, `core_profiles/profiles_2d(itime)/grid/dim1(i1)` and `.../dim2(i1)`
    /// * `source` - the path the measurement was read from, `core_profiles/profiles_2d(:)/pressure_thermal(i1,0)`
    /// * `time_measurement` - the time-slice's own time, because the measurement is interpolated rather than taken at one of the times it
    ///   was measured, [second]
    /// * `weight` - the fit settings' `weight`
    /// * `expected_value` - a custom key: the fit settings' `expected_value`, the magnitude the measurement is normalised by, so that
    ///   the solver's least-squares weight is `weight / expected_value`
    ///
    /// When the fit settings do not include pressure, there are no pressure constraints. Any pressure constraints already on a time-slice
    /// are replaced, so calling this twice does not repeat them.
    ///
    /// # Arguments
    /// * `core_profiles` - the core_profiles IDS, `gsfit_rs.imas.CoreProfiles`, holding `core_profiles/profiles_2d`, as a database reader's
    ///   `setup_core_profiles` makes it
    ///
    /// # Errors
    /// A `ValueError` when the fit settings include pressure but have no `sensor_name_prefix`, `weight` or `expected_value`, or when the
    /// kinetic profiles cannot be read: a `profiles_2d(itime)` at a time which is not finite, or not later than the one before it, not on the
    /// irregular (R, Z) grid `irregular_rz_na`, or at other points than `profiles_2d(0)`, a point which is not at a positive major radius and
    /// a finite height, or a `pressure_thermal` without one value for each point. Or when `core_profiles/profiles_2d` has fewer than two
    /// times.
    fn copy_from_core_profiles_ids(&mut self, core_profiles: PyRef<PyCoreProfiles>) -> PyResult<()> {
        self.inner.copy_from_core_profiles_ids(&core_profiles.inner).map_err(PyValueError::new_err)
    }

    /// Calculate the Greens function with the PF coils
    /// The Greens tables are stored within self. Example data structure:
    /// `greens_tables/grid/pf_active(i)/psi`, one for each `pf_active/coil(i)`, in the same order
    ///
    /// # Arguments
    /// * `pf_active` - the pf_active IDS, `gsfit_rs.imas.PfActive`, holding the PF coils' filaments
    ///
    /// # Errors
    /// A `ValueError` when the PF coils cannot be read, see `copy_from_pf_active_ids`, when a coil's filaments cannot be described as
    /// conductors, or the Greens tables cannot be calculated with the settings' `numerics/greens/conductor_model`
    fn greens_with_pf_active(&mut self, pf_active: PyRef<PyPfActive>) -> PyResult<()> {
        self.inner.greens_with_pf_active(&pf_active.inner).map_err(PyValueError::new_err)
    }

    /// Calculate the Greens function with the passive conductors
    /// The Greens tables are stored within self. Example data structure:
    /// `greens_tables/grid/pf_passive(i)/dof(j)/psi`
    ///
    /// The degrees of freedom are the equilibrium's, `time_slice(itime)/constraints/pf_passive_current(i1)/dof(i2)`, which
    /// `copy_from_pf_passive_ids` makes from the fit settings, so it has to be called first, with the same `pf_passive`.
    ///
    /// The tables are in the order of `constraints/pf_passive_current`, and then of each one's `dof`. This is the order of the passive
    /// degrees of freedom everywhere in the solve: the sensors' Greens are gathered in it, the regularisations are assembled in it, and
    /// so `time_slice(itime)/passive_dof_values` follows it
    ///
    /// # Arguments
    /// * `pf_passive` - the pf_passive IDS, `gsfit_rs.imas.PfPassive`, holding the passive conductors' filaments
    ///
    /// # Errors
    /// A `ValueError` when the passive conductors cannot be read, see `copy_from_pf_passive_ids`, when the equilibrium's passive conductors
    /// are not the ones in the fit settings, as `copy_from_pf_passive_ids` has not been called, or when one of them is not in `pf_passive`
    fn greens_with_pf_passive(&mut self, pf_passive: PyRef<PyPfPassive>) -> PyResult<()> {
        self.inner.greens_with_pf_passive(&pf_passive.inner).map_err(PyValueError::new_err)
    }

    /// Calculate the magnetic sensors' Greens tables: what each sensor measures, per ampere in each current source.
    ///
    /// Fills, for every sensor in the fit settings, `equilibrium_settings/constraints`, which are the sensors `copy_from_magnetics_ids`
    /// copies, with the same name and in the order of the Magnetics IDS, `greens_tables/b_field_pol_probe(i1)`, `greens_tables/flux_loop(i1)` and
    /// `greens_tables/rogowski_coil(i1)`, each with the sensor's tables with:
    /// * `plasma` - the plasma current in each grid cell, shape = (n_z, n_r)
    /// * `d_plasma_d_z` - the same, differentiated with respect to the sensor's height, shape = (n_z, n_r)
    /// * `pf_active` - each PF coil, in the order of `greens_tables/grid/pf_active`, shape = (n_coil)
    /// * `pf_passive` - each passive degree of freedom, in the order of `greens_tables/grid/pf_passive(:)/dof(:)`, shape = (n_dof_total)
    ///
    /// And for every constraint at points which can move in the fit settings, `greens_tables/isoflux(i1)`, `greens_tables/isoflux_boundary(i1)`
    /// and `greens_tables/stationary_point(i1)`, with the same tables, but one for each time-slice, as their points can move: `plasma` and
    /// `d_plasma_d_z` of shape = (n_time, n_z, n_r), `pf_active` of shape = (n_time, n_coil) and `pf_passive` of shape = (n_time, n_dof_total),
    /// NaN where the points are not known. Their points are interpolated onto the time-slices' times as `copy_from_magnetics_ids` interpolates
    /// them, so the two can be called in either order. A stationary point has the tables of both derivatives of the poloidal flux,
    /// `d_psi_d_r` and `d_psi_d_z`.
    ///
    /// `greens_tables/grid/pf_active` and `greens_tables/grid/pf_passive` name the PF coils and the passive degrees of freedom, so
    /// `GradShafranov.greens_with_pf_active` and `GradShafranov.greens_with_pf_passive` have to be called first, with the same `pf_active` and
    /// `pf_passive`. The passive degrees of freedom are the equilibrium's, `time_slice(itime)/constraints/pf_passive_current(:)/dof(:)`,
    /// which `copy_from_pf_passive_ids` makes.
    ///
    /// Any sensors' Greens tables already in `greens_tables` are replaced, so calling this twice does not repeat them.
    ///
    /// # Arguments
    /// * `magnetics` - the magnetics IDS, `gsfit_rs.imas.Magnetics`, holding where the sensors are
    /// * `pf_active` - the pf_active IDS, `gsfit_rs.imas.PfActive`, holding the PF coils' filaments
    /// * `pf_passive` - the pf_passive IDS, `gsfit_rs.imas.PfPassive`, holding the passive conductors' filaments
    ///
    /// # Errors
    /// A `ValueError` when the PF coils or the passive conductors cannot be read, see `copy_from_pf_active_ids` and `copy_from_pf_passive_ids`,
    /// when the sensors cannot be read: a probe, flux loop or Rogowski coil without a name, or with the name of an earlier one, a probe not
    /// at a positive major radius and a finite height, or without a finite `poloidal_angle`, a flux loop which is not one loop all the way
    /// around the machine, `type/index` 1, with one position, at a positive major radius and a finite height, a Rogowski coil whose contour
    /// is not at least 3 such points, or which has a gap without a name of its own, or whose ends are not such points, or are the same
    /// point, or a constraint at points which can move whose time trace cannot be interpolated;
    /// when a sensor in the fit settings is not in the Magnetics IDS, when the PF coils, or the equilibrium's passive
    /// degrees of freedom, are not the ones `greens_tables/grid/pf_active` and `greens_tables/grid/pf_passive` were calculated with, in the same order,
    /// when a passive conductor the equilibrium fits is not in `pf_passive`, or when the points of a constraint at points which can move
    /// cannot be interpolated onto the time-slices' times.
    fn greens_with_magnetics(&mut self, magnetics: PyRef<PyMagnetics>, pf_active: PyRef<PyPfActive>, pf_passive: PyRef<PyPfPassive>) -> PyResult<()> {
        self.inner
            .greens_with_magnetics(&magnetics.inner, &pf_active.inner, &pf_passive.inner)
            .map_err(PyValueError::new_err)
    }

    /// Read the data at `path`, a path from `gsfit_rs.imas.equilibrium_paths`, straight out of the Equilibrium IDS.
    ///
    /// This is how the data is read: there are no bespoke accessors, so every quantity is reached by its data dictionary path,
    /// e.g. `equilibrium_paths.time_slice[0].global_quantities.ip`. A path holds no data, so the IDS is only borrowed for the read,
    /// never copied.
    fn get<'py>(&self, py: Python<'py>, path: &PyPath) -> PyResult<Bound<'py, PyAny>> {
        read_path(py, &self.inner.equilibrium_ids, "equilibrium", path)
    }

    /// A copy of the whole Equilibrium IDS, for reading with `gsfit_rs.imas.equilibrium_paths`.
    ///
    /// Read the data with `get` instead. This copies everything on every access. It is for when a detached snapshot is wanted:
    /// changes made on the Rust side afterwards are not seen by it.
    #[getter]
    fn equilibrium_ids(&self) -> PyEquilibrium {
        PyEquilibrium::new(self.inner.equilibrium_ids.clone())
    }

    /// A copy of the Greens tables, for reading with `gsfit_rs.imas.greens_tables_paths`.
    ///
    /// This copies every table on every access, so take it once and read it with `get` as often as needed. It is a detached
    /// snapshot: changes made on the Rust side afterwards are not seen by it.
    #[getter]
    fn greens_tables(&self) -> PyGreensTables {
        PyGreensTables::new(self.inner.greens_tables.clone())
    }

    /// Print to screen, to be used within Python
    fn __repr__(&self) -> String {
        let version: &str = env!("CARGO_PKG_VERSION");

        let mut string_output = String::from("╔═════════════════════════════════════════════════════════════════════════════╗\n");
        string_output += &format!("║  {:<74} ║\n", "<gsfit_rs.GradShafranov>");
        string_output += &format!("║  {:<74} ║\n", version);

        let n_characters: usize = self.inner.equilibrium_ids.code.parameters.chars().count();
        string_output += &format!("║  {:<74} ║\n", format!(" code/parameters: {n_characters} characters of XML"));

        let n_r: usize = self.inner.settings_equilibrium.grid.n_r;
        let n_z: usize = self.inner.settings_equilibrium.grid.n_z;
        string_output += &format!("║  {:<74} ║\n", format!(" grid: n_r = {n_r}, n_z = {n_z}"));

        let p_prime_n_dof: usize = self.inner.p_prime_source_function.source_function_n_dof();
        let ff_prime_n_dof: usize = self.inner.ff_prime_source_function.source_function_n_dof();
        string_output += &format!(
            "║  {:<74} ║\n",
            format!(" source functions: p' with {p_prime_n_dof} and ff' with {ff_prime_n_dof} degrees of freedom")
        );

        let n_time: usize = self.inner.equilibrium_ids.time_slice.len();
        if n_time == 0 {
            string_output += &format!("║  {:<74} ║\n", " time_slice: none");
        } else {
            let time_first: f64 = self.inner.equilibrium_ids.time_slice[0].time;
            let time_last: f64 = self.inner.equilibrium_ids.time_slice[n_time - 1].time;
            string_output += &format!("║  {:<74} ║\n", format!(" time_slice: {n_time}, from {time_first} to {time_last} second"));
        }

        string_output.push_str("╚═════════════════════════════════════════════════════════════════════════════╝");

        string_output
    }

    /// Pickle this. Its state is a `dict` of the version of `gsfit_rs` which pickled it, `version`, when, `pickled_datetime`, in
    /// seconds since 1970, and its data: `equilibrium_ids` and `greens_tables`, the `dict`s of their nodes, see
    /// `imas_python_bindings::PickleState`. `_from_pickle_state` reads it back.
    ///
    /// The settings, `settings_equilibrium`, are not pickled: they are read again from the XML which `equilibrium_ids` holds in
    /// `code/parameters`, which they were read from, and the source functions and the nonlinear solver are made from them again,
    /// as `new` makes them; see `gsfit::grad_shafranov::GradShafranov::from_equilibrium_ids_and_greens_tables`.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
        let state: Bound<'py, PyDict> = PyDict::new(py);
        state.set_item("version", env!("CARGO_PKG_VERSION"))?;
        let pickled_datetime: f64 = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error: SystemTimeError| PyValueError::new_err(format!("The system clock is before 1970: {error}")))?
            .as_secs_f64();
        state.set_item("pickled_datetime", pickled_datetime)?;
        state.set_item("equilibrium_ids", self.inner.equilibrium_ids.to_pickle_state(py)?)?;
        state.set_item(
            "greens_tables",
            to_pickle_state_through_paths(py, &self.inner.greens_tables, &GREENS_TABLES_ROOT)?,
        )?;
        Ok((py.get_type::<Self>().getattr("_from_pickle_state")?, (state,)))
    }

    /// Unpickle: read back the state which `__reduce__` made.
    ///
    /// # Errors
    /// `ValueError` if the state is not what `__reduce__` makes, e.g. it was pickled by a version of `gsfit_rs` with a different
    /// data dictionary, or its settings cannot be read into `settings_equilibrium`. A different version of `gsfit_rs` whose state is
    /// the same only gives a warning
    #[staticmethod]
    fn _from_pickle_state(state: &Bound<'_, PyDict>) -> PyResult<Self> {
        let version: String = state
            .get_item("version")?
            .ok_or_else(|| PyValueError::new_err("The pickled `GradShafranov` has no `version`"))?
            .extract()?;
        if version != env!("CARGO_PKG_VERSION") {
            eprintln!(
                "Warning: the `GradShafranov` being unpickled was pickled by gsfit_rs v{version}, but this is v{}",
                env!("CARGO_PKG_VERSION")
            );
        }
        let equilibrium_ids_state: Bound<'_, PyAny> = state
            .get_item("equilibrium_ids")?
            .ok_or_else(|| PyValueError::new_err("The pickled `GradShafranov` has no `equilibrium_ids`"))?;
        let equilibrium_ids: EquilibriumIds =
            PickleState::from_pickle_state(&equilibrium_ids_state).map_err(|error: PickleStateError| error.into_py_err("`GradShafranov.equilibrium_ids`"))?;
        let greens_tables_state: Bound<'_, PyAny> = state
            .get_item("greens_tables")?
            .ok_or_else(|| PyValueError::new_err("The pickled `GradShafranov` has no `greens_tables`"))?;
        let greens_tables: GreensTables = from_pickle_state_through_paths(&greens_tables_state, &GREENS_TABLES_ROOT)
            .map_err(|error: PickleStateError| error.into_py_err("`GradShafranov.greens_tables`"))?;
        let inner: GradShafranov = GradShafranov::from_equilibrium_ids_and_greens_tables(equilibrium_ids, greens_tables)
            .map_err(|error: String| PyValueError::new_err(format!("The pickled `GradShafranov` cannot be rebuilt: {error}")))?;
        Ok(Self { inner })
    }
}

/// Solve the Grad-Shafranov equation for every time-slice of `equilibrium`, writing the solutions into its Equilibrium IDS; see
/// `gsfit::grad_shafranov::solve_grad_shafranov`.
///
/// # Errors
/// A `ValueError`, raised before anything is solved, when an input the solver needs has not been copied into the Equilibrium IDS or does
/// not match the Greens tables. It is an exception, not a panic, so that a Python `except Exception` catches it, e.g. when running many pulses.
#[pyfunction]
#[pyo3(signature = (equilibrium))]
pub fn solve_grad_shafranov(mut equilibrium: PyRefMut<'_, PyGradShafranov>) -> PyResult<()> {
    gsfit::grad_shafranov::solve_grad_shafranov(&mut equilibrium.inner).map_err(PyValueError::new_err)
}
