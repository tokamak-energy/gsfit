use super::nonlinear_solvers::{NewtonKrylov, NewtonPicard, Picard, SharedNonlinearSolver};
use crate::core_profiles::check_core_profiles_profiles_2d;
use crate::greens::{Conductor, ConductorModel, Greens, Sensor};
use crate::greens_storage::{GreensGrid, GreensGridPfActive, GreensGridPfPassive, GreensGridPfPassiveDof, GreensGridPlasma, GreensTables};
use crate::magnetics::{check_magnetics_ids_geometry, check_magnetics_ids_moving_points, check_magnetics_ids_signals};
use crate::pf_active::check_pf_active_ids;
use crate::pf_passive::{check_pf_passive_ids, i_loop_named};
use crate::settings::settings_equilibrium::{
    SettingsEquilibrium, SettingsEquilibriumEfitPolynomial, SettingsEquilibriumEquilibriumConstraints, SettingsEquilibriumGrid, SettingsEquilibriumJParallel,
    SettingsEquilibriumNumerics, SettingsEquilibriumNumericsNonlinearSolver, SettingsEquilibriumNumericsNonlinearSolverNewtonKrylov,
    SettingsEquilibriumNumericsNonlinearSolverNewtonPicard, SettingsEquilibriumNumericsNonlinearSolverPicard, SettingsEquilibriumPassive,
    SettingsEquilibriumPressure, SettingsEquilibriumRegularisationBuilder, SettingsEquilibriumTensionedCubicBSpline,
};
use crate::source_functions::{EfitPolynomial, SharedSourceFunction, TensionedCubicBSpline};
use faer::Side;
use imas::dd_support::parameters_input::ParametersInput;
use imas::ids::core_profiles::{CoreProfiles as CoreProfilesIds, CoreProfilesProfiles2d};
use imas::ids::equilibrium::{
    Equilibrium as EquilibriumIds, EquilibriumConstraints, EquilibriumConstraints0d, EquilibriumConstraints0dB0Like, EquilibriumConstraints0dDof,
    EquilibriumConstraints0dIpLike, EquilibriumConstraints0dOneLike, EquilibriumConstraints0dPosition, EquilibriumConstraintsIsoflux,
    EquilibriumConstraintsIsofluxBoundary, EquilibriumConstraintsStationaryPoint, EquilibriumGap, EquilibriumLimiterUnit, EquilibriumLimiterUnitOutline,
    EquilibriumProfiles2d, EquilibriumTimeSlice, Rphizpsirho0dDynamicAos3,
};
use imas::ids::magnetics::Magnetics as MagneticsIds;
use imas::ids::pf_active::{PfActive as PfActiveIds, PfCoils};
use imas::ids::pf_passive::{PfPassive as PfPassiveIds, PfPassiveLoops};
use imas::ids::pulse_schedule::{PulseSchedule, PulseScheduleGap};
use imas::ids::tf::Tf;
use imas::ids::wall::{Wall, Wall2d, Wall2dLimiterUnit};
use ndarray::{Array1, Array2, ArrayView2, Axis, MeshIndex, meshgrid, s};
use oxml::Document;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::Arc;
use xmlschema::{Report, Schema, SchemaError};

/// How close an equilibrium time-slice's time must be to the time of a flux-surface averaged parallel current constraint in the fit
/// settings, `equilibrium_settings/constraints/j_parallel(:)/time`, for it to be its [second]
const J_PARALLEL_TIME_TOLERANCE: f64 = 1.0e-6;

/// The free-boundary Grad-Shafranov equation, and its solution, the equilibrium, stored as an IMAS `equilibrium` IDS.
///
/// It is built in the Equilibrium IDS the caller makes, which holds one time-slice for each time to reconstruct, with its `time`, as
/// which times to reconstruct is the caller's choice, e.g. from a database. Everything else is made from GSFit's settings,
/// `settings_equilibrium`:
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
/// The IDS's data, and the Greens tables, are read with their generated accessors, e.g. `equilibrium_ids.time_slice(..).time` and
/// `greens_tables.flux_loop(name)`; there are no bespoke accessors.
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
pub struct GradShafranov {
    /// The Equilibrium IDS data structure
    pub equilibrium_ids: EquilibriumIds,
    /// The Equilibrium XML settings passed into typed struct
    pub settings_equilibrium: SettingsEquilibrium,
    /// The p' source function, made from `settings_equilibrium.source_function_p_prime`
    pub p_prime_source_function: SharedSourceFunction,
    /// The ff' source function, made from `settings_equilibrium.source_function_ff_prime`
    pub ff_prime_source_function: SharedSourceFunction,
    /// The nonlinear solver, made from `settings_equilibrium.numerics`
    pub nonlinear_solver: SharedNonlinearSolver,
    /// The Greens tables
    pub greens_tables: GreensTables,
}

impl GradShafranov {
    /// Construct the equilibrium from GSFit's settings, in the Equilibrium IDS the caller made with the times to reconstruct.
    ///
    /// The settings are read into `settings_equilibrium`, and everything else is made from them, on every time-slice of `equilibrium_ids`:
    /// the grid, the normalised poloidal flux grid of the 1D profiles, and the magnetic sensors' weights; and alongside the IDS, the Greens
    /// tables between the grid points, the source functions and the nonlinear solver. See `GradShafranov`.
    ///
    /// # Arguments
    /// * `parameters_input` - GSFit's settings, the Equilibrium IDS is filled from:
    ///   - `parameters_input.parameters_value` = XML data as a string: `equilibrium.xml`, with each file it links to written in its link's place
    ///   - `parameters_input.schema` = XML schema as a string
    ///   - `parameters_input.parameters_default` = default XML values as a string
    /// * `equilibrium_ids` - the Equilibrium IDS to fill: one time-slice for each time to reconstruct, holding its `time`, in increasing
    ///   order, and none of what is made here: `code/parameters`, and on each time-slice `profiles_2d`, `profiles_1d/psi_norm`, and the
    ///   constraints which the fit settings make
    ///
    /// # Errors
    /// * there is no XSD schema, or it cannot be read
    /// * there is no XML, or it is not well-formed
    /// * the XML does not follow the XSD schema
    /// * the XML cannot be read into `settings_equilibrium` data types, e.g. an integer too large for its type
    /// * `equilibrium_ids` has no time-slices, a time which is not finite, times which do not increase, or already holds what is made here
    /// * the settings cannot make an equilibrium, e.g. a radial grid which goes negative
    pub fn new(parameters_input: &ParametersInput, mut equilibrium_ids: EquilibriumIds) -> Result<Self, String> {
        // Create schema from the XSD string
        let schema: Schema = xmlschema::parse_schema(&parameters_input.schema)
            .map_err(|error: SchemaError| format!("`parameters_input.schema`, the XML schema of GSFit's settings, cannot be read: {error}"))?;
        // Create XML document from the XML string
        let parameters_value: &str = &parameters_input.parameters_value;
        let settings_document: Document = oxml::parse(parameters_value)
            .map_err(|error: oxml::Error| format!("`parameters_input.parameters_value`, GSFit's settings, is not well-formed XML: {error}"))?;
        // Validate the XML document against the schema
        let report: Report = xmlschema::validate(&settings_document, &schema);
        if !report.is_valid() {
            return Err(format!("GSFit's settings do not follow their XML schema:\n{report}"));
        }

        // Parse the XML string settings into a typed `SettingsEquilibrium` struct
        let settings_equilibrium: SettingsEquilibrium = SettingsEquilibrium::from_xml(parameters_value)
            .map_err(|error: String| format!("GSFit's settings cannot be read into `SettingsEquilibrium`: {error}"))?;

        // The times to reconstruct, those of the time-slices the caller made, which must hold nothing else which is made here
        check_equilibrium_ids_to_fill(&equilibrium_ids)?;
        let times_to_reconstruct: Array1<f64> = equilibrium_ids.time_slice(..).time.to_array();

        // The (R, Z) grid. The XML schema has each number of points at least 2, and the extent finite
        let grid: &SettingsEquilibriumGrid = &settings_equilibrium.grid;
        let n_r: usize = grid.n_r;
        let n_z: usize = grid.n_z;
        let r: Array1<f64> = Array1::linspace(grid.r_min, grid.r_max, n_r);
        let z: Array1<f64> = Array1::linspace(grid.z_min, grid.z_max, n_z);

        // Grid spacing
        let d_r: f64 = r[1] - r[0];
        let d_z: f64 = z[1] - z[0];
        let d_area: f64 = d_r * d_z;

        // Check that the R grid doesn't go negative
        // Note, we allow cells to touch the axis (R=0), which would be excluded by `r_min - d_r / 2.0 <= 0.0`
        // but we do not allow cells to go negative.
        if grid.r_min - d_r / 2.0 < 0.0 {
            return Err(format!(
                "`equilibrium_settings/grid` has r_min - d_r / 2 = {}, so the radial grid goes negative",
                grid.r_min - d_r / 2.0
            ));
        }

        // 2d (r, z) mesh
        let (mesh_z_view, mesh_r_view): (ArrayView2<f64>, ArrayView2<f64>) = meshgrid((&z, &r), MeshIndex::IJ);
        let mesh_z: Array2<f64> = mesh_z_view.to_owned(); // shape = (n_z, n_r)
        let mesh_r: Array2<f64> = mesh_r_view.to_owned(); // shape = (n_z, n_r)

        // The normalised poloidal flux grid of the 1D profiles, which the source functions are evaluated on
        let psi_norm: Array1<f64> = Array1::linspace(0.0, 1.0, grid.n_psi_norm);

        // The nonlinear solver
        let nonlinear_solver: SharedNonlinearSolver = nonlinear_solver_from_settings(&settings_equilibrium.numerics)?;

        // The source functions
        let p_prime_source_function: SharedSourceFunction = source_function_from_settings(
            &settings_equilibrium.source_function_p_prime.method,
            settings_equilibrium.source_function_p_prime.efit_polynomial.as_ref(),
            settings_equilibrium.source_function_p_prime.tensioned_cubic_b_spline.as_ref(),
            "equilibrium_settings/source_function_p_prime",
        )?;
        let ff_prime_source_function: SharedSourceFunction = source_function_from_settings(
            &settings_equilibrium.source_function_ff_prime.method,
            settings_equilibrium.source_function_ff_prime.efit_polynomial.as_ref(),
            settings_equilibrium.source_function_ff_prime.tensioned_cubic_b_spline.as_ref(),
            "equilibrium_settings/source_function_ff_prime",
        )?;

        // The Greens tables between the grid points, `greens_tables/grid/plasma`. The sensors are every grid point, row by row, and the
        // conductors the cells of the lowest row, so each table is calculated with shape (n_z * n_r, n_r), and stored as
        // (i_z_sensor, i_r_sensor, i_r_conductor). A sensor's row is then its offset above the conductor
        let conductor_model: ConductorModel = ConductorModel::from_settings(&settings_equilibrium.numerics.greens)?;
        let grid_sensor: Sensor =
            Sensor::new(&mesh_r.flatten().to_owned(), &mesh_z.flatten().to_owned()).map_err(|error: String| format!("the grid points, as sensors: {error}"))?;
        // The cells of the lowest row, `d_r` by `d_z`, centred on the grid points; as an oblique, each is described from its corner at the
        // smallest r and z
        let lowest_row_cell: Conductor = Conductor::from_oblique(
            &(&r - 0.5 * d_r),
            &Array1::from_elem(n_r, z[0] - 0.5 * d_z),
            &Array1::from_elem(n_r, d_r),
            &Array1::from_elem(n_r, d_z),
            &Array1::zeros(n_r),
            &Array1::zeros(n_r),
        )
        .map_err(|error: String| format!("the cells of the grid's lowest row: {error}"))?;
        let greens_calculator: Greens = Greens::sensor_to_conductor(&grid_sensor, &lowest_row_cell, conductor_model)?;
        let greens_grid_plasma_error = |error: String| -> String { format!("`greens_tables/grid/plasma`: {error}") };
        let g_psi: Array2<f64> = greens_calculator.psi().map_err(greens_grid_plasma_error)?;
        let mut g_d_psi_d_r: Array2<f64> = greens_calculator.d_psi_d_r().map_err(greens_grid_plasma_error)?;
        let mut g_d_psi_d_z: Array2<f64> = greens_calculator.d_psi_d_z().map_err(greens_grid_plasma_error)?;
        let mut g_d2_psi_d_r2: Array2<f64> = greens_calculator.d2_psi_d_r2().map_err(greens_grid_plasma_error)?;
        let mut g_d2_psi_d_r_d_z: Array2<f64> = greens_calculator.d2_psi_d_r_d_z().map_err(greens_grid_plasma_error)?;
        let mut g_d2_psi_d_z2: Array2<f64> = greens_calculator.d2_psi_d_z2().map_err(greens_grid_plasma_error)?;
        let mut g_d3_psi_d_r2_d_z: Array2<f64> = greens_calculator.d3_psi_d_r2_d_z().map_err(greens_grid_plasma_error)?;
        let mut g_d3_psi_d_r_d_z2: Array2<f64> = greens_calculator.d3_psi_d_r_d_z2().map_err(greens_grid_plasma_error)?;
        let mut g_d3_psi_d_z3: Array2<f64> = greens_calculator.d3_psi_d_z3().map_err(greens_grid_plasma_error)?;
        // A derivative which could not be calculated is NaN, and is taken as 0
        for g_derivative in [
            &mut g_d_psi_d_r,
            &mut g_d_psi_d_z,
            &mut g_d2_psi_d_r2,
            &mut g_d2_psi_d_r_d_z,
            &mut g_d2_psi_d_z2,
            &mut g_d3_psi_d_r2_d_z,
            &mut g_d3_psi_d_r_d_z2,
            &mut g_d3_psi_d_z3,
        ] {
            g_derivative.mapv_inplace(|value: f64| if value.is_nan() { 0.0 } else { value });
        }
        let greens_grid_plasma: GreensGridPlasma = GreensGridPlasma {
            psi: g_psi
                .into_shape_with_order((n_z, n_r, n_r))
                .expect("GradShafranov::new: failed to reshape `g_psi` into (n_z, n_r, n_r)"),
            d_psi_d_r: g_d_psi_d_r
                .into_shape_with_order((n_z, n_r, n_r))
                .expect("GradShafranov::new: failed to reshape `g_d_psi_d_r` into (n_z, n_r, n_r)"),
            d_psi_d_z: g_d_psi_d_z
                .into_shape_with_order((n_z, n_r, n_r))
                .expect("GradShafranov::new: failed to reshape `g_d_psi_d_z` into (n_z, n_r, n_r)"),
            d2_psi_d_r2: g_d2_psi_d_r2
                .into_shape_with_order((n_z, n_r, n_r))
                .expect("GradShafranov::new: failed to reshape `g_d2_psi_d_r2` into (n_z, n_r, n_r)"),
            d2_psi_d_r_d_z: g_d2_psi_d_r_d_z
                .into_shape_with_order((n_z, n_r, n_r))
                .expect("GradShafranov::new: failed to reshape `g_d2_psi_d_r_d_z` into (n_z, n_r, n_r)"),
            d2_psi_d_z2: g_d2_psi_d_z2
                .into_shape_with_order((n_z, n_r, n_r))
                .expect("GradShafranov::new: failed to reshape `g_d2_psi_d_z2` into (n_z, n_r, n_r)"),
            d3_psi_d_r2_d_z: g_d3_psi_d_r2_d_z
                .into_shape_with_order((n_z, n_r, n_r))
                .expect("GradShafranov::new: failed to reshape `g_d3_psi_d_r2_d_z` into (n_z, n_r, n_r)"),
            d3_psi_d_r_d_z2: g_d3_psi_d_r_d_z2
                .into_shape_with_order((n_z, n_r, n_r))
                .expect("GradShafranov::new: failed to reshape `g_d3_psi_d_r_d_z2` into (n_z, n_r, n_r)"),
            d3_psi_d_z3: g_d3_psi_d_z3
                .into_shape_with_order((n_z, n_r, n_r))
                .expect("GradShafranov::new: failed to reshape `g_d3_psi_d_z3` into (n_z, n_r, n_r)"),
        };

        // The magnetic sensors' weights, from their fit settings, `equilibrium_settings/constraints`: one constraint for each sensor in
        // the settings, with its `name`, `weight` and `expected_value`. `copy_from_magnetics_ids` adds each sensor's measurement, found by its name
        let constraints_settings: &SettingsEquilibriumEquilibriumConstraints = &settings_equilibrium.constraints;
        let n_b_field_pol_probe: usize = constraints_settings.b_field_pol_probe.len();
        let mut b_field_pol_probe_constraints: Vec<EquilibriumConstraints0dOneLike> = Vec::with_capacity(n_b_field_pol_probe);
        for i_b_field_pol_probe in 0..n_b_field_pol_probe {
            b_field_pol_probe_constraints.push(EquilibriumConstraints0dOneLike {
                name: constraints_settings.b_field_pol_probe[i_b_field_pol_probe].name.clone(),
                weight: constraints_settings.b_field_pol_probe[i_b_field_pol_probe].weight,
                expected_value: constraints_settings.b_field_pol_probe[i_b_field_pol_probe].expected_value,
                ..Default::default()
            });
        }
        let n_flux_loop: usize = constraints_settings.flux_loop.len();
        let mut flux_loop_constraints: Vec<EquilibriumConstraints0d> = Vec::with_capacity(n_flux_loop);
        for i_flux_loop in 0..n_flux_loop {
            flux_loop_constraints.push(EquilibriumConstraints0d {
                name: constraints_settings.flux_loop[i_flux_loop].name.clone(),
                weight: constraints_settings.flux_loop[i_flux_loop].weight,
                expected_value: constraints_settings.flux_loop[i_flux_loop].expected_value,
                ..Default::default()
            });
        }
        let n_rogowski_coil: usize = constraints_settings.rogowski_coil.len();
        let mut rogowski_coil_constraints: Vec<EquilibriumConstraints0dIpLike> = Vec::with_capacity(n_rogowski_coil);
        for i_rogowski_coil in 0..n_rogowski_coil {
            rogowski_coil_constraints.push(EquilibriumConstraints0dIpLike {
                name: constraints_settings.rogowski_coil[i_rogowski_coil].name.clone(),
                weight: constraints_settings.rogowski_coil[i_rogowski_coil].weight,
                expected_value: constraints_settings.rogowski_coil[i_rogowski_coil].expected_value,
                ..Default::default()
            });
        }
        // The data dictionary has a single diamagnetic flux constraint, which has no name. Its settings are optional: without them it is
        // left unset
        let mut diamagnetic_flux_constraint: EquilibriumConstraints0dB0Like = EquilibriumConstraints0dB0Like::default();
        if let Some(diamagnetic_flux_settings) = &constraints_settings.diamagnetic_flux {
            diamagnetic_flux_constraint.weight = diamagnetic_flux_settings.weight;
            diamagnetic_flux_constraint.expected_value = diamagnetic_flux_settings.expected_value;
        }
        // Likewise the constraints at points which can move, custom keys: `copy_from_magnetics_ids` adds each one's points, found by its name
        let n_isoflux: usize = constraints_settings.isoflux.len();
        let mut isoflux_constraints: Vec<EquilibriumConstraintsIsoflux> = Vec::with_capacity(n_isoflux);
        for i_isoflux in 0..n_isoflux {
            isoflux_constraints.push(EquilibriumConstraintsIsoflux {
                name: constraints_settings.isoflux[i_isoflux].name.clone(),
                weight: constraints_settings.isoflux[i_isoflux].weight,
                expected_value: constraints_settings.isoflux[i_isoflux].expected_value,
                ..Default::default()
            });
        }
        let n_isoflux_boundary: usize = constraints_settings.isoflux_boundary.len();
        let mut isoflux_boundary_constraints: Vec<EquilibriumConstraintsIsofluxBoundary> = Vec::with_capacity(n_isoflux_boundary);
        for i_isoflux_boundary in 0..n_isoflux_boundary {
            isoflux_boundary_constraints.push(EquilibriumConstraintsIsofluxBoundary {
                name: constraints_settings.isoflux_boundary[i_isoflux_boundary].name.clone(),
                weight: constraints_settings.isoflux_boundary[i_isoflux_boundary].weight,
                expected_value: constraints_settings.isoflux_boundary[i_isoflux_boundary].expected_value,
                ..Default::default()
            });
        }
        let n_stationary_point: usize = constraints_settings.stationary_point.len();
        let mut stationary_point_constraints: Vec<EquilibriumConstraintsStationaryPoint> = Vec::with_capacity(n_stationary_point);
        for i_stationary_point in 0..n_stationary_point {
            stationary_point_constraints.push(EquilibriumConstraintsStationaryPoint {
                name: constraints_settings.stationary_point[i_stationary_point].name.clone(),
                weight: constraints_settings.stationary_point[i_stationary_point].weight,
                expected_value: constraints_settings.stationary_point[i_stationary_point].expected_value,
                ..Default::default()
            });
        }

        // The flux-surface averaged parallel current constraints: each one in the fit settings, `equilibrium_settings/constraints/j_parallel(:)`,
        // on the equilibrium time-slice at its time, whether or not the fit includes it. Each is on its flux surface, `position/psi_norm`, and
        // holds `f` and `gm5` of the equilibrium `measured` was calculated on, which make it linear in the source functions
        let settings_j_parallel: &Vec<SettingsEquilibriumJParallel> = &constraints_settings.j_parallel;
        let n_time: usize = times_to_reconstruct.len();
        let mut j_parallel_constraints: Vec<Vec<EquilibriumConstraints0dPosition>> = vec![Vec::new(); n_time];
        let n_j_parallel: usize = settings_j_parallel.len();
        for i_j_parallel in 0..n_j_parallel {
            let settings_constraint: &SettingsEquilibriumJParallel = &settings_j_parallel[i_j_parallel];
            let settings_path: String = format!("equilibrium_settings/constraints/j_parallel({i_j_parallel})");
            if !(0.0..=1.0).contains(&settings_constraint.psi_norm) {
                return Err(format!(
                    "`{settings_path}/psi_norm` = {} is not between 0, the magnetic axis, and 1, the boundary",
                    settings_constraint.psi_norm
                ));
            }
            if settings_constraint.f == 0.0 {
                return Err(format!("`{settings_path}/f` is 0, but the constraint divides by it"));
            }

            // The equilibrium time-slice at its time
            let mut i_time_found: Option<usize> = None;
            for i_time in 0..n_time {
                if (times_to_reconstruct[i_time] - settings_constraint.time).abs() <= J_PARALLEL_TIME_TOLERANCE {
                    i_time_found = Some(i_time);
                }
            }
            let Some(i_time) = i_time_found else {
                return Err(format!(
                    "`{settings_path}/time` = {} second is not the time of a time-slice to reconstruct, within {J_PARALLEL_TIME_TOLERANCE} second",
                    settings_constraint.time
                ));
            };

            // The settings keep each name unique at its time, but two times within `J_PARALLEL_TIME_TOLERANCE` are on the same time-slice
            let n_j_parallel_on_time_slice: usize = j_parallel_constraints[i_time].len();
            for i_j_parallel_on_time_slice in 0..n_j_parallel_on_time_slice {
                if j_parallel_constraints[i_time][i_j_parallel_on_time_slice].name == settings_constraint.name {
                    return Err(format!(
                        "`{settings_path}/name` = \"{}\" is the name of another constraint on the time-slice at {} second",
                        settings_constraint.name, times_to_reconstruct[i_time]
                    ));
                }
            }

            j_parallel_constraints[i_time].push(EquilibriumConstraints0dPosition {
                name: settings_constraint.name.clone(),
                measured: settings_constraint.measured,
                position: Rphizpsirho0dDynamicAos3 {
                    psi_norm: settings_constraint.psi_norm,
                    ..Default::default()
                },
                source: format!("{settings_path}/measured"),
                time_measurement: settings_constraint.time,
                weight: settings_constraint.weight,
                expected_value: settings_constraint.expected_value,
                f: settings_constraint.f,
                gm5: settings_constraint.gm5,
                ..Default::default()
            });
        }

        // The settings, as XML, where IMAS records the parameters of the code which made an IDS
        equilibrium_ids.code.parameters = parameters_value.to_string();

        // Each time-slice holds the grid. The data dictionary has no IDS-level grid: `grid`, `grid_type` and the (R, Z) positions all live
        // inside `time_slice(itime)/profiles_2d`
        for time_slice in equilibrium_ids.time_slice.iter_mut() {
            // GSFit solves on a single rectangular (R, Z) grid, so there is exactly one entry in this array of structures
            let mut profiles_2d: EquilibriumProfiles2d = EquilibriumProfiles2d::default();

            // `rectangular` is index 1 of the data dictionary's poloidal plane coordinates
            // enumeration: "Cylindrical R,Z ala eqdsk (R=dim1, Z=dim2)"
            profiles_2d.grid_type.name = "rectangular".to_string();
            profiles_2d.grid_type.index = 1;
            profiles_2d.grid_type.description = "Cylindrical R,Z ala eqdsk (R=dim1, Z=dim2)".to_string();

            profiles_2d.grid.dim1 = r.clone();
            profiles_2d.grid.dim2 = z.clone();
            profiles_2d.grid.d_area = d_area;
            profiles_2d.r = mesh_r.clone();
            profiles_2d.z = mesh_z.clone();
            time_slice.profiles_2d = vec![profiles_2d];

            // The psi_norm grid the source functions are defined on
            time_slice.profiles_1d.psi_norm = psi_norm.clone();

            // The magnetic sensors' weights
            time_slice.constraints.b_field_pol_probe = b_field_pol_probe_constraints.clone();
            time_slice.constraints.flux_loop = flux_loop_constraints.clone();
            time_slice.constraints.rogowski_coil = rogowski_coil_constraints.clone();
            time_slice.constraints.diamagnetic_flux = diamagnetic_flux_constraint.clone();
            time_slice.constraints.isoflux = isoflux_constraints.clone();
            time_slice.constraints.isoflux_boundary = isoflux_boundary_constraints.clone();
            time_slice.constraints.stationary_point = stationary_point_constraints.clone();
        }
        // The flux-surface averaged parallel current constraints, on the time-slices they are for
        for i_time in 0..n_time {
            equilibrium_ids.time_slice[i_time].constraints.j_parallel = std::mem::take(&mut j_parallel_constraints[i_time]);
        }

        // The Greens tables, starting with those between the grid points. They are geometry, so they are the same for every time-slice
        let greens_tables: GreensTables = GreensTables {
            grid: GreensGrid {
                plasma: greens_grid_plasma,
                ..Default::default()
            },
            ..Default::default()
        };

        Ok(Self {
            equilibrium_ids,
            settings_equilibrium,
            p_prime_source_function,
            ff_prime_source_function,
            nonlinear_solver,
            greens_tables,
        })
    }

    /// Rebuild from what is data, the Equilibrium IDS and the Greens tables, e.g. when they were saved: the settings are read again from the
    /// XML which the Equilibrium IDS holds in `code/parameters`, which `new` read them from, and the source functions and the nonlinear
    /// solver are made from them again, as `new` makes them.
    ///
    /// # Arguments
    /// * `equilibrium_ids` - the Equilibrium IDS, as `new` made it, and as anything since filled it
    /// * `greens_tables` - the Greens tables, as `new` made them, and as anything since filled them
    ///
    /// # Errors
    /// The settings in `code/parameters` cannot be read into `settings_equilibrium`, or cannot make the source functions or the nonlinear
    /// solver
    pub fn from_equilibrium_ids_and_greens_tables(equilibrium_ids: EquilibriumIds, greens_tables: GreensTables) -> Result<Self, String> {
        let settings_equilibrium: SettingsEquilibrium = SettingsEquilibrium::from_xml(&equilibrium_ids.code.parameters)
            .map_err(|error: String| format!("the settings in `equilibrium/code/parameters` cannot be read into `SettingsEquilibrium`: {error}"))?;
        let nonlinear_solver: SharedNonlinearSolver = nonlinear_solver_from_settings(&settings_equilibrium.numerics)?;
        let p_prime_source_function: SharedSourceFunction = source_function_from_settings(
            &settings_equilibrium.source_function_p_prime.method,
            settings_equilibrium.source_function_p_prime.efit_polynomial.as_ref(),
            settings_equilibrium.source_function_p_prime.tensioned_cubic_b_spline.as_ref(),
            "equilibrium_settings/source_function_p_prime",
        )?;
        let ff_prime_source_function: SharedSourceFunction = source_function_from_settings(
            &settings_equilibrium.source_function_ff_prime.method,
            settings_equilibrium.source_function_ff_prime.efit_polynomial.as_ref(),
            settings_equilibrium.source_function_ff_prime.tensioned_cubic_b_spline.as_ref(),
            "equilibrium_settings/source_function_ff_prime",
        )?;

        Ok(Self {
            equilibrium_ids,
            settings_equilibrium,
            p_prime_source_function,
            ff_prime_source_function,
            nonlinear_solver,
            greens_tables,
        })
    }

    /// Calculate the Greens function with the PF coils
    /// The Greens tables are stored within self. Example data structure:
    /// `greens_tables/grid/pf_active(i)/psi`, one for each `pf_active/coil(i)`, in the same order
    ///
    /// # Arguments
    /// * `pf_active` - the pf_active IDS, holding the PF coils' filaments
    ///
    /// # Errors
    /// When the PF coils cannot be read, see `copy_from_pf_active_ids`, when a coil's filaments cannot be described as
    /// conductors, or the Greens tables cannot be calculated with the settings' `numerics/greens/conductor_model`
    pub fn greens_with_pf_active(&mut self, pf_active: &PfActiveIds) -> Result<(), String> {
        check_pf_active_ids(pf_active)?;

        // Unpack from self
        let n_r: usize = self.settings_equilibrium.grid.n_r;
        let n_z: usize = self.settings_equilibrium.grid.n_z;
        let mesh_r: &Array2<f64> = &self.equilibrium_ids.time_slice[0].profiles_2d[0].r;
        let mesh_z: &Array2<f64> = &self.equilibrium_ids.time_slice[0].profiles_2d[0].z;
        let grid_sensor: Sensor = Sensor::new(&Array1::from_iter(mesh_r.iter().copied()), &Array1::from_iter(mesh_z.iter().copied()))
            .map_err(|error: String| format!("the grid points, as sensors: {error}"))?;
        let conductor_model: ConductorModel = ConductorModel::from_settings(&self.settings_equilibrium.numerics.greens)?;

        // Greens tables, one for each PF coil, in the order of `pf_active/coil`, which is
        // the order `GradShafranov.copy_from_pf_active_ids` copies the PF coil currents in
        let pf_active_coils: &Vec<PfCoils> = &pf_active.coil;
        let n_coil: usize = pf_active_coils.len();
        let mut greens_pf_active: Vec<GreensGridPfActive> = Vec::with_capacity(n_coil);

        for i_coil in 0..n_coil {
            // The coil's filaments, `element(i2)/geometry/rectangle`, described from their centres. As obliques they are described from
            // their corners at the smallest r and z, with both angles zero
            let coil_name: &str = &pf_active_coils[i_coil].name;
            let coil_width: Array1<f64> = pf_active_coils[i_coil].element(..).geometry.rectangle.width.to_array();
            let coil_height: Array1<f64> = pf_active_coils[i_coil].element(..).geometry.rectangle.height.to_array();
            let n_coil_filaments: usize = coil_width.len();
            let coil_conductor: Conductor = Conductor::from_oblique(
                &(pf_active_coils[i_coil].element(..).geometry.rectangle.r.to_array() - 0.5 * &coil_width),
                &(pf_active_coils[i_coil].element(..).geometry.rectangle.z.to_array() - 0.5 * &coil_height),
                &coil_width,
                &coil_height,
                &Array1::zeros(n_coil_filaments),
                &Array1::zeros(n_coil_filaments),
            )
            .map_err(|error: String| format!("PF coil `{coil_name}`: {error}"))?;

            // Greens function for flux
            let greens_calculator: Greens = Greens::sensor_to_conductor(&grid_sensor, &coil_conductor, conductor_model.clone())?;
            let greens_pf_active_error = |error: String| -> String { format!("`greens_tables/grid/pf_active` of `{coil_name}`: {error}") };

            // Greens function for psi, and derivatives
            let g_psi_filaments: Array2<f64> = greens_calculator.psi().map_err(greens_pf_active_error)?; // shape = (n_z * n_r, n_coil_filaments)
            let g_d_psi_d_r_filaments: Array2<f64> = greens_calculator.d_psi_d_r().map_err(greens_pf_active_error)?; // shape = (n_z * n_r, n_coil_filaments)
            let g_d_psi_d_z_filaments: Array2<f64> = greens_calculator.d_psi_d_z().map_err(greens_pf_active_error)?; // shape = (n_z * n_r, n_coil_filaments)
            let d2_g_d_r2_all_filaments: Array2<f64> = greens_calculator.d2_psi_d_r2().map_err(greens_pf_active_error)?; // shape = (n_z * n_r, n_coil_filaments)
            let d2_g_d_r_d_z_all_filaments: Array2<f64> = greens_calculator.d2_psi_d_r_d_z().map_err(greens_pf_active_error)?; // shape = (n_z * n_r, n_coil_filaments)
            let d2_g_d_z2_all_filaments: Array2<f64> = greens_calculator.d2_psi_d_z2().map_err(greens_pf_active_error)?; // shape = (n_z * n_r, n_coil_filaments)
            let d3_g_d_r2_d_z_all_filaments: Array2<f64> = greens_calculator.d3_psi_d_r2_d_z().map_err(greens_pf_active_error)?; // shape = (n_z * n_r, n_coil_filaments)
            let d3_g_d_r_d_z2_all_filaments: Array2<f64> = greens_calculator.d3_psi_d_r_d_z2().map_err(greens_pf_active_error)?; // shape = (n_z * n_r, n_coil_filaments)
            let d3_g_d_z3_all_filaments: Array2<f64> = greens_calculator.d3_psi_d_z3().map_err(greens_pf_active_error)?; // shape = (n_z * n_r, n_coil_filaments)

            // sum over all filaments and convert into shape = (n_z, n_r)
            let g_psi: Array2<f64> = g_psi_filaments
                .sum_axis(Axis(1))
                .to_shape((n_z, n_r))
                .expect("GradShafranov.greens_with_pf_active: Failed to reshape `g_psi_filaments` into (n_z, n_r)")
                .to_owned();
            let g_d_psi_d_r: Array2<f64> = g_d_psi_d_r_filaments
                .sum_axis(Axis(1))
                .to_shape((n_z, n_r))
                .expect("GradShafranov.greens_with_pf_active: Failed to reshape `g_d_psi_d_r_filaments` into (n_z, n_r)")
                .to_owned();
            let g_d_psi_d_z: Array2<f64> = g_d_psi_d_z_filaments
                .sum_axis(Axis(1))
                .to_shape((n_z, n_r))
                .expect("GradShafranov.greens_with_pf_active: Failed to reshape `g_d_psi_d_z_filaments` into (n_z, n_r)")
                .to_owned();
            let g_d2_psi_d_r2: Array2<f64> = d2_g_d_r2_all_filaments
                .sum_axis(Axis(1))
                .to_shape((n_z, n_r))
                .expect("GradShafranov.greens_with_pf_active: Failed to reshape `d2_g_d_r2_all_filaments` into (n_z, n_r)")
                .to_owned();
            let g_d2_psi_d_r_d_z: Array2<f64> = d2_g_d_r_d_z_all_filaments
                .sum_axis(Axis(1))
                .to_shape((n_z, n_r))
                .expect("GradShafranov.greens_with_pf_active: Failed to reshape `d2_g_d_r_d_z_all_filaments` into (n_z, n_r)")
                .to_owned();
            let g_d2_psi_d_z2: Array2<f64> = d2_g_d_z2_all_filaments
                .sum_axis(Axis(1))
                .to_shape((n_z, n_r))
                .expect("GradShafranov.greens_with_pf_active: Failed to reshape `d2_g_d_z2_all_filaments` into (n_z, n_r)")
                .to_owned();
            let g_d3_psi_d_r2_d_z: Array2<f64> = d3_g_d_r2_d_z_all_filaments
                .sum_axis(Axis(1))
                .to_shape((n_z, n_r))
                .expect("GradShafranov.greens_with_pf_active: Failed to reshape `d3_g_d_r2_d_z_all_filaments` into (n_z, n_r)")
                .to_owned();
            let g_d3_psi_d_r_d_z2: Array2<f64> = d3_g_d_r_d_z2_all_filaments
                .sum_axis(Axis(1))
                .to_shape((n_z, n_r))
                .expect("GradShafranov.greens_with_pf_active: Failed to reshape `d3_g_d_r_d_z2_all_filaments` into (n_z, n_r)")
                .to_owned();
            let g_d3_psi_d_z3: Array2<f64> = d3_g_d_z3_all_filaments
                .sum_axis(Axis(1))
                .to_shape((n_z, n_r))
                .expect("GradShafranov.greens_with_pf_active: Failed to reshape `d3_g_d_z3_all_filaments` into (n_z, n_r)")
                .to_owned();

            // Store in the Equilibrium IDS
            greens_pf_active.push(GreensGridPfActive {
                name: pf_active_coils[i_coil].name.clone(),
                psi: g_psi,
                d_psi_d_r: g_d_psi_d_r,
                d_psi_d_z: g_d_psi_d_z,
                d2_psi_d_r2: g_d2_psi_d_r2,
                d2_psi_d_r_d_z: g_d2_psi_d_r_d_z,
                d2_psi_d_z2: g_d2_psi_d_z2,
                d3_psi_d_r2_d_z: g_d3_psi_d_r2_d_z,
                d3_psi_d_r_d_z2: g_d3_psi_d_r_d_z2,
                d3_psi_d_z3: g_d3_psi_d_z3,
            });
        }

        self.greens_tables.grid.pf_active = greens_pf_active;

        Ok(())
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
    /// * `pf_passive` - the pf_passive IDS, holding the passive conductors' filaments
    ///
    /// # Errors
    /// When the passive conductors cannot be read, see `copy_from_pf_passive_ids`, when the equilibrium's passive conductors
    /// are not the ones in the fit settings, as `copy_from_pf_passive_ids` has not been called, or when one of them is not in `pf_passive`
    pub fn greens_with_pf_passive(&mut self, pf_passive: &PfPassiveIds) -> Result<(), String> {
        check_pf_passive_ids(pf_passive)?;

        // The passive conductors the equilibrium fits, with their degrees of freedom, which `copy_from_pf_passive_ids` made from the fit
        // settings. `time_slice(0)` because they are the same on every time-slice
        let mut settings_names: Vec<String> = Vec::new();
        for passive_settings in &self.settings_equilibrium.pf_passive_dof.passive {
            settings_names.push(passive_settings.name.clone());
        }
        let pf_passive_current_names: Vec<String> = self.equilibrium_ids.time_slice[0].constraints.pf_passive_current(..).name.to_vec();
        if pf_passive_current_names != settings_names {
            return Err(format!(
                "the passive conductors in the fit settings, `equilibrium_settings/pf_passive_dof/passive(:)/name`, are {settings_names:?}, but \
                 `time_slice(0)/constraints/pf_passive_current(:)/name` is {pf_passive_current_names:?}; call `GradShafranov.copy_from_pf_passive_ids` first"
            ));
        }
        let pf_passive_currents: &Vec<EquilibriumConstraints0d> = &self.equilibrium_ids.time_slice[0].constraints.pf_passive_current;
        let n_loop: usize = pf_passive_currents.len();

        // Each one's filaments, found in `pf_passive` by its name
        let mut pf_passive_loops: Vec<&PfPassiveLoops> = Vec::with_capacity(n_loop);
        for i_loop in 0..n_loop {
            let i_pf_passive_loop: usize = i_loop_named(pf_passive, &pf_passive_currents[i_loop].name)?;
            pf_passive_loops.push(&pf_passive.r#loop[i_pf_passive_loop]);
        }

        // Get variables out of self
        // `profiles_2d/r` and `/z` are the (R, Z) mesh, so iterating them row-major gives the
        // flattened grid
        let n_r: usize = self.settings_equilibrium.grid.n_r;
        let n_z: usize = self.settings_equilibrium.grid.n_z;
        let mesh_r: &Array2<f64> = &self.equilibrium_ids.time_slice[0].profiles_2d[0].r;
        let mesh_z: &Array2<f64> = &self.equilibrium_ids.time_slice[0].profiles_2d[0].z;
        let grid_sensor: Sensor = Sensor::new(&Array1::from_iter(mesh_r.iter().copied()), &Array1::from_iter(mesh_z.iter().copied()))
            .map_err(|error: String| format!("the grid points, as sensors: {error}"))?;
        let conductor_model: ConductorModel = ConductorModel::from_settings(&self.settings_equilibrium.numerics.greens)?;

        // Greens tables, one for each passive conductor the equilibrium fits
        let mut greens_pf_passive: Vec<GreensGridPfPassive> = Vec::with_capacity(n_loop);

        // Calculate Greens with each passive degree of freedom
        for i_loop in 0..n_loop {
            let passive_name: &str = &pf_passive_loops[i_loop].name;
            let passive_conductor: Conductor = Conductor::from_oblique(
                &pf_passive_loops[i_loop].element(..).geometry.oblique.r.to_array(),
                &pf_passive_loops[i_loop].element(..).geometry.oblique.z.to_array(),
                &pf_passive_loops[i_loop].element(..).geometry.oblique.length_alpha.to_array(),
                &pf_passive_loops[i_loop].element(..).geometry.oblique.length_beta.to_array(),
                &pf_passive_loops[i_loop].element(..).geometry.oblique.alpha.to_array(),
                &pf_passive_loops[i_loop].element(..).geometry.oblique.beta.to_array(),
            )
            .map_err(|error: String| format!("passive conductor `{passive_name}`: {error}"))?;

            // Green's tables. These depend only on the grid and this passive's filament geometry,
            // so they are built once per passive; the degree of freedom is applied to them below
            let greens_calculator: Greens = Greens::sensor_to_conductor(&grid_sensor, &passive_conductor, conductor_model.clone())?;
            let greens_pf_passive_error = |error: String| -> String { format!("`greens_tables/grid/pf_passive` of `{passive_name}`: {error}") };

            // Green's functions for `psi`, and derivatives
            let g_psi_filaments: Array2<f64> = greens_calculator.psi().map_err(greens_pf_passive_error)?; // shape = [n_r * n_z, n_filament]
            let g_d_psi_d_r_coil_filaments: Array2<f64> = greens_calculator.d_psi_d_r().map_err(greens_pf_passive_error)?; // shape = [n_r * n_z, n_filament]
            let g_d_psi_d_z_coil_filaments: Array2<f64> = greens_calculator.d_psi_d_z().map_err(greens_pf_passive_error)?; // shape = [n_r * n_z, n_filament]
            let g_d2_psi_d_r2_filaments: Array2<f64> = greens_calculator.d2_psi_d_r2().map_err(greens_pf_passive_error)?; // shape = [n_r * n_z, n_filament]
            let g_d2_psi_d_r_d_z_filaments: Array2<f64> = greens_calculator.d2_psi_d_r_d_z().map_err(greens_pf_passive_error)?; // shape = [n_r * n_z, n_filament]
            let g_d2_psi_d_z2_filaments: Array2<f64> = greens_calculator.d2_psi_d_z2().map_err(greens_pf_passive_error)?; // shape = [n_r * n_z, n_filament]
            let g_d3_psi_d_r2_d_z_filaments: Array2<f64> = greens_calculator.d3_psi_d_r2_d_z().map_err(greens_pf_passive_error)?; // shape = [n_r * n_z, n_filament]
            let g_d3_psi_d_r_d_z2_filaments: Array2<f64> = greens_calculator.d3_psi_d_r_d_z2().map_err(greens_pf_passive_error)?; // shape = [n_r * n_z, n_filament]
            let g_d3_psi_d_z3_filaments: Array2<f64> = greens_calculator.d3_psi_d_z3().map_err(greens_pf_passive_error)?; // shape = [n_r * n_z, n_filament]

            // The current distribution belonging to each degree of freedom, collected up-front so that
            // all of them can be applied to a Green's table in a single pass over it
            let n_dof: usize = pf_passive_currents[i_loop].dof.len();
            let mut current_distributions: Vec<Array1<f64>> = Vec::with_capacity(n_dof);
            for i_dof in 0..n_dof {
                current_distributions.push(pf_passive_currents[i_loop].dof[i_dof].current_distribution.clone());
            }

            // Apply the current distributions and sum over the filaments; one column per degree of freedom
            let g_psi_with_dof: Array2<f64> = apply_current_distributions(&g_psi_filaments, &current_distributions); // shape = [n_r * n_z, n_dof]
            let g_d_psi_d_r_with_dof: Array2<f64> = apply_current_distributions(&g_d_psi_d_r_coil_filaments, &current_distributions); // shape = [n_r * n_z, n_dof]
            let g_d_psi_d_z_with_dof: Array2<f64> = apply_current_distributions(&g_d_psi_d_z_coil_filaments, &current_distributions); // shape = [n_r * n_z, n_dof]
            let g_d2_psi_d_r2_with_dof: Array2<f64> = apply_current_distributions(&g_d2_psi_d_r2_filaments, &current_distributions); // shape = [n_r * n_z, n_dof]
            let g_d2_psi_d_r_d_z_with_dof: Array2<f64> = apply_current_distributions(&g_d2_psi_d_r_d_z_filaments, &current_distributions); // shape = [n_r * n_z, n_dof]
            let g_d2_psi_d_z2_with_dof: Array2<f64> = apply_current_distributions(&g_d2_psi_d_z2_filaments, &current_distributions); // shape = [n_r * n_z, n_dof]
            let g_d3_psi_d_r2_d_z_with_dof: Array2<f64> = apply_current_distributions(&g_d3_psi_d_r2_d_z_filaments, &current_distributions); // shape = [n_r * n_z, n_dof]
            let g_d3_psi_d_r_d_z2_with_dof: Array2<f64> = apply_current_distributions(&g_d3_psi_d_r_d_z2_filaments, &current_distributions); // shape = [n_r * n_z, n_dof]
            let g_d3_psi_d_z3_with_dof: Array2<f64> = apply_current_distributions(&g_d3_psi_d_z3_filaments, &current_distributions); // shape = [n_r * n_z, n_dof]

            // One table over the grid, shape = (n_z, n_r), for each degree of freedom
            let mut greens_dof: Vec<GreensGridPfPassiveDof> = Vec::with_capacity(n_dof);
            for i_dof in 0..n_dof {
                greens_dof.push(GreensGridPfPassiveDof {
                    name: pf_passive_currents[i_loop].dof[i_dof].name.clone(),
                    psi: g_psi_with_dof
                        .column(i_dof)
                        .to_owned()
                        .into_shape_with_order((n_z, n_r))
                        .expect("GradShafranov.greens_with_pf_passive: failed to reshape `g_psi_with_dof` into (n_z, n_r)"),
                    d_psi_d_r: g_d_psi_d_r_with_dof
                        .column(i_dof)
                        .to_owned()
                        .into_shape_with_order((n_z, n_r))
                        .expect("GradShafranov.greens_with_pf_passive: failed to reshape `g_d_psi_d_r_with_dof` into (n_z, n_r)"),
                    d_psi_d_z: g_d_psi_d_z_with_dof
                        .column(i_dof)
                        .to_owned()
                        .into_shape_with_order((n_z, n_r))
                        .expect("GradShafranov.greens_with_pf_passive: failed to reshape `g_d_psi_d_z_with_dof` into (n_z, n_r)"),
                    d2_psi_d_r2: g_d2_psi_d_r2_with_dof
                        .column(i_dof)
                        .to_owned()
                        .into_shape_with_order((n_z, n_r))
                        .expect("GradShafranov.greens_with_pf_passive: failed to reshape `g_d2_psi_d_r2_with_dof` into (n_z, n_r)"),
                    d2_psi_d_r_d_z: g_d2_psi_d_r_d_z_with_dof
                        .column(i_dof)
                        .to_owned()
                        .into_shape_with_order((n_z, n_r))
                        .expect("GradShafranov.greens_with_pf_passive: failed to reshape `g_d2_psi_d_r_d_z_with_dof` into (n_z, n_r)"),
                    d2_psi_d_z2: g_d2_psi_d_z2_with_dof
                        .column(i_dof)
                        .to_owned()
                        .into_shape_with_order((n_z, n_r))
                        .expect("GradShafranov.greens_with_pf_passive: failed to reshape `g_d2_psi_d_z2_with_dof` into (n_z, n_r)"),
                    d3_psi_d_r2_d_z: g_d3_psi_d_r2_d_z_with_dof
                        .column(i_dof)
                        .to_owned()
                        .into_shape_with_order((n_z, n_r))
                        .expect("GradShafranov.greens_with_pf_passive: failed to reshape `g_d3_psi_d_r2_d_z_with_dof` into (n_z, n_r)"),
                    d3_psi_d_r_d_z2: g_d3_psi_d_r_d_z2_with_dof
                        .column(i_dof)
                        .to_owned()
                        .into_shape_with_order((n_z, n_r))
                        .expect("GradShafranov.greens_with_pf_passive: failed to reshape `g_d3_psi_d_r_d_z2_with_dof` into (n_z, n_r)"),
                    d3_psi_d_z3: g_d3_psi_d_z3_with_dof
                        .column(i_dof)
                        .to_owned()
                        .into_shape_with_order((n_z, n_r))
                        .expect("GradShafranov.greens_with_pf_passive: failed to reshape `g_d3_psi_d_z3_with_dof` into (n_z, n_r)"),
                });
            }

            greens_pf_passive.push(GreensGridPfPassive {
                name: passive_name.to_string(),
                dof: greens_dof,
            });
        }

        // Assigned rather than appended, so that calling this twice replaces the tables instead of
        // silently doubling them up
        self.greens_tables.grid.pf_passive = greens_pf_passive;

        Ok(())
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
    /// * `magnetics` - the magnetics IDS, holding where the sensors are
    /// * `pf_active` - the pf_active IDS, holding the PF coils' filaments
    /// * `pf_passive` - the pf_passive IDS, holding the passive conductors' filaments
    ///
    /// # Errors
    /// When the PF coils or the passive conductors cannot be read, see `copy_from_pf_active_ids` and `copy_from_pf_passive_ids`,
    /// when the sensors cannot be read: a probe, flux loop or Rogowski coil without a name, or with the name of an earlier one, a probe not
    /// at a positive major radius and a finite height, or without a finite `poloidal_angle`, a flux loop which is not one loop all the way
    /// around the machine, `type/index` 1, with one position, at a positive major radius and a finite height, a Rogowski coil whose contour
    /// is not at least 3 such points, or which has a gap without a name of its own, or whose ends are not such points, or are the same
    /// point, or a constraint at points which can move whose time trace cannot be interpolated;
    /// when a sensor in the fit settings is not in the Magnetics IDS, when the PF coils, or the equilibrium's passive
    /// degrees of freedom, are not the ones `greens_tables/grid/pf_active` and `greens_tables/grid/pf_passive` were calculated with, in the same order,
    /// when a passive conductor the equilibrium fits is not in `pf_passive`, or when the points of a constraint at points which can move
    /// cannot be interpolated onto the time-slices' times.
    pub fn greens_with_magnetics(&mut self, magnetics: &MagneticsIds, pf_active: &PfActiveIds, pf_passive: &PfPassiveIds) -> Result<(), String> {
        check_magnetics_ids_geometry(magnetics)?;
        check_magnetics_ids_moving_points(magnetics)?;
        check_pf_active_ids(pf_active)?;
        check_pf_passive_ids(pf_passive)?;

        // Every sensor's `pf_active` is in the order of `greens_tables/grid/pf_active`, which names the PF coils, so the coils have to be
        // the ones those tables were calculated with
        let pf_active_names: Vec<String> = pf_active.coil(..).name.to_vec();
        let greens_pf_active_names: Vec<String> = self.greens_tables.grid.pf_active(..).name.to_vec();
        if pf_active_names != greens_pf_active_names {
            return Err(format!(
                "`pf_active/coil(:)/name` is {pf_active_names:?}, but the Greens tables, `greens_tables/grid/pf_active(:)/name`, are for \
                 {greens_pf_active_names:?}; call `GradShafranov.greens_with_pf_active` with these PF coils first"
            ));
        }

        // Likewise, every sensor's `pf_passive` is in the order of `greens_tables/grid/pf_passive(:)/dof(:)`, which has to be the equilibrium's
        // passive degrees of freedom, which `copy_from_pf_passive_ids` made. `time_slice(0)` because they are the same on every time-slice
        let pf_passive_currents: &Vec<EquilibriumConstraints0d> = &self.equilibrium_ids.time_slice[0].constraints.pf_passive_current;
        let n_loop: usize = pf_passive_currents.len();
        let mut pf_passive_dof_names: Vec<(String, String)> = Vec::new();
        for i_loop in 0..n_loop {
            let n_dof: usize = pf_passive_currents[i_loop].dof.len();
            for i_dof in 0..n_dof {
                pf_passive_dof_names.push((pf_passive_currents[i_loop].name.clone(), pf_passive_currents[i_loop].dof[i_dof].name.clone()));
            }
            // Each passive conductor has to be in `pf_passive`, which holds its filaments
            i_loop_named(pf_passive, &pf_passive_currents[i_loop].name)?;
        }
        let n_greens_pf_passive: usize = self.greens_tables.grid.pf_passive.len();
        let mut greens_pf_passive_dof_names: Vec<(String, String)> = Vec::new();
        for i_greens_pf_passive in 0..n_greens_pf_passive {
            let n_dof: usize = self.greens_tables.grid.pf_passive[i_greens_pf_passive].dof.len();
            for i_dof in 0..n_dof {
                greens_pf_passive_dof_names.push((
                    self.greens_tables.grid.pf_passive[i_greens_pf_passive].name.clone(),
                    self.greens_tables.grid.pf_passive[i_greens_pf_passive].dof[i_dof].name.clone(),
                ));
            }
        }
        if pf_passive_dof_names != greens_pf_passive_dof_names {
            return Err(format!(
                "the passive degrees of freedom, `time_slice(0)/constraints/pf_passive_current(:)/dof(:)/name`, are {pf_passive_dof_names:?}, but \
                 the Greens tables, `greens_tables/grid/pf_passive(:)/dof(:)/name`, are for {greens_pf_passive_dof_names:?}; call \
                 `GradShafranov.greens_with_pf_passive` after `GradShafranov.copy_from_pf_passive_ids`"
            ));
        }

        // Only the sensors in the fit settings have Greens tables, and each of them has to be in the Magnetics IDS
        let constraints_settings: &SettingsEquilibriumEquilibriumConstraints = &self.settings_equilibrium.constraints;
        let mut b_field_pol_probe_settings_names: Vec<String> = Vec::new();
        for b_field_pol_probe_settings in &constraints_settings.b_field_pol_probe {
            b_field_pol_probe_settings_names.push(b_field_pol_probe_settings.name.clone());
        }
        let mut flux_loop_settings_names: Vec<String> = Vec::new();
        for flux_loop_settings in &constraints_settings.flux_loop {
            flux_loop_settings_names.push(flux_loop_settings.name.clone());
        }
        let mut rogowski_coil_settings_names: Vec<String> = Vec::new();
        for rogowski_coil_settings in &constraints_settings.rogowski_coil {
            rogowski_coil_settings_names.push(rogowski_coil_settings.name.clone());
        }
        for (sensor, settings_names, magnetics_names) in [
            (
                "b_field_pol_probe",
                b_field_pol_probe_settings_names,
                magnetics.b_field_pol_probe(..).name.to_vec(),
            ),
            ("flux_loop", flux_loop_settings_names, magnetics.flux_loop(..).name.to_vec()),
            ("rogowski_coil", rogowski_coil_settings_names, magnetics.rogowski_coil(..).name.to_vec()),
        ] {
            for settings_name in &settings_names {
                if !magnetics_names.contains(settings_name) {
                    return Err(format!(
                        "`{settings_name}` is in the fit settings, `equilibrium_settings/constraints/{sensor}`, but not in the magnetics IDS, `magnetics/{sensor}`"
                    ));
                }
            }
        }

        // Each kind of sensor is calculated by its own method, in `magnetic_sensors/`
        self.greens_with_magnetics_b_field_pol_probe(magnetics, pf_active, pf_passive)?;
        self.greens_with_magnetics_flux_loop(magnetics, pf_active, pf_passive)?;
        self.greens_with_magnetics_rogowski_coil(magnetics, pf_active, pf_passive)?;
        self.greens_with_magnetics_isoflux(magnetics, pf_active, pf_passive)?;
        self.greens_with_magnetics_isoflux_boundary(magnetics, pf_active, pf_passive)?;
        self.greens_with_magnetics_stationary_point(magnetics, pf_active, pf_passive)?;

        Ok(())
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
    /// * `pf_active` - the pf_active IDS, holding the PF coils and their currents, as a database reader's
    ///   `setup_pf_active` makes it
    ///
    /// # Errors
    /// When the PF coils cannot be read: a coil without a name of its own, or without elements, or without a current with one
    /// value for each time, or with a voltage without one value for each time, or an element which is not a rectangle at a positive major
    /// radius, of a positive width and height, at a finite height. Or when `pf_active/coil` is empty, or when a coil's current cannot be
    /// interpolated onto the reconstruction times, e.g. because its timebase does not cover them.
    pub fn copy_from_pf_active_ids(&mut self, pf_active: &PfActiveIds) -> Result<(), String> {
        check_pf_active_ids(pf_active)?;

        let pf_active_coils: &Vec<PfCoils> = &pf_active.coil;
        let n_coil: usize = pf_active_coils.len();
        if n_coil == 0 {
            return Err("`pf_active/coil` is empty".to_string());
        }

        // Each coil's current is on the experimental timebase, so it is interpolated onto the times of the
        // time-slices of the Equilibrium IDS
        let times_to_reconstruct: Array1<f64> = self.equilibrium_ids.time_slice(..).time.to_array();
        let n_time: usize = times_to_reconstruct.len();
        let mut pf_currents_measured: Array2<f64> = Array2::from_elem((n_time, n_coil), f64::NAN);
        for i_coil in 0..n_coil {
            let coil_name: &str = &pf_active_coils[i_coil].name;
            let interpolator: interpolation::Dim1Linear =
                interpolation::Dim1Linear::new(pf_active_coils[i_coil].current.time.clone(), pf_active_coils[i_coil].current.data.clone())
                    .map_err(|error: interpolation::Error| format!("cannot interpolate `pf_active/coil({i_coil})/current` ({coil_name}): {error:?}"))?;
            let measured: Array1<f64> = interpolator.interpolate_array1(&times_to_reconstruct).map_err(|error: interpolation::Error| {
                format!("cannot interpolate `pf_active/coil({i_coil})/current` ({coil_name}) onto the reconstruction times: {error:?}")
            })?;
            pf_currents_measured.slice_mut(s![.., i_coil]).assign(&measured);
        }

        // Assigned rather than appended, so that calling this twice replaces the PF coil currents instead of
        // repeating them
        for i_time in 0..n_time {
            let mut pf_currents: Vec<EquilibriumConstraints0dIpLike> = Vec::with_capacity(n_coil);
            for i_coil in 0..n_coil {
                pf_currents.push(EquilibriumConstraints0dIpLike {
                    name: pf_active_coils[i_coil].name.clone(),
                    measured: pf_currents_measured[[i_time, i_coil]],
                    source: format!("pf_active/coil({i_coil})/current"),
                    time_measurement: times_to_reconstruct[i_time],
                    ..Default::default()
                });
            }
            self.equilibrium_ids.time_slice[i_time].constraints.pf_current = pf_currents;
        }

        Ok(())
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
    /// * `wall` - the wall IDS, as a database reader's `setup_wall` makes it
    ///
    /// # Errors
    /// When the wall has no `description_2d`, or no limiter units, or a unit's outline is empty or does not have
    /// one `z` for each `r`.
    pub fn copy_from_wall_ids(&mut self, wall: &Wall) -> Result<(), String> {
        // The limiter is in the first 2D description, where the database readers put it
        let description_2d: &Wall2d = wall.description_2d.first().ok_or_else(|| "`wall/description_2d` is empty".to_string())?;
        let wall_units: &Vec<Wall2dLimiterUnit> = &description_2d.limiter.unit;
        let n_unit: usize = wall_units.len();
        if n_unit == 0 {
            return Err("`wall/description_2d(0)/limiter/unit` is empty".to_string());
        }

        let mut equilibrium_units: Vec<EquilibriumLimiterUnit> = Vec::with_capacity(n_unit);
        for i_unit in 0..n_unit {
            let unit_name: &str = &wall_units[i_unit].name;
            let n_r: usize = wall_units[i_unit].outline.r.len();
            let n_z: usize = wall_units[i_unit].outline.z.len();
            if n_r != n_z {
                return Err(format!(
                    "`wall/description_2d(0)/limiter/unit({i_unit})/outline` ({unit_name}): `r` has {n_r} point(s) but `z` has {n_z}; an outline needs one `z` for each `r`"
                ));
            }
            if n_r == 0 {
                return Err(format!("`wall/description_2d(0)/limiter/unit({i_unit})/outline` ({unit_name}) is empty"));
            }
            equilibrium_units.push(EquilibriumLimiterUnit {
                name: unit_name.to_string(),
                outline: EquilibriumLimiterUnitOutline {
                    r: wall_units[i_unit].outline.r.clone(),
                    z: wall_units[i_unit].outline.z.clone(),
                },
            });
        }

        // Assigned rather than appended, so that calling this twice replaces the units instead of
        // repeating them
        self.equilibrium_ids.limiter.unit = equilibrium_units;

        Ok(())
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
    /// * `tf` - the tf IDS, as a database reader's `setup_tf` makes it
    ///
    /// # Errors
    /// When `tf/r0` is not a positive major radius, when `tf/b_field_phi_vacuum_r` is unset, does not have
    /// one `data` for each `time`, or has fewer than 2 points, or when it cannot be interpolated onto the reconstruction
    /// times, e.g. because its timebase does not cover them.
    pub fn copy_from_tf_ids(&mut self, tf: &Tf) -> Result<(), String> {
        // An unset `tf/r0` is NaN, the data dictionary's empty value, so is refused too
        let r0: f64 = tf.r0;
        if !r0.is_finite() || r0 <= 0.0 {
            return Err(format!("`tf/r0` must be a positive major radius, got {r0}"));
        }

        let b_field_phi_vacuum_r_time: &Array1<f64> = &tf.b_field_phi_vacuum_r.time;
        let b_field_phi_vacuum_r_data: &Array1<f64> = &tf.b_field_phi_vacuum_r.data;
        if b_field_phi_vacuum_r_time.is_empty() && b_field_phi_vacuum_r_data.is_empty() {
            return Err("`tf/b_field_phi_vacuum_r` is unset".to_string());
        }
        if b_field_phi_vacuum_r_time.len() != b_field_phi_vacuum_r_data.len() {
            return Err(format!(
                "`tf/b_field_phi_vacuum_r`: `time` has {} point(s) but `data` has {}; a signal needs one value per time",
                b_field_phi_vacuum_r_time.len(),
                b_field_phi_vacuum_r_data.len()
            ));
        }
        if b_field_phi_vacuum_r_time.len() < 2 {
            return Err(format!(
                "`tf/b_field_phi_vacuum_r`: {} point(s) is not enough to interpolate from; at least 2 are needed",
                b_field_phi_vacuum_r_time.len()
            ));
        }

        // `b_field_phi_vacuum_r` is on the experimental timebase, so it is interpolated onto the times of
        // the time-slices of the Equilibrium IDS
        let times_to_reconstruct: Array1<f64> = self.equilibrium_ids.time_slice(..).time.to_array();
        let interpolator: interpolation::Dim1Linear =
            interpolation::Dim1Linear::new(b_field_phi_vacuum_r_time.to_owned(), b_field_phi_vacuum_r_data.to_owned())
                .map_err(|error: interpolation::Error| format!("cannot interpolate `tf/b_field_phi_vacuum_r`: {error:?}"))?;
        let b_field_phi_vacuum_r: Array1<f64> = interpolator
            .interpolate_array1(&times_to_reconstruct)
            .map_err(|error: interpolation::Error| format!("cannot interpolate `tf/b_field_phi_vacuum_r` onto the reconstruction times: {error:?}"))?;

        // The data dictionary requires `vacuum_toroidal_field/r0 * b0` to equal `tf/b_field_phi_vacuum_r`,
        // so both are filled from that one signal. The sign carries through. The rod current is not a data
        // dictionary node, so it is recovered from these two wherever it is needed
        self.equilibrium_ids.vacuum_toroidal_field.r0 = r0;
        self.equilibrium_ids.vacuum_toroidal_field.b0 = b_field_phi_vacuum_r / r0;

        Ok(())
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
    /// * `pf_passive` - the pf_passive IDS, holding the passive conductors' filaments, as a database reader's
    ///   `setup_pf_passive` makes it
    ///
    /// # Errors
    /// When the passive conductors cannot be read, see `check_pf_passive_ids`: a passive conductor without a name of its own, or
    /// without elements, or an element which is not an oblique parallelogram at a positive major radius, with sides of positive length, at a
    /// finite height and with finite angles. Or when a passive conductor in the fit settings is not in the pf_passive IDS, or is in the fit
    /// settings twice, or when its fit settings cannot make its degrees of freedom: an `n_dof` which is not 1 for `constant_current_density`,
    /// or is more than its elements for `eig`, a resistivity which is not positive for `eig`, or regularisations which are not of shape
    /// (n_regularisations, n_dof), with one weight each.
    pub fn copy_from_pf_passive_ids(&mut self, pf_passive: &PfPassiveIds) -> Result<(), String> {
        check_pf_passive_ids(pf_passive)?;

        let passives_settings: &Vec<SettingsEquilibriumPassive> = &self.settings_equilibrium.pf_passive_dof.passive;
        let n_passive: usize = passives_settings.len();

        let mut pf_passive_currents: Vec<EquilibriumConstraints0d> = Vec::with_capacity(n_passive);
        for i_passive in 0..n_passive {
            let passive_settings: &SettingsEquilibriumPassive = &passives_settings[i_passive];
            let passive_name: &str = &passive_settings.name;
            let settings_path: String = format!("equilibrium_settings/pf_passive_dof/passive({i_passive})");

            // A passive conductor is fitted with one set of degrees of freedom
            for j_passive in 0..i_passive {
                if passives_settings[j_passive].name == passive_settings.name {
                    return Err(format!(
                        "`{passive_name}` is in the fit settings twice, at `equilibrium_settings/pf_passive_dof/passive({j_passive})` and `{settings_path}`"
                    ));
                }
            }

            // Each passive conductor in the fit settings has to be in the pf_passive IDS, which holds its filaments
            let i_loop: usize = i_loop_named(pf_passive, passive_name)
                .map_err(|_| format!("`{passive_name}` is in the fit settings, `{settings_path}/name`, but not in the pf_passive IDS, `pf_passive/loop`"))?;
            let pf_passive_loop: &PfPassiveLoops = &pf_passive.r#loop[i_loop];
            let n_element: usize = pf_passive_loop.element.len();

            // The regularisations: one row of `n_dof` coefficients for each. No regularisations is a matrix with no rows, which the settings
            // read with no columns either
            let n_dof: usize = passive_settings.n_dof;
            let n_regularisation: usize = passive_settings.regularisations.nrows();
            let regularisations: Array2<f64> = if n_regularisation == 0 {
                Array2::zeros((0, n_dof))
            } else {
                passive_settings.regularisations.clone()
            };
            if regularisations.ncols() != n_dof || passive_settings.regularisations_weight.len() != n_regularisation {
                return Err(format!(
                    "`{settings_path}` ({passive_name}): `regularisations` has shape {:?} and `regularisations_weight` has {} value(s); they need \
                     shape (n_regularisations, n_dof) = (n_regularisations, {n_dof}) and n_regularisations values",
                    regularisations.shape(),
                    passive_settings.regularisations_weight.len()
                ));
            }

            // The elements as the data dictionary describes them, `loop(i1)/element(i2)/geometry/oblique`, with each one's area and centroid
            // calculated from that geometry, as the Greens functions take it
            let passive_conductor: Conductor = Conductor::from_oblique(
                &pf_passive_loop.element(..).geometry.oblique.r.to_array(),
                &pf_passive_loop.element(..).geometry.oblique.z.to_array(),
                &pf_passive_loop.element(..).geometry.oblique.length_alpha.to_array(),
                &pf_passive_loop.element(..).geometry.oblique.length_beta.to_array(),
                &pf_passive_loop.element(..).geometry.oblique.alpha.to_array(),
                &pf_passive_loop.element(..).geometry.oblique.beta.to_array(),
            )
            .map_err(|error: String| format!("`pf_passive/loop({i_loop})/element` ({passive_name}): {error}"))?;

            // The degrees of freedom
            let current_distribution_type: &str = &passive_settings.current_distribution_type;
            let dofs: Vec<EquilibriumConstraints0dDof> = if current_distribution_type == "constant_current_density" {
                if n_dof != 1 {
                    return Err(format!(
                        "`{settings_path}` ({passive_name}): `current_distribution_type` is constant_current_density, which has 1 degree of freedom, \
                         but `n_dof` is {n_dof}"
                    ));
                }

                // The current in each element is its area, so that the degree of freedom is the current density
                vec![EquilibriumConstraints0dDof {
                    name: "constant_current_density".to_string(),
                    current_distribution: passive_conductor.area.clone(),
                    time_constant: f64::NAN,
                }]
            } else if current_distribution_type == "eig" {
                if n_dof > n_element {
                    return Err(format!(
                        "`{settings_path}` ({passive_name}): `n_dof` is {n_dof}, but `pf_passive/loop({i_loop})` has only {n_element} elements, and so \
                         only {n_element} eigenmodes"
                    ));
                }

                // The eigenmodes decay through the resistance
                let resistivity: f64 = pf_passive_loop.resistivity;
                if !(resistivity > 0.0 && resistivity.is_finite()) {
                    return Err(format!(
                        "`pf_passive/loop({i_loop})/resistivity` ({passive_name}) is {resistivity}, but its eigenmodes, which `{settings_path}` fits, need it positive"
                    ));
                }

                let conductor_model: ConductorModel = ConductorModel::from_settings(&self.settings_equilibrium.numerics.greens)?;
                pf_passive_eigenmodes(&passive_conductor, resistivity, n_dof, conductor_model)
                    .map_err(|error: String| format!("`{settings_path}` ({passive_name}): {error}"))?
            } else {
                return Err(format!(
                    "`{settings_path}/current_distribution_type` = \"{current_distribution_type}\" is not recognized"
                ));
            };

            pf_passive_currents.push(EquilibriumConstraints0d {
                name: passive_name.to_string(),
                dof: dofs,
                regularisations,
                regularisations_weight: passive_settings.regularisations_weight.clone(),
                ..Default::default()
            });
        }

        // Assigned rather than appended, so that calling this twice replaces the passive conductors instead of
        // repeating them
        let n_time: usize = self.equilibrium_ids.time_slice.len();
        for i_time in 0..n_time {
            self.equilibrium_ids.time_slice[i_time].constraints.pf_passive_current = pf_passive_currents.clone();
        }

        Ok(())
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
    /// * `pulse_schedule` - the pulse_schedule IDS, as a database reader's
    ///   `setup_pulse_schedule` makes it
    ///
    /// # Errors
    /// When a gap has no `name`, or the `name` of an earlier gap, or when its reference point is not
    /// at a positive major radius `r` and a finite `z`, or its `angle` is not finite.
    pub fn copy_from_pulse_schedule_ids(&mut self, pulse_schedule: &PulseSchedule) -> Result<(), String> {
        let pulse_schedule_gaps: &Vec<PulseScheduleGap> = &pulse_schedule.position_control.gap;
        let n_gap: usize = pulse_schedule_gaps.len();

        let mut equilibrium_gaps: Vec<EquilibriumGap> = Vec::with_capacity(n_gap);
        for i_gap in 0..n_gap {
            let gap: &PulseScheduleGap = &pulse_schedule_gaps[i_gap];
            if gap.name.is_empty() {
                return Err(format!(
                    "`pulse_schedule/position_control/gap({i_gap})/name` is empty; a gap needs a short identifier"
                ));
            }
            // The data dictionary asks for the name to be "unique for a given device", and a repeated name
            // would make the gaps impossible to tell apart downstream
            for j_gap in 0..i_gap {
                if pulse_schedule_gaps[j_gap].name == gap.name {
                    return Err(format!(
                        "`pulse_schedule/position_control/gap({i_gap})` ({}): a gap with this name already exists, at `pulse_schedule/position_control/gap({j_gap})`",
                        gap.name
                    ));
                }
            }
            if !gap.r.is_finite() || gap.r <= 0.0 {
                return Err(format!(
                    "`pulse_schedule/position_control/gap({i_gap})` ({}): `r` must be a positive major radius, got {}",
                    gap.name, gap.r
                ));
            }
            if !gap.z.is_finite() {
                return Err(format!(
                    "`pulse_schedule/position_control/gap({i_gap})` ({}): `z` must be finite, got {}",
                    gap.name, gap.z
                ));
            }
            if !gap.angle.is_finite() {
                return Err(format!(
                    "`pulse_schedule/position_control/gap({i_gap})` ({}): `angle` must be finite, got {}",
                    gap.name, gap.angle
                ));
            }

            equilibrium_gaps.push(EquilibriumGap {
                name: gap.name.clone(),
                description: gap.description.clone(),
                r: gap.r,
                z: gap.z,
                // In the equilibrium's convention already; see `copy_from_pulse_schedule_ids`
                angle: gap.angle,
                // Left unset, for the equilibrium post-processor to calculate
                value: f64::NAN,
            });
        }

        // Assigned rather than appended, so that calling this twice replaces the gaps instead of
        // repeating them
        let n_time: usize = self.equilibrium_ids.time_slice.len();
        for i_time in 0..n_time {
            self.equilibrium_ids.time_slice[i_time].boundary.gap = equilibrium_gaps.clone();
        }

        Ok(())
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
    /// * `magnetics` - the magnetics IDS, as a database reader's `setup_magnetics` makes it
    ///
    /// # Errors
    /// When the magnetics IDS cannot be read: a probe, flux loop or Rogowski coil without a name, or with the name of an
    /// earlier one, or a measurement without at least one time, and one value per time, or a constraint at points which can move whose
    /// time trace cannot be interpolated. Or when a sensor in the fit settings is not in the Magnetics IDS, when the Magnetics IDS holds
    /// more than one diamagnetic flux, or when a measurement cannot be interpolated onto the reconstruction times, e.g. because its
    /// timebase does not cover them. The diamagnetic flux is the exception: a time-slice it cannot be interpolated onto gets a `weight` of
    /// 0 instead.
    pub fn copy_from_magnetics_ids(&mut self, magnetics: &MagneticsIds) -> Result<(), String> {
        check_magnetics_ids_signals(magnetics)?;
        check_magnetics_ids_moving_points(magnetics)?;

        // Each kind of sensor is copied by its own method, in `magnetic_sensors/`
        self.copy_from_magnetics_ids_b_field_pol_probe(magnetics)?;
        self.copy_from_magnetics_ids_diamagnetic_flux(magnetics)?;
        self.copy_from_magnetics_ids_flux_loop(magnetics)?;
        self.copy_from_magnetics_ids_ip(magnetics)?;
        self.copy_from_magnetics_ids_rogowski_coil(magnetics)?;
        self.copy_from_magnetics_ids_isoflux(magnetics)?;
        self.copy_from_magnetics_ids_isoflux_boundary(magnetics)?;
        self.copy_from_magnetics_ids_stationary_point(magnetics)?;

        Ok(())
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
    /// * `core_profiles` - the core_profiles IDS, holding `core_profiles/profiles_2d`, as a database reader's
    ///   `setup_core_profiles` makes it
    ///
    /// # Errors
    /// When the fit settings include pressure but have no `sensor_name_prefix`, `weight` or `expected_value`, or when the
    /// kinetic profiles cannot be read: a `profiles_2d(itime)` at a time which is not finite, or not later than the one before it, not on the
    /// irregular (R, Z) grid `irregular_rz_na`, or at other points than `profiles_2d(0)`, a point which is not at a positive major radius and
    /// a finite height, or a `pressure_thermal` without one value for each point. Or when `core_profiles/profiles_2d` has fewer than two
    /// times.
    pub fn copy_from_core_profiles_ids(&mut self, core_profiles: &CoreProfilesIds) -> Result<(), String> {
        let n_time: usize = self.equilibrium_ids.time_slice.len();

        // Without pressure in the fit settings there are no pressure constraints
        let settings_pressure: &SettingsEquilibriumPressure = &self.settings_equilibrium.constraints.pressure;
        if !settings_pressure.include {
            for i_time in 0..n_time {
                self.equilibrium_ids.time_slice[i_time].constraints.pressure = Vec::new();
            }
            return Ok(());
        }
        let (Some(sensor_name_prefix), Some(weight), Some(expected_value)) = (
            settings_pressure.sensor_name_prefix.clone(),
            settings_pressure.weight,
            settings_pressure.expected_value,
        ) else {
            return Err(
                "`equilibrium_settings/constraints/pressure/pressure` includes pressure, so needs `sensor_name_prefix`, `weight` and `expected_value`"
                    .to_string(),
            );
        };

        // The points and times of `core_profiles/profiles_2d`, which are on the same irregular (R, Z) grid at every time
        check_core_profiles_profiles_2d(core_profiles)?;
        let profiles_2d: &Vec<CoreProfilesProfiles2d> = &core_profiles.profiles_2d;
        let n_profiles_2d: usize = profiles_2d.len();
        if n_profiles_2d < 2 {
            return Err(format!(
                "`core_profiles/profiles_2d` has {n_profiles_2d} time(s); at least 2 are needed to interpolate the pressure onto the reconstruction times"
            ));
        }
        let point_r: Array1<f64> = profiles_2d[0].grid.dim1.clone();
        let point_z: Array1<f64> = profiles_2d[0].grid.dim2.clone();
        let n_point: usize = point_r.len();
        let mut profiles_2d_time: Array1<f64> = Array1::from_elem(n_profiles_2d, f64::NAN);
        let mut pressure_thermal: Array2<f64> = Array2::from_elem((n_profiles_2d, n_point), f64::NAN); // shape = (n_profiles_2d, n_point)
        for i_profiles_2d in 0..n_profiles_2d {
            let profiles_2d_this_time: &CoreProfilesProfiles2d = &profiles_2d[i_profiles_2d];
            profiles_2d_time[i_profiles_2d] = profiles_2d_this_time.time;
            pressure_thermal
                .row_mut(i_profiles_2d)
                .assign(&profiles_2d_this_time.pressure_thermal.column(0));
        }

        // Each point's thermal pressure is on the experimental timebase, so it is interpolated onto the times of the time-slices
        // of the Equilibrium IDS. A time-slice it cannot be interpolated onto, e.g. one outside the experimental timebase, gets NaN,
        // which the solver does not fit
        let times_to_reconstruct: Array1<f64> = self.equilibrium_ids.time_slice(..).time.to_array();
        let mut pressure_measured: Array2<f64> = Array2::from_elem((n_time, n_point), f64::NAN); // shape = (n_time, n_point)
        for i_point in 0..n_point {
            let interpolator: interpolation::Dim1Linear = interpolation::Dim1Linear::new(profiles_2d_time.clone(), pressure_thermal.column(i_point).to_owned())
                .map_err(|error: interpolation::Error| format!("cannot interpolate `core_profiles/profiles_2d(:)/pressure_thermal({i_point},0)`: {error:?}"))?;
            for i_time in 0..n_time {
                if let Ok(measured) = interpolator.interpolate_scalar(times_to_reconstruct[i_time]) {
                    pressure_measured[[i_time, i_point]] = measured;
                }
            }
        }

        // Rebuilt on every time-slice, so that calling this twice replaces them instead of repeating them
        for i_time in 0..n_time {
            let mut pressure_constraints: Vec<EquilibriumConstraints0dPosition> = Vec::with_capacity(n_point);
            for i_point in 0..n_point {
                pressure_constraints.push(EquilibriumConstraints0dPosition {
                    name: format!("{sensor_name_prefix}{:02}", i_point + 1),
                    measured: pressure_measured[[i_time, i_point]],
                    position: Rphizpsirho0dDynamicAos3 {
                        r: point_r[i_point],
                        z: point_z[i_point],
                        ..Default::default()
                    },
                    source: format!("core_profiles/profiles_2d(:)/pressure_thermal({i_point},0)"),
                    time_measurement: times_to_reconstruct[i_time],
                    weight,
                    expected_value,
                    ..Default::default()
                });
            }
            self.equilibrium_ids.time_slice[i_time].constraints.pressure = pressure_constraints;
        }

        Ok(())
    }
}

/// The `n_dof` slowest decaying eigenmodes of the current in a passive conductor, as its degrees of freedom.
///
/// The eigenmodes are the solutions of `M x = tau R x`, with `M` the mutual inductances between the conductor's elements, `R` their
/// resistances, and `tau` the mode's time constant. This is solved as a symmetric eigenproblem, through the Cholesky factorisation of `R`.
///
/// # Arguments
/// * `conductor` - the passive conductor's elements, `pf_passive/loop(i1)/element`, one per filament, with each one's area and centroid
/// * `resistivity` - the passive conductor's resistivity, positive, [ohm * metre]
/// * `n_dof` - how many eigenmodes, at most the number of elements
/// * `conductor_model` - how the mutual inductances between the elements are calculated, from `equilibrium_settings/numerics/greens`
///
/// # Returns
/// The degrees of freedom `eig_01`, `eig_02`, ..., slowest decaying first, each with its current distribution, 100 times its
/// eigenvector normalised to a length of 1, and its time constant, [second]
///
/// # Errors
/// The mutual inductances cannot be calculated, or the Cholesky factorisation of the resistance matrix, or the eigendecomposition, fails
fn pf_passive_eigenmodes(
    conductor: &Conductor,
    resistivity: f64,
    n_dof: usize,
    conductor_model: ConductorModel,
) -> Result<Vec<EquilibriumConstraints0dDof>, String> {
    let n_element: usize = conductor.n_conductor;

    // Mutual inductance matrix, symmetric
    let mutual_inductance_matrix: Array2<f64> = Greens::conductor_to_self(conductor, conductor_model)?.psi()?;

    // Resistance matrix, with each element's length around the torus at its centroid
    let length: Array1<f64> = 2.0 * PI * &conductor.centroid_r;
    let resistance_matrix: Array2<f64> = Array2::eye(n_element) * resistivity * length / &conductor.area;

    // Generalized symmetric eigenproblem: A x = λ B x
    // where A = mutual_inductance_matrix, B = resistance_matrix
    // Solved via: L L^T = B (Cholesky), then standard eigenproblem on L^{-1} A L^{-T}

    // Convert ndarray matrices to faer matrices
    let n: usize = n_element;
    let a_faer: faer::Mat<f64> = faer::Mat::from_fn(n, n, |i, j| mutual_inductance_matrix[[i, j]]);
    let b_faer: faer::Mat<f64> = faer::Mat::from_fn(n, n, |i, j| resistance_matrix[[i, j]]);

    // Cholesky factorization of B: B = L L^T
    let b_llt: faer::linalg::solvers::Llt<f64> = b_faer
        .llt(Side::Lower)
        .map_err(|error| format!("the Cholesky factorisation of the resistance matrix failed: {error:?}"))?;
    let l_factor: faer::MatRef<'_, f64> = b_llt.L();

    // Form C = L^{-1} A L^{-T} for the standard symmetric eigenproblem
    // Step 1: solve L Y = A  (forward substitution, Y = L^{-1} A)
    let mut y: faer::Mat<f64> = a_faer.clone();
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(l_factor, y.as_mut(), faer::Par::Seq);
    // Step 2: C = Y L^{-T}, equivalent to solving L^T C^T = Y^T
    let mut c: faer::Mat<f64> = y.transpose().to_owned();
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(l_factor, c.as_mut(), faer::Par::Seq);
    let c: faer::Mat<f64> = c.transpose().to_owned();

    // Symmetric eigendecomposition of C: eigenvalues in nondecreasing order
    let eigen: faer::linalg::solvers::SelfAdjointEigen<f64> = c
        .self_adjoint_eigen(Side::Lower)
        .map_err(|error| format!("the symmetric eigendecomposition failed: {error:?}"))?;
    let eigenvalues_faer: faer::Col<f64> = eigen.S().column_vector().to_owned();
    let eigenvectors_c: faer::Mat<f64> = eigen.U().to_owned();

    // Back-transform eigenvectors: x = L^{-T} u
    // Solve L^T X = U  (back substitution)
    let mut eigenvectors_faer: faer::Mat<f64> = eigenvectors_c;
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(l_factor.transpose(), eigenvectors_faer.as_mut(), faer::Par::Seq);

    // Eigenvalues are already sorted nondecreasing (smallest to largest)
    let mut eigenvalues: Array1<f64> = Array1::from_elem(n, f64::NAN);
    for i_eig in 0..n {
        eigenvalues[i_eig] = eigenvalues_faer[i_eig];
    }

    // Normalize eigenvectors using "2-norm" and store in ndarray (row-major: row i = eigenvector i)
    // This will panic if the eigenvector is itself zero, which should never happen, so let's keep the panic in place as it's the correct behaviour
    let mut eigenvectors: Array2<f64> = Array2::from_elem((n, n), f64::NAN);
    for i_eig in 0..n {
        let eigenvector_col: faer::ColRef<'_, f64> = eigenvectors_faer.col(i_eig);
        let norm: f64 = eigenvector_col.norm_l2();
        for j_elem in 0..n {
            eigenvectors[[i_eig, j_elem]] = eigenvector_col[j_elem] / norm;
        }
    }

    // The slowest decaying eigenmodes, which have the largest eigenvalues, first
    let mut dofs: Vec<EquilibriumConstraints0dDof> = Vec::with_capacity(n_dof);
    for i_eig in 0..n_dof {
        dofs.push(EquilibriumConstraints0dDof {
            name: format!("eig_{:02}", i_eig + 1),
            current_distribution: eigenvectors.slice(s![n_element - i_eig - 1, ..]).to_owned() * 100.0,
            time_constant: eigenvalues[n_element - i_eig - 1],
        });
    }

    Ok(dofs)
}

/// Make a source function, p' or ff', from its settings, as `make_source_function` in the database reader's `setup_plasma.py` does.
///
/// # Arguments
/// * `method` - the source function's `method`: "efit_polynomial" or "tensioned_cubic_b_spline"
/// * `efit_polynomial` - the source function's `efit_polynomial` settings, if they are given, used when `method` is "efit_polynomial"
/// * `tensioned_cubic_b_spline` - the source function's `tensioned_cubic_b_spline` settings, if they are given, used when `method` is
///   "tensioned_cubic_b_spline"
/// * `path` - the path of the source function's settings, e.g. `equilibrium_settings/source_function_p_prime`, for the errors
///
/// # Errors
/// `method` is not a source function, its settings are left out, or they cannot make a source function
fn source_function_from_settings(
    method: &str,
    efit_polynomial: Option<&SettingsEquilibriumEfitPolynomial>,
    tensioned_cubic_b_spline: Option<&SettingsEquilibriumTensionedCubicBSpline>,
    path: &str,
) -> Result<SharedSourceFunction, String> {
    match method {
        "efit_polynomial" => {
            let efit_polynomial: &SettingsEquilibriumEfitPolynomial =
                efit_polynomial.ok_or_else(|| format!("`{path}/method` is \"efit_polynomial\", but `{path}/efit_polynomial` is not in the settings"))?;
            let n_dof: usize = efit_polynomial.n_dof;

            // No regularisations is a matrix with no rows, which the settings give as shape (0, 0).
            // The source function takes shape (n_regularisations, n_dof), so it needs shape (0, n_dof)
            let regularisations: Array2<f64> = if efit_polynomial.regularisations.nrows() == 0 {
                Array2::zeros((0, n_dof))
            } else {
                efit_polynomial.regularisations.clone()
            };
            if regularisations.ncols() != n_dof {
                return Err(format!(
                    "`{path}/efit_polynomial/regularisations` has {} columns, but there are n_dof = {n_dof} degrees of freedom",
                    regularisations.ncols()
                ));
            }

            // `exact` fixes the coefficients to `coefficients`, rather than fitting them. Both are left out when the coefficients
            // are fitted
            let exact: bool = efit_polynomial.exact.unwrap_or(false);
            let coefficients: Array1<f64> = efit_polynomial.coefficients.clone().unwrap_or_else(|| Array1::zeros(0));
            let source_function: EfitPolynomial =
                EfitPolynomial::new(n_dof, regularisations, exact, coefficients).map_err(|error| format!("`{path}/efit_polynomial`: {error}"))?;

            Ok(Arc::new(source_function))
        }
        "tensioned_cubic_b_spline" => {
            let tensioned_cubic_b_spline: &SettingsEquilibriumTensionedCubicBSpline = tensioned_cubic_b_spline
                .ok_or_else(|| format!("`{path}/method` is \"tensioned_cubic_b_spline\", but `{path}/tensioned_cubic_b_spline` is not in the settings"))?;
            let interior_knots: &Array1<f64> = &tensioned_cubic_b_spline.interior_knots;
            let interval_tensions: &Array1<f64> = &tensioned_cubic_b_spline.interval_tensions;
            // There is one tension per interval between the knots, one more than the interior knots
            if interval_tensions.len() != interior_knots.len() + 1 {
                return Err(format!(
                    "`{path}/tensioned_cubic_b_spline/interval_tensions` has {} values, but there are {} intervals between the knots: one more than the {} interior knots",
                    interval_tensions.len(),
                    interior_knots.len() + 1,
                    interior_knots.len()
                ));
            }
            let n_dof: usize = interior_knots.len() + 4;

            // The regularisations are either built from `regularisation_builder` or given in `regularisations`.
            // `make_cubic_spline_regularisations` is false when left out
            let regularisations: Array2<f64> = if tensioned_cubic_b_spline.make_cubic_spline_regularisations.unwrap_or(false) {
                let regularisation_builder: &SettingsEquilibriumRegularisationBuilder =
                    tensioned_cubic_b_spline.regularisation_builder.as_ref().ok_or_else(|| {
                        format!(
                            "`{path}/tensioned_cubic_b_spline/make_cubic_spline_regularisations` is true, but `{path}/tensioned_cubic_b_spline/regularisation_builder` is not in the settings"
                        )
                    })?;
                TensionedCubicBSpline::make_regularisations(interior_knots, interval_tensions, regularisation_builder)
                    .map_err(|error| format!("`{path}/tensioned_cubic_b_spline/regularisation_builder`: {error}"))?
            } else {
                match &tensioned_cubic_b_spline.regularisations {
                    Some(regularisations) if regularisations.nrows() > 0 => regularisations.clone(),
                    // No regularisations is a matrix with no rows, which the settings give as shape (0, 0), or leave out.
                    // The source function takes shape (n_regularisations, n_dof), so it needs shape (0, n_dof)
                    _ => Array2::zeros((0, n_dof)),
                }
            };
            // The source function takes its number of degrees of freedom from the regularisations
            if regularisations.ncols() != n_dof {
                return Err(format!(
                    "`{path}/tensioned_cubic_b_spline/regularisations` has {} columns, but there are n_dof = (number of interior knots) + 4 = {n_dof} degrees of freedom",
                    regularisations.ncols()
                ));
            }

            Ok(Arc::new(TensionedCubicBSpline::new(
                regularisations,
                interior_knots.clone(),
                interval_tensions.clone(),
            )))
        }
        _ => Err(format!("`{path}/method` = \"{method}\" is not recognized")),
    }
}
/// Check that the Equilibrium IDS given to `GradShafranov::new` holds the times to reconstruct, one time-slice for each, and none of what
/// `new` makes from the settings, which it would otherwise replace.
///
/// # Errors
/// There are no time-slices; a time-slice's `time` is not finite, e.g. unset; the times do not increase; or `code/parameters`, or a
/// time-slice's `profiles_2d`, `profiles_1d/psi_norm` or a constraint which the fit settings make, is already set
fn check_equilibrium_ids_to_fill(equilibrium_ids: &EquilibriumIds) -> Result<(), String> {
    let n_time: usize = equilibrium_ids.time_slice.len();
    if n_time == 0 {
        return Err("`equilibrium/time_slice` is empty: it needs one time-slice for each time to reconstruct, with its `time`".to_string());
    }
    for i_time in 0..n_time {
        let time: f64 = equilibrium_ids.time_slice[i_time].time;
        if !time.is_finite() {
            return Err(format!(
                "`equilibrium/time_slice({i_time})/time` is {time}: each time-slice needs the time to reconstruct, a finite number"
            ));
        }
        if i_time > 0 && time <= equilibrium_ids.time_slice[i_time - 1].time {
            return Err(format!(
                "`equilibrium/time_slice({i_time})/time` = {time} second is not after `equilibrium/time_slice({})/time` = {} second: the times to reconstruct must increase",
                i_time - 1,
                equilibrium_ids.time_slice[i_time - 1].time
            ));
        }
    }

    if !equilibrium_ids.code.parameters.is_empty() {
        return Err("`equilibrium/code/parameters` is already set: `GradShafranov` writes its settings there".to_string());
    }
    for i_time in 0..n_time {
        let time_slice: &EquilibriumTimeSlice = &equilibrium_ids.time_slice[i_time];
        let constraints: &EquilibriumConstraints = &time_slice.constraints;
        let already_set = |node: &str| -> String {
            format!(
                "`equilibrium/time_slice({i_time})/{node}` is already set: `GradShafranov` makes it from its settings, so the Equilibrium IDS it is \
                 given holds only the time-slices' times"
            )
        };
        if !time_slice.profiles_2d.is_empty() {
            return Err(already_set("profiles_2d"));
        }
        if !time_slice.profiles_1d.psi_norm.is_empty() {
            return Err(already_set("profiles_1d/psi_norm"));
        }
        if !constraints.b_field_pol_probe.is_empty() {
            return Err(already_set("constraints/b_field_pol_probe"));
        }
        if !constraints.flux_loop.is_empty() {
            return Err(already_set("constraints/flux_loop"));
        }
        if !constraints.rogowski_coil.is_empty() {
            return Err(already_set("constraints/rogowski_coil"));
        }
        if !constraints.diamagnetic_flux.weight.is_nan() {
            return Err(already_set("constraints/diamagnetic_flux"));
        }
        if !constraints.isoflux.is_empty() {
            return Err(already_set("constraints/isoflux"));
        }
        if !constraints.isoflux_boundary.is_empty() {
            return Err(already_set("constraints/isoflux_boundary"));
        }
        if !constraints.stationary_point.is_empty() {
            return Err(already_set("constraints/stationary_point"));
        }
        if !constraints.j_parallel.is_empty() {
            return Err(already_set("constraints/j_parallel"));
        }
    }

    Ok(())
}

/// Make the nonlinear solver chosen by `numerics/nonlinear_solver/method`, with its settings.
///
/// The settings it reads are not checked here: the XML schema they were validated against has each count at least 1 and each
/// tolerance, step and mixing fraction positive and finite.
///
/// # Arguments
/// * `settings_numerics` - `equilibrium_settings/numerics`
///
/// # Errors
/// `method` is not a nonlinear solver
fn nonlinear_solver_from_settings(settings_numerics: &SettingsEquilibriumNumerics) -> Result<SharedNonlinearSolver, String> {
    // The settings every nonlinear solver reads
    let n_iter_max: usize = settings_numerics.n_iter_max;
    let n_iter_min: usize = settings_numerics.n_iter_min;
    let grad_shafranov_deviation_tolerance: f64 = settings_numerics.grad_shafranov_deviation_tolerance;

    let settings_nonlinear_solver: &SettingsEquilibriumNumericsNonlinearSolver = &settings_numerics.nonlinear_solver;
    match settings_nonlinear_solver.method.as_str() {
        "picard" => {
            let settings_picard: &SettingsEquilibriumNumericsNonlinearSolverPicard = &settings_nonlinear_solver.picard;
            Ok(Arc::new(Picard {
                n_iter_max,
                n_iter_min,
                grad_shafranov_deviation_tolerance,
                n_iter_no_vertical_feedback: settings_picard.n_iter_no_vertical_feedback,
                apply_anderson_mixing: settings_picard.apply_anderson_mixing,
                anderson_n_history: settings_picard.anderson_n_history,
                anderson_mixing: settings_picard.anderson_mixing,
            }))
        }
        "newton_krylov" => {
            let settings_newton_krylov: &SettingsEquilibriumNumericsNonlinearSolverNewtonKrylov = &settings_nonlinear_solver.newton_krylov;
            Ok(Arc::new(NewtonKrylov {
                n_iter_max,
                n_iter_min,
                grad_shafranov_deviation_tolerance,
                n_iter_no_vertical_feedback: settings_newton_krylov.n_iter_no_vertical_feedback,
                picard_handover: settings_newton_krylov.picard_handover,
                n_krylov_max: settings_newton_krylov.n_krylov_max,
                krylov_tolerance: settings_newton_krylov.krylov_tolerance,
                finite_difference_step: settings_newton_krylov.finite_difference_step,
                verbose: settings_newton_krylov.verbose,
            }))
        }
        "newton_picard" => {
            let settings_newton_picard: &SettingsEquilibriumNumericsNonlinearSolverNewtonPicard = &settings_nonlinear_solver.newton_picard;
            Ok(Arc::new(NewtonPicard {
                n_iter_max,
                n_iter_min,
                grad_shafranov_deviation_tolerance,
                n_basis_max: settings_newton_picard.n_basis_max,
                contraction_threshold: settings_newton_picard.contraction_threshold,
                finite_difference_step: settings_newton_picard.finite_difference_step,
                verbose: settings_newton_picard.verbose,
            }))
        }
        method => Err(format!(
            "`equilibrium_settings/numerics/nonlinear_solver/method` = \"{method}\" is not recognized"
        )),
    }
}

/// Apply every degree of freedom's current distribution to a Green's table, and sum over the passive
/// filaments.
///
/// The straightforward way to write this is one pass per degree of freedom:
/// ```ignore
/// let with_dof: Array2<f64> = &greens_filaments * &current_distribution;  // a table-sized temporary
/// let g: Array1<f64> = with_dof.sum_axis(Axis(1));
/// ```
/// which re-reads the whole `[n_grid, n_filament]` table once per degree of freedom, and allocates
/// and streams a table-sized temporary each time. For ST40's inner vessel that is 15 degrees of
/// freedom against a 56 MB table, for each of 13 tables.
///
/// This does all the degrees of freedom in a single pass over the table instead: one grid point's
/// row is loaded, and every degree of freedom is applied to it while it is still in cache. Nothing
/// table-sized is allocated.
///
/// The arithmetic is unchanged. The products are formed in the same order and handed to the same
/// `ndarray` summation that `sum_axis` used, so the answer is identical bit for bit.
///
/// # Arguments
/// * `greens_filaments` - Green's table between the grid and this passive's filaments, shape = [n_grid, n_filament]
/// * `current_distributions` - one current distribution per degree of freedom, each of length `n_filament`, [dimensionless]
///
/// # Returns
/// * `greens_with_dof` - shape = [n_grid, n_dof]
fn apply_current_distributions(greens_filaments: &Array2<f64>, current_distributions: &[Array1<f64>]) -> Array2<f64> {
    let n_grid: usize = greens_filaments.nrows();
    let n_filament: usize = greens_filaments.ncols();
    let n_dof: usize = current_distributions.len();

    let mut greens_with_dof: Array2<f64> = Array2::from_elem((n_grid, n_dof), f64::NAN);
    if n_dof == 0 || n_filament == 0 || n_grid == 0 {
        return greens_with_dof;
    }

    // Both arrays are freshly allocated, and so are contiguous and row-major
    let greens_filaments_flat: &[f64] = greens_filaments
        .as_slice()
        .expect("apply_current_distributions: `greens_filaments` must be contiguous");
    let mut current_distributions_flat: Vec<&[f64]> = Vec::with_capacity(n_dof);
    for i_dof in 0..n_dof {
        current_distributions_flat.push(
            current_distributions[i_dof]
                .as_slice()
                .expect("apply_current_distributions: `current_distribution` must be contiguous"),
        );
    }

    // One rayon task per block of grid points, rather than per grid point, so that the work in a
    // task is large compared with the cost of handing it to a worker thread
    const N_GRID_PER_TASK: usize = 64;

    {
        let greens_with_dof_flat: &mut [f64] = greens_with_dof
            .as_slice_mut()
            .expect("apply_current_distributions: `greens_with_dof` must be contiguous");

        greens_filaments_flat
            .par_chunks(N_GRID_PER_TASK * n_filament)
            .zip(greens_with_dof_flat.par_chunks_mut(N_GRID_PER_TASK * n_dof))
            .for_each(|(greens_filaments_block, greens_with_dof_block): (&[f64], &mut [f64])| {
                let n_grid_in_block: usize = greens_filaments_block.len() / n_filament;

                // Scratch space for one grid point's row, re-used by every degree of freedom and
                // every grid point in this block
                let mut products: Array1<f64> = Array1::from_elem(n_filament, f64::NAN);

                for i_grid_in_block in 0..n_grid_in_block {
                    let greens_filaments_row: &[f64] = &greens_filaments_block[i_grid_in_block * n_filament..(i_grid_in_block + 1) * n_filament];

                    for i_dof in 0..n_dof {
                        let current_distribution: &[f64] = current_distributions_flat[i_dof];
                        for i_filament in 0..n_filament {
                            products[i_filament] = greens_filaments_row[i_filament] * current_distribution[i_filament];
                        }

                        // `Array1::sum()` on contiguous data is the same eight-accumulator reduction
                        // that `sum_axis(Axis(1))` applied to each row, so this is bit-identical
                        greens_with_dof_block[i_grid_in_block * n_dof + i_dof] = products.sum();
                    }
                }
            });
    }

    greens_with_dof
}

#[cfg(test)]
mod tests {
    use super::*;
    use imas::dd_support::parameters_input::ParametersInput;
    use imas::ids::core_profiles::{EquilibriumProfiles2dGrid, IdentifierDynamicAos3};
    use imas::ids::pf_active::{
        Outline2dGeometryStatic as PfActiveOutline2dGeometryStatic, PfCoilsElements as PfActiveElements, RectangleStatic, SignalFlt1d as PfActiveSignalFlt1d,
    };
    use imas::ids::pf_passive::{ObliqueStatic, Outline2dGeometryStatic as PfPassiveOutline2dGeometryStatic, PfCoilsElements as PfPassiveElements};
    use imas::ids::tf::SignalFlt1d;
    use imas::ids::wall::Rz1dStatic;

    /// An XML schema accepting any `<equilibrium_settings>`. The real one is `equilibrium.xsd`, with the XML schema of each file it links to merged in,
    /// which `serialise_python_dataclass_to_imas_parameters_input` does in Python; these tests are of what `GradShafranov::new` makes from the settings
    const ANY_EQUILIBRIUM_SETTINGS_XSD: &str = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
    <xs:element name="equilibrium_settings">
        <xs:complexType>
            <xs:sequence>
                <xs:any processContents="skip" minOccurs="0" maxOccurs="unbounded"/>
            </xs:sequence>
        </xs:complexType>
    </xs:element>
</xs:schema>"#;

    /// Settings with every required element, on a small grid, without the optional diamagnetic flux
    const SETTINGS_XML: &str = "<equilibrium_settings>
        <numerics>
            <RAYON_NUM_THREADS>1</RAYON_NUM_THREADS><n_iter_max>100</n_iter_max><grad_shafranov_deviation_tolerance>5.0e-6</grad_shafranov_deviation_tolerance>
            <n_iter_min>0</n_iter_min>
            <nonlinear_solver>
                <method>picard</method>
                <picard>
                    <n_iter_no_vertical_feedback>1</n_iter_no_vertical_feedback><apply_anderson_mixing>false</apply_anderson_mixing>
                    <anderson_n_history>5</anderson_n_history><anderson_mixing>1.0</anderson_mixing>
                </picard>
                <newton_krylov>
                    <n_iter_no_vertical_feedback>1</n_iter_no_vertical_feedback><picard_handover>0.01</picard_handover><n_krylov_max>10</n_krylov_max><krylov_tolerance>0.1</krylov_tolerance>
                    <finite_difference_step>1.0</finite_difference_step><verbose>false</verbose>
                </newton_krylov>
                <newton_picard>
                    <n_basis_max>10</n_basis_max><contraction_threshold>0.5</contraction_threshold><finite_difference_step>1.0</finite_difference_step>
                    <verbose>false</verbose>
                </newton_picard>
            </nonlinear_solver>
            <greens>
                <conductor_model>point</conductor_model>
                <finite_size>
                    <n_elliptic>6</n_elliptic><n_thin_ring>12</n_thin_ring><n_multipole>12</n_multipole><relative_tolerance>1.0e-9</relative_tolerance>
                    <n_subdivision_max>30</n_subdivision_max>
                </finite_size>
            </greens>
        </numerics>
        <grid><n_r>5</n_r><n_z>4</n_z><r_min>0.2</r_min><r_max>1.0</r_max><z_min>-1.0</z_min><z_max>1.0</z_max><n_psi_norm>11</n_psi_norm></grid>
        <initial_guess><ip>3.0e5</ip><cur_r>0.5</cur_r><cur_z>0.0</cur_z><minor_radius>0.2</minor_radius><elongation>1.2</elongation></initial_guess>
        <source_function_p_prime><method>efit_polynomial</method><efit_polynomial><n_dof>2</n_dof><regularisations/></efit_polynomial><pressure_edge><free>false</free><regularisation_weight>1.0e-4</regularisation_weight></pressure_edge></source_function_p_prime>
        <source_function_ff_prime>
            <method>efit_polynomial</method><efit_polynomial><n_dof>3</n_dof><regularisations><row>1.0 0.0 0.0</row></regularisations></efit_polynomial>
        </source_function_ff_prime>
        <pf_passive_dof/>
        <constraints>
            <b_field_pol_probe/><flux_loop/><rogowski_coil/><diamagnetic_flux/><isoflux/><isoflux_boundary/><stationary_point/>
            <pressure><pressure><include>false</include></pressure></pressure>
            <j_parallel/>
        </constraints>
    </equilibrium_settings>";

    fn parameters_input_with(parameters_value: &str, schema: &str) -> ParametersInput {
        ParametersInput {
            parameters_value: parameters_value.to_string(),
            parameters_default: String::new(),
            schema: schema.to_string(),
        }
    }

    /// The empty Equilibrium IDS the caller makes, with the times to reconstruct, 0.1 and 0.2 second
    fn time_slices_to_fill() -> EquilibriumIds {
        let mut equilibrium_ids: EquilibriumIds = EquilibriumIds::default();
        equilibrium_ids.allocate_time_slices(&Array1::from_vec(vec![0.1, 0.2]));
        equilibrium_ids
    }

    #[test]
    fn the_equilibrium_is_built_from_its_settings() {
        let equilibrium: GradShafranov = GradShafranov::new(&parameters_input_with(SETTINGS_XML, ANY_EQUILIBRIUM_SETTINGS_XSD), time_slices_to_fill())
            .expect("the settings make an equilibrium");

        // The settings, as XML and parsed
        assert_eq!(equilibrium.equilibrium_ids.code.parameters, SETTINGS_XML);
        assert_eq!(equilibrium.settings_equilibrium.grid.n_r, 5);
        // Left out of the settings
        assert_eq!(equilibrium.settings_equilibrium.constraints.diamagnetic_flux, None);

        // The time-slices it was given, each holding the grid
        assert_eq!(equilibrium.equilibrium_ids.time_slice.len(), 2);
        assert_eq!(equilibrium.equilibrium_ids.time_slice[1].time, 0.2);
        assert_eq!(equilibrium.equilibrium_ids.time_slice[1].profiles_2d[0].grid.dim1.len(), 5);
        assert_eq!(equilibrium.equilibrium_ids.time_slice[1].profiles_2d[0].r.shape(), &[4, 5]);
        assert_eq!(equilibrium.equilibrium_ids.time_slice[1].profiles_1d.psi_norm.len(), 11);
        assert_eq!(equilibrium.equilibrium_ids.time_slice[1].profiles_1d.psi_norm[10], 1.0);

        // The Greens tables between the grid points
        assert_eq!(equilibrium.greens_tables.grid.plasma.psi.shape(), &[4, 5, 5]);

        // The source functions; p' has no regularisations
        assert_eq!(equilibrium.p_prime_source_function.source_function_n_dof(), 2);
        assert_eq!(equilibrium.p_prime_source_function.source_function_regularisation().shape(), &[0, 2]);
        assert_eq!(equilibrium.ff_prime_source_function.source_function_n_dof(), 3);
        assert_eq!(equilibrium.ff_prime_source_function.source_function_regularisation().shape(), &[1, 3]);
    }

    #[test]
    fn settings_without_their_xml_schema_are_an_error() {
        assert!(GradShafranov::new(&parameters_input_with(SETTINGS_XML, ""), time_slices_to_fill()).is_err());
    }

    #[test]
    fn settings_which_do_not_follow_their_xml_schema_are_an_error() {
        // Not XML at all, which is what an empty `ParametersInput()` holds
        assert!(GradShafranov::new(&parameters_input_with("", ANY_EQUILIBRIUM_SETTINGS_XSD), time_slices_to_fill()).is_err());
        // Another IDS's settings
        assert!(GradShafranov::new(&parameters_input_with("<wall_settings/>", ANY_EQUILIBRIUM_SETTINGS_XSD), time_slices_to_fill()).is_err());
    }

    #[test]
    fn an_equilibrium_ids_without_usable_times_to_reconstruct_is_an_error() {
        let parameters_input: ParametersInput = parameters_input_with(SETTINGS_XML, ANY_EQUILIBRIUM_SETTINGS_XSD);

        let mut without_time_slices: EquilibriumIds = time_slices_to_fill();
        without_time_slices.time_slice.clear();
        let error: String = GradShafranov::new(&parameters_input, without_time_slices).err().expect("no time-slices");
        assert!(error.contains("`equilibrium/time_slice` is empty"), "{error}");

        let mut time_unset: EquilibriumIds = time_slices_to_fill();
        time_unset.time_slice[1].time = f64::NAN;
        let error: String = GradShafranov::new(&parameters_input, time_unset).err().expect("a time which is unset");
        assert!(error.contains("`equilibrium/time_slice(1)/time` is NaN"), "{error}");

        let mut times_not_increasing: EquilibriumIds = time_slices_to_fill();
        times_not_increasing.time_slice[1].time = 0.1;
        let error: String = GradShafranov::new(&parameters_input, times_not_increasing)
            .err()
            .expect("times which do not increase");
        assert!(error.contains("`equilibrium/time_slice(1)/time` = 0.1 second is not after"), "{error}");
    }

    #[test]
    fn an_equilibrium_ids_already_holding_what_is_made_from_the_settings_is_an_error() {
        let parameters_input: ParametersInput = parameters_input_with(SETTINGS_XML, ANY_EQUILIBRIUM_SETTINGS_XSD);
        // One made from the same settings already holds all of it
        let filled: GradShafranov = GradShafranov::new(&parameters_input, time_slices_to_fill()).expect("the settings make an equilibrium");

        let error: String = GradShafranov::new(&parameters_input, filled.equilibrium_ids.clone())
            .err()
            .expect("settings already written");
        assert!(error.contains("`equilibrium/code/parameters` is already set"), "{error}");

        let mut grid_already_set: EquilibriumIds = filled.equilibrium_ids.clone();
        grid_already_set.code.parameters = String::new();
        let error: String = GradShafranov::new(&parameters_input, grid_already_set).err().expect("a grid already set");
        assert!(error.contains("`equilibrium/time_slice(0)/profiles_2d` is already set"), "{error}");

        let mut weight_already_set: EquilibriumIds = time_slices_to_fill();
        weight_already_set.time_slice[1].constraints.diamagnetic_flux.weight = 1.0;
        let error: String = GradShafranov::new(&parameters_input, weight_already_set)
            .err()
            .expect("a constraint already set");
        assert!(
            error.contains("`equilibrium/time_slice(1)/constraints/diamagnetic_flux` is already set"),
            "{error}"
        );
    }

    #[test]
    fn settings_missing_a_required_element_are_an_error() {
        let without_initial_guess: String = SETTINGS_XML.replace(
            "<initial_guess><ip>3.0e5</ip><cur_r>0.5</cur_r><cur_z>0.0</cur_z><minor_radius>0.2</minor_radius><elongation>1.2</elongation></initial_guess>",
            "",
        );
        assert_ne!(without_initial_guess, SETTINGS_XML);

        assert!(
            GradShafranov::new(
                &parameters_input_with(&without_initial_guess, ANY_EQUILIBRIUM_SETTINGS_XSD),
                time_slices_to_fill()
            )
            .is_err()
        );
    }

    /// The fit settings of two passive conductors, in the other order to `pf_passive_with_two_loops`: the vessel's two slowest decaying
    /// eigenmodes, regularised, and the plate's constant current density
    const PF_PASSIVE_DOF_XML: &str = "<pf_passive_dof>
            <passive>
                <name>VESSEL</name><current_distribution_type>eig</current_distribution_type><include>true</include><n_dof>2</n_dof>
                <regularisations><row>1.0 -1.0</row></regularisations><regularisations_weight>0.5</regularisations_weight>
            </passive>
            <passive>
                <name>PLATE</name><current_distribution_type>constant_current_density</current_distribution_type><include>true</include>
                <n_dof>1</n_dof><regularisations/><regularisations_weight/>
            </passive>
        </pf_passive_dof>";

    /// An equilibrium whose fit settings hold `pf_passive_dof_xml` in place of no passive conductors
    fn equilibrium_with_pf_passive_dof(pf_passive_dof_xml: &str) -> GradShafranov {
        let settings_xml: String = SETTINGS_XML.replace("<pf_passive_dof/>", pf_passive_dof_xml);
        assert_ne!(settings_xml, SETTINGS_XML);

        GradShafranov::new(&parameters_input_with(&settings_xml, ANY_EQUILIBRIUM_SETTINGS_XSD), time_slices_to_fill())
            .expect("the settings make an equilibrium")
    }

    /// Two passive conductors, `PLATE` and `VESSEL`, as the database readers make them: each a row of four square filaments, 1 centimetre
    /// across
    fn pf_passive_with_two_loops() -> PfPassiveIds {
        let loop_names: [&str; 2] = ["PLATE", "VESSEL"];
        let loop_z: [f64; 2] = [-0.5, 0.5];
        let element_r: [f64; 4] = [0.50, 0.52, 0.54, 0.56];
        let n_loop: usize = loop_names.len();
        let n_element: usize = element_r.len();
        let mut pf_passive_loops: Vec<PfPassiveLoops> = Vec::with_capacity(n_loop);
        for i_loop in 0..n_loop {
            let mut elements: Vec<PfPassiveElements> = Vec::with_capacity(n_element);
            for i_element in 0..n_element {
                elements.push(PfPassiveElements {
                    turns_with_sign: 1.0,
                    geometry: PfPassiveOutline2dGeometryStatic {
                        geometry_type: 3, // oblique
                        oblique: ObliqueStatic {
                            r: element_r[i_element],
                            z: loop_z[i_loop],
                            length_alpha: 0.01,
                            length_beta: 0.01,
                            alpha: 0.0,
                            beta: 0.0,
                        },
                        ..Default::default()
                    },
                    ..Default::default()
                });
            }
            pf_passive_loops.push(PfPassiveLoops {
                name: loop_names[i_loop].to_string(),
                resistivity: 7.4e-7,
                element: elements,
                ..Default::default()
            });
        }

        PfPassiveIds {
            r#loop: pf_passive_loops,
            ..Default::default()
        }
    }

    #[test]
    fn the_passive_conductors_in_the_fit_settings_get_their_degrees_of_freedom_in_the_fit_settings_order() {
        let mut equilibrium: GradShafranov = equilibrium_with_pf_passive_dof(PF_PASSIVE_DOF_XML);
        let pf_passive: PfPassiveIds = pf_passive_with_two_loops();

        equilibrium
            .copy_from_pf_passive_ids(&pf_passive)
            .expect("the fit settings make degrees of freedom");
        // Calling it again replaces them, rather than repeating them
        equilibrium
            .copy_from_pf_passive_ids(&pf_passive)
            .expect("the fit settings make degrees of freedom");

        let n_time: usize = equilibrium.equilibrium_ids.time_slice.len();
        assert_eq!(n_time, 2);
        for i_time in 0..n_time {
            let pf_passive_currents: &Vec<EquilibriumConstraints0d> = &equilibrium.equilibrium_ids.time_slice[i_time].constraints.pf_passive_current;
            assert_eq!(pf_passive_currents.len(), 2);

            // The vessel's eigenmodes, slowest decaying first
            let vessel: &EquilibriumConstraints0d = &pf_passive_currents[0];
            assert_eq!(vessel.name, "VESSEL");
            assert_eq!(vessel.dof.len(), 2);
            assert_eq!(vessel.dof[0].name, "eig_01");
            assert_eq!(vessel.dof[1].name, "eig_02");
            assert!(vessel.dof[0].time_constant > vessel.dof[1].time_constant);
            assert_eq!(vessel.dof[0].current_distribution.len(), 4);
            assert_eq!(vessel.regularisations.shape(), &[1, 2]);
            assert_eq!(vessel.regularisations_weight[0], 0.5);

            // The plate's constant current density, whose current distribution is the elements' areas, calculated from their geometry:
            // squares 1 centimetre across
            let plate: &EquilibriumConstraints0d = &pf_passive_currents[1];
            assert_eq!(plate.name, "PLATE");
            assert_eq!(plate.dof.len(), 1);
            assert_eq!(plate.dof[0].name, "constant_current_density");
            assert!(plate.dof[0].time_constant.is_nan());
            let n_element: usize = 4;
            for i_element in 0..n_element {
                assert!((plate.dof[0].current_distribution[i_element] - 1.0e-4).abs() < 1.0e-16);
            }
            // No rows, with a column for each degree of freedom
            assert_eq!(plate.regularisations.shape(), &[0, 1]);
        }
    }

    #[test]
    fn a_passive_conductor_in_the_fit_settings_which_is_not_in_pf_passive_is_an_error() {
        let mut equilibrium: GradShafranov = equilibrium_with_pf_passive_dof(&PF_PASSIVE_DOF_XML.replace("<name>PLATE</name>", "<name>IVC</name>"));

        let result: Result<(), String> = equilibrium.copy_from_pf_passive_ids(&pf_passive_with_two_loops());

        assert!(result.expect_err("IVC is not in pf_passive").contains("`IVC`"));
    }

    #[test]
    fn fit_settings_which_cannot_make_degrees_of_freedom_are_an_error() {
        let pf_passive: PfPassiveIds = pf_passive_with_two_loops();
        let pf_passive_dof_xmls: Vec<String> = vec![
            // More eigenmodes than elements
            PF_PASSIVE_DOF_XML
                .replace("<n_dof>2</n_dof>", "<n_dof>5</n_dof>")
                .replace("<row>1.0 -1.0</row>", "<row>1.0 -1.0 0.0 0.0 0.0</row>"),
            // A constant current density has one degree of freedom
            PF_PASSIVE_DOF_XML.replace("<n_dof>1</n_dof>", "<n_dof>2</n_dof>"),
            // A regularisation with the wrong number of coefficients
            PF_PASSIVE_DOF_XML.replace("<row>1.0 -1.0</row>", "<row>1.0 -1.0 0.0</row>"),
            // A regularisation without a weight
            PF_PASSIVE_DOF_XML.replace("<regularisations_weight>0.5</regularisations_weight>", "<regularisations_weight/>"),
            // The same passive conductor twice
            PF_PASSIVE_DOF_XML.replace("<name>PLATE</name>", "<name>VESSEL</name>"),
        ];
        let n_case: usize = pf_passive_dof_xmls.len();
        for i_case in 0..n_case {
            assert_ne!(pf_passive_dof_xmls[i_case], PF_PASSIVE_DOF_XML);
            let mut equilibrium: GradShafranov = equilibrium_with_pf_passive_dof(&pf_passive_dof_xmls[i_case]);

            assert!(equilibrium.copy_from_pf_passive_ids(&pf_passive).is_err(), "{}", pf_passive_dof_xmls[i_case]);
        }
    }

    /// An equilibrium whose fit settings hold the diamagnetic flux, with `include`, and magnetics without a diamagnetic flux
    fn equilibrium_and_magnetics_without_diamagnetic_flux(include: bool) -> (GradShafranov, MagneticsIds) {
        let settings_xml: String = SETTINGS_XML.replace(
            "<diamagnetic_flux/>",
            &format!(
                "<diamagnetic_flux><diamagnetic_flux><expected_value>0.005</expected_value><weight>1.0</weight><include>{include}</include><comment/></diamagnetic_flux></diamagnetic_flux>"
            ),
        );
        assert_ne!(settings_xml, SETTINGS_XML);
        let equilibrium: GradShafranov = GradShafranov::new(&parameters_input_with(&settings_xml, ANY_EQUILIBRIUM_SETTINGS_XSD), time_slices_to_fill())
            .expect("the settings make an equilibrium");

        let magnetics: MagneticsIds = MagneticsIds::default();
        assert!(magnetics.diamagnetic_flux.is_empty());

        (equilibrium, magnetics)
    }

    #[test]
    fn a_diamagnetic_flux_not_included_and_not_in_the_magnetics_ids_is_nan() {
        let (mut equilibrium, magnetics): (GradShafranov, MagneticsIds) = equilibrium_and_magnetics_without_diamagnetic_flux(false);

        equilibrium
            .copy_from_magnetics_ids_diamagnetic_flux(&magnetics)
            .expect("the diamagnetic flux is not included, so may be missing");

        let n_time: usize = equilibrium.equilibrium_ids.time_slice.len();
        assert_eq!(n_time, 2);
        for i_time in 0..n_time {
            let constraint: &EquilibriumConstraints0dB0Like = &equilibrium.equilibrium_ids.time_slice[i_time].constraints.diamagnetic_flux;
            assert!(constraint.measured.is_nan());
            assert!(constraint.weight.is_nan());
            assert!(constraint.expected_value.is_nan());
        }
    }

    #[test]
    fn a_diamagnetic_flux_included_but_not_in_the_magnetics_ids_is_an_error() {
        let (mut equilibrium, magnetics): (GradShafranov, MagneticsIds) = equilibrium_and_magnetics_without_diamagnetic_flux(true);

        let result: Result<(), String> = equilibrium.copy_from_magnetics_ids_diamagnetic_flux(&magnetics);

        assert!(result.expect_err("the diamagnetic flux is included").contains("not in the magnetics IDS"));
    }

    /// An equilibrium with two time-slices, at 0.1 and 0.2 second
    fn equilibrium_with_two_time_slices() -> GradShafranov {
        GradShafranov::new(&parameters_input_with(SETTINGS_XML, ANY_EQUILIBRIUM_SETTINGS_XSD), time_slices_to_fill()).expect("the settings make an equilibrium")
    }

    /// A wall as the database readers make it, with two limiter units: the vacuum vessel's contour, a rectangle, and a tile, one point
    fn wall_with_two_limiter_units() -> Wall {
        let mut description_2d: Wall2d = Wall2d::default();
        description_2d.limiter.unit = vec![
            Wall2dLimiterUnit {
                name: "vacuum_vessel".to_string(),
                outline: Rz1dStatic {
                    r: Array1::from_vec(vec![0.2, 1.0, 1.0, 0.2]),
                    z: Array1::from_vec(vec![-1.0, -1.0, 1.0, 1.0]),
                },
                ..Default::default()
            },
            Wall2dLimiterUnit {
                name: "tile".to_string(),
                outline: Rz1dStatic {
                    r: Array1::from_vec(vec![0.9]),
                    z: Array1::from_vec(vec![0.5]),
                },
                ..Default::default()
            },
        ];

        Wall {
            description_2d: vec![description_2d],
            ..Default::default()
        }
    }

    #[test]
    fn the_limiter_units_are_copied_in_order() {
        let mut equilibrium: GradShafranov = equilibrium_with_two_time_slices();
        let wall: Wall = wall_with_two_limiter_units();

        equilibrium.copy_from_wall_ids(&wall).expect("the limiter is usable");
        // Calling it again replaces the units, rather than repeating them
        equilibrium.copy_from_wall_ids(&wall).expect("the limiter is usable");

        let units: &Vec<EquilibriumLimiterUnit> = &equilibrium.equilibrium_ids.limiter.unit;
        assert_eq!(units.len(), 2);
        // `unit(0)` is still the vacuum vessel's contour
        assert_eq!(units[0].name, "vacuum_vessel");
        assert_eq!(units[0].outline.r, wall.description_2d[0].limiter.unit[0].outline.r);
        assert_eq!(units[0].outline.z, wall.description_2d[0].limiter.unit[0].outline.z);
        assert_eq!(units[1].name, "tile");
        assert_eq!(units[1].outline.r, wall.description_2d[0].limiter.unit[1].outline.r);
    }

    #[test]
    fn a_wall_without_a_usable_limiter_is_an_error() {
        let mut equilibrium: GradShafranov = equilibrium_with_two_time_slices();

        // No 2D description
        assert!(equilibrium.copy_from_wall_ids(&Wall::default()).is_err());

        // No limiter units
        let mut wall_without_units: Wall = wall_with_two_limiter_units();
        wall_without_units.description_2d[0].limiter.unit.clear();
        assert!(equilibrium.copy_from_wall_ids(&wall_without_units).is_err());

        // An outline without one `z` for each `r`, which the error names by its unit
        let mut wall_with_unequal_outline: Wall = wall_with_two_limiter_units();
        wall_with_unequal_outline.description_2d[0].limiter.unit[1].outline.z = Array1::from_vec(vec![0.5, 0.6]);
        let error: String = equilibrium
            .copy_from_wall_ids(&wall_with_unequal_outline)
            .expect_err("the tile's outline has two `z` for one `r`");
        assert!(error.contains("`wall/description_2d(0)/limiter/unit(1)/outline`"), "{error}");

        // An empty outline
        let mut wall_with_empty_outline: Wall = wall_with_two_limiter_units();
        wall_with_empty_outline.description_2d[0].limiter.unit[1].outline = Rz1dStatic::default();
        assert!(equilibrium.copy_from_wall_ids(&wall_with_empty_outline).is_err());
    }

    /// A toroidal field as the database readers make it, quoted at a major radius of 0.4 metre, on a timebase which covers the time-slices.
    /// It is negative, clockwise viewed from above, so that its sign is seen to carry through
    fn tf_covering_the_time_slices() -> Tf {
        Tf {
            r0: 0.4,
            b_field_phi_vacuum_r: SignalFlt1d {
                data: Array1::from_vec(vec![-0.4, -0.7]),
                time: Array1::from_vec(vec![0.0, 0.3]),
            },
            ..Default::default()
        }
    }

    #[test]
    fn the_vacuum_toroidal_field_is_interpolated_onto_the_time_slices() {
        let mut equilibrium: GradShafranov = equilibrium_with_two_time_slices();

        equilibrium
            .copy_from_tf_ids(&tf_covering_the_time_slices())
            .expect("the toroidal field is usable");

        assert_eq!(equilibrium.equilibrium_ids.vacuum_toroidal_field.r0, 0.4);
        // `b_field_phi_vacuum_r` is -0.5 and -0.6 tesla * metre at the time-slices' 0.1 and 0.2 second, and `b0` is that divided by `r0`
        let b0: &Array1<f64> = &equilibrium.equilibrium_ids.vacuum_toroidal_field.b0;
        assert_eq!(b0.len(), 2);
        assert!((b0[0] - (-0.5 / 0.4)).abs() < 1.0e-12, "{b0}");
        assert!((b0[1] - (-0.6 / 0.4)).abs() < 1.0e-12, "{b0}");
    }

    #[test]
    fn a_reference_radius_which_is_not_a_positive_major_radius_is_an_error() {
        let mut equilibrium: GradShafranov = equilibrium_with_two_time_slices();

        // NaN is the data dictionary's empty value, so is what an unset `tf/r0` holds
        let r0_values: [f64; 4] = [0.0, -0.4, f64::NAN, f64::INFINITY];
        for r0 in r0_values {
            let tf: Tf = Tf {
                r0,
                ..tf_covering_the_time_slices()
            };
            assert!(equilibrium.copy_from_tf_ids(&tf).is_err(), "`r0` = {r0} was accepted");
        }
    }

    #[test]
    fn a_vacuum_toroidal_field_which_cannot_be_interpolated_onto_the_time_slices_is_an_error() {
        let mut equilibrium: GradShafranov = equilibrium_with_two_time_slices();

        let signals: Vec<SignalFlt1d> = vec![
            // Unset
            SignalFlt1d::default(),
            // Not one `data` for each `time`
            SignalFlt1d {
                data: Array1::from_vec(vec![-0.4, -0.5, -0.7]),
                time: Array1::from_vec(vec![0.0, 0.3]),
            },
            // One point, which cannot be interpolated from
            SignalFlt1d {
                data: Array1::from_vec(vec![-0.5]),
                time: Array1::from_vec(vec![0.1]),
            },
            // A timebase which does not cover the first time-slice
            SignalFlt1d {
                data: Array1::from_vec(vec![-0.4, -0.7]),
                time: Array1::from_vec(vec![0.15, 0.3]),
            },
        ];
        let n_signal: usize = signals.len();
        for i_signal in 0..n_signal {
            let tf: Tf = Tf {
                b_field_phi_vacuum_r: signals[i_signal].clone(),
                ..tf_covering_the_time_slices()
            };
            assert!(equilibrium.copy_from_tf_ids(&tf).is_err(), "{:?}", signals[i_signal]);
        }
    }

    /// A gap as the database readers make it, called `name`, measured outwards from a reference point at a positive major radius
    fn gap_called(name: &str) -> PulseScheduleGap {
        PulseScheduleGap {
            name: name.to_string(),
            r: 0.175,
            z: 0.0,
            angle: 0.0,
            ..Default::default()
        }
    }

    /// A pulse schedule holding `gaps`
    fn pulse_schedule_with_gaps(gaps: Vec<PulseScheduleGap>) -> PulseSchedule {
        let mut pulse_schedule: PulseSchedule = PulseSchedule::default();
        pulse_schedule.position_control.gap = gaps;

        pulse_schedule
    }

    #[test]
    fn the_gap_definitions_are_copied_onto_every_time_slice() {
        let mut equilibrium: GradShafranov = equilibrium_with_two_time_slices();
        let mctgap: PulseScheduleGap = PulseScheduleGap {
            r: 0.716,
            z: 0.32,
            angle: 2.48,
            ..gap_called("MCTGAP")
        };
        let pulse_schedule: PulseSchedule = pulse_schedule_with_gaps(vec![gap_called("IMGAP"), mctgap]);

        equilibrium.copy_from_pulse_schedule_ids(&pulse_schedule).expect("the gaps are usable");
        // Calling it again replaces the gaps, rather than repeating them
        equilibrium.copy_from_pulse_schedule_ids(&pulse_schedule).expect("the gaps are usable");

        let n_time: usize = equilibrium.equilibrium_ids.time_slice.len();
        assert_eq!(n_time, 2);
        for i_time in 0..n_time {
            let gaps: &Vec<EquilibriumGap> = &equilibrium.equilibrium_ids.time_slice[i_time].boundary.gap;
            assert_eq!(gaps.len(), 2);
            assert_eq!(gaps[0].name, "IMGAP");
            assert_eq!(gaps[1].name, "MCTGAP");
            assert_eq!(gaps[1].r, 0.716);
            assert_eq!(gaps[1].z, 0.32);
            // In the equilibrium's convention already, so copied unchanged
            assert_eq!(gaps[1].angle, 2.48);
            // Left for the equilibrium post-processor to calculate
            assert!(gaps[1].value.is_nan());
        }

        // A pulse schedule without gaps leaves the equilibrium without gaps
        equilibrium
            .copy_from_pulse_schedule_ids(&PulseSchedule::default())
            .expect("a pulse schedule without gaps is usable");
        for i_time in 0..n_time {
            assert!(equilibrium.equilibrium_ids.time_slice[i_time].boundary.gap.is_empty());
        }
    }

    #[test]
    fn a_repeated_gap_name_is_an_error_naming_the_earlier_gap() {
        let mut equilibrium: GradShafranov = equilibrium_with_two_time_slices();
        let pulse_schedule: PulseSchedule = pulse_schedule_with_gaps(vec![gap_called("IMGAP"), gap_called("MCTGAP"), gap_called("MCTGAP")]);

        let error: String = equilibrium.copy_from_pulse_schedule_ids(&pulse_schedule).expect_err("MCTGAP is repeated");

        assert!(error.contains("`pulse_schedule/position_control/gap(1)`"), "{error}");
    }

    #[test]
    fn an_unusable_gap_definition_is_an_error() {
        let mut equilibrium: GradShafranov = equilibrium_with_two_time_slices();
        // The gap each case below changes is usable, so that each is refused for its own reason
        equilibrium
            .copy_from_pulse_schedule_ids(&pulse_schedule_with_gaps(vec![gap_called("IMGAP")]))
            .expect("the gap is usable");

        let unusable_gaps: Vec<PulseScheduleGap> = vec![
            // No name
            gap_called(""),
            // Not at a positive major radius
            PulseScheduleGap { r: 0.0, ..gap_called("IMGAP") },
            PulseScheduleGap {
                r: f64::NAN,
                ..gap_called("IMGAP")
            },
            // Not at a finite height
            PulseScheduleGap {
                z: f64::INFINITY,
                ..gap_called("IMGAP")
            },
            // Not in a finite direction
            PulseScheduleGap {
                angle: f64::NAN,
                ..gap_called("IMGAP")
            },
        ];
        let n_case: usize = unusable_gaps.len();
        for i_case in 0..n_case {
            let pulse_schedule: PulseSchedule = pulse_schedule_with_gaps(vec![unusable_gaps[i_case].clone()]);
            assert!(
                equilibrium.copy_from_pulse_schedule_ids(&pulse_schedule).is_err(),
                "{:?}",
                unusable_gaps[i_case]
            );
        }
    }

    /// One PF coil, `BVL`, as the database readers make it: one square filament, 3 centimetres across, whose current ramps from 0 to 4 kA over
    /// 0.4 second, so 1 kA at the first time-slice and 2 kA at the second
    fn pf_active_ramping() -> PfActiveIds {
        PfActiveIds {
            coil: vec![PfCoils {
                name: "BVL".to_string(),
                element: vec![PfActiveElements {
                    turns_with_sign: 1.0,
                    geometry: PfActiveOutline2dGeometryStatic {
                        geometry_type: 2, // rectangle
                        rectangle: RectangleStatic {
                            r: 0.9,
                            z: 0.8,
                            width: 0.03,
                            height: 0.03,
                        },
                        ..Default::default()
                    },
                    ..Default::default()
                }],
                current: PfActiveSignalFlt1d {
                    data: Array1::from_vec(vec![0.0, 4.0e3]),
                    time: Array1::from_vec(vec![0.0, 0.4]),
                },
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn the_pf_coil_currents_are_interpolated_onto_every_time_slice() {
        let mut equilibrium: GradShafranov = equilibrium_with_two_time_slices();
        let pf_active: PfActiveIds = pf_active_ramping();

        equilibrium.copy_from_pf_active_ids(&pf_active).expect("the PF coils can be read");
        // Calling it again replaces the PF coil currents, rather than repeating them
        equilibrium.copy_from_pf_active_ids(&pf_active).expect("the PF coils can be read");

        let currents_expected: [f64; 2] = [1.0e3, 2.0e3]; // [ampere]
        let n_time: usize = equilibrium.equilibrium_ids.time_slice.len();
        assert_eq!(n_time, 2);
        for i_time in 0..n_time {
            let pf_currents: &Vec<EquilibriumConstraints0dIpLike> = &equilibrium.equilibrium_ids.time_slice[i_time].constraints.pf_current;
            assert_eq!(pf_currents.len(), 1);
            assert_eq!(pf_currents[0].name, "BVL");
            assert!((pf_currents[0].measured - currents_expected[i_time]).abs() < 1.0e-9);
            assert_eq!(pf_currents[0].source, "pf_active/coil(0)/current");
            assert_eq!(pf_currents[0].time_measurement, equilibrium.equilibrium_ids.time_slice[i_time].time);
        }
    }

    #[test]
    fn pf_coils_which_cannot_be_read_or_interpolated_are_an_error() {
        let mut equilibrium: GradShafranov = equilibrium_with_two_time_slices();

        // No PF coils
        assert!(equilibrium.copy_from_pf_active_ids(&PfActiveIds::default()).is_err());

        // A PF coil without a current
        let mut pf_active_without_current: PfActiveIds = pf_active_ramping();
        pf_active_without_current.coil[0].current = PfActiveSignalFlt1d::default();
        assert!(equilibrium.copy_from_pf_active_ids(&pf_active_without_current).is_err());

        // A current whose timebase does not cover the first time-slice, at 0.1 second
        let mut pf_active_late: PfActiveIds = pf_active_ramping();
        pf_active_late.coil[0].current.time = Array1::from_vec(vec![0.15, 0.4]);
        let late: Result<(), String> = equilibrium.copy_from_pf_active_ids(&pf_active_late);
        assert!(
            late.clone().expect_err("0.1 second is not covered").contains("`pf_active/coil(0)/current`"),
            "{late:?}"
        );
    }

    /// The equilibrium of two time-slices, at 0.1 and 0.2 second, which fits pressure: its constraints are named `PRESSURE01`, ..., with a
    /// weight of 2 and an expected value of 1 kilopascal
    fn equilibrium_fitting_pressure() -> GradShafranov {
        let settings_xml: String = SETTINGS_XML.replace(
            "<pressure><pressure><include>false</include></pressure></pressure>",
            "<pressure><pressure><include>true</include><sensor_name_prefix>PRESSURE</sensor_name_prefix><expected_value>1.0e3</expected_value>\
             <weight>2.0</weight><comment/></pressure></pressure>",
        );
        assert_ne!(settings_xml, SETTINGS_XML);

        GradShafranov::new(&parameters_input_with(&settings_xml, ANY_EQUILIBRIUM_SETTINGS_XSD), time_slices_to_fill())
            .expect("the settings make an equilibrium")
    }

    /// Kinetic profiles at three points on the irregular (R, Z) grid, one `profiles_2d` for each of `times`, with the thermal pressure
    /// `pressure_thermal[i_time]` at its time
    fn core_profiles_at(times: &[f64], pressure_thermal: &[[f64; 3]]) -> CoreProfilesIds {
        let n_time: usize = times.len();
        let mut profiles_2d: Vec<CoreProfilesProfiles2d> = Vec::with_capacity(n_time);
        for i_time in 0..n_time {
            profiles_2d.push(CoreProfilesProfiles2d {
                grid_type: IdentifierDynamicAos3 {
                    name: "irregular_rz_na".to_string(),
                    index: 91,
                    ..Default::default()
                },
                grid: EquilibriumProfiles2dGrid {
                    dim1: Array1::from_vec(vec![0.3, 0.4, 0.5]),
                    dim2: Array1::from_vec(vec![0.0, 0.01, -0.01]),
                    ..Default::default()
                },
                pressure_thermal: Array1::from_vec(pressure_thermal[i_time].to_vec()).insert_axis(Axis(1)),
                time: times[i_time],
                ..Default::default()
            });
        }

        CoreProfilesIds {
            profiles_2d,
            ..Default::default()
        }
    }

    #[test]
    fn the_pressure_constraints_are_the_thermal_pressure_interpolated_onto_every_time_slice() {
        let mut equilibrium: GradShafranov = equilibrium_fitting_pressure();
        // The third point is not measured at the first time, so it cannot be interpolated onto the time-slice at 0.1 second
        let core_profiles: CoreProfilesIds = core_profiles_at(&[0.0, 0.2], &[[1.0e3, 2.0e3, f64::NAN], [3.0e3, 4.0e3, 5.0e3]]);

        equilibrium
            .copy_from_core_profiles_ids(&core_profiles)
            .expect("the kinetic profiles can be read");
        // Calling it again replaces the pressure constraints, rather than repeating them
        equilibrium
            .copy_from_core_profiles_ids(&core_profiles)
            .expect("the kinetic profiles can be read");

        let measured_expected: [[f64; 3]; 2] = [[2.0e3, 3.0e3, f64::NAN], [3.0e3, 4.0e3, 5.0e3]]; // [pascal]
        let point_r: [f64; 3] = [0.3, 0.4, 0.5]; // [metre]
        let n_time: usize = equilibrium.equilibrium_ids.time_slice.len();
        assert_eq!(n_time, 2);
        for i_time in 0..n_time {
            let time: f64 = equilibrium.equilibrium_ids.time_slice[i_time].time;
            let pressures: &Vec<EquilibriumConstraints0dPosition> = &equilibrium.equilibrium_ids.time_slice[i_time].constraints.pressure;
            assert_eq!(pressures.len(), 3);
            for i_point in 0..3 {
                let pressure: &EquilibriumConstraints0dPosition = &pressures[i_point];
                assert_eq!(pressure.name, format!("PRESSURE{:02}", i_point + 1));
                let expected: f64 = measured_expected[i_time][i_point];
                assert!(
                    (pressure.measured - expected).abs() < 1.0e-9 || (pressure.measured.is_nan() && expected.is_nan()),
                    "time-slice {i_time}, point {i_point}: {} pascal",
                    pressure.measured
                );
                assert_eq!(pressure.position.r, point_r[i_point]);
                assert_eq!(pressure.source, format!("core_profiles/profiles_2d(:)/pressure_thermal({i_point},0)"));
                assert_eq!(pressure.time_measurement, time);
                assert_eq!(pressure.weight, 2.0);
                assert_eq!(pressure.expected_value, 1.0e3);
            }
        }
    }

    #[test]
    fn kinetic_profiles_which_cannot_be_read_are_an_error_and_are_not_read_without_pressure() {
        let mut equilibrium: GradShafranov = equilibrium_fitting_pressure();

        // One time cannot be interpolated onto the time-slices
        let one_time: CoreProfilesIds = core_profiles_at(&[0.0], &[[1.0e3, 2.0e3, 3.0e3]]);
        let error: String = equilibrium.copy_from_core_profiles_ids(&one_time).unwrap_err();
        assert!(error.contains("`core_profiles/profiles_2d` has 1 time(s)"), "{error}");

        // Kinetic profiles which are not on the irregular (R, Z) grid
        let mut other_grid: CoreProfilesIds = core_profiles_at(&[0.0, 0.2], &[[1.0e3, 2.0e3, 3.0e3], [1.0e3, 2.0e3, 3.0e3]]);
        other_grid.profiles_2d[1].grid_type.index = 1;
        let error: String = equilibrium.copy_from_core_profiles_ids(&other_grid).unwrap_err();
        assert!(error.contains("`core_profiles/profiles_2d(1)/grid_type/index` is 1"), "{error}");
        assert!(equilibrium.equilibrium_ids.time_slice[0].constraints.pressure.is_empty());

        // Without pressure in the fit settings, the kinetic profiles are not read, and there are no pressure constraints
        let mut equilibrium_without_pressure: GradShafranov = equilibrium_with_two_time_slices();
        equilibrium_without_pressure
            .copy_from_core_profiles_ids(&other_grid)
            .expect("the kinetic profiles are not read");
        assert!(equilibrium_without_pressure.equilibrium_ids.time_slice[0].constraints.pressure.is_empty());
    }
}
