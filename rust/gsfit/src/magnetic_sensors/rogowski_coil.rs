//! `magnetics/rogowski_coil(i1)`: the Rogowski coils, with the custom key `gap(i2)`, the gaps in each coil's winding

use crate::grad_shafranov::GradShafranov;
use crate::greens::{Conductor, ConductorModel, Greens, Sensor};
use crate::greens_storage::GreensRogowskiCoil;
use crate::pf_passive::i_loop_named;
use crate::settings::settings_equilibrium::SettingsEquilibriumRogowskiCoil;
use geo::{Contains, Coord, LineString, Point, Polygon};
use imas::ids::magnetics::{Magnetics as MagneticsIds, MagneticsRogowski, MagneticsRogowskiGap, Rphiz0dStatic};
use imas::ids::pf_active::{PfActive as PfActiveIds, PfCoils};
use imas::ids::pf_passive::{PfPassive as PfPassiveIds, PfPassiveLoops};
use imas::{EquilibriumConstraints0d, EquilibriumConstraints0dIpLike};
use ndarray::{Array1, Array2, Axis, s};

const MU_0: f64 = physical_constants::VACUUM_MAG_PERMEABILITY;

/// Number of points along each gap at which the poloidal field is integrated, by the trapezium rule
const N_GAP_POINTS: usize = 50;

/// Rust only methods, copying the Rogowski coils into the Equilibrium IDS
impl GradShafranov {
    /// Copy the Rogowski coils' currents from the Magnetics IDS onto every time-slice of the Equilibrium IDS, as
    /// `equilibrium/time_slice(itime)/constraints/rogowski_coil(i1)`, a custom key. This does part of the work of
    /// `GradShafranov::copy_from_magnetics_ids`; see it for what is stored.
    ///
    /// # Arguments
    /// * `magnetics` - the magnetic sensors, holding the Rogowski coils in `magnetics/rogowski_coil`
    ///
    /// # Errors
    /// A Rogowski coil in the fit settings, `equilibrium_settings/constraints/rogowski_coil`, is not in the Magnetics IDS, or a Rogowski coil's
    /// measurement cannot be interpolated onto the reconstruction times, e.g. because its timebase does not cover them.
    pub fn copy_from_magnetics_ids_rogowski_coil(&mut self, magnetics: &MagneticsIds) -> Result<(), String> {
        let rogowski_coils: &Vec<MagneticsRogowski> = &magnetics.rogowski_coil;
        let n_rogowski_coil: usize = rogowski_coils.len();

        // Only the Rogowski coils in the fit settings, `equilibrium_settings/constraints/rogowski_coil`, are copied, and each of them has to
        // be in the Magnetics IDS. Checked before anything is copied
        let settings_sensors: &Vec<SettingsEquilibriumRogowskiCoil> = &self.settings_equilibrium.constraints.rogowski_coil;
        let n_settings: usize = settings_sensors.len();
        let mut settings_names: Vec<String> = Vec::with_capacity(n_settings);
        let mut settings_weights: Array1<f64> = Array1::from_elem(n_settings, f64::NAN);
        let mut settings_expected_values: Array1<f64> = Array1::from_elem(n_settings, f64::NAN);
        for i_settings in 0..n_settings {
            settings_names.push(settings_sensors[i_settings].name.clone());
            settings_weights[i_settings] = settings_sensors[i_settings].weight;
            settings_expected_values[i_settings] = settings_sensors[i_settings].expected_value;
        }
        for i_settings in 0..n_settings {
            let settings_name: &str = &settings_names[i_settings];
            if !rogowski_coils
                .iter()
                .any(|magnetics_sensor: &MagneticsRogowski| magnetics_sensor.name == settings_name)
            {
                return Err(format!(
                    "`{settings_name}` is in the fit settings, `equilibrium_settings/constraints/rogowski_coil`, but not in the magnetics IDS, `magnetics/rogowski_coil`"
                ));
            }
        }

        // Each Rogowski coil's current is on the experimental timebase, so it is interpolated onto the times of the time-slices
        // of the Equilibrium IDS
        let times_to_reconstruct: Array1<f64> = self.equilibrium_ids.time_slice(..).time.to_array();
        let n_time: usize = times_to_reconstruct.len();
        let mut current_measured: Array2<f64> = Array2::from_elem((n_time, n_rogowski_coil), f64::NAN); // shape = (n_time, n_rogowski_coil)
        for i_rogowski_coil in 0..n_rogowski_coil {
            let rogowski_coil_name: &str = &rogowski_coils[i_rogowski_coil].name;
            if !settings_names.iter().any(|settings_name: &String| settings_name.as_str() == rogowski_coil_name) {
                continue;
            }
            let interpolator: interpolation::Dim1Linear = interpolation::Dim1Linear::new(
                rogowski_coils[i_rogowski_coil].current.time.clone(),
                rogowski_coils[i_rogowski_coil].current.data.clone(),
            )
            .map_err(|error: interpolation::Error| {
                format!("cannot interpolate `magnetics/rogowski_coil({i_rogowski_coil})/current` ({rogowski_coil_name}): {error:?}")
            })?;
            let measured: Array1<f64> = interpolator.interpolate_array1(&times_to_reconstruct).map_err(|error: interpolation::Error| {
                format!(
                    "cannot interpolate `magnetics/rogowski_coil({i_rogowski_coil})/current` ({rogowski_coil_name}) onto the reconstruction times: {error:?}"
                )
            })?;
            current_measured.slice_mut(s![.., i_rogowski_coil]).assign(&measured);
        }

        // Rebuilt from the Rogowski coils in the fit settings, in the order of the Magnetics IDS, so that calling this twice replaces them
        // instead of repeating them. Each keeps the constraint `GradShafranov::new` made from its fit settings, with its `weight` and
        // `expected_value`, found by its name
        for i_time in 0..n_time {
            let mut settings_constraints: Vec<EquilibriumConstraints0dIpLike> =
                std::mem::take(&mut self.equilibrium_ids.time_slice[i_time].constraints.rogowski_coil);
            let mut rogowski_coil_constraints: Vec<EquilibriumConstraints0dIpLike> = Vec::with_capacity(n_settings);
            for i_rogowski_coil in 0..n_rogowski_coil {
                let rogowski_coil_name: &str = &rogowski_coils[i_rogowski_coil].name;
                let Some(i_settings) = settings_names
                    .iter()
                    .position(|settings_name: &String| settings_name.as_str() == rogowski_coil_name)
                else {
                    continue;
                };
                let mut constraint: EquilibriumConstraints0dIpLike = match settings_constraints
                    .iter()
                    .position(|settings_constraint: &EquilibriumConstraints0dIpLike| settings_constraint.name == rogowski_coil_name)
                {
                    Some(i_settings_constraint) => settings_constraints.swap_remove(i_settings_constraint),
                    None => EquilibriumConstraints0dIpLike {
                        name: rogowski_coil_name.to_string(),
                        weight: settings_weights[i_settings],
                        expected_value: settings_expected_values[i_settings],
                        ..Default::default()
                    },
                };
                constraint.measured = current_measured[[i_time, i_rogowski_coil]];
                constraint.source = format!("magnetics/rogowski_coil({i_rogowski_coil})/current");
                constraint.time_measurement = times_to_reconstruct[i_time];
                rogowski_coil_constraints.push(constraint);
            }
            self.equilibrium_ids.time_slice[i_time].constraints.rogowski_coil = rogowski_coil_constraints;
        }

        Ok(())
    }
}

/// Rust only methods, calculating the Rogowski coils' Greens tables
impl GradShafranov {
    /// Calculate the Rogowski coils' Greens tables, `greens_tables/rogowski_coil(i1)`, one for each coil in the fit settings,
    /// `equilibrium_settings/constraints/rogowski_coil`, in the order of `magnetics/rogowski_coil`. This does part of the work of
    /// `GradShafranov::greens_with_magnetics`; see it for what is stored, and for the checks on `pf_active`, `pf_passive` and the fit
    /// settings.
    ///
    /// Each table is the current the coil measures: the current inside its contour, `position`, less `integral(b . d_l) / mu_0`
    /// along each of its gaps, `gap(i2)`, from the gap's `position/first_point` to its `position/second_point`. A grid cell, or a
    /// conductor's filament, is inside when its centre is. The integral along a gap is the trapezium rule over `N_GAP_POINTS` points.
    ///
    /// # Arguments
    /// * `magnetics` - the magnetic sensors, holding the Rogowski coils, and their gaps, in `magnetics/rogowski_coil`
    /// * `pf_active` - the PF coils, in the order of `greens_tables/grid/pf_active`
    /// * `pf_passive` - the passive conductors, holding the filaments of those the equilibrium fits
    pub fn greens_with_magnetics_rogowski_coil(&mut self, magnetics: &MagneticsIds, pf_active: &PfActiveIds, pf_passive: &PfPassiveIds) -> Result<(), String> {
        let rogowski_coils: &Vec<MagneticsRogowski> = &magnetics.rogowski_coil;
        let n_rogowski_coil: usize = rogowski_coils.len();

        // Only the Rogowski coils in the fit settings, `equilibrium_settings/constraints/rogowski_coil`, which `copy_from_magnetics_ids` copies,
        // have Greens tables. `greens_with_magnetics` checked that each of them is in the Magnetics IDS
        let mut settings_names: Vec<String> = Vec::new();
        for settings_sensor in &self.settings_equilibrium.constraints.rogowski_coil {
            settings_names.push(settings_sensor.name.clone());
        }

        // The grid. `time_slice(0)` because the grid is the same on every time-slice, and `profiles_2d(0)` because GSFit solves
        // on a single rectangular (R, Z) grid. `profiles_2d/r` and `/z` are the (R, Z) mesh, so iterating them row-major gives
        // the flattened grid
        let n_r: usize = self.settings_equilibrium.grid.n_r;
        let n_z: usize = self.settings_equilibrium.grid.n_z;
        let mesh_r: &Array2<f64> = &self.equilibrium_ids.time_slice[0].profiles_2d[0].r;
        let mesh_z: &Array2<f64> = &self.equilibrium_ids.time_slice[0].profiles_2d[0].z;
        let conductor_model: ConductorModel = ConductorModel::from_settings(&self.settings_equilibrium.numerics.greens)?;

        // The grid's cells, `d_r` by `d_z`, centred on the grid points, flattened; as obliques, each is described from its corner at the
        // smallest r and z
        let d_r: f64 = mesh_r[(0, 1)] - mesh_r[(0, 0)];
        let d_z: f64 = mesh_z[(1, 0)] - mesh_z[(0, 0)];
        let grid_r: Array1<f64> = Array1::from_iter(mesh_r.iter().copied());
        let grid_z: Array1<f64> = Array1::from_iter(mesh_z.iter().copied());
        let n_grid: usize = grid_r.len();
        let grid_cell: Conductor = Conductor::from_oblique(
            &(&grid_r - 0.5 * d_r),
            &(&grid_z - 0.5 * d_z),
            &Array1::from_elem(n_grid, d_r),
            &Array1::from_elem(n_grid, d_z),
            &Array1::zeros(n_grid),
            &Array1::zeros(n_grid),
        )
        .map_err(|error: String| format!("the grid's cells: {error}"))?;

        // The PF coils' filaments, which are the same for every Rogowski coil: `element(i2)/geometry/rectangle`, described from their
        // centres. As obliques they are described from their corners at the smallest r and z, with both angles zero
        let pf_active_coils: &Vec<PfCoils> = &pf_active.coil;
        let n_coil: usize = pf_active_coils.len();
        let mut coil_conductors: Vec<Conductor> = Vec::with_capacity(n_coil);
        for i_coil in 0..n_coil {
            let coil_width: Array1<f64> = pf_active_coils[i_coil].element(..).geometry.rectangle.width.to_array();
            let coil_height: Array1<f64> = pf_active_coils[i_coil].element(..).geometry.rectangle.height.to_array();
            let n_coil_filaments: usize = coil_width.len();
            coil_conductors.push(
                Conductor::from_oblique(
                    &(pf_active_coils[i_coil].element(..).geometry.rectangle.r.to_array() - 0.5 * &coil_width),
                    &(pf_active_coils[i_coil].element(..).geometry.rectangle.z.to_array() - 0.5 * &coil_height),
                    &coil_width,
                    &coil_height,
                    &Array1::zeros(n_coil_filaments),
                    &Array1::zeros(n_coil_filaments),
                )
                .map_err(|error: String| format!("PF coil `{}`: {error}", pf_active_coils[i_coil].name))?,
            );
        }

        // The passive conductors the equilibrium fits, with their degrees of freedom, `constraints/pf_passive_current`, in the order of
        // `greens_tables/grid/pf_passive`, and their elements, which are the same for every Rogowski coil. `time_slice(0)` because the degrees of
        // freedom are the same on every time-slice. `greens_with_magnetics` checked that each passive conductor is in `pf_passive`
        let pf_passive_currents: &Vec<EquilibriumConstraints0d> = &self.equilibrium_ids.time_slice[0].constraints.pf_passive_current;
        let n_loop: usize = pf_passive_currents.len();
        let mut loop_conductors: Vec<Conductor> = Vec::with_capacity(n_loop);
        let mut n_dof_total: usize = 0;
        for i_loop in 0..n_loop {
            let i_pf_passive_loop: usize = i_loop_named(pf_passive, &pf_passive_currents[i_loop].name)?;
            let pf_passive_loop: &PfPassiveLoops = &pf_passive.r#loop[i_pf_passive_loop];
            loop_conductors.push(
                Conductor::from_oblique(
                    &pf_passive_loop.element(..).geometry.oblique.r.to_array(),
                    &pf_passive_loop.element(..).geometry.oblique.z.to_array(),
                    &pf_passive_loop.element(..).geometry.oblique.length_alpha.to_array(),
                    &pf_passive_loop.element(..).geometry.oblique.length_beta.to_array(),
                    &pf_passive_loop.element(..).geometry.oblique.alpha.to_array(),
                    &pf_passive_loop.element(..).geometry.oblique.beta.to_array(),
                )
                .map_err(|error: String| format!("passive conductor `{}`: {error}", pf_passive_loop.name))?,
            );
            n_dof_total += pf_passive_currents[i_loop].dof.len();
        }

        // The trapezium rule's weight for each point along a gap: half at the gap's two ends
        let mut gap_point_weights: Array1<f64> = Array1::ones(N_GAP_POINTS);
        gap_point_weights[0] = 0.5;
        gap_point_weights[N_GAP_POINTS - 1] = 0.5;

        let mut greens_rogowski_coils: Vec<GreensRogowskiCoil> = Vec::with_capacity(n_rogowski_coil);
        for i_rogowski_coil in 0..n_rogowski_coil {
            if !settings_names
                .iter()
                .any(|settings_name: &String| *settings_name == rogowski_coils[i_rogowski_coil].name)
            {
                continue;
            }
            // The coil's contour, which `Polygon` closes
            let positions: &Vec<Rphiz0dStatic> = &rogowski_coils[i_rogowski_coil].position;
            let n_position: usize = positions.len();
            let mut contour_coordinates: Vec<Coord<f64>> = Vec::with_capacity(n_position);
            for i_position in 0..n_position {
                contour_coordinates.push(Coord {
                    x: positions[i_position].r,
                    y: positions[i_position].z,
                });
            }
            let contour: Polygon = Polygon::new(
                LineString::new(contour_coordinates),
                vec![], // No holes
            );

            // The points along each gap, from its first point to its second, and the step between them
            let rogowski_coil_name: &str = &rogowski_coils[i_rogowski_coil].name;
            let rogowski_coil_error = |error: String| -> String { format!("`greens_tables/rogowski_coil` of `{rogowski_coil_name}`: {error}") };
            let gaps: &Vec<MagneticsRogowskiGap> = &rogowski_coils[i_rogowski_coil].gap;
            let n_gap: usize = gaps.len();
            let mut gaps_sensor: Vec<Sensor> = Vec::with_capacity(n_gap);
            let mut gaps_d_r: Vec<f64> = Vec::with_capacity(n_gap);
            let mut gaps_d_z: Vec<f64> = Vec::with_capacity(n_gap);
            for i_gap in 0..n_gap {
                let gap_r: Array1<f64> = Array1::linspace(gaps[i_gap].position.first_point.r, gaps[i_gap].position.second_point.r, N_GAP_POINTS);
                let gap_z: Array1<f64> = Array1::linspace(gaps[i_gap].position.first_point.z, gaps[i_gap].position.second_point.z, N_GAP_POINTS);
                gaps_d_r.push(gap_r[1] - gap_r[0]);
                gaps_d_z.push(gap_z[1] - gap_z[0]);
                gaps_sensor.push(Sensor::new(&gap_r, &gap_z).map_err(|error: String| format!("Rogowski coil `{rogowski_coil_name}`, gap {i_gap}: {error}"))?);
            }

            // With the plasma: the grid cells inside the contour, less `integral(b . d_l) / mu_0` along the gaps
            let mut g_plasma_inside: Array1<f64> = Array1::zeros(n_grid); // 1 for a grid cell inside the contour; shape = [n_z * n_r]
            for i_grid in 0..n_grid {
                if contour.contains(&Point::new(grid_r[i_grid], grid_z[i_grid])) {
                    g_plasma_inside[i_grid] = 1.0;
                }
            }
            let mut g_plasma_gaps: Array1<f64> = Array1::zeros(n_grid); // shape = [n_z * n_r]
            let mut g_d_plasma_d_z_gaps: Array1<f64> = Array1::zeros(n_grid); // shape = [n_z * n_r]
            for i_gap in 0..n_gap {
                let greens_calculator: Greens = Greens::sensor_to_conductor(&gaps_sensor[i_gap], &grid_cell, conductor_model.clone())?;
                let g_br: Array2<f64> = greens_calculator.b_r().map_err(rogowski_coil_error)?; // shape = [N_GAP_POINTS, n_z * n_r]
                let g_bz: Array2<f64> = greens_calculator.b_z().map_err(rogowski_coil_error)?; // shape = [N_GAP_POINTS, n_z * n_r]
                let g_d_br_d_z: Array2<f64> = greens_calculator.d_b_r_d_z().map_err(rogowski_coil_error)?; // shape = [N_GAP_POINTS, n_z * n_r]
                let g_d_bz_d_z: Array2<f64> = greens_calculator.d_b_z_d_z().map_err(rogowski_coil_error)?; // shape = [N_GAP_POINTS, n_z * n_r]
                for i_gap_point in 0..N_GAP_POINTS {
                    let weight: f64 = gap_point_weights[i_gap_point];
                    g_plasma_gaps = g_plasma_gaps + &g_br.row(i_gap_point) * weight * gaps_d_r[i_gap] + &g_bz.row(i_gap_point) * weight * gaps_d_z[i_gap];
                    g_d_plasma_d_z_gaps =
                        g_d_plasma_d_z_gaps + &g_d_br_d_z.row(i_gap_point) * weight * gaps_d_r[i_gap] + &g_d_bz_d_z.row(i_gap_point) * weight * gaps_d_z[i_gap];
                }
            }
            let g_plasma: Array1<f64> = g_plasma_inside - g_plasma_gaps / MU_0; // shape = [n_z * n_r]
            // The current inside the contour does not change with a small shift, so only the gaps contribute
            let g_d_plasma_d_z: Array1<f64> = Array1::zeros(n_grid) - g_d_plasma_d_z_gaps / MU_0; // shape = [n_z * n_r]

            // With each PF coil: its filaments inside the contour, less `integral(b . d_l) / mu_0` along the gaps
            let mut g_pf_active: Array1<f64> = Array1::from_elem(n_coil, f64::NAN); // shape = [n_coil]
            for i_coil in 0..n_coil {
                let n_filament: usize = coil_conductors[i_coil].n_conductor;
                let mut g_inside: f64 = 0.0;
                for i_filament in 0..n_filament {
                    if contour.contains(&Point::new(
                        coil_conductors[i_coil].centroid_r[i_filament],
                        coil_conductors[i_coil].centroid_z[i_filament],
                    )) {
                        g_inside += 1.0;
                    }
                }

                let mut g_gaps: f64 = 0.0;
                for i_gap in 0..n_gap {
                    let greens_calculator: Greens = Greens::sensor_to_conductor(&gaps_sensor[i_gap], &coil_conductors[i_coil], conductor_model.clone())?;
                    let g_br: Array1<f64> = greens_calculator.b_r().map_err(rogowski_coil_error)?.sum_axis(Axis(1)); // summed over the coil's filaments; shape = [N_GAP_POINTS]
                    let g_bz: Array1<f64> = greens_calculator.b_z().map_err(rogowski_coil_error)?.sum_axis(Axis(1)); // summed over the coil's filaments; shape = [N_GAP_POINTS]
                    for i_gap_point in 0..N_GAP_POINTS {
                        let weight: f64 = gap_point_weights[i_gap_point];
                        g_gaps += g_br[i_gap_point] * weight * gaps_d_r[i_gap] + g_bz[i_gap_point] * weight * gaps_d_z[i_gap];
                    }
                }

                g_pf_active[i_coil] = g_inside - g_gaps / MU_0;
            }

            // With each passive degree of freedom: the loop's filaments inside the contour, weighted by the degree of freedom's
            // current distribution, less `integral(b . d_l) / mu_0` along the gaps
            let mut g_pf_passive: Array1<f64> = Array1::from_elem(n_dof_total, f64::NAN); // shape = [n_dof_total]
            let mut i_dof_total: usize = 0;
            for i_loop in 0..n_loop {
                let n_filament: usize = loop_conductors[i_loop].n_conductor;
                let mut filaments_inside: Array1<f64> = Array1::zeros(n_filament); // 1 for a filament inside the contour; shape = [n_filament]
                for i_filament in 0..n_filament {
                    if contour.contains(&Point::new(
                        loop_conductors[i_loop].centroid_r[i_filament],
                        loop_conductors[i_loop].centroid_z[i_filament],
                    )) {
                        filaments_inside[i_filament] = 1.0;
                    }
                }

                // The field at the points along each gap, from each filament. These depend on the gap and the loop, not on the
                // degree of freedom, so they are calculated once for all of them
                let mut gaps_g_br_filaments: Vec<Array2<f64>> = Vec::with_capacity(n_gap);
                let mut gaps_g_bz_filaments: Vec<Array2<f64>> = Vec::with_capacity(n_gap);
                for i_gap in 0..n_gap {
                    let greens_calculator: Greens = Greens::sensor_to_conductor(&gaps_sensor[i_gap], &loop_conductors[i_loop], conductor_model.clone())?;
                    gaps_g_br_filaments.push(greens_calculator.b_r().map_err(rogowski_coil_error)?); // shape = [N_GAP_POINTS, n_filament]
                    gaps_g_bz_filaments.push(greens_calculator.b_z().map_err(rogowski_coil_error)?); // shape = [N_GAP_POINTS, n_filament]
                }

                let n_dof: usize = pf_passive_currents[i_loop].dof.len();
                for i_dof in 0..n_dof {
                    let current_distribution: &Array1<f64> = &pf_passive_currents[i_loop].dof[i_dof].current_distribution;
                    let g_inside: f64 = (&filaments_inside * current_distribution).sum();

                    let mut g_gaps: f64 = 0.0;
                    for i_gap in 0..n_gap {
                        let g_br: Array1<f64> = (&gaps_g_br_filaments[i_gap] * current_distribution).sum_axis(Axis(1)); // shape = [N_GAP_POINTS]
                        let g_bz: Array1<f64> = (&gaps_g_bz_filaments[i_gap] * current_distribution).sum_axis(Axis(1)); // shape = [N_GAP_POINTS]
                        for i_gap_point in 0..N_GAP_POINTS {
                            let weight: f64 = gap_point_weights[i_gap_point];
                            g_gaps += g_br[i_gap_point] * weight * gaps_d_r[i_gap] + g_bz[i_gap_point] * weight * gaps_d_z[i_gap];
                        }
                    }

                    g_pf_passive[i_dof_total] = g_inside - g_gaps / MU_0;
                    i_dof_total += 1;
                }
            }

            greens_rogowski_coils.push(GreensRogowskiCoil {
                name: rogowski_coils[i_rogowski_coil].name.clone(),
                plasma: g_plasma
                    .into_shape_with_order((n_z, n_r))
                    .expect("greens_with_magnetics_rogowski_coil: failed to reshape `g_plasma` into (n_z, n_r)"),
                d_plasma_d_z: g_d_plasma_d_z
                    .into_shape_with_order((n_z, n_r))
                    .expect("greens_with_magnetics_rogowski_coil: failed to reshape `g_d_plasma_d_z` into (n_z, n_r)"),
                pf_active: g_pf_active,
                pf_passive: g_pf_passive,
            });
        }

        // Assigned rather than appended, so that calling this twice replaces the Rogowski coils' tables instead of repeating them
        self.greens_tables.rogowski_coil = greens_rogowski_coils;

        Ok(())
    }
}
