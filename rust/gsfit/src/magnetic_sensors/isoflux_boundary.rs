//! `magnetics/isoflux_boundary(i1)`: the isoflux boundary constraints, each a point which lies on the plasma boundary; a custom key, as
//! the data dictionary has none. The point can move, see `moving_point`.

use super::moving_point::{GreensQuantity, GreensSources, PointGreens, interpolate_onto_times};
use crate::grad_shafranov::GradShafranov;
use crate::greens::Greens;
use crate::greens_storage::GreensIsofluxBoundary;
use crate::settings::settings_equilibrium::SettingsEquilibriumIsofluxBoundary;
use imas::EquilibriumConstraintsIsofluxBoundary;
use imas::ids::magnetics::{Magnetics as MagneticsIds, MagneticsIsofluxBoundary};
use imas::ids::pf_active::PfActive as PfActiveIds;
use imas::ids::pf_passive::PfPassive as PfPassiveIds;
use ndarray::{Array1, Array2, Array3, s};

/// Interpolate the point of `magnetics/isoflux_boundary(i_isoflux_boundary)` onto the reconstruction times, as (`position_r`,
/// `position_z`), each NaN where the point is not known [metre]
///
/// # Errors
/// The point cannot be interpolated, which `check_magnetics_ids_moving_points` stops
fn isoflux_boundary_point(
    isoflux_boundaries: &[MagneticsIsofluxBoundary],
    i_isoflux_boundary: usize,
    times_to_reconstruct: &Array1<f64>,
) -> Result<(Array1<f64>, Array1<f64>), String> {
    let isoflux_boundary: &MagneticsIsofluxBoundary = &isoflux_boundaries[i_isoflux_boundary];
    let interpolate = |coordinate_name: &str, coordinate: &Array1<f64>| -> Result<Array1<f64>, String> {
        interpolate_onto_times(
            &isoflux_boundary.time,
            coordinate,
            &isoflux_boundary.validity_timed,
            isoflux_boundary.validity,
            times_to_reconstruct,
        )
        .map_err(|error: String| {
            format!(
                "cannot interpolate `magnetics/isoflux_boundary({i_isoflux_boundary})/{coordinate_name}` ({}) onto the reconstruction times: {error}",
                isoflux_boundary.name
            )
        })
    };
    Ok((
        interpolate("position/r", &isoflux_boundary.position.r)?,
        interpolate("position/z", &isoflux_boundary.position.z)?,
    ))
}

/// The names in the isoflux boundary fit settings, `equilibrium_settings/constraints/isoflux_boundary`, checked against the Magnetics IDS
///
/// # Errors
/// A name in the fit settings is not in the Magnetics IDS, `magnetics/isoflux_boundary`
fn settings_names(settings: &[SettingsEquilibriumIsofluxBoundary], isoflux_boundaries: &[MagneticsIsofluxBoundary]) -> Result<Vec<String>, String> {
    let n_settings: usize = settings.len();
    let mut names: Vec<String> = Vec::with_capacity(n_settings);
    for i_settings in 0..n_settings {
        let settings_name: &str = &settings[i_settings].name;
        if !isoflux_boundaries
            .iter()
            .any(|isoflux_boundary: &MagneticsIsofluxBoundary| isoflux_boundary.name == settings_name)
        {
            return Err(format!(
                "`{settings_name}` is in the fit settings, `equilibrium_settings/constraints/isoflux_boundary`, but not in the magnetics IDS, `magnetics/isoflux_boundary`"
            ));
        }
        names.push(settings_name.to_string());
    }
    Ok(names)
}

/// Rust only methods, copying the isoflux boundary constraints into the Equilibrium IDS
impl GradShafranov {
    /// Copy the isoflux boundary constraints from the Magnetics IDS onto every time-slice of the Equilibrium IDS, as
    /// `equilibrium/time_slice(itime)/constraints/isoflux_boundary(i1)`, a custom key. This does part of the work of
    /// `GradShafranov::copy_from_magnetics_ids`; see it for what is stored.
    ///
    /// Each constraint gets its point, `position`, interpolated onto the time-slice's time, and `measured`, the poloidal flux there minus
    /// that at the boundary, which is zero as the point lies on the boundary; or NaN, which is not fitted, when the point is not known at
    /// the time-slice.
    ///
    /// # Arguments
    /// * `magnetics` - the magnetic sensors, holding the isoflux boundary constraints in `magnetics/isoflux_boundary`
    ///
    /// # Errors
    /// An isoflux boundary constraint in the fit settings, `equilibrium_settings/constraints/isoflux_boundary`, is not in the magnetics
    /// IDS, or cannot be interpolated onto the reconstruction times.
    pub fn copy_from_magnetics_ids_isoflux_boundary(&mut self, magnetics: &MagneticsIds) -> Result<(), String> {
        let isoflux_boundaries: &Vec<MagneticsIsofluxBoundary> = &magnetics.isoflux_boundary;
        let n_isoflux_boundary: usize = isoflux_boundaries.len();

        // Only the isoflux boundary constraints in the fit settings are copied, and each of them has to be in the Magnetics IDS. Checked
        // before anything is copied
        let settings: &Vec<SettingsEquilibriumIsofluxBoundary> = &self.settings_equilibrium.constraints.isoflux_boundary;
        let names: Vec<String> = settings_names(settings, isoflux_boundaries)?;

        // Each point is on the constraint's own timebase, so it is interpolated onto the times of the time-slices of the Equilibrium IDS
        let times_to_reconstruct: Array1<f64> = self.equilibrium_ids.time_slice(..).time.to_array();
        let n_time: usize = times_to_reconstruct.len();
        let mut points: Vec<Option<(Array1<f64>, Array1<f64>)>> = Vec::with_capacity(n_isoflux_boundary);
        for i_isoflux_boundary in 0..n_isoflux_boundary {
            if names.contains(&isoflux_boundaries[i_isoflux_boundary].name) {
                points.push(Some(isoflux_boundary_point(isoflux_boundaries, i_isoflux_boundary, &times_to_reconstruct)?));
            } else {
                points.push(None);
            }
        }

        // Rebuilt from the isoflux boundary constraints in the fit settings, in the order of the Magnetics IDS, so that calling this twice
        // replaces them instead of repeating them. Each keeps the constraint `GradShafranov::new` made from its fit settings, with its `weight`
        // and `expected_value`, found by its name
        for i_time in 0..n_time {
            let mut settings_constraints: Vec<EquilibriumConstraintsIsofluxBoundary> =
                std::mem::take(&mut self.equilibrium_ids.time_slice[i_time].constraints.isoflux_boundary);
            let mut isoflux_boundary_constraints: Vec<EquilibriumConstraintsIsofluxBoundary> = Vec::with_capacity(names.len());
            for i_isoflux_boundary in 0..n_isoflux_boundary {
                let Some((position_r, position_z)) = &points[i_isoflux_boundary] else {
                    continue;
                };
                let isoflux_boundary_name: &str = &isoflux_boundaries[i_isoflux_boundary].name;
                let mut constraint: EquilibriumConstraintsIsofluxBoundary = match settings_constraints
                    .iter()
                    .position(|settings_constraint: &EquilibriumConstraintsIsofluxBoundary| settings_constraint.name == isoflux_boundary_name)
                {
                    Some(i_settings_constraint) => settings_constraints.swap_remove(i_settings_constraint),
                    None => {
                        let i_settings: usize = settings
                            .iter()
                            .position(|settings_isoflux_boundary: &SettingsEquilibriumIsofluxBoundary| settings_isoflux_boundary.name == isoflux_boundary_name)
                            .expect("only the isoflux boundary constraints in the fit settings are copied");
                        EquilibriumConstraintsIsofluxBoundary {
                            name: isoflux_boundary_name.to_string(),
                            weight: settings[i_settings].weight,
                            expected_value: settings[i_settings].expected_value,
                            ..Default::default()
                        }
                    }
                };
                constraint.position.r = position_r[i_time];
                constraint.position.z = position_z[i_time];
                let is_known: bool = position_r[i_time].is_finite() && position_z[i_time].is_finite();
                constraint.measured = if is_known { 0.0 } else { f64::NAN };
                constraint.source = format!("magnetics/isoflux_boundary({i_isoflux_boundary})");
                constraint.time_measurement = times_to_reconstruct[i_time];
                isoflux_boundary_constraints.push(constraint);
            }
            self.equilibrium_ids.time_slice[i_time].constraints.isoflux_boundary = isoflux_boundary_constraints;
        }

        Ok(())
    }
}

/// Rust only methods, calculating the isoflux boundary constraints' Greens tables
impl GradShafranov {
    /// Calculate the isoflux boundary constraints' Greens tables, `greens_tables/isoflux_boundary(i1)`, one for each isoflux boundary
    /// constraint in the fit settings, `equilibrium_settings/constraints/isoflux_boundary`, in the order of `magnetics/isoflux_boundary`.
    /// This does part of the work of `GradShafranov::greens_with_magnetics`; see it for what is stored, and for the checks on
    /// `pf_active`, `pf_passive` and the fit settings.
    ///
    /// Each table is the poloidal flux at the point, GSFit's `psi`. The point can move, so there is a table for each time-slice, with the
    /// point interpolated onto its time as `copy_from_magnetics_ids` interpolates it; NaN where the point is not known.
    ///
    /// # Arguments
    /// * `magnetics` - the magnetic sensors, holding the isoflux boundary constraints in `magnetics/isoflux_boundary`
    /// * `pf_active` - the PF coils, in the order of `greens_tables/grid/pf_active`
    /// * `pf_passive` - the passive conductors, holding the filaments of those the equilibrium fits
    ///
    /// # Errors
    /// A point cannot be interpolated onto the reconstruction times, or a passive conductor the equilibrium fits is not in `pf_passive`
    pub fn greens_with_magnetics_isoflux_boundary(
        &mut self,
        magnetics: &MagneticsIds,
        pf_active: &PfActiveIds,
        pf_passive: &PfPassiveIds,
    ) -> Result<(), String> {
        let isoflux_boundaries: &Vec<MagneticsIsofluxBoundary> = &magnetics.isoflux_boundary;
        let n_isoflux_boundary: usize = isoflux_boundaries.len();
        let names: Vec<String> = settings_names(&self.settings_equilibrium.constraints.isoflux_boundary, isoflux_boundaries)?;

        let times_to_reconstruct: Array1<f64> = self.equilibrium_ids.time_slice(..).time.to_array();
        let n_time: usize = times_to_reconstruct.len();
        let sources: GreensSources = GreensSources::new(self, pf_active, pf_passive)?;
        let (n_r, n_z, n_coil, n_dof_total): (usize, usize, usize, usize) = (sources.n_r, sources.n_z, sources.n_coil, sources.n_dof_total);

        let mut greens_isoflux_boundaries: Vec<GreensIsofluxBoundary> = Vec::with_capacity(names.len());
        for i_isoflux_boundary in 0..n_isoflux_boundary {
            if !names.contains(&isoflux_boundaries[i_isoflux_boundary].name) {
                continue;
            }
            let (position_r, position_z): (Array1<f64>, Array1<f64>) = isoflux_boundary_point(isoflux_boundaries, i_isoflux_boundary, &times_to_reconstruct)?;

            let mut g_plasma: Array3<f64> = Array3::from_elem((n_time, n_z, n_r), f64::NAN);
            let mut g_d_plasma_d_z: Array3<f64> = Array3::from_elem((n_time, n_z, n_r), f64::NAN);
            let mut g_pf_active: Array2<f64> = Array2::from_elem((n_time, n_coil), f64::NAN);
            let mut g_pf_passive: Array2<f64> = Array2::from_elem((n_time, n_dof_total), f64::NAN);
            for i_time in 0..n_time {
                if !(position_r[i_time].is_finite() && position_z[i_time].is_finite()) {
                    continue;
                }
                // The poloidal flux, and its derivative with height for the vertical shift
                let quantities: [GreensQuantity; 2] = [Greens::psi, Greens::d_psi_d_z];
                let greens: Vec<PointGreens> = sources.point_greens(position_r[i_time], position_z[i_time], &quantities)?;

                g_plasma.slice_mut(s![i_time, .., ..]).assign(
                    &greens[0]
                        .plasma
                        .view()
                        .into_shape_with_order((n_z, n_r))
                        .expect("greens_with_magnetics_isoflux_boundary: failed to reshape `plasma` into (n_z, n_r)"),
                );
                g_d_plasma_d_z.slice_mut(s![i_time, .., ..]).assign(
                    &greens[1]
                        .plasma
                        .view()
                        .into_shape_with_order((n_z, n_r))
                        .expect("greens_with_magnetics_isoflux_boundary: failed to reshape `d_plasma_d_z` into (n_z, n_r)"),
                );
                g_pf_active.row_mut(i_time).assign(&greens[0].pf_active);
                g_pf_passive.row_mut(i_time).assign(&greens[0].pf_passive);
            }

            greens_isoflux_boundaries.push(GreensIsofluxBoundary {
                name: isoflux_boundaries[i_isoflux_boundary].name.clone(),
                plasma: g_plasma,
                d_plasma_d_z: g_d_plasma_d_z,
                pf_active: g_pf_active,
                pf_passive: g_pf_passive,
            });
        }

        // Assigned rather than appended, so that calling this twice replaces the isoflux boundary constraints' tables instead of repeating them
        self.greens_tables.isoflux_boundary = greens_isoflux_boundaries;

        Ok(())
    }
}
