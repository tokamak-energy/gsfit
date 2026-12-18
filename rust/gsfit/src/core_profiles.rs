//! The kinetic profiles, as GSFit reads them from an IMAS `core_profiles` IDS, as a database reader's `setup_core_profiles` makes it, or as
//! it is written by hand.
//!
//! Two parts are read, each by what uses it, which checks it where it reads it.
//!
//! # `profiles_2d(itime)`: the pressure constraints
//!
//! `GradShafranov.copy_from_core_profiles_ids` makes the pressure constraints, `equilibrium/time_slice(itime)/constraints/pressure(i1)`,
//! from `pressure_thermal`, one per point, when the fit settings include pressure. It reads, at a list of points in the poloidal
//! cross-section, the irregular (R, Z) grid `irregular_rz_na`, index 91 of the data dictionary's poloidal plane coordinates, whose points
//! are `grid/dim1(i)`, `grid/dim2(i)`, and whose fields are on `values(i, 0)`, one `profiles_2d(itime)` per measurement time:
//! * `time` - the measurement time [second]
//! * `grid_type/index` - 91, `irregular_rz_na`
//! * `grid/dim1`, `grid/dim2` - the points: the major radius and height of each [metre]
//! * `pressure_thermal` - the thermal pressure, electrons and ions, shape = (n_point, 1) [pascal]
//!
//! A value which was not measured, or is not physical, is NaN; the equilibrium does not fit it. `check_core_profiles_profiles_2d` checks
//! them. The readers also write `electrons/pressure`, the electron pressure, a custom key, as the data dictionary has no electrons in
//! `profiles_2d`, which GSFit does not read.
//!
//! # `profiles_1d(itime)`: the plasma current's components
//!
//! `plasma_current_sources::calculate_plasma_current_components` reads the kinetic profiles, one `profiles_1d(itime)` per time, on the radial grid
//! `grid/rho_pol_norm = sqrt(psi_norm)`, which, with `time`, every quantity of a `profiles_1d(itime)` shares:
//! * `electrons/density_thermal` [1 / metre ** 3] and `electrons/temperature` [electron_volt]
//! * `zeff` [dimensionless]
//! * `ion(i1)/density_thermal` [1 / metre ** 3], `ion(i1)/temperature` [electron_volt] and `ion(i1)/z_ion` [dimensionless], with
//!   `ion(0)` the main ion
//! * `e_field/parallel = <E . B> / B0` [volt / metre], with `B0` the `vacuum_toroidal_field/b0` of the same time [tesla]
//!
//! It checks each where it reads it (see `plasma_current_sources::kinetic_profiles`), and writes the electron collisionality back, as
//! `electrons/collisionality_norm`.

use imas::ids::core_profiles::{CoreProfiles as CoreProfilesIds, CoreProfilesProfiles2d};
use ndarray::Array1;

/// `irregular_rz_na`, the irregular (R, Z) grid, is index 91 of the data dictionary's poloidal plane coordinates enumeration
const IRREGULAR_RZ_NA_INDEX: i32 = 91;

/// Check that `core_profiles/profiles_2d` can be read as the pressure constraints are made from it: each `profiles_2d(itime)` at a finite
/// time, later than the one before it, on the irregular (R, Z) grid `irregular_rz_na`, at the same points as `profiles_2d(0)`, which are at
/// a positive major radius and a finite height, with one `pressure_thermal` for each of them.
///
/// # Errors
/// The first `profiles_2d(itime)`, or point, which cannot be read, and why
pub fn check_core_profiles_profiles_2d(core_profiles: &CoreProfilesIds) -> Result<(), String> {
    let profiles_2d: &Vec<CoreProfilesProfiles2d> = &core_profiles.profiles_2d;
    let n_time: usize = profiles_2d.len();
    if n_time == 0 {
        return Ok(());
    }

    // The points, which every time shares
    let point_r: &Array1<f64> = &profiles_2d[0].grid.dim1;
    let point_z: &Array1<f64> = &profiles_2d[0].grid.dim2;
    let n_point: usize = point_r.len();
    if n_point == 0 {
        return Err("`core_profiles/profiles_2d(0)/grid/dim1` is empty; the pressure constraints need at least one point".to_string());
    }
    if point_z.len() != n_point {
        return Err(format!(
            "`core_profiles/profiles_2d(0)/grid`: `dim1` has {n_point} point(s) but `dim2` has {}; each point needs both",
            point_z.len()
        ));
    }
    for i_point in 0..n_point {
        let is_usable_point: bool = point_r[i_point] > 0.0 && point_r[i_point].is_finite() && point_z[i_point].is_finite();
        if !is_usable_point {
            return Err(format!(
                "`core_profiles/profiles_2d(0)/grid`: point {i_point} has dim1 = {} and dim2 = {} metre; its major radius, dim1, must be positive, \
                 and both finite",
                point_r[i_point], point_z[i_point]
            ));
        }
    }

    for i_time in 0..n_time {
        let profiles_2d_this_time: &CoreProfilesProfiles2d = &profiles_2d[i_time];
        if !profiles_2d_this_time.time.is_finite() {
            return Err(format!(
                "`core_profiles/profiles_2d({i_time})/time` = {} is not finite",
                profiles_2d_this_time.time
            ));
        }
        if i_time > 0 && profiles_2d_this_time.time <= profiles_2d[i_time - 1].time {
            return Err(format!(
                "`core_profiles/profiles_2d`: the times must increase, but `profiles_2d({i_time})/time` = {} follows `profiles_2d({})/time` = {}",
                profiles_2d_this_time.time,
                i_time - 1,
                profiles_2d[i_time - 1].time
            ));
        }
        if profiles_2d_this_time.grid_type.index != IRREGULAR_RZ_NA_INDEX {
            return Err(format!(
                "`core_profiles/profiles_2d({i_time})/grid_type/index` is {}; the pressure constraints need the irregular (R, Z) grid \
                 `irregular_rz_na`, {IRREGULAR_RZ_NA_INDEX}",
                profiles_2d_this_time.grid_type.index
            ));
        }
        if profiles_2d_this_time.grid.dim1 != point_r || profiles_2d_this_time.grid.dim2 != point_z {
            return Err(format!(
                "`core_profiles/profiles_2d({i_time})/grid` has other points than `core_profiles/profiles_2d(0)/grid`; the pressure constraints need \
                 the same points at every time"
            ));
        }
        if profiles_2d_this_time.pressure_thermal.dim() != (n_point, 1) {
            return Err(format!(
                "`core_profiles/profiles_2d({i_time})/pressure_thermal` has shape {:?}, but the irregular grid has {n_point} point(s), so it needs \
                 ({n_point}, 1)",
                profiles_2d_this_time.pressure_thermal.dim()
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use imas::ids::core_profiles::{EquilibriumProfiles2dGrid, IdentifierDynamicAos3};
    use ndarray::{Array2, array};

    /// Kinetic profiles at the times 0.1 and 0.2 second, at three points on the irregular (R, Z) grid
    fn core_profiles_at_three_points() -> CoreProfilesIds {
        let times: [f64; 2] = [0.1, 0.2];
        let n_time: usize = times.len();
        let mut profiles_2d: Vec<CoreProfilesProfiles2d> = Vec::with_capacity(n_time);
        for i_time in 0..n_time {
            profiles_2d.push(CoreProfilesProfiles2d {
                grid_type: IdentifierDynamicAos3 {
                    name: "irregular_rz_na".to_string(),
                    index: IRREGULAR_RZ_NA_INDEX,
                    ..Default::default()
                },
                grid: EquilibriumProfiles2dGrid {
                    dim1: array![0.3, 0.4, 0.5],
                    dim2: array![0.0, 0.01, -0.01],
                    ..Default::default()
                },
                pressure_thermal: array![[1.0e3], [2.0e3], [f64::NAN]],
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
    fn kinetic_profiles_which_can_be_read_pass_the_check() {
        check_core_profiles_profiles_2d(&core_profiles_at_three_points()).expect("the kinetic profiles can be read, NaN included");
        check_core_profiles_profiles_2d(&CoreProfilesIds::default()).expect("no kinetic profiles have nothing to check");
    }

    #[test]
    fn kinetic_profiles_which_cannot_be_read_are_an_error_saying_where() {
        let mut times_not_increasing: CoreProfilesIds = core_profiles_at_three_points();
        times_not_increasing.profiles_2d[1].time = 0.1;
        let mut time_not_finite: CoreProfilesIds = core_profiles_at_three_points();
        time_not_finite.profiles_2d[1].time = f64::NAN;
        let mut other_grid: CoreProfilesIds = core_profiles_at_three_points();
        other_grid.profiles_2d[1].grid_type.index = 1;
        let mut other_points: CoreProfilesIds = core_profiles_at_three_points();
        other_points.profiles_2d[1].grid.dim2[0] = 0.02;
        let mut negative_major_radius: CoreProfilesIds = core_profiles_at_three_points();
        negative_major_radius.profiles_2d[0].grid.dim1[1] = -0.4;
        let mut dim2_missing_a_point: CoreProfilesIds = core_profiles_at_three_points();
        dim2_missing_a_point.profiles_2d[0].grid.dim2 = array![0.0, 0.01];
        let mut pressure_not_on_the_points: CoreProfilesIds = core_profiles_at_three_points();
        pressure_not_on_the_points.profiles_2d[1].pressure_thermal = Array2::from_elem((3, 2), 1.0e3);
        let mut no_points: CoreProfilesIds = core_profiles_at_three_points();
        for i_time in 0..2 {
            no_points.profiles_2d[i_time].grid.dim1 = Array1::zeros(0);
            no_points.profiles_2d[i_time].grid.dim2 = Array1::zeros(0);
            no_points.profiles_2d[i_time].pressure_thermal = Array2::zeros((0, 1));
        }

        let cases: [(CoreProfilesIds, &str); 8] = [
            (times_not_increasing, "the times must increase"),
            (time_not_finite, "`core_profiles/profiles_2d(1)/time` = NaN is not finite"),
            (other_grid, "`core_profiles/profiles_2d(1)/grid_type/index` is 1"),
            (other_points, "`core_profiles/profiles_2d(1)/grid` has other points"),
            (negative_major_radius, "point 1 has dim1 = -0.4"),
            (dim2_missing_a_point, "`dim1` has 3 point(s) but `dim2` has 2"),
            (pressure_not_on_the_points, "`core_profiles/profiles_2d(1)/pressure_thermal` has shape (3, 2)"),
            (no_points, "`core_profiles/profiles_2d(0)/grid/dim1` is empty"),
        ];
        for (core_profiles, expected) in cases {
            let error: String = check_core_profiles_profiles_2d(&core_profiles).unwrap_err();
            assert!(error.contains(expected), "expected \"{expected}\" in \"{error}\"");
        }
    }
}
