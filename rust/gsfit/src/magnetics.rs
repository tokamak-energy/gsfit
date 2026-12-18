//! The machine's magnetic sensors, as GSFit reads them from an IMAS `magnetics` IDS, as a database reader's `setup_magnetics` makes it.
//!
//! For each poloidal field probe, `b_field_pol_probe(i1)`, GSFit reads:
//! * `name` - which the fit settings, the equilibrium's constraints and the Greens tables find it by, so it has to be unique
//! * `position/r` and `position/z` - the probe's centre
//! * `poloidal_angle` - the direction of the probe's normal; see "Poloidal angle" below
//! * `field` - the measured field along the probe's normal, on the experimental timebase
//!
//! For each flux loop, `flux_loop(i1)`:
//! * `name`
//! * `type/index` = 1, `poloidal_flux` - a loop all the way around the machine, at one major radius and height
//! * `position(0)/r` and `position(0)/z` - the loop's one point in the poloidal plane
//! * `flux` - the measured poloidal flux, on the experimental timebase
//!
//! For each Rogowski coil, `rogowski_coil(i1)`:
//! * `name`
//! * `position(i2)/r` and `position(i2)/z` - the coil's contour in the poloidal plane
//! * `gap(i2)` - a custom key, as the data dictionary has none: each gap in the coil's winding, with its `name`, and
//!   `position/first_point` and `position/second_point`, the ends of the straight line it runs along, in the direction of the contour.
//!   Empty for a coil whose winding goes all the way around its contour
//! * `current` - the measured current, on the experimental timebase
//!
//! For the diamagnetic flux, `diamagnetic_flux(0)`, and the plasma current, `ip(i1)`:
//! * `method_name`
//! * `data` and `time` - on the experimental timebase
//!
//! The data dictionary allows one entry for each method of calculating them. GSFit takes the plasma current's first, generally
//! recommended, method, but accepts only one diamagnetic flux, as the Equilibrium IDS has a single diamagnetic flux constraint, so the
//! signals of several diamagnetic loops are averaged into one before it is added.
//!
//! The constraints at points which can move are custom keys, as the data dictionary has none, each a time trace on its own timebase,
//! with `name`, `description`, `validity_timed`, `validity` and `time`:
//! * `isoflux(i1)` - two points which lie on the same flux surface, `position_1` and `position_2`
//! * `isoflux_boundary(i1)` - a point which lies on the plasma boundary, `position`
//! * `stationary_point(i1)` - a point where both derivatives of the poloidal flux are zero, an X-point or the magnetic axis, `position`
//!
//! Nothing else is read, e.g. each position's `phi`, the probes' `toroidal_angle`, `area` and `turns`, and the loops' `area`.
//!
//! # Poloidal angle
//!
//! **For now, `b_field_pol_probe(i1)/poloidal_angle` keeps GSFit's present definition, COCOS 13, as MDSplus stores it.** It is
//! measured counter-clockwise from `grad(R)`, in the usual plot with `R` to the right and `Z` upwards, so the probe's normal is
//! `cos(poloidal_angle) * grad(R) + sin(poloidal_angle) * grad(Z)`, and an angle of `PI / 2` points towards `+Z`. It is the angle
//! GSFit has always called `angle_pol`, and is read as given, without being wrapped into a range.
//!
//! This is **not** the data dictionary's definition. Its COCOS 17 measures the angle clockwise, so that the normal is
//! `cos(poloidal_angle) * grad(R) - sin(poloidal_angle) * grad(Z)`, and keeps it within [0, 2 * PI].
//! TODO: convert to COCOS 17, `poloidal_angle = (-poloidal_angle) mod (2 * PI)`, before the Magnetics IDS is written to an IMAS
//! backend.
//!
//! `toroidal_angle` is not read: every probe's normal is taken to lie in the poloidal plane.
//!
//! # Sign
//!
//! * `flux_loop(i1)/flux` is GSFit's `psi`, the total poloidal flux. GSFit's COCOS 13 and the data dictionary's COCOS 17 both have
//!   `e_Bp = 1` and `sigma_Bp = -1`, so there is no factor of 2 * PI and no change of sign.
//! * `ip(i1)/data` and `diamagnetic_flux(i1)/data` are positive counter-clockwise viewed from above.
//! * `rogowski_coil(i1)/current` is positive along the coil's normal, which the order of the `position` points sets by the
//!   right-hand rule. For the normal to be counter-clockwise viewed from above, like the toroidal currents the coil encloses, the
//!   points run clockwise in the usual plot.
//!
//! # Checks
//!
//! The Magnetics IDS is checked where it is read:
//! * `check_magnetics_ids_geometry` - the sensors' names, and where they are; by `GradShafranov.greens_with_magnetics` and
//!   `GuazzottoFreidberg.get_sensor_values`
//! * `check_magnetics_ids_signals` - the sensors' names, and what they measured; by `GradShafranov.copy_from_magnetics_ids`
//! * `check_magnetics_ids_moving_points` - the constraints at points which can move; by both `GradShafranov.copy_from_magnetics_ids`
//!   and `GradShafranov.greens_with_magnetics`

use imas::ids::magnetics::{
    Magnetics as MagneticsIds, MagneticsBpolProbe, MagneticsFluxLoop, MagneticsIsoflux, MagneticsIsofluxBoundary, MagneticsMethodDistinct, MagneticsRogowski,
    MagneticsRogowskiGap, MagneticsStationaryPoint, Rz0dStatic,
};
use ndarray::Array1;

/// The `flux_loop(i1)/type/index` of a loop all the way around the machine, `poloidal_flux`, from the data dictionary's
/// `magnetics_flux_loop_type_identifier.xml`
const FLUX_LOOP_TYPE_POLOIDAL_FLUX_INDEX: i32 = 1;

/// Check that the poloidal field probes, the flux loops and the Rogowski coils can be read as the Greens functions read them: each has a
/// name of its own; each probe is at a positive major radius and a finite height, with a finite `poloidal_angle`; each flux loop is a
/// loop all the way around the machine, `poloidal_flux`, with one position, at a positive major radius and a finite height; and each
/// Rogowski coil has a contour of at least 3 points, each at a positive major radius and a finite height, and gaps which have names of
/// their own, and ends at positive major radii and finite heights, which are not the same point.
///
/// # Errors
/// The first sensor which cannot be read, and why
pub fn check_magnetics_ids_geometry(magnetics: &MagneticsIds) -> Result<(), String> {
    let b_field_pol_probes: &Vec<MagneticsBpolProbe> = &magnetics.b_field_pol_probe;
    check_names("magnetics/b_field_pol_probe", &magnetics.b_field_pol_probe(..).name.to_vec())?;
    let n_b_field_pol_probe: usize = b_field_pol_probes.len();
    for i_b_field_pol_probe in 0..n_b_field_pol_probe {
        let b_field_pol_probe: &MagneticsBpolProbe = &b_field_pol_probes[i_b_field_pol_probe];
        let probe_name: &str = &b_field_pol_probe.name;
        let (r, z): (f64, f64) = (b_field_pol_probe.position.r, b_field_pol_probe.position.z);
        if !(r > 0.0 && r.is_finite() && z.is_finite()) {
            return Err(format!(
                "`magnetics/b_field_pol_probe({i_b_field_pol_probe})/position` ({probe_name}): r = {r} and z = {z} metre; r must be positive, and \
                 both finite"
            ));
        }

        // The angle is read as given, in GSFit's COCOS 13, so it is not checked against the data dictionary's [0, 2 * PI]
        let poloidal_angle: f64 = b_field_pol_probe.poloidal_angle;
        if !poloidal_angle.is_finite() {
            return Err(format!(
                "`magnetics/b_field_pol_probe({i_b_field_pol_probe})/poloidal_angle` ({probe_name}) = {poloidal_angle} radian; it must be finite"
            ));
        }
    }

    let flux_loops: &Vec<MagneticsFluxLoop> = &magnetics.flux_loop;
    check_names("magnetics/flux_loop", &magnetics.flux_loop(..).name.to_vec())?;
    let n_flux_loop: usize = flux_loops.len();
    for i_flux_loop in 0..n_flux_loop {
        let flux_loop: &MagneticsFluxLoop = &flux_loops[i_flux_loop];
        let flux_loop_name: &str = &flux_loop.name;
        let type_index: i32 = flux_loop.r#type.index;
        if type_index != FLUX_LOOP_TYPE_POLOIDAL_FLUX_INDEX {
            return Err(format!(
                "`magnetics/flux_loop({i_flux_loop})/type/index` ({flux_loop_name}) is {type_index}, but GSFit reads each flux loop as a loop all \
                 the way around the machine, `poloidal_flux`, {FLUX_LOOP_TYPE_POLOIDAL_FLUX_INDEX}"
            ));
        }

        let n_position: usize = flux_loop.position.len();
        if n_position != 1 {
            return Err(format!(
                "`magnetics/flux_loop({i_flux_loop})/position` ({flux_loop_name}) has {n_position} point(s), but a loop all the way around the \
                 machine has one"
            ));
        }
        let (r, z): (f64, f64) = (flux_loop.position[0].r, flux_loop.position[0].z);
        if !(r > 0.0 && r.is_finite() && z.is_finite()) {
            return Err(format!(
                "`magnetics/flux_loop({i_flux_loop})/position(0)` ({flux_loop_name}): r = {r} and z = {z} metre; r must be positive, and both finite"
            ));
        }
    }

    let rogowski_coils: &Vec<MagneticsRogowski> = &magnetics.rogowski_coil;
    check_names("magnetics/rogowski_coil", &magnetics.rogowski_coil(..).name.to_vec())?;
    let n_rogowski_coil: usize = rogowski_coils.len();
    for i_rogowski_coil in 0..n_rogowski_coil {
        let rogowski_coil: &MagneticsRogowski = &rogowski_coils[i_rogowski_coil];
        let rogowski_coil_name: &str = &rogowski_coil.name;

        // The coil measures the current inside its contour, so the contour has to enclose an area
        let n_position: usize = rogowski_coil.position.len();
        if n_position < 3 {
            return Err(format!(
                "`magnetics/rogowski_coil({i_rogowski_coil})/position` ({rogowski_coil_name}) has {n_position} point(s); at least 3 are needed to \
                 enclose a current"
            ));
        }
        for i_position in 0..n_position {
            let (r, z): (f64, f64) = (rogowski_coil.position[i_position].r, rogowski_coil.position[i_position].z);
            if !(r > 0.0 && r.is_finite() && z.is_finite()) {
                return Err(format!(
                    "`magnetics/rogowski_coil({i_rogowski_coil})/position({i_position})` ({rogowski_coil_name}): r = {r} and z = {z} metre; r must \
                     be positive, and both finite"
                ));
            }
        }

        let gaps: &Vec<MagneticsRogowskiGap> = &rogowski_coil.gap;
        check_names(&format!("magnetics/rogowski_coil({i_rogowski_coil})/gap"), &rogowski_coil.gap(..).name.to_vec())?;
        let n_gap: usize = gaps.len();
        for i_gap in 0..n_gap {
            let gap_name: &str = &gaps[i_gap].name;
            let first_point: &Rz0dStatic = &gaps[i_gap].position.first_point;
            let second_point: &Rz0dStatic = &gaps[i_gap].position.second_point;
            let is_usable_gap: bool = first_point.r > 0.0
                && first_point.r.is_finite()
                && first_point.z.is_finite()
                && second_point.r > 0.0
                && second_point.r.is_finite()
                && second_point.z.is_finite();
            if !is_usable_gap {
                return Err(format!(
                    "`magnetics/rogowski_coil({i_rogowski_coil})/gap({i_gap})/position` ({rogowski_coil_name}, {gap_name}): it runs from (r, z) = \
                     ({}, {}) to ({}, {}) metre; r must be positive, and both finite",
                    first_point.r, first_point.z, second_point.r, second_point.z
                ));
            }

            // A gap with no length would leave nothing out of the winding
            if first_point.r == second_point.r && first_point.z == second_point.z {
                return Err(format!(
                    "`magnetics/rogowski_coil({i_rogowski_coil})/gap({i_gap})/position` ({rogowski_coil_name}, {gap_name}): it starts and ends at \
                     (r, z) = ({}, {}) metre, so has no length",
                    first_point.r, first_point.z
                ));
            }
        }
    }

    Ok(())
}

/// Check that the poloidal field probes, the flux loops, the Rogowski coils, the plasma currents and the diamagnetic fluxes can be read as
/// their measurements are copied into the Equilibrium IDS: each probe, flux loop and Rogowski coil has a name of its own, and every
/// measurement has at least one time, and one value per time, so that it can be interpolated onto the reconstruction times.
///
/// # Errors
/// The first sensor which cannot be read, and why
pub fn check_magnetics_ids_signals(magnetics: &MagneticsIds) -> Result<(), String> {
    let b_field_pol_probes: &Vec<MagneticsBpolProbe> = &magnetics.b_field_pol_probe;
    check_names("magnetics/b_field_pol_probe", &magnetics.b_field_pol_probe(..).name.to_vec())?;
    let n_b_field_pol_probe: usize = b_field_pol_probes.len();
    for i_b_field_pol_probe in 0..n_b_field_pol_probe {
        check_signal(
            &format!("magnetics/b_field_pol_probe({i_b_field_pol_probe})/field"),
            &b_field_pol_probes[i_b_field_pol_probe].name,
            &b_field_pol_probes[i_b_field_pol_probe].field.time,
            &b_field_pol_probes[i_b_field_pol_probe].field.data,
        )?;
    }

    let flux_loops: &Vec<MagneticsFluxLoop> = &magnetics.flux_loop;
    check_names("magnetics/flux_loop", &magnetics.flux_loop(..).name.to_vec())?;
    let n_flux_loop: usize = flux_loops.len();
    for i_flux_loop in 0..n_flux_loop {
        check_signal(
            &format!("magnetics/flux_loop({i_flux_loop})/flux"),
            &flux_loops[i_flux_loop].name,
            &flux_loops[i_flux_loop].flux.time,
            &flux_loops[i_flux_loop].flux.data,
        )?;
    }

    let rogowski_coils: &Vec<MagneticsRogowski> = &magnetics.rogowski_coil;
    check_names("magnetics/rogowski_coil", &magnetics.rogowski_coil(..).name.to_vec())?;
    let n_rogowski_coil: usize = rogowski_coils.len();
    for i_rogowski_coil in 0..n_rogowski_coil {
        check_signal(
            &format!("magnetics/rogowski_coil({i_rogowski_coil})/current"),
            &rogowski_coils[i_rogowski_coil].name,
            &rogowski_coils[i_rogowski_coil].current.time,
            &rogowski_coils[i_rogowski_coil].current.data,
        )?;
    }

    for (method_path, methods) in [("magnetics/ip", &magnetics.ip), ("magnetics/diamagnetic_flux", &magnetics.diamagnetic_flux)] {
        let n_method: usize = methods.len();
        for i_method in 0..n_method {
            let method: &MagneticsMethodDistinct = &methods[i_method];
            check_signal(&format!("{method_path}({i_method})"), &method.method_name, &method.time, &method.data)?;
        }
    }

    Ok(())
}

/// Check that the constraints at points which can move, `isoflux`, `isoflux_boundary` and `stationary_point`, can be read as they are
/// interpolated onto the reconstruction times: each has a name of its own, and a time trace which `check_time_trace` accepts.
///
/// # Errors
/// The first constraint which cannot be read, and why
pub fn check_magnetics_ids_moving_points(magnetics: &MagneticsIds) -> Result<(), String> {
    let isofluxes: &Vec<MagneticsIsoflux> = &magnetics.isoflux;
    check_names("magnetics/isoflux", &magnetics.isoflux(..).name.to_vec())?;
    let n_isoflux: usize = isofluxes.len();
    for i_isoflux in 0..n_isoflux {
        let isoflux: &MagneticsIsoflux = &isofluxes[i_isoflux];
        check_time_trace(
            &format!("`magnetics/isoflux({i_isoflux})` ({})", isoflux.name),
            &isoflux.time,
            &[
                ("position_1", &isoflux.position_1.r, &isoflux.position_1.z),
                ("position_2", &isoflux.position_2.r, &isoflux.position_2.z),
            ],
            &isoflux.validity_timed,
        )?;
    }

    let isoflux_boundaries: &Vec<MagneticsIsofluxBoundary> = &magnetics.isoflux_boundary;
    check_names("magnetics/isoflux_boundary", &magnetics.isoflux_boundary(..).name.to_vec())?;
    let n_isoflux_boundary: usize = isoflux_boundaries.len();
    for i_isoflux_boundary in 0..n_isoflux_boundary {
        let isoflux_boundary: &MagneticsIsofluxBoundary = &isoflux_boundaries[i_isoflux_boundary];
        check_time_trace(
            &format!("`magnetics/isoflux_boundary({i_isoflux_boundary})` ({})", isoflux_boundary.name),
            &isoflux_boundary.time,
            &[("position", &isoflux_boundary.position.r, &isoflux_boundary.position.z)],
            &isoflux_boundary.validity_timed,
        )?;
    }

    let stationary_points: &Vec<MagneticsStationaryPoint> = &magnetics.stationary_point;
    check_names("magnetics/stationary_point", &magnetics.stationary_point(..).name.to_vec())?;
    let n_stationary_point: usize = stationary_points.len();
    for i_stationary_point in 0..n_stationary_point {
        let stationary_point: &MagneticsStationaryPoint = &stationary_points[i_stationary_point];
        check_time_trace(
            &format!("`magnetics/stationary_point({i_stationary_point})` ({})", stationary_point.name),
            &stationary_point.time,
            &[("position", &stationary_point.position.r, &stationary_point.position.z)],
            &stationary_point.validity_timed,
        )?;
    }

    Ok(())
}

/// Check that each sensor, or constraint, of one kind has a name, and one of its own: the fit settings, the Equilibrium IDS's constraints
/// and the Greens tables find it by its name, and the data dictionary asks for the name to be "unique for a given device".
///
/// # Arguments
/// * `path` - where they are, for the errors, e.g. "magnetics/b_field_pol_probe"
/// * `names` - each one's name, in order
///
/// # Errors
/// A name is empty, or is an earlier one's
fn check_names(path: &str, names: &[String]) -> Result<(), String> {
    let n_name: usize = names.len();
    for i_name in 0..n_name {
        if names[i_name].is_empty() {
            return Err(format!("`{path}({i_name})/name` is empty; it needs a short identifier"));
        }
        for j_name in 0..i_name {
            if names[j_name] == names[i_name] {
                return Err(format!(
                    "`{path}({i_name})` ({}): its name is already that of `{path}({j_name})`",
                    names[i_name]
                ));
            }
        }
    }

    Ok(())
}

/// Check that a sensor's measurement has at least one time, and one value per time, so that it can be interpolated.
///
/// # Arguments
/// * `path` - where the measurement is, for the errors, e.g. "magnetics/flux_loop(0)/flux"
/// * `name` - the sensor's name, or the method's, for the errors
/// * `time` - the measurement's timebase [second]
/// * `data` - the measurement at each time
///
/// # Errors
/// It does not
fn check_signal(path: &str, name: &str, time: &Array1<f64>, data: &Array1<f64>) -> Result<(), String> {
    if time.is_empty() {
        return Err(format!("`{path}` ({name}): `time` is empty; the measurement needs at least one time"));
    }
    if time.len() != data.len() {
        return Err(format!(
            "`{path}` ({name}): `time` has {} point(s) but `data` has {}; a measurement needs one value per time",
            time.len(),
            data.len()
        ));
    }

    Ok(())
}

/// Check the time trace of a constraint at points which can move, so that it can be interpolated onto the reconstruction times.
///
/// # Arguments
/// * `constraint` - where the constraint is, and its name, for the errors, e.g. "`magnetics/isoflux(0)` (ISOFLUX01)"
/// * `time` - the constraint's timebase [second]
/// * `points` - each point's name, for the errors, e.g. "position_1", and its major radius and height at each time [metre]
/// * `validity_timed` - the validity at each time; empty when every time is valid
///
/// # Errors
/// An empty timebase, one which is not finite and increasing, a point or `validity_timed` without one value per time, or a major radius
/// which is finite but not positive. A NaN is allowed: the point is not known at that time, which is not fitted.
fn check_time_trace(constraint: &str, time: &Array1<f64>, points: &[(&str, &Array1<f64>, &Array1<f64>)], validity_timed: &Array1<i32>) -> Result<(), String> {
    let n_time: usize = time.len();
    if n_time == 0 {
        return Err(format!("{constraint}: `time` is empty; the point needs at least one time"));
    }
    for i_time in 0..n_time {
        if !time[i_time].is_finite() {
            return Err(format!("{constraint}: `time[{i_time}]` is {}; every time must be finite", time[i_time]));
        }
        if i_time > 0 && time[i_time] <= time[i_time - 1] {
            return Err(format!(
                "{constraint}: `time` is not increasing at index {i_time}: {} follows {}",
                time[i_time],
                time[i_time - 1]
            ));
        }
    }

    for (point_name, point_r, point_z) in points {
        for (coordinate_name, coordinate) in [("r", point_r), ("z", point_z)] {
            if coordinate.len() != n_time {
                return Err(format!(
                    "{constraint}: `time` has {n_time} point(s) but `{point_name}/{coordinate_name}` has {}; a point needs one value per time",
                    coordinate.len()
                ));
            }
        }
        // `Greens` needs a positive major radius
        for i_time in 0..n_time {
            if point_r[i_time].is_finite() && point_r[i_time] <= 0.0 {
                return Err(format!(
                    "{constraint}: `{point_name}/r[{i_time}]` = {} metre; a major radius must be positive, or NaN where the point is not known",
                    point_r[i_time]
                ));
            }
        }
    }

    if !validity_timed.is_empty() && validity_timed.len() != n_time {
        return Err(format!(
            "{constraint}: `time` has {n_time} point(s) but `validity_timed` has {}; it needs one value per time, or none when every time is valid",
            validity_timed.len()
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use imas::ids::magnetics::{IdentifierStatic, LineOfSight2pointsRz, MagneticsPositionDynamic, Rphiz0dStatic, SignalFlt1dValidity};
    use ndarray::array;

    /// A measurement of `value` at the times 0 and 1 second
    fn signal(value: f64) -> SignalFlt1dValidity {
        SignalFlt1dValidity {
            data: array![value, value],
            time: array![0.0, 1.0],
            ..Default::default()
        }
    }

    /// A point in the poloidal plane, at `r` and `z` [metre]
    fn rphiz(r: f64, z: f64) -> Rphiz0dStatic {
        Rphiz0dStatic { r, z, ..Default::default() }
    }

    /// A Magnetics IDS which can be read: a probe, a flux loop, a Rogowski coil with a gap, a plasma current, a diamagnetic flux, and one
    /// of each constraint at points which can move
    fn magnetics_which_can_be_read() -> MagneticsIds {
        MagneticsIds {
            b_field_pol_probe: vec![MagneticsBpolProbe {
                name: "P101".to_string(),
                position: rphiz(0.2, 0.5),
                poloidal_angle: 1.5,
                field: signal(0.1),
                ..Default::default()
            }],
            flux_loop: vec![MagneticsFluxLoop {
                name: "L001".to_string(),
                r#type: IdentifierStatic {
                    name: "poloidal_flux".to_string(),
                    index: 1,
                    description: "Poloidal flux loop".to_string(),
                },
                position: vec![rphiz(0.9, 0.0)],
                flux: signal(-0.2),
                ..Default::default()
            }],
            rogowski_coil: vec![MagneticsRogowski {
                name: "INIVC000".to_string(),
                position: vec![rphiz(0.2, -0.8), rphiz(0.2, 0.8), rphiz(0.9, 0.8), rphiz(0.9, -0.8)],
                gap: vec![MagneticsRogowskiGap {
                    name: "GAP00".to_string(),
                    position: LineOfSight2pointsRz {
                        first_point: Rz0dStatic { r: 0.9, z: 0.1 },
                        second_point: Rz0dStatic { r: 0.9, z: -0.1 },
                    },
                }],
                current: signal(3.0e5),
                ..Default::default()
            }],
            ip: vec![MagneticsMethodDistinct {
                method_name: "ROGOWSKI".to_string(),
                data: array![3.0e5],
                time: array![0.5],
            }],
            diamagnetic_flux: vec![MagneticsMethodDistinct {
                method_name: "DIALOOP".to_string(),
                data: array![1.0e-3],
                time: array![0.5],
            }],
            isoflux: vec![MagneticsIsoflux {
                name: "ISOFLUX01".to_string(),
                position_1: MagneticsPositionDynamic {
                    r: array![0.3, f64::NAN],
                    z: array![0.0, 0.0],
                },
                position_2: MagneticsPositionDynamic {
                    r: array![0.7, 0.7],
                    z: array![0.0, 0.0],
                },
                validity_timed: array![0, -2],
                time: array![0.0, 1.0],
                ..Default::default()
            }],
            isoflux_boundary: vec![MagneticsIsofluxBoundary {
                name: "OUTER_STRIKE_POINT".to_string(),
                position: MagneticsPositionDynamic {
                    r: array![0.7],
                    z: array![-0.7],
                },
                time: array![0.5],
                ..Default::default()
            }],
            stationary_point: vec![MagneticsStationaryPoint {
                name: "MAGNETIC_AXIS".to_string(),
                position: MagneticsPositionDynamic {
                    r: array![0.5],
                    z: array![0.0],
                },
                time: array![0.5],
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// The error of a check, which must fail
    fn error_of(result: Result<(), String>) -> String {
        result.expect_err("the Magnetics IDS cannot be read")
    }

    /// A Magnetics IDS which cannot be read, made by spoiling `magnetics_which_can_be_read`
    struct SpoiltMagnetics {
        /// Where the check's error must say the problem is, e.g. "`magnetics/b_field_pol_probe(0)/position` (P101)"
        expected_path: &'static str,
        /// Spoils a Magnetics IDS which can be read
        spoil: fn(&mut MagneticsIds),
    }

    /// Check that `check` rejects each of `cases`, with an error saying where the problem is
    fn assert_each_is_an_error_saying_where(cases: &[SpoiltMagnetics], check: fn(&MagneticsIds) -> Result<(), String>) {
        for case in cases {
            let mut magnetics: MagneticsIds = magnetics_which_can_be_read();
            (case.spoil)(&mut magnetics);
            let error: String = error_of(check(&magnetics));
            assert!(error.contains(case.expected_path), "{} is not in: {error}", case.expected_path);
        }
    }

    #[test]
    fn magnetic_sensors_which_can_be_read_pass_every_check() {
        let magnetics: MagneticsIds = magnetics_which_can_be_read();

        assert_eq!(check_magnetics_ids_geometry(&magnetics), Ok(()));
        assert_eq!(check_magnetics_ids_signals(&magnetics), Ok(()));
        assert_eq!(check_magnetics_ids_moving_points(&magnetics), Ok(()));
        assert_eq!(check_magnetics_ids_geometry(&MagneticsIds::default()), Ok(()));
        assert_eq!(check_magnetics_ids_signals(&MagneticsIds::default()), Ok(()));
        assert_eq!(check_magnetics_ids_moving_points(&MagneticsIds::default()), Ok(()));
    }

    #[test]
    fn sensors_without_measurements_have_geometry_which_can_be_read() {
        // As `GuazzottoFreidberg.get_sensor_values` is given them, to fill in their measurements
        let mut magnetics: MagneticsIds = magnetics_which_can_be_read();
        magnetics.b_field_pol_probe[0].field = SignalFlt1dValidity::default();
        magnetics.flux_loop[0].flux = SignalFlt1dValidity::default();

        assert_eq!(check_magnetics_ids_geometry(&magnetics), Ok(()));
        assert!(error_of(check_magnetics_ids_signals(&magnetics)).contains("`magnetics/b_field_pol_probe(0)/field` (P101)"));
    }

    #[test]
    fn sensors_whose_geometry_cannot_be_read_are_an_error_saying_where() {
        let cases: Vec<SpoiltMagnetics> = vec![
            SpoiltMagnetics {
                expected_path: "`magnetics/b_field_pol_probe(0)/name`",
                spoil: |magnetics: &mut MagneticsIds| magnetics.b_field_pol_probe[0].name.clear(),
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/b_field_pol_probe(1)` (P101)",
                spoil: |magnetics: &mut MagneticsIds| {
                    let probe: MagneticsBpolProbe = magnetics.b_field_pol_probe[0].clone();
                    magnetics.b_field_pol_probe.push(probe);
                },
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/b_field_pol_probe(0)/position` (P101)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.b_field_pol_probe[0].position.r = 0.0,
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/b_field_pol_probe(0)/poloidal_angle` (P101)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.b_field_pol_probe[0].poloidal_angle = f64::NAN,
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/flux_loop(0)/type/index` (L001)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.flux_loop[0].r#type.index = 2,
            },
            // No position, or more than one
            SpoiltMagnetics {
                expected_path: "`magnetics/flux_loop(0)/position` (L001)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.flux_loop[0].position.clear(),
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/flux_loop(0)/position` (L001)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.flux_loop[0].position.push(rphiz(1.0, 0.0)),
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/flux_loop(0)/position(0)` (L001)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.flux_loop[0].position[0].z = f64::NAN,
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/rogowski_coil(0)/position` (INIVC000)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.rogowski_coil[0].position.truncate(2),
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/rogowski_coil(0)/position(2)` (INIVC000)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.rogowski_coil[0].position[2].r = -0.9,
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/rogowski_coil(0)/gap(0)/name`",
                spoil: |magnetics: &mut MagneticsIds| magnetics.rogowski_coil[0].gap[0].name.clear(),
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/rogowski_coil(0)/gap(1)` (GAP00)",
                spoil: |magnetics: &mut MagneticsIds| {
                    let gap: MagneticsRogowskiGap = magnetics.rogowski_coil[0].gap[0].clone();
                    magnetics.rogowski_coil[0].gap.push(gap);
                },
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/rogowski_coil(0)/gap(0)/position` (INIVC000, GAP00)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.rogowski_coil[0].gap[0].position.second_point.r = f64::NAN,
            },
            // A gap of no length
            SpoiltMagnetics {
                expected_path: "`magnetics/rogowski_coil(0)/gap(0)/position` (INIVC000, GAP00)",
                spoil: |magnetics: &mut MagneticsIds| {
                    magnetics.rogowski_coil[0].gap[0].position.second_point = magnetics.rogowski_coil[0].gap[0].position.first_point.clone();
                },
            },
        ];

        assert_each_is_an_error_saying_where(&cases, check_magnetics_ids_geometry);
    }

    #[test]
    fn sensors_whose_measurements_cannot_be_read_are_an_error_saying_where() {
        let cases: Vec<SpoiltMagnetics> = vec![
            SpoiltMagnetics {
                expected_path: "`magnetics/flux_loop(1)` (L001)",
                spoil: |magnetics: &mut MagneticsIds| {
                    let flux_loop: MagneticsFluxLoop = magnetics.flux_loop[0].clone();
                    magnetics.flux_loop.push(flux_loop);
                },
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/b_field_pol_probe(0)/field` (P101)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.b_field_pol_probe[0].field.time = Array1::zeros(0),
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/flux_loop(0)/flux` (L001)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.flux_loop[0].flux.data = array![1.0],
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/rogowski_coil(0)/current` (INIVC000)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.rogowski_coil[0].current.data = array![1.0, 2.0, 3.0],
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/ip(0)` (ROGOWSKI)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.ip[0].time = Array1::zeros(0),
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/diamagnetic_flux(0)` (DIALOOP)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.diamagnetic_flux[0].data = Array1::zeros(0),
            },
        ];

        assert_each_is_an_error_saying_where(&cases, check_magnetics_ids_signals);
    }

    #[test]
    fn constraints_at_points_which_can_move_which_cannot_be_read_are_an_error_saying_where() {
        let cases: Vec<SpoiltMagnetics> = vec![
            SpoiltMagnetics {
                expected_path: "`magnetics/isoflux(0)/name`",
                spoil: |magnetics: &mut MagneticsIds| magnetics.isoflux[0].name.clear(),
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/isoflux_boundary(1)` (OUTER_STRIKE_POINT)",
                spoil: |magnetics: &mut MagneticsIds| {
                    let isoflux_boundary: MagneticsIsofluxBoundary = magnetics.isoflux_boundary[0].clone();
                    magnetics.isoflux_boundary.push(isoflux_boundary);
                },
            },
            // Times which are empty, not increasing, or not finite
            SpoiltMagnetics {
                expected_path: "`magnetics/stationary_point(0)` (MAGNETIC_AXIS)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.stationary_point[0].time = Array1::zeros(0),
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/isoflux(0)` (ISOFLUX01)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.isoflux[0].time = array![1.0, 0.0],
            },
            SpoiltMagnetics {
                expected_path: "`magnetics/isoflux(0)` (ISOFLUX01)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.isoflux[0].time = array![0.0, f64::NAN],
            },
            // A point without one value per time
            SpoiltMagnetics {
                expected_path: "`magnetics/isoflux(0)` (ISOFLUX01)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.isoflux[0].position_2.z = array![0.0],
            },
            // A major radius which is not positive
            SpoiltMagnetics {
                expected_path: "`magnetics/isoflux_boundary(0)` (OUTER_STRIKE_POINT)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.isoflux_boundary[0].position.r = array![-0.7],
            },
            // `validity_timed` without one value per time
            SpoiltMagnetics {
                expected_path: "`magnetics/isoflux(0)` (ISOFLUX01)",
                spoil: |magnetics: &mut MagneticsIds| magnetics.isoflux[0].validity_timed = array![0],
            },
        ];

        assert_each_is_an_error_saying_where(&cases, check_magnetics_ids_moving_points);
    }
}
