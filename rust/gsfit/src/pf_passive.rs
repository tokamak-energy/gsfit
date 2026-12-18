//! The machine's passive conductors, e.g. the vacuum vessel, the passive plates and the PF coil cases, as GSFit reads them from an IMAS
//! `pf_passive` IDS, as a database reader's `setup_pf_passive` makes it.
//!
//! For each passive conductor, `loop(i1)`, GSFit reads:
//! * `name` - which the equilibrium's fit settings, `equilibrium/pf_passive_dof.xml`, find it by, so it has to be unique
//! * `resistivity` - for the eigenmodes of its current and for the circuit equations, [ohm * metre]
//! * `element(i2)/geometry/oblique/r`, `z`, `length_alpha`, `length_beta`, `alpha` and `beta` - one element per filament, with
//!   `element(i2)/geometry/geometry_type` = 3, oblique (a parallelogram)
//!
//! Each element's area is calculated from its geometry wherever it is needed, as the Greens functions take the geometry, so
//! `element(i2)/area` is not read.
//!
//! # Geometry
//!
//! The data dictionary describes a parallelogram from one of its corners, the reference point `oblique/r` and `z`. One side,
//! `length_alpha` long, leaves it at angle `alpha` counter-clockwise from the R axis; the other, `length_beta` long, leaves it at
//! angle `beta` counter-clockwise from the Z axis. The database readers convert into this.
//!
//! # Machine data only
//!
//! These are the conductors themselves, whichever code made the IDS. What the reconstruction fits their currents with is not: it is
//! the equilibrium's, from its fit settings, which say which passive conductors to fit, found here by their `name`, and how.
//! `GradShafranov.copy_from_pf_passive_ids` makes their degrees of freedom from these conductors' filaments.
//!
//! `check_pf_passive_ids` checks the passive conductors where they are read: by `GradShafranov.copy_from_pf_passive_ids`,
//! `GradShafranov.greens_with_pf_passive` and `GradShafranov.greens_with_magnetics`, and by `CircuitEquations`.

use imas::ids::pf_passive::{ObliqueStatic, PfCoilsElements, PfPassive as PfPassiveIds, PfPassiveLoops};

/// The position in `pf_passive/loop` of the passive conductor named `loop_name`.
///
/// # Errors
/// There is no passive conductor with this name
pub fn i_loop_named(pf_passive: &PfPassiveIds, loop_name: &str) -> Result<usize, String> {
    let n_loop: usize = pf_passive.r#loop.len();
    for i_loop in 0..n_loop {
        if pf_passive.r#loop[i_loop].name == loop_name {
            return Ok(i_loop);
        }
    }

    Err(format!(
        "passive conductor `{loop_name}`: there is no passive conductor with this name in `pf_passive/loop`"
    ))
}

/// Check that the passive conductors can be read: each has a name of its own and at least one element, and each element is an oblique
/// parallelogram, as the Greens functions need it, at a positive major radius, with sides of positive length, at a finite height, and
/// with finite angles.
///
/// The resistivity is checked where it is read, as fitting a passive conductor's current with a constant current density does not need it.
///
/// # Errors
/// The first passive conductor, or element, which cannot be read, and why
pub fn check_pf_passive_ids(pf_passive: &PfPassiveIds) -> Result<(), String> {
    let pf_passive_loops: &Vec<PfPassiveLoops> = &pf_passive.r#loop;
    let n_loop: usize = pf_passive_loops.len();
    for i_loop in 0..n_loop {
        let loop_name: &str = &pf_passive_loops[i_loop].name;
        if loop_name.is_empty() {
            return Err(format!(
                "`pf_passive/loop({i_loop})/name` is empty; a passive conductor needs a short identifier"
            ));
        }

        // The data dictionary asks for the name to be "unique for a given device", and the equilibrium's fit settings and the sensors find
        // each passive conductor by it
        for j_loop in 0..i_loop {
            if pf_passive_loops[j_loop].name == loop_name {
                return Err(format!(
                    "`pf_passive/loop({i_loop})` ({loop_name}): a passive conductor with this name already exists, at `pf_passive/loop({j_loop})`"
                ));
            }
        }

        let elements: &Vec<PfCoilsElements> = &pf_passive_loops[i_loop].element;
        let n_element: usize = elements.len();
        if n_element == 0 {
            return Err(format!(
                "`pf_passive/loop({i_loop})/element` ({loop_name}) is empty; a passive conductor needs at least one filament"
            ));
        }

        for i_element in 0..n_element {
            let geometry_type: i32 = elements[i_element].geometry.geometry_type;
            if geometry_type != 3 {
                return Err(format!(
                    "`pf_passive/loop({i_loop})/element({i_element})/geometry/geometry_type` ({loop_name}) is {geometry_type}, but GSFit reads each \
                     element as an oblique parallelogram, 3"
                ));
            }

            // The Greens functions need every filament at a positive radius, and of a positive size
            let oblique: &ObliqueStatic = &elements[i_element].geometry.oblique;
            let is_usable_filament: bool = oblique.r > 0.0
                && oblique.r.is_finite()
                && oblique.z.is_finite()
                && oblique.length_alpha > 0.0
                && oblique.length_alpha.is_finite()
                && oblique.length_beta > 0.0
                && oblique.length_beta.is_finite()
                && oblique.alpha.is_finite()
                && oblique.beta.is_finite();
            if !is_usable_filament {
                return Err(format!(
                    "`pf_passive/loop({i_loop})/element({i_element})/geometry/oblique` ({loop_name}): r = {}, z = {} metre, length_alpha = {}, \
                     length_beta = {} metre, alpha = {} and beta = {} radian; r and the lengths must be positive, and all of them finite",
                    oblique.r, oblique.z, oblique.length_alpha, oblique.length_beta, oblique.alpha, oblique.beta
                ));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use imas::ids::pf_passive::Outline2dGeometryStatic;

    /// A passive conductor called `name`, of four square filaments, 1 centimetre across, side by side on the midplane
    fn loop_of_four_filaments(name: &str) -> PfPassiveLoops {
        let element_r: [f64; 4] = [0.50, 0.52, 0.54, 0.56];
        let n_element: usize = element_r.len();
        let mut elements: Vec<PfCoilsElements> = Vec::with_capacity(n_element);
        for i_element in 0..n_element {
            elements.push(PfCoilsElements {
                turns_with_sign: 1.0,
                geometry: Outline2dGeometryStatic {
                    geometry_type: 3, // oblique
                    oblique: ObliqueStatic {
                        r: element_r[i_element],
                        z: 0.0,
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

        PfPassiveLoops {
            name: name.to_string(),
            resistivity: 7.4e-7,
            element: elements,
            ..Default::default()
        }
    }

    /// Passive conductors called `names`, each of `loop_of_four_filaments`
    fn pf_passive_with_loops(names: &[&str]) -> PfPassiveIds {
        let mut pf_passive_loops: Vec<PfPassiveLoops> = Vec::with_capacity(names.len());
        for name in names {
            pf_passive_loops.push(loop_of_four_filaments(name));
        }

        PfPassiveIds {
            r#loop: pf_passive_loops,
            ..Default::default()
        }
    }

    #[test]
    fn a_loop_is_found_by_its_name() {
        let pf_passive: PfPassiveIds = pf_passive_with_loops(&["PLATE", "VESSEL"]);

        assert_eq!(i_loop_named(&pf_passive, "VESSEL"), Ok(1));
        assert!(i_loop_named(&pf_passive, "IVC").is_err());
    }

    #[test]
    fn passive_conductors_which_can_be_read_pass_the_check() {
        assert_eq!(check_pf_passive_ids(&pf_passive_with_loops(&["PLATE", "VESSEL"])), Ok(()));
        // No passive conductors at all, which a machine without any has
        assert_eq!(check_pf_passive_ids(&PfPassiveIds::default()), Ok(()));
    }

    #[test]
    fn a_passive_conductor_which_cannot_be_read_is_an_error_naming_it() {
        // A repeated name, named by the earlier passive conductor
        let repeated_name: Result<(), String> = check_pf_passive_ids(&pf_passive_with_loops(&["VESSEL", "PLATE", "VESSEL"]));
        assert!(
            repeated_name.clone().expect_err("VESSEL is repeated").contains("`pf_passive/loop(0)`"),
            "{repeated_name:?}"
        );

        // No name
        assert!(check_pf_passive_ids(&pf_passive_with_loops(&[""])).is_err());

        // No elements
        let mut pf_passive_without_elements: PfPassiveIds = pf_passive_with_loops(&["VESSEL"]);
        pf_passive_without_elements.r#loop[0].element.clear();
        assert!(check_pf_passive_ids(&pf_passive_without_elements).is_err());

        // An element which is not an oblique parallelogram, named by its passive conductor and its position
        let mut pf_passive_with_rectangle: PfPassiveIds = pf_passive_with_loops(&["PLATE", "VESSEL"]);
        pf_passive_with_rectangle.r#loop[1].element[2].geometry.geometry_type = 2;
        let rectangle: Result<(), String> = check_pf_passive_ids(&pf_passive_with_rectangle);
        assert!(
            rectangle
                .clone()
                .expect_err("element 2 is a rectangle")
                .contains("`pf_passive/loop(1)/element(2)/geometry/geometry_type`"),
            "{rectangle:?}"
        );
    }

    #[test]
    fn an_element_which_the_greens_functions_cannot_take_is_an_error() {
        let unusable_obliques: Vec<ObliqueStatic> = vec![
            // On the axis
            ObliqueStatic {
                r: 0.0,
                ..loop_of_four_filaments("VESSEL").element[0].geometry.oblique.clone()
            },
            // Of no size
            ObliqueStatic {
                length_alpha: 0.0,
                ..loop_of_four_filaments("VESSEL").element[0].geometry.oblique.clone()
            },
            // Unset, NaN, as the data dictionary's empty value
            ObliqueStatic {
                length_beta: f64::NAN,
                ..loop_of_four_filaments("VESSEL").element[0].geometry.oblique.clone()
            },
            // Not at a finite height
            ObliqueStatic {
                z: f64::INFINITY,
                ..loop_of_four_filaments("VESSEL").element[0].geometry.oblique.clone()
            },
            // Not at a finite angle
            ObliqueStatic {
                beta: f64::NAN,
                ..loop_of_four_filaments("VESSEL").element[0].geometry.oblique.clone()
            },
        ];
        let n_case: usize = unusable_obliques.len();
        for i_case in 0..n_case {
            let mut pf_passive: PfPassiveIds = pf_passive_with_loops(&["VESSEL"]);
            pf_passive.r#loop[0].element[1].geometry.oblique = unusable_obliques[i_case].clone();

            assert!(check_pf_passive_ids(&pf_passive).is_err(), "{:?}", unusable_obliques[i_case]);
        }
    }
}
