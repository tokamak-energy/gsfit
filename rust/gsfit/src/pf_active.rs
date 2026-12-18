//! The machine's active poloidal field (PF) coils, as GSFit reads them from an IMAS `pf_active` IDS, as a database reader's
//! `setup_pf_active` makes it.
//!
//! For each coil, `coil(i1)`, GSFit reads:
//! * `name` - which the Greens tables and the equilibrium's PF coil currents name it by, so it has to be unique
//! * `element(i2)/geometry/rectangle/r`, `z`, `width` and `height` - one element per filament, with
//!   `element(i2)/geometry/geometry_type` = 2, a rectangle
//! * `current` - the current per turn, on the experimental timebase
//! * `voltage` - only when the coil's voltage is prescribed
//!
//! # Turns
//!
//! The data dictionary gives `coil(i1)/current` for one turn, "to be multiplied by the number of turns to obtain the generated magnetic
//! field". GSFit takes every filament as one turn, so every filament carries the whole of `coil(i1)/current`, and
//! `element(i2)/turns_with_sign` is not read.
//!
//! # Sign
//!
//! `coil(i1)/current` is signed: the data dictionary reads "Positive when the current flows counter-clockwise in the coil when viewed from
//! above".
//!
//! # Prescribed current or voltage
//!
//! A coil's current is prescribed, unless the coil has a voltage, `coil(i1)/voltage`, in which case `CircuitEquations.solve` calculates its
//! current. `GradShafranov.copy_from_pf_active_ids` copies each coil's current onto every time-slice of the Equilibrium IDS, as
//! `constraints/pf_current(i1)`, interpolated onto the reconstruction times.
//!
//! The circuits (`pf_active/circuit`) and supplies (`pf_active/supply`) are not read: a power supply which feeds several coils in series is
//! described by giving each coil its current.
//!
//! `check_pf_active_ids` checks the PF coils where they are read: by `GradShafranov.copy_from_pf_active_ids`, `GradShafranov.greens_with_pf_active`
//! and `GradShafranov.greens_with_magnetics`, by `CircuitEquations`, and by `GuazzottoFreidberg.get_sensor_values`.

use imas::ids::pf_active::{PfActive as PfActiveIds, PfCoils, PfCoilsElements, RectangleStatic};

/// Check that the PF coils can be read: each has a name of its own, at least one element, and a current with one value for each time, and
/// a voltage, when it has one, with one value for each time too; and each element is a rectangle, as the Greens functions take it, at a
/// positive major radius, of a positive width and height, and at a finite height.
///
/// # Errors
/// The first PF coil, or element, which cannot be read, and why
pub fn check_pf_active_ids(pf_active: &PfActiveIds) -> Result<(), String> {
    let pf_active_coils: &Vec<PfCoils> = &pf_active.coil;
    let n_coil: usize = pf_active_coils.len();
    for i_coil in 0..n_coil {
        let coil_name: &str = &pf_active_coils[i_coil].name;
        if coil_name.is_empty() {
            return Err(format!("`pf_active/coil({i_coil})/name` is empty; a PF coil needs a short identifier"));
        }

        // The data dictionary asks for the name to be "unique for a given device", and the Greens tables and the equilibrium's PF coil currents
        // are named by it
        for j_coil in 0..i_coil {
            if pf_active_coils[j_coil].name == coil_name {
                return Err(format!(
                    "`pf_active/coil({i_coil})` ({coil_name}): a PF coil with this name already exists, at `pf_active/coil({j_coil})`"
                ));
            }
        }

        let elements: &Vec<PfCoilsElements> = &pf_active_coils[i_coil].element;
        let n_element: usize = elements.len();
        if n_element == 0 {
            return Err(format!(
                "`pf_active/coil({i_coil})/element` ({coil_name}) is empty; a PF coil needs at least one filament"
            ));
        }

        for i_element in 0..n_element {
            let geometry_type: i32 = elements[i_element].geometry.geometry_type;
            if geometry_type != 2 {
                return Err(format!(
                    "`pf_active/coil({i_coil})/element({i_element})/geometry/geometry_type` ({coil_name}) is {geometry_type}, but GSFit reads each \
                     element as a rectangle, 2"
                ));
            }

            // The Greens functions need every filament at a positive radius, and of a positive size
            let rectangle: &RectangleStatic = &elements[i_element].geometry.rectangle;
            let is_usable_filament: bool = rectangle.r > 0.0
                && rectangle.r.is_finite()
                && rectangle.z.is_finite()
                && rectangle.width > 0.0
                && rectangle.width.is_finite()
                && rectangle.height > 0.0
                && rectangle.height.is_finite();
            if !is_usable_filament {
                return Err(format!(
                    "`pf_active/coil({i_coil})/element({i_element})/geometry/rectangle` ({coil_name}): r = {}, z = {}, width = {} and height = {} \
                     metre; r, width and height must be positive, and all of them finite",
                    rectangle.r, rectangle.z, rectangle.width, rectangle.height
                ));
            }
        }

        let n_current_time: usize = pf_active_coils[i_coil].current.time.len();
        let n_current_data: usize = pf_active_coils[i_coil].current.data.len();
        if n_current_time != n_current_data || n_current_time == 0 {
            return Err(format!(
                "`pf_active/coil({i_coil})/current` ({coil_name}): `time` has {n_current_time} point(s) and `data` has {n_current_data}; a PF coil \
                 needs a current, with one value for each time"
            ));
        }

        // A coil without a voltage has its current prescribed
        let n_voltage_time: usize = pf_active_coils[i_coil].voltage.time.len();
        let n_voltage_data: usize = pf_active_coils[i_coil].voltage.data.len();
        if n_voltage_time != n_voltage_data {
            return Err(format!(
                "`pf_active/coil({i_coil})/voltage` ({coil_name}): `time` has {n_voltage_time} point(s) but `data` has {n_voltage_data}; a voltage \
                 needs one value for each time"
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use imas::ids::pf_active::{Outline2dGeometryStatic, SignalFlt1d};
    use ndarray::Array1;

    /// A PF coil called `name`, of two square filaments, 3 centimetres across, with a current at two times
    fn coil_of_two_filaments(name: &str) -> PfCoils {
        let element_r: [f64; 2] = [0.90, 0.93];
        let n_element: usize = element_r.len();
        let mut elements: Vec<PfCoilsElements> = Vec::with_capacity(n_element);
        for i_element in 0..n_element {
            elements.push(PfCoilsElements {
                turns_with_sign: 1.0,
                geometry: Outline2dGeometryStatic {
                    geometry_type: 2, // rectangle
                    rectangle: RectangleStatic {
                        r: element_r[i_element],
                        z: 0.8,
                        width: 0.03,
                        height: 0.03,
                    },
                    ..Default::default()
                },
                ..Default::default()
            });
        }

        PfCoils {
            name: name.to_string(),
            element: elements,
            current: SignalFlt1d {
                data: Array1::from_vec(vec![1.0e3, 2.0e3]),
                time: Array1::from_vec(vec![0.0, 1.0]),
            },
            ..Default::default()
        }
    }

    /// PF coils called `names`, each of `coil_of_two_filaments`
    fn pf_active_with_coils(names: &[&str]) -> PfActiveIds {
        let mut pf_active_coils: Vec<PfCoils> = Vec::with_capacity(names.len());
        for name in names {
            pf_active_coils.push(coil_of_two_filaments(name));
        }

        PfActiveIds {
            coil: pf_active_coils,
            ..Default::default()
        }
    }

    #[test]
    fn pf_coils_which_can_be_read_pass_the_check() {
        assert_eq!(check_pf_active_ids(&pf_active_with_coils(&["BVL", "DIV"])), Ok(()));

        // A coil with its voltage prescribed
        let mut pf_active_with_voltage: PfActiveIds = pf_active_with_coils(&["BVL"]);
        pf_active_with_voltage.coil[0].voltage = SignalFlt1d {
            data: Array1::from_vec(vec![0.0, 10.0]),
            time: Array1::from_vec(vec![0.0, 1.0]),
        };
        assert_eq!(check_pf_active_ids(&pf_active_with_voltage), Ok(()));
    }

    #[test]
    fn a_pf_coil_which_cannot_be_read_is_an_error_naming_it() {
        // A repeated name, named by the earlier coil
        let repeated_name: Result<(), String> = check_pf_active_ids(&pf_active_with_coils(&["BVL", "DIV", "BVL"]));
        assert!(
            repeated_name.clone().expect_err("BVL is repeated").contains("`pf_active/coil(0)`"),
            "{repeated_name:?}"
        );

        // No name
        assert!(check_pf_active_ids(&pf_active_with_coils(&[""])).is_err());

        // No elements
        let mut pf_active_without_elements: PfActiveIds = pf_active_with_coils(&["BVL"]);
        pf_active_without_elements.coil[0].element.clear();
        assert!(check_pf_active_ids(&pf_active_without_elements).is_err());

        // An element which is not a rectangle, named by its coil and its position
        let mut pf_active_with_oblique: PfActiveIds = pf_active_with_coils(&["BVL", "DIV"]);
        pf_active_with_oblique.coil[1].element[1].geometry.geometry_type = 3;
        let oblique: Result<(), String> = check_pf_active_ids(&pf_active_with_oblique);
        assert!(
            oblique
                .clone()
                .expect_err("element 1 is an oblique")
                .contains("`pf_active/coil(1)/element(1)/geometry/geometry_type`"),
            "{oblique:?}"
        );

        // No current
        let mut pf_active_without_current: PfActiveIds = pf_active_with_coils(&["BVL"]);
        pf_active_without_current.coil[0].current = SignalFlt1d::default();
        assert!(check_pf_active_ids(&pf_active_without_current).is_err());

        // A current without one value for each time
        let mut pf_active_with_unequal_current: PfActiveIds = pf_active_with_coils(&["BVL"]);
        pf_active_with_unequal_current.coil[0].current.data = Array1::from_vec(vec![1.0e3]);
        assert!(check_pf_active_ids(&pf_active_with_unequal_current).is_err());

        // A voltage without one value for each time
        let mut pf_active_with_unequal_voltage: PfActiveIds = pf_active_with_coils(&["BVL"]);
        pf_active_with_unequal_voltage.coil[0].voltage = SignalFlt1d {
            data: Array1::from_vec(vec![10.0]),
            time: Array1::from_vec(vec![0.0, 1.0]),
        };
        assert!(check_pf_active_ids(&pf_active_with_unequal_voltage).is_err());
    }

    #[test]
    fn a_filament_which_the_greens_functions_cannot_take_is_an_error() {
        let unusable_rectangles: Vec<RectangleStatic> = vec![
            // On the axis
            RectangleStatic {
                r: 0.0,
                ..coil_of_two_filaments("BVL").element[0].geometry.rectangle.clone()
            },
            // Of no width
            RectangleStatic {
                width: 0.0,
                ..coil_of_two_filaments("BVL").element[0].geometry.rectangle.clone()
            },
            // Unset, NaN, as the data dictionary's empty value
            RectangleStatic {
                height: f64::NAN,
                ..coil_of_two_filaments("BVL").element[0].geometry.rectangle.clone()
            },
            // Not at a finite height
            RectangleStatic {
                z: f64::INFINITY,
                ..coil_of_two_filaments("BVL").element[0].geometry.rectangle.clone()
            },
        ];
        let n_case: usize = unusable_rectangles.len();
        for i_case in 0..n_case {
            let mut pf_active: PfActiveIds = pf_active_with_coils(&["BVL"]);
            pf_active.coil[0].element[1].geometry.rectangle = unusable_rectangles[i_case].clone();

            assert!(check_pf_active_ids(&pf_active).is_err(), "{:?}", unusable_rectangles[i_case]);
        }
    }
}
