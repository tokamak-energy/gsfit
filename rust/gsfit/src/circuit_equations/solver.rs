use crate::circuit_equations::circuit_equations_storage::{CircuitEquationsResults, CircuitEquationsResultsPfActive, CircuitEquationsResultsPfPassive};
use crate::greens::{Conductor, ConductorModel, Greens};
use crate::material_properties::copper_resistivity;
use crate::pf_active::check_pf_active_ids;
use crate::pf_passive::check_pf_passive_ids;
use diffsol::{DiffsolError, NalgebraMat, OdeBuilder, OdeSolverMethod, OdeSolverStopReason};
use faer::linalg::solvers::Solve;
use imas::ids::pf_active::{PfActive as PfActiveIds, PfCoils};
use imas::ids::pf_passive::{ObliqueStatic, PfPassive as PfPassiveIds, PfPassiveLoops};
use ndarray::{Array1, Array2, ArrayView1, Axis, concatenate, s};
use std::f64::consts::PI;

// Choice of ODE solver:
//
// * Explicit methods (e.g. Runge-Kutta):
//   `y(t + d_t) = y(t) + d_t * y_prime(t)`
//
// * Implicit methods (e.g. BDF):
//   `y(t + d_t) = y(t) + d_t * y_prime(t + d_t)`
//
// The important difference is that implicit methods have y(t + d_t) on the RHS, which have to be solved iteratively.
//
// Explicit methods are generally simpler and faster. But implicit methods are more stable for stiff ODEs.
//
// The BDF (Backward Differentiation Formula) method switches between BDF1, BDF2, BDF3, BDF4, and BDF5 depending on stiffness.
// It is **very** complicated to implement BDF, so we use the excellent `diffsol` crate.

#[derive(Clone, PartialEq)]
enum CurrentSourceType {
    PF,
    Alpha,
    Beta,
    Passive,
}

#[derive(Clone)]
struct StateIdentifier {
    current_source_type: CurrentSourceType,
    circuit_name: String,                  // e.g., "SOL", "BVLT", "IVC", "plasma"
    passive_filament_index: Option<usize>, // only used for passive filaments
}

/// The state-space model of the circuit equations, made once from the PF coils and the passive conductors. Only what describes it is public.
#[derive(Clone)]
pub struct CircuitEquationModel {
    state_space_matrix_a: Array2<f64>,
    state_space_matrix_b: Array2<f64>,
    pf_current_prescribed_current_interpolators: Vec<interpolation::Dim1Linear>, // I_PF_I
    pf_current_prescribed_current_derivative_interpolators: Vec<interpolation::Dim1Linear>, // d(I_PF_I)/d(t)
    /// The name of each current prescribed PF coil, in the order of the interpolators
    pf_current_prescribed_names: Vec<String>,
    /// The first time of each current prescribed PF coil's current, in the order of the interpolators [second]
    pf_current_prescribed_time_start: Vec<f64>,
    /// The last time of each current prescribed PF coil's current, in the order of the interpolators [second]
    pf_current_prescribed_time_end: Vec<f64>,
    /// The name of every PF coil, in the order of `pf_active/coil`
    pub pf_active_coil_names: Vec<String>,
    /// The name of every passive conductor, in the order of `pf_passive/loop`
    pub pf_passive_loop_names: Vec<String>,
    /// The number of elements of every passive conductor, in the order of `pf_passive/loop`
    pub pf_passive_loop_n_elements: Vec<usize>,
    n_current_prescribed: usize,
    /// The number of PF coils whose voltage is prescribed, so whose current is simulated
    pub n_voltage_prescribed: usize,
    n_plasma: usize,
    n_states: usize,
    state_identifiers: Vec<StateIdentifier>,
}

impl CircuitEquationModel {
    /// Constructor for CircuitEquationModel
    ///
    /// # Arguments
    /// * `pf_active_ids` - The PF coils, each with its current prescribed, or its voltage when it has one (`coil(i1)/voltage`)
    /// * `pf_passive_ids` - The passive conductors, whose filaments, `loop(i1)/element(i2)`, carry eddy currents
    /// * `conductor_model` - How the conductors are modelled, which the mutual inductances between the filaments are calculated with
    ///
    /// # Errors
    /// The PF coils or the passive conductors cannot be read, see `check_pf_active_ids` and `check_pf_passive_ids`, or a passive conductor's
    /// resistivity is not positive, a current prescribed PF coil's current has fewer than 2 times, or cannot be interpolated, or the self and
    /// mutual inductances cannot be calculated
    fn new(pf_active_ids: &PfActiveIds, pf_passive_ids: &PfPassiveIds, conductor_model: &ConductorModel) -> Result<Self, String> {
        check_pf_active_ids(pf_active_ids)?;
        check_pf_passive_ids(pf_passive_ids)?;

        // Find which PF coils have their current prescribed and which their voltage, by name and by position in `pf_active/coil`
        let pf_active_coils: &Vec<PfCoils> = &pf_active_ids.coil;
        let n_pf: usize = pf_active_coils.len();
        let mut pf_active_coil_names: Vec<String> = Vec::with_capacity(n_pf);
        let mut pf_current_prescribed_names: Vec<String> = Vec::new();
        let mut pf_current_prescribed_indices: Vec<usize> = Vec::new();
        let mut pf_voltage_prescribed_names: Vec<String> = Vec::new();
        let mut pf_voltage_prescribed_indices: Vec<usize> = Vec::new();
        for i_pf in 0..n_pf {
            pf_active_coil_names.push(pf_active_coils[i_pf].name.clone());
            // A coil's voltage is prescribed when it has one
            if pf_active_coils[i_pf].voltage.data.is_empty() {
                pf_current_prescribed_names.push(pf_active_coils[i_pf].name.clone());
                pf_current_prescribed_indices.push(i_pf);
            } else {
                pf_voltage_prescribed_names.push(pf_active_coils[i_pf].name.clone());
                pf_voltage_prescribed_indices.push(i_pf);
            }
        }
        let n_current_prescribed: usize = pf_current_prescribed_names.len();
        let n_voltage_prescribed: usize = pf_voltage_prescribed_names.len();

        // Collect I_PF_I and d(I_PF_I)/d(t) (current prescribed PF coils)
        let mut pf_current_prescribed_current_interpolators: Vec<interpolation::Dim1Linear> = Vec::with_capacity(n_current_prescribed);
        let mut pf_current_prescribed_current_derivative_interpolators: Vec<interpolation::Dim1Linear> = Vec::with_capacity(n_current_prescribed);
        let mut pf_current_prescribed_time_start: Vec<f64> = Vec::with_capacity(n_current_prescribed);
        let mut pf_current_prescribed_time_end: Vec<f64> = Vec::with_capacity(n_current_prescribed);
        for i_current_prescribed in 0..n_current_prescribed {
            let i_pf: usize = pf_current_prescribed_indices[i_current_prescribed];
            let pf_name: &str = &pf_active_coils[i_pf].name;
            let pf_exp_time: &Array1<f64> = &pf_active_coils[i_pf].current.time;
            let pf_exp_current: &Array1<f64> = &pf_active_coils[i_pf].current.data;

            // The derivative needs two times
            let n_time: usize = pf_exp_time.len();
            if n_time < 2 || pf_exp_current.len() != n_time {
                return Err(format!(
                    "`pf_active/coil({i_pf})/current` ({pf_name}): `time` has {n_time} point(s) and `data` has {}; a prescribed current needs at least \
                     2 times, with one value for each",
                    pf_exp_current.len()
                ));
            }

            // Construct and store the interpolator, I_PF_I
            let current_interpolator: interpolation::Dim1Linear = interpolation::Dim1Linear::new(pf_exp_time.clone(), pf_exp_current.clone())
                .map_err(|error: interpolation::Error| format!("cannot interpolate `pf_active/coil({i_pf})/current` ({pf_name}): {error:?}"))?;
            pf_current_prescribed_current_interpolators.push(current_interpolator);

            let mut pf_exp_current_derivatives: Array1<f64> = Array1::from_elem(n_time, f64::NAN);
            // Users will send in non-uniform time, when designing a waveform for the PF coils
            // Forward difference for first point
            pf_exp_current_derivatives[0] = (pf_exp_current[1] - pf_exp_current[0]) / (pf_exp_time[1] - pf_exp_time[0]);
            // Central difference for interior points
            for i_time in 1..n_time - 1 {
                pf_exp_current_derivatives[i_time] =
                    (pf_exp_current[i_time + 1] - pf_exp_current[i_time - 1]) / (pf_exp_time[i_time + 1] - pf_exp_time[i_time - 1]);
            }
            // Backward difference for last point
            let last: usize = n_time - 1;
            pf_exp_current_derivatives[last] = (pf_exp_current[last] - pf_exp_current[last - 1]) / (pf_exp_time[last] - pf_exp_time[last - 1]);

            // Construct and store the interpolator, d(I_PF_I)/d(t)
            let current_derivatives_interpolator: interpolation::Dim1Linear = interpolation::Dim1Linear::new(pf_exp_time.clone(), pf_exp_current_derivatives)
                .map_err(|error: interpolation::Error| {
                format!("cannot interpolate the derivative of `pf_active/coil({i_pf})/current` ({pf_name}): {error:?}")
            })?;
            pf_current_prescribed_current_derivative_interpolators.push(current_derivatives_interpolator);

            pf_current_prescribed_time_start.push(pf_exp_time[0]);
            pf_current_prescribed_time_end.push(pf_exp_time[last]);
        }

        // Every passive filament, in the order of `pf_passive/loop` and then of `loop(i1)/element`, with the resistivity of its passive
        // conductor. The mutual inductances take each filament as the data dictionary describes it, `element(i2)/geometry/oblique`, and so
        // do the resistances, with the area and the centroid calculated from it
        let pf_passive_loops: &Vec<PfPassiveLoops> = &pf_passive_ids.r#loop;
        let n_loop: usize = pf_passive_loops.len();
        let mut pf_passive_loop_names: Vec<String> = Vec::with_capacity(n_loop);
        let mut pf_passive_loop_n_elements: Vec<usize> = Vec::with_capacity(n_loop);
        let mut passive_oblique_r_vec: Vec<f64> = Vec::new();
        let mut passive_oblique_z_vec: Vec<f64> = Vec::new();
        let mut passive_oblique_length_alpha_vec: Vec<f64> = Vec::new();
        let mut passive_oblique_length_beta_vec: Vec<f64> = Vec::new();
        let mut passive_oblique_alpha_vec: Vec<f64> = Vec::new();
        let mut passive_oblique_beta_vec: Vec<f64> = Vec::new();
        let mut passive_resistivity_vec: Vec<f64> = Vec::new();
        for i_loop in 0..n_loop {
            let resistivity: f64 = pf_passive_loops[i_loop].resistivity;
            if !(resistivity > 0.0 && resistivity.is_finite()) {
                return Err(format!(
                    "`pf_passive/loop({i_loop})/resistivity` ({}) is {resistivity}, but the circuit equations need it positive",
                    pf_passive_loops[i_loop].name
                ));
            }

            pf_passive_loop_names.push(pf_passive_loops[i_loop].name.clone());
            let n_element: usize = pf_passive_loops[i_loop].element.len();
            pf_passive_loop_n_elements.push(n_element);
            for i_element in 0..n_element {
                let oblique: &ObliqueStatic = &pf_passive_loops[i_loop].element[i_element].geometry.oblique;
                passive_oblique_r_vec.push(oblique.r);
                passive_oblique_z_vec.push(oblique.z);
                passive_oblique_length_alpha_vec.push(oblique.length_alpha);
                passive_oblique_length_beta_vec.push(oblique.length_beta);
                passive_oblique_alpha_vec.push(oblique.alpha);
                passive_oblique_beta_vec.push(oblique.beta);
                passive_resistivity_vec.push(pf_passive_loops[i_loop].resistivity);
            }
        }
        let passive_oblique_r: Array1<f64> = Array1::from_vec(passive_oblique_r_vec);
        let passive_oblique_z: Array1<f64> = Array1::from_vec(passive_oblique_z_vec);
        let passive_oblique_length_alpha: Array1<f64> = Array1::from_vec(passive_oblique_length_alpha_vec);
        let passive_oblique_length_beta: Array1<f64> = Array1::from_vec(passive_oblique_length_beta_vec);
        let passive_oblique_alpha: Array1<f64> = Array1::from_vec(passive_oblique_alpha_vec);
        let passive_oblique_beta: Array1<f64> = Array1::from_vec(passive_oblique_beta_vec);
        let passive_resistivity: Array1<f64> = Array1::from_vec(passive_resistivity_vec);
        let n_passive_filaments: usize = passive_resistivity.len();

        // Find if we are solving for the plasma current state or not
        let n_plasma: usize = 0; // TODO: temporarily **NOT** including plasma

        // Store the variable names we are solving for
        let n_variables_solving: usize = n_voltage_prescribed + n_passive_filaments + n_current_prescribed + n_plasma;
        let mut state_identifiers: Vec<StateIdentifier> = Vec::with_capacity(n_variables_solving);
        for pf_name in &pf_voltage_prescribed_names {
            state_identifiers.push(StateIdentifier {
                current_source_type: CurrentSourceType::PF,
                circuit_name: pf_name.to_string(),
                passive_filament_index: None,
            });
        }
        for i_loop in 0..n_loop {
            let n_element: usize = pf_passive_loops[i_loop].element.len();
            for i_element in 0..n_element {
                state_identifiers.push(StateIdentifier {
                    current_source_type: CurrentSourceType::Passive,
                    circuit_name: pf_passive_loops[i_loop].name.clone(),
                    passive_filament_index: Some(i_element),
                });
            }
        }
        for pf_name in &pf_current_prescribed_names {
            state_identifiers.push(StateIdentifier {
                current_source_type: CurrentSourceType::Alpha,
                circuit_name: pf_name.to_string(),
                passive_filament_index: None,
            });
        }
        for _ in 0..n_plasma {
            // will only add if plasma is included
            state_identifiers.push(StateIdentifier {
                current_source_type: CurrentSourceType::Beta,
                circuit_name: "plasma".to_string(),
                passive_filament_index: None,
            });
        }

        // Matrix dimensions are: (vertical, horizontal)
        let mut mutual_11: Array2<f64> = Array2::from_elem((n_current_prescribed, n_current_prescribed), f64::NAN);
        let mut mutual_12: Array2<f64> = Array2::from_elem((n_current_prescribed, n_voltage_prescribed), f64::NAN);
        let mut mutual_13: Array2<f64> = Array2::from_elem((n_current_prescribed, n_passive_filaments), f64::NAN);
        let mutual_14: Array2<f64> = Array2::from_elem((n_current_prescribed, n_plasma), f64::NAN); // plasma

        let mut mutual_21: Array2<f64> = Array2::from_elem((n_voltage_prescribed, n_current_prescribed), f64::NAN);
        let mut mutual_22: Array2<f64> = Array2::from_elem((n_voltage_prescribed, n_voltage_prescribed), f64::NAN);
        let mut mutual_23: Array2<f64> = Array2::from_elem((n_voltage_prescribed, n_passive_filaments), f64::NAN);
        let mutual_24: Array2<f64> = Array2::from_elem((n_voltage_prescribed, n_plasma), f64::NAN); // plasma

        let mutual_31: Array2<f64>; // symmetric with mutual_13; shape = (n_passive_filaments, n_current_prescribed)
        let mutual_32: Array2<f64>; // symmetric with mutual_23; shape = (n_passive_filaments, n_voltage_prescribed)
        // Every passive filament, as the data dictionary describes it, `element(i2)/geometry/oblique`, and how the conductors are treated
        let passive_conductor: Conductor = Conductor::from_oblique(
            &passive_oblique_r,
            &passive_oblique_z,
            &passive_oblique_length_alpha,
            &passive_oblique_length_beta,
            &passive_oblique_alpha,
            &passive_oblique_beta,
        )
        .map_err(|error: String| format!("cannot describe the passive filaments, `pf_passive/loop(:)/element(:)`, as conductors: {error}"))?;
        let mutual_33: Array2<f64> = Greens::conductor_to_self(&passive_conductor, conductor_model.clone())
            .and_then(|greens_calculator: Greens| greens_calculator.psi())
            .map_err(|error: String| format!("cannot calculate the mutual inductances between the passive filaments: {error}"))?; // shape = (n_passive_filaments, n_passive_filaments)
        let mutual_34: Array2<f64> = Array2::from_elem((n_passive_filaments, n_plasma), f64::NAN); // plasma

        let mutual_41: Array2<f64> = Array2::from_elem((n_plasma, n_current_prescribed), f64::NAN);
        let mutual_42: Array2<f64> = Array2::from_elem((n_plasma, n_voltage_prescribed), f64::NAN);
        let mutual_43: Array2<f64> = Array2::from_elem((n_plasma, n_passive_filaments), f64::NAN);
        let mutual_44: Array2<f64> = Array2::from_elem((n_plasma, n_plasma), f64::NAN); // plasma

        let mut res_1: Array2<f64> = Array2::zeros((n_current_prescribed, n_current_prescribed)); // PF_I
        let mut res_2: Array2<f64> = Array2::zeros((n_voltage_prescribed, n_voltage_prescribed)); // PF_V
        let mut res_3: Array2<f64> = Array2::zeros((n_passive_filaments, n_passive_filaments)); // passives
        let res_4: Array2<f64> = Array2::zeros((n_plasma, n_plasma)); // plasma

        // Each PF coil's filaments, `element(i2)/geometry/rectangle`, described from their centres. As obliques they are described from
        // their corners at the smallest r and z, with both angles zero
        let mut coil_conductors: Vec<Conductor> = Vec::with_capacity(n_pf);
        for i_pf in 0..n_pf {
            let coil_width: Array1<f64> = pf_active_coils[i_pf].element(..).geometry.rectangle.width.to_array();
            let coil_height: Array1<f64> = pf_active_coils[i_pf].element(..).geometry.rectangle.height.to_array();
            let n_coil_filaments: usize = coil_width.len();
            coil_conductors.push(
                Conductor::from_oblique(
                    &(pf_active_coils[i_pf].element(..).geometry.rectangle.r.to_array() - 0.5 * &coil_width),
                    &(pf_active_coils[i_pf].element(..).geometry.rectangle.z.to_array() - 0.5 * &coil_height),
                    &coil_width,
                    &coil_height,
                    &Array1::zeros(n_coil_filaments),
                    &Array1::zeros(n_coil_filaments),
                )
                .map_err(|error: String| {
                    format!(
                        "cannot describe the filaments of `pf_active/coil({i_pf})` ({}) as conductors: {error}",
                        pf_active_coils[i_pf].name
                    )
                })?,
            );
        }

        // Mutual inductance between every pair of PF coils, [henry]: the flux linking the filaments of one coil, per ampere in the
        // other's filaments, summed over both
        let mut mutual_pf: Array2<f64> = Array2::from_elem((n_pf, n_pf), f64::NAN);
        for i_pf in 0..n_pf {
            for j_pf in 0..n_pf {
                mutual_pf[[i_pf, j_pf]] = Greens::conductor_to_conductor(&coil_conductors[i_pf], &coil_conductors[j_pf], conductor_model.clone())
                    .and_then(|greens_calculator: Greens| greens_calculator.psi())
                    .map_err(|error: String| {
                        format!(
                            "cannot calculate the mutual inductance between `pf_active/coil({i_pf})` ({}) and `pf_active/coil({j_pf})` ({}): {error}",
                            pf_active_coils[i_pf].name, pf_active_coils[j_pf].name
                        )
                    })?
                    .sum();
            }
        }

        // Resistance of each PF coil, [ohm]: its filaments in series, each a copper loop at 20 degrees C
        let resistivity_copper_20c: f64 = copper_resistivity(293.15); // ~ 1.68e-8 ohm * metre
        let mut resistance_pf: Array1<f64> = Array1::from_elem(n_pf, f64::NAN);
        for i_pf in 0..n_pf {
            let area: Array1<f64> =
                pf_active_coils[i_pf].element(..).geometry.rectangle.width.to_array() * pf_active_coils[i_pf].element(..).geometry.rectangle.height.to_array();
            let length: Array1<f64> = 2.0 * PI * pf_active_coils[i_pf].element(..).geometry.rectangle.r.to_array();
            resistance_pf[i_pf] = (resistivity_copper_20c * length / area).sum();
        }

        // Loop over current prescribed PF coils (vertical index)
        for i_pf_current_prescribed in 0..n_current_prescribed {
            let i_pf: usize = pf_current_prescribed_indices[i_pf_current_prescribed];

            // Loop over current prescribed PF coils (horizontal index)
            for j_pf_current_prescribed in 0..n_current_prescribed {
                mutual_11[[i_pf_current_prescribed, j_pf_current_prescribed]] = mutual_pf[[i_pf, pf_current_prescribed_indices[j_pf_current_prescribed]]];
            }

            // Loop over voltage prescribed PF coils (horizontal index)
            for j_pf_voltage_prescribed in 0..n_voltage_prescribed {
                mutual_12[[i_pf_current_prescribed, j_pf_voltage_prescribed]] = mutual_pf[[i_pf, pf_voltage_prescribed_indices[j_pf_voltage_prescribed]]];
            }

            // Resistance matrix
            res_1[(i_pf_current_prescribed, i_pf_current_prescribed)] = resistance_pf[i_pf];
        }

        // Loop over voltage prescribed PF coils
        for i_pf_voltage_prescribed in 0..n_voltage_prescribed {
            let i_pf: usize = pf_voltage_prescribed_indices[i_pf_voltage_prescribed];

            // Loop over current prescribed PF coils
            for j_pf_current_prescribed in 0..n_current_prescribed {
                mutual_21[[i_pf_voltage_prescribed, j_pf_current_prescribed]] = mutual_pf[[i_pf, pf_current_prescribed_indices[j_pf_current_prescribed]]];
            }

            // Loop over voltage prescribed PF coils
            for j_pf_voltage_prescribed in 0..n_voltage_prescribed {
                mutual_22[[i_pf_voltage_prescribed, j_pf_voltage_prescribed]] = mutual_pf[[i_pf, pf_voltage_prescribed_indices[j_pf_voltage_prescribed]]];
            }

            // Resistance matrix
            res_2[(i_pf_voltage_prescribed, i_pf_voltage_prescribed)] = resistance_pf[i_pf];
        }

        // Mutual inductance between I_PF_I and passives
        // mutual_13.shape = (n_current_prescribed, n_passive_filaments)
        for i_current_prescribed in 0..n_current_prescribed {
            // The coil, found by its name in `pf_active/coil`
            let i_pf: usize = pf_current_prescribed_indices[i_current_prescribed];
            let g_coil_filaments_passive_filaments: Array2<f64> =
                Greens::conductor_to_conductor(&coil_conductors[i_pf], &passive_conductor, conductor_model.clone())
                    .and_then(|greens_calculator: Greens| greens_calculator.psi())
                    .map_err(|error: String| {
                        format!(
                            "cannot calculate the mutual inductances between `pf_active/coil({i_pf})` ({}) and the passive filaments: {error}",
                            pf_active_coils[i_pf].name
                        )
                    })?; // shape = [n_coil_filaments, n_passive_filaments]

            // Sum over all coil filaments
            let g_coil_passive_filaments: Array1<f64> = g_coil_filaments_passive_filaments.sum_axis(Axis(0)); // shape = [n_passive_filaments]

            // Store in mutual_13
            mutual_13.slice_mut(s![i_current_prescribed, ..]).assign(&g_coil_passive_filaments);
        }
        // mutual_31 is the transpose of mutual_13
        mutual_31 = mutual_13.t().to_owned();

        // Mutual inductance between I_PF_V and passives
        // mutual_23.shape = (n_voltage_prescribed, n_passive_filaments)
        for i_voltage_prescribed in 0..n_voltage_prescribed {
            // The coil, found by its name in `pf_active/coil`
            let i_pf: usize = pf_voltage_prescribed_indices[i_voltage_prescribed];
            let g_coil_filaments_passive_filaments: Array2<f64> =
                Greens::conductor_to_conductor(&coil_conductors[i_pf], &passive_conductor, conductor_model.clone())
                    .and_then(|greens_calculator: Greens| greens_calculator.psi())
                    .map_err(|error: String| {
                        format!(
                            "cannot calculate the mutual inductances between `pf_active/coil({i_pf})` ({}) and the passive filaments: {error}",
                            pf_active_coils[i_pf].name
                        )
                    })?; // shape = [n_coil_filaments, n_passive_filaments]

            // Sum over all coil filaments
            let g_coil_passive_filaments: Array1<f64> = g_coil_filaments_passive_filaments.sum_axis(Axis(0)); // shape = [n_passive_filaments]

            // Store in mutual_23
            mutual_23.slice_mut(s![i_voltage_prescribed, ..]).assign(&g_coil_passive_filaments);
        }
        // mutual_32 is the transpose of mutual_23
        mutual_32 = mutual_23.t().to_owned();

        // Passive resistance matrix, with each filament's area, and its length around the torus at its centroid
        for i_passive in 0..n_passive_filaments {
            let area: f64 = passive_conductor.area[i_passive];
            let length: f64 = 2.0 * PI * passive_conductor.centroid_r[i_passive];

            res_3[(i_passive, i_passive)] = passive_resistivity[i_passive] * length / area;
        }

        // The circuit equation is:
        // mass_matrix * d(states)/d(t) = stiffness_matrix * states + source_matrix * u
        // circuit_equation_matrix_1 * d(states)/d(t) = circuit_equation_matrix_2 * states + circuit_equation_matrix_3 * u
        //
        // Later we will rearrange this to state-space form:
        // d(states)/d(t) = a_matrix * states + b_matrix * u

        // circuit_equation_matrix_1 = "mass matrix"
        #[rustfmt::skip]
        let circuit_equation_matrix_1: Array2<f64> = concatenate(
            Axis(0),
            &[
                concatenate(Axis(1), &[(-1.0 * &mutual_12).view(),   (-1.0 * &mutual_13).view(),   Array2::eye(n_current_prescribed).view(),                       Array2::zeros((n_current_prescribed, n_plasma)).view()]).unwrap().view(),
                concatenate(Axis(1), &[(-1.0 * &mutual_22).view(),   (-1.0 * &mutual_23).view(),   Array2::zeros((n_voltage_prescribed, n_current_prescribed)).view(), Array2::zeros((n_voltage_prescribed, n_plasma)).view()]).unwrap().view(),
                concatenate(Axis(1), &[(-1.0 * &mutual_32).view(),   (-1.0 * &mutual_33).view(),   Array2::zeros((n_passive_filaments, n_current_prescribed)).view(),       Array2::zeros((n_passive_filaments, n_plasma)).view()]).unwrap().view(),
                concatenate(Axis(1), &[(-1.0 * &mutual_42).view(),   (-1.0 * &mutual_43).view(),   Array2::zeros((n_plasma, n_current_prescribed)).view(),         Array2::eye(n_plasma).view()]).unwrap().view(),
            ]
        ).unwrap();

        // circuit_equation_matrix_2 = "stiffness matrix"
        #[rustfmt::skip]
        let circuit_equation_matrix_2: Array2<f64> = concatenate(
            Axis(0),
            &[
                concatenate(Axis(1), &[Array2::zeros((n_current_prescribed, n_voltage_prescribed)).view(),   Array2::zeros((n_current_prescribed, n_passive_filaments)).view(),       Array2::zeros((n_current_prescribed, n_current_prescribed)).view(),       Array2::zeros((n_current_prescribed, n_plasma)).view()]).unwrap().view(),
                concatenate(Axis(1), &[res_2.view(),                                                 Array2::zeros((n_voltage_prescribed, n_passive_filaments)).view(),       Array2::zeros((n_voltage_prescribed, n_current_prescribed)).view(),       Array2::zeros((n_voltage_prescribed, n_plasma)).view()]).unwrap().view(),
                concatenate(Axis(1), &[Array2::zeros((n_passive_filaments, n_voltage_prescribed)).view(),         res_3.view(),                                               Array2::zeros((n_passive_filaments, n_current_prescribed)).view(),             Array2::zeros((n_passive_filaments, n_plasma)).view()]).unwrap().view(),
                concatenate(Axis(1), &[Array2::zeros((n_plasma, n_voltage_prescribed)).view(),           Array2::zeros((n_plasma, n_passive_filaments)).view(),               Array2::zeros((n_plasma, n_current_prescribed)).view(),               Array2::zeros((n_plasma, n_plasma)).view()]).unwrap().view(),
            ]
        ).unwrap();

        // circuit_equation_matrix_3 = "source matrix"
        #[rustfmt::skip]
        let circuit_equation_matrix_3: Array2<f64> = concatenate(
            Axis(0),
            &[
                concatenate(Axis(1), &[res_1.view(),                                               Array2::zeros((n_current_prescribed, n_voltage_prescribed)).view(),     Array2::zeros((n_current_prescribed, n_plasma)).view(),       mutual_11.view(),   mutual_14.view()]).unwrap().view(),
                concatenate(Axis(1), &[Array2::zeros((n_voltage_prescribed, n_current_prescribed)).view(), (-1.0f64 * Array2::eye(n_voltage_prescribed)).view(),               Array2::zeros((n_voltage_prescribed, n_plasma)).view(),       mutual_21.view(),   mutual_24.view()]).unwrap().view(),
                concatenate(Axis(1), &[Array2::zeros((n_passive_filaments, n_current_prescribed)).view(),       Array2::zeros((n_passive_filaments, n_voltage_prescribed)).view(),           Array2::zeros((n_passive_filaments, n_plasma)).view(),             mutual_31.view(),   mutual_34.view()]).unwrap().view(),
                concatenate(Axis(1), &[Array2::zeros((n_plasma, n_current_prescribed)).view(),         Array2::zeros((n_plasma, n_voltage_prescribed)).view(),             res_4.view(),                                             mutual_41.view(),   mutual_44.view()]).unwrap().view(),
            ]
        ).unwrap();

        // In state space notation, `A` = "state matrix"
        // We could compute it directly by taking the inverse, but solving the linear system is more stable.
        //
        // We use faer's partial pivoting LU decomposition plus 3 iterations of iterative refinement:
        //   1. Solve M1 * X0 = RHS using LU
        //   2. Compute residual r = RHS - M1 * X0
        //   3. Solve M1 * correction = r using the same LU factors
        //   4. X = X0 + correction
        // This typically recovers near-full precision for moderate condition numbers (~1e7).
        let n_rows: usize = circuit_equation_matrix_1.nrows();
        let n_cols_1: usize = circuit_equation_matrix_1.ncols();
        let n_cols_2: usize = circuit_equation_matrix_2.ncols();
        let n_cols_3: usize = circuit_equation_matrix_3.ncols();

        // Convert to faer and compute LU decomposition once
        let matrix_1_faer: faer::Mat<f64> = faer::Mat::from_fn(n_rows, n_cols_1, |i, j| circuit_equation_matrix_1[[i, j]]);
        let rhs_a_faer: faer::Mat<f64> = faer::Mat::from_fn(n_rows, n_cols_2, |i, j| circuit_equation_matrix_2[[i, j]]);
        let rhs_b_faer: faer::Mat<f64> = faer::Mat::from_fn(n_rows, n_cols_3, |i, j| circuit_equation_matrix_3[[i, j]]);
        let lu: faer::linalg::solvers::PartialPivLu<f64> = matrix_1_faer.partial_piv_lu();

        // Solve for state_space_matrix_a: circuit_equation_matrix_1 * X = circuit_equation_matrix_2
        let mut solution_a: faer::Mat<f64> = lu.solve(&rhs_a_faer);
        for _ in 0..3 {
            let residual: faer::Mat<f64> = &rhs_a_faer - &matrix_1_faer * &solution_a;
            let correction: faer::Mat<f64> = lu.solve(&residual);
            solution_a = &solution_a + &correction;
        }
        let state_space_matrix_a: Array2<f64> = Array2::from_shape_fn((n_rows, n_cols_2), |(i, j)| solution_a[(i, j)]);

        // Solve for state_space_matrix_b: circuit_equation_matrix_1 * X = circuit_equation_matrix_3
        let mut solution_b: faer::Mat<f64> = lu.solve(&rhs_b_faer);
        for _ in 0..3 {
            let residual: faer::Mat<f64> = &rhs_b_faer - &matrix_1_faer * &solution_b;
            let correction: faer::Mat<f64> = lu.solve(&residual);
            solution_b = &solution_b + &correction;
        }
        let state_space_matrix_b: Array2<f64> = Array2::from_shape_fn((n_rows, n_cols_3), |(i, j)| solution_b[(i, j)]);

        // TODO: by taking the eigenvalues of `state_space_matrix_a`, we can check if the system is stiff or not.
        // * If the eigenvalues have widely different magnitudes, then the "stiffness ratio" is large
        // * `stiffness_ratio = max(|Re(λ)|) / min(|Re(λ)|)`, if `stiffness_ratio >> 1` then the system is stiff

        Ok(CircuitEquationModel {
            n_current_prescribed,
            n_voltage_prescribed,
            n_plasma,
            n_states: n_voltage_prescribed + n_passive_filaments + n_current_prescribed + n_plasma,
            state_space_matrix_a,
            state_space_matrix_b,
            pf_current_prescribed_current_interpolators,
            pf_current_prescribed_current_derivative_interpolators,
            pf_current_prescribed_names,
            pf_current_prescribed_time_start,
            pf_current_prescribed_time_end,
            pf_active_coil_names,
            pf_passive_loop_names,
            pf_passive_loop_n_elements,
            state_identifiers,
        })
    }

    /// Compute the control input vector u(t) at the given time [various units]
    /// u = [I_PF_I; V_PF_V; Ip; d(I_PF_I)/d(t); d(Ip)/d(t)]
    ///
    /// The prescribed currents are interpolated at `time_now`, held within each one's timebase. `CircuitEquations::solve` checks the
    /// timebases cover the times solved at, but the integration can evaluate a rounding error beyond the last of them, e.g.
    /// 0.020000000000000004 for 0.02 second, so holding the end value only removes that rounding error
    fn compute_input_vector(&self, time_now: f64) -> Array1<f64> {
        // Get sizes
        let n_pf_current_prescribed: usize = self.n_current_prescribed;
        let n_pf_voltage_prescribed: usize = self.n_voltage_prescribed;
        let n_plasma: usize = self.n_plasma;

        // The control input vector u
        // `u = [I_PF_I; V_PF_V; Ip; d(I_PF_I)/d(t); d(Ip)/d(t)]`
        let n_u: usize = n_pf_current_prescribed + n_pf_voltage_prescribed + n_plasma + n_pf_current_prescribed + n_plasma;
        let mut u: Array1<f64> = Array1::from_elem(n_u, f64::NAN);

        // Add I_PF_I to `u` vector
        let mut pf_current_prescribed_values: Array1<f64> = Array1::from_elem(n_pf_current_prescribed, f64::NAN);
        for i_pf in 0..n_pf_current_prescribed {
            let pf_current_prescribed_interpolator: &interpolation::Dim1Linear = &self.pf_current_prescribed_current_interpolators[i_pf];

            // Interpolate to get current at present time [ampere]
            let time_held: f64 = time_now.clamp(self.pf_current_prescribed_time_start[i_pf], self.pf_current_prescribed_time_end[i_pf]);
            pf_current_prescribed_values[i_pf] = pf_current_prescribed_interpolator
                .interpolate_scalar(time_held)
                .expect("Failed to interpolate PF current");
        }
        u.slice_mut(s![0..n_pf_current_prescribed]).assign(&pf_current_prescribed_values);

        // Add V_PF_V to `u` vector
        let pf_voltage_prescribed_v: Array1<f64> = Array1::from_elem(n_pf_voltage_prescribed, 0.0); // TODO: replace with actual values [volt]
        u.slice_mut(s![n_pf_current_prescribed..n_pf_current_prescribed + n_pf_voltage_prescribed])
            .assign(&pf_voltage_prescribed_v);

        // Add Ip to `u` vector
        // TODO: add plasma state

        // Add d(I_PF_I)/d(t) to `u` vector
        let mut pf_current_prescribed_derivative_values: Array1<f64> = Array1::from_elem(n_pf_current_prescribed, f64::NAN);
        for i_pf in 0..n_pf_current_prescribed {
            let pf_current_prescribed_derivative_interpolator: &interpolation::Dim1Linear = &self.pf_current_prescribed_current_derivative_interpolators[i_pf];

            // Interpolate to get derivative of current at present time [ampere / second]
            let time_held: f64 = time_now.clamp(self.pf_current_prescribed_time_start[i_pf], self.pf_current_prescribed_time_end[i_pf]);
            pf_current_prescribed_derivative_values[i_pf] = pf_current_prescribed_derivative_interpolator
                .interpolate_scalar(time_held)
                .expect("Failed to interpolate PF current derivative");
        }
        u.slice_mut(s![n_pf_current_prescribed + n_pf_voltage_prescribed + n_plasma
            ..n_pf_current_prescribed + n_pf_voltage_prescribed + n_plasma + n_pf_current_prescribed])
            .assign(&pf_current_prescribed_derivative_values);

        // Add d(Ip)/d(t) to `u` vector
        // TODO: Add plasma state

        u
    }

    /// Returns a function which computes the right-hand side (RHS) of the ODE system:
    /// d(states)/dt = A*states + B*u(t)
    /// where A is the state matrix, B is the input matrix, and u(t) is the control input vector.
    ///
    /// This function is run inside `diffsol` during integration.
    /// `diffsol` passes the vectors to the closures as slices, `&[f64]`.
    fn rhs(&self) -> impl Fn(&[f64], &[f64], f64, &mut [f64]) {
        let state_space_matrix_a: Array2<f64> = self.state_space_matrix_a.clone();
        let state_space_matrix_b: Array2<f64> = self.state_space_matrix_b.clone();
        let model: CircuitEquationModel = self.clone();
        let n_states: usize = self.n_states;

        // Note: `diffsol` has defined the function arguments for `rhs`. But we need to pass in additional data, specifically the state-space matrices.
        // The easiest way to do this is to use `move` "closures", which produce a function with the correct arguments.
        move |states: &[f64], _ode_params: &[f64], time_now: f64, d_states_d_t: &mut [f64]| {
            // Compute control input u(t)
            let u: Array1<f64> = model.compute_input_vector(time_now);

            // View the slice as an ndarray (no copy)
            let states_ndarray: ArrayView1<f64> = ArrayView1::from(states);

            // Calculate d(states)/d(t) = A*states + B*u [ampere / second]
            let d_states_d_t_ndarray: Array1<f64> = state_space_matrix_a.dot(&states_ndarray) + state_space_matrix_b.dot(&u);

            // Copy the result back into the output slice
            for i_state in 0..n_states {
                d_states_d_t[i_state] = d_states_d_t_ndarray[i_state];
            }
        }
    }

    /// Returns a function which computes the Jacobian-vector product for the ODE system.
    /// The Jacobian-vector product is: jac_v = A * v
    ///
    /// This function is run inside `diffsol` during implicit integration steps.
    /// `diffsol` passes the vectors to the closures as slices, `&[f64]`.
    fn rhs_jacobian(&self) -> impl Fn(&[f64], &[f64], f64, &[f64], &mut [f64]) {
        let state_space_matrix_a: Array2<f64> = self.state_space_matrix_a.clone();
        let n_states: usize = self.n_states;

        move |_states: &[f64], _ode_params: &[f64], _time_now: f64, v: &[f64], jac_v: &mut [f64]| {
            // View the slice as an ndarray (no copy)
            let v_ndarray: ArrayView1<f64> = ArrayView1::from(v);

            // Compute Jacobian-vector product: jac_v = A * v
            let jac_v_ndarray: Array1<f64> = state_space_matrix_a.dot(&v_ndarray);

            // Copy the result back into the output slice
            for i_state in 0..n_states {
                jac_v[i_state] = jac_v_ndarray[i_state];
            }
        }
    }

    /// Returns a function, which produces the `initial_states`.
    /// This function is run inside `diffsol`
    /// `diffsol` passes the vectors to the closures as slices, `&[f64]`.
    fn initial_states(&self) -> impl Fn(&[f64], f64, &mut [f64]) {
        /// Initialize the state vector at the start of integration.
        ///
        /// Present implementation fills the initial state vector with zeros.
        ///
        /// # Arguments
        /// * `_ode_params` - ODE parameters, shape = (0), [unknown]
        /// * `_time_initial` - The initial time, [second]
        /// * `initial_states` - Initial state vector to fill, shape=(n_states), [ampere]
        ///
        fn initial_states_function(_ode_params: &[f64], _time_initial: f64, initial_states: &mut [f64]) {
            initial_states.fill(0.0);
        }

        initial_states_function
    }
}

/// The circuit equations of the PF coils and the passive conductors: the currents which flow in them over time.
///
/// Each PF coil's current is prescribed, unless the coil has a voltage, `pf_active/coil(i1)/voltage`, in which case its current is
/// simulated. Each element of each passive conductor, `pf_passive/loop(i1)/element(i2)`, is a circuit of its own, whose eddy current is
/// simulated. The plasma is not included yet.
///
/// The circuit model is made once, from the PF coils and the passive conductors, when this is constructed: their self and mutual
/// inductances, from the Greens functions, and their resistances. `solve` then integrates the circuit equations over time, as often as
/// wanted, and keeps the currents in `results`, a structure of GSFit's own. The pf_active and pf_passive IDSs it is made from are not
/// changed, so the simulated currents are kept apart from the measured ones.
pub struct CircuitEquations {
    /// The state-space model, made once from the PF coils and the passive conductors
    pub model: CircuitEquationModel,
    /// The currents, which `solve` fills; until then, only their names
    pub results: CircuitEquationsResults,
}

impl CircuitEquations {
    /// Make the circuit model of the PF coils and the passive conductors: their self and mutual inductances, and their resistances.
    ///
    /// # Arguments
    /// * `pf_active_ids` - the pf_active IDS: the PF coils, each with its current prescribed, or its voltage when it has one
    ///   (`coil(i1)/voltage`)
    /// * `pf_passive_ids` - the pf_passive IDS: the passive conductors, whose filaments, `loop(i1)/element(i2)`, carry eddy currents
    /// * `conductor_model` - how each conductor is modelled when the mutual inductances are calculated, as
    ///   `equilibrium_settings/numerics/greens/conductor_model` says for the equilibrium; see `ConductorModel::from_name`
    ///
    /// # Errors
    /// The PF coils or the passive conductors cannot be read, as for `GradShafranov::copy_from_pf_active_ids` and
    /// `GradShafranov::copy_from_pf_passive_ids`, or a passive conductor's resistivity is not positive, a current prescribed PF coil's current
    /// has fewer than 2 times, or the self and mutual inductances cannot be calculated
    pub fn new(pf_active_ids: &PfActiveIds, pf_passive_ids: &PfPassiveIds, conductor_model: &ConductorModel) -> Result<Self, String> {
        let model: CircuitEquationModel = CircuitEquationModel::new(pf_active_ids, pf_passive_ids, conductor_model)?;

        // Until `solve` is called, the results hold only the names
        let n_pf: usize = model.pf_active_coil_names.len();
        let mut pf_active_results: Vec<CircuitEquationsResultsPfActive> = Vec::with_capacity(n_pf);
        for i_pf in 0..n_pf {
            pf_active_results.push(CircuitEquationsResultsPfActive {
                name: model.pf_active_coil_names[i_pf].clone(),
                ..Default::default()
            });
        }
        let n_loop: usize = model.pf_passive_loop_names.len();
        let mut pf_passive_results: Vec<CircuitEquationsResultsPfPassive> = Vec::with_capacity(n_loop);
        for i_loop in 0..n_loop {
            pf_passive_results.push(CircuitEquationsResultsPfPassive {
                name: model.pf_passive_loop_names[i_loop].clone(),
                ..Default::default()
            });
        }

        Ok(Self {
            model,
            results: CircuitEquationsResults {
                pf_active: pf_active_results,
                pf_passive: pf_passive_results,
                ..Default::default()
            },
        })
    }

    /// Integrate the circuit equations from the first of `times_to_solve` to the last, starting with no current in the passive
    /// elements or the voltage prescribed PF coils, and keep the currents in `results`, replacing any already there.
    ///
    /// The circuit equations are always integrated with adaptive time steps, which can be many, so `adaptive_time_stepping = false`
    /// is usually wanted.
    ///
    /// # Arguments
    /// * `times_to_solve` - Times to solve the circuit equations at, increasing, [second]
    /// * `adaptive_time_stepping` - Whether the currents are kept at the times the integration stepped to, rather than interpolated
    ///   onto `times_to_solve`
    ///
    /// # Errors
    /// `times_to_solve` has fewer than 2 times, or is not finite and increasing, a current prescribed PF coil's current is not known over
    /// all of `times_to_solve`, or the circuit equations cannot be integrated
    pub fn solve(&mut self, times_to_solve: &Array1<f64>, adaptive_time_stepping: bool) -> Result<(), String> {
        let n_time_to_solve: usize = times_to_solve.len();
        if n_time_to_solve < 2 {
            return Err(format!(
                "`times_to_solve` has {n_time_to_solve} time(s); the circuit equations are integrated from the first to the last, so need at least 2"
            ));
        }
        for i_time in 0..n_time_to_solve {
            if !times_to_solve[i_time].is_finite() {
                return Err(format!("`times_to_solve[{i_time}]` is {}; every time must be finite", times_to_solve[i_time]));
            }
            if i_time > 0 && times_to_solve[i_time] <= times_to_solve[i_time - 1] {
                return Err(format!(
                    "`times_to_solve` is not increasing at index {i_time}: {} follows {}",
                    times_to_solve[i_time],
                    times_to_solve[i_time - 1]
                ));
            }
        }
        let time_start: f64 = times_to_solve[0];
        let time_end: f64 = times_to_solve[n_time_to_solve - 1];

        let model: &CircuitEquationModel = &self.model;

        // The integration interpolates each prescribed current at every time it steps to, from `time_start` to `time_end`, give or take a
        // rounding error, which `compute_input_vector` allows for
        for i_current_prescribed in 0..model.n_current_prescribed {
            let pf_time_start: f64 = model.pf_current_prescribed_time_start[i_current_prescribed];
            let pf_time_end: f64 = model.pf_current_prescribed_time_end[i_current_prescribed];
            if time_start < pf_time_start || time_end > pf_time_end {
                return Err(format!(
                    "PF coil `{}`: its prescribed current is known from {pf_time_start} to {pf_time_end} second, which does not cover `times_to_solve`, \
                     from {time_start} to {time_end} second",
                    model.pf_current_prescribed_names[i_current_prescribed]
                ));
            }
        }

        // Solver tolerances [dimensionless]
        // Relative tolerance = 0.1% [dimensionless]. diffsol 0.20's BDF is looser at the same tolerance than diffsol 0.17's, which used 0.5%:
        // for ST40 pulse 12612 (example 08), 0.1% gives the poloidal field probes about as close to their measurement as 0.17 did at 0.5%,
        // in about 50% more time steps
        let rtol: f64 = 0.001;

        // Absolute tolerance per state [multiple_units]
        // Different states have very different magnitudes:
        //   - Voltage-prescribed PF coil currents: typical scale ~10's of kA, so atol ~ 10 A is fine
        //   - Passive filament eddy currents. In totality the vessel currents can be large, but since we have
        //     discretized into many filaments, each filament will be ~500A, so atol ~ 0.5 A
        //   - d(Alpha)/d(time) = V_PF; checking Alpha ~6 volt * second, so atol ~0.06
        //   - Beta (plasma state): not yet implemented
        let mut atol: Vec<f64> = Vec::with_capacity(model.n_states);
        for state_identifier in &model.state_identifiers {
            match state_identifier.current_source_type {
                CurrentSourceType::PF => atol.push(100.0),    // voltage-prescribed PF coil current [ampere]
                CurrentSourceType::Passive => atol.push(0.5), // passive eddy current [ampere]
                CurrentSourceType::Alpha => atol.push(0.06),  // auxiliary state for current-prescribed PF [volt * second]
                CurrentSourceType::Beta => atol.push(10.0),   // auxiliary state for plasma [TODO: set appropriately]
            }
        }

        // Build the ODE problem with both RHS and Jacobian
        let problem = OdeBuilder::<NalgebraMat<f64>>::new()
            .p(vec![]) // No parameters
            .rhs_implicit(
                model.rhs(),          // a function which computes the RHS of the ODE system
                model.rhs_jacobian(), // a function which computes the Jacobian-vector product of the ODE system
            )
            .init(
                model.initial_states(), // a function which initializes the state vector
                model.n_states,         // the number of states, usize
            )
            .rtol(rtol)
            .atol(atol) // per-state absolute tolerances
            .t0(time_start) // initial time [second]
            .build()
            .map_err(|error: DiffsolError| format!("cannot build the circuit equations as an ODE problem: {error}"))?;

        // Create BDF solver with specified tolerances using dense nalgebra matrices
        type LS = diffsol::NalgebraLU<f64>;
        let mut solver = problem
            .bdf::<LS>()
            .map_err(|error: DiffsolError| format!("cannot make the BDF solver of the circuit equations: {error}"))?;

        // Since diffsol 0.20, a solve stops with `TooManyTimesteps` after 5000 time steps by default. PF coil currents prescribed from experimental
        // data need more, as the solver follows their noise, so the limit is raised. It is kept finite, so that a solve which cannot converge
        // still stops
        let n_time_step_max: usize = 1_000_000;
        solver.config_mut().maximum_number_timesteps = n_time_step_max;

        // Solve the ODE system
        let (calculated_states, calculated_times_vec, _ode_stop_reason): (NalgebraMat<f64>, Vec<f64>, OdeSolverStopReason<f64>) = solver
            .solve(time_end)
            .map_err(|error: DiffsolError| format!("cannot integrate the circuit equations from {time_start} to {time_end} second: {error}"))?;
        println!("Integration completed, in {} time steps", solver.get_statistics().number_of_steps);

        // Extract results
        let calculated_times: Array1<f64> = Array1::from_vec(calculated_times_vec);
        let n_time: usize = calculated_times.len();
        let simulated_time: Array1<f64> = if adaptive_time_stepping {
            calculated_times.clone()
        } else {
            times_to_solve.clone()
        };
        let n_time_simulated: usize = simulated_time.len();

        // The currents of every PF coil and of every passive conductor's elements, on the simulated timebase, filled below
        let n_pf: usize = model.pf_active_coil_names.len();
        let mut pf_active_results: Vec<CircuitEquationsResultsPfActive> = Vec::with_capacity(n_pf);
        for i_pf in 0..n_pf {
            pf_active_results.push(CircuitEquationsResultsPfActive {
                name: model.pf_active_coil_names[i_pf].clone(),
                current: Array1::from_elem(n_time_simulated, f64::NAN),
            });
        }
        let n_loop: usize = model.pf_passive_loop_names.len();
        let mut pf_passive_results: Vec<CircuitEquationsResultsPfPassive> = Vec::with_capacity(n_loop);
        for i_loop in 0..n_loop {
            pf_passive_results.push(CircuitEquationsResultsPfPassive {
                name: model.pf_passive_loop_names[i_loop].clone(),
                element_current: Array2::from_elem((model.pf_passive_loop_n_elements[i_loop], n_time_simulated), f64::NAN),
            });
        }

        // Store the results of every state
        let mut index_pf_current_counter: usize = 0;
        for (i_state, state_identifier) in model.state_identifiers.iter().enumerate() {
            match state_identifier.current_source_type {
                CurrentSourceType::PF => {
                    let circuit_name: &String = &state_identifier.circuit_name;

                    // Extract simulated current
                    let mut current_simulated: Array1<f64> = Array1::from_elem(n_time, f64::NAN);
                    for i_time in 0..n_time {
                        current_simulated[i_time] = calculated_states[(i_state, i_time)];
                    }

                    // Non-adaptive time-stepping means we need to interpolate results onto `times_to_solve`
                    if !adaptive_time_stepping {
                        current_simulated = interpolation::Dim1Linear::new(calculated_times.clone(), current_simulated)
                            .and_then(|interpolator: interpolation::Dim1Linear| interpolator.interpolate_array1(times_to_solve))
                            .map_err(|error: interpolation::Error| {
                                format!("cannot interpolate the simulated current of PF coil `{circuit_name}` onto `times_to_solve`: {error:?}")
                            })?;
                    }

                    // Store the simulated current, on the calculated times, or on `times_to_solve` when it has been interpolated onto them
                    for i_pf in 0..n_pf {
                        if pf_active_results[i_pf].name == *circuit_name {
                            pf_active_results[i_pf].current = current_simulated.clone();
                        }
                    }

                    // TODO: store voltage
                }
                CurrentSourceType::Passive => {
                    let circuit_name: &String = &state_identifier.circuit_name;

                    // Extract simulated current
                    let mut current_simulated: Array1<f64> = Array1::from_elem(n_time, f64::NAN);
                    for i_time in 0..n_time {
                        current_simulated[i_time] = calculated_states[(i_state, i_time)];
                    }

                    // Non-adaptive time-stepping means we need to interpolate results onto `times_to_solve`
                    if !adaptive_time_stepping {
                        current_simulated = interpolation::Dim1Linear::new(calculated_times.clone(), current_simulated)
                            .and_then(|interpolator: interpolation::Dim1Linear| interpolator.interpolate_array1(times_to_solve))
                            .map_err(|error: interpolation::Error| {
                                format!("cannot interpolate the simulated current of passive conductor `{circuit_name}` onto `times_to_solve`: {error:?}")
                            })?;
                    }

                    // Store the simulated current in the passive conductor's element, on the calculated times, or on `times_to_solve` when it
                    // has been interpolated onto them
                    let i_element: usize = state_identifier
                        .passive_filament_index
                        .expect("every passive state is made with the index of its element");
                    for i_loop in 0..n_loop {
                        if pf_passive_results[i_loop].name == *circuit_name {
                            pf_passive_results[i_loop].element_current.row_mut(i_element).assign(&current_simulated);
                        }
                    }
                }
                CurrentSourceType::Alpha => {
                    // This is for current-prescribed PF coils
                    let circuit_name: &String = &state_identifier.circuit_name;

                    // Calculate the "simulated" current
                    // Note, the current is actually imposed, but we still want it on the simulation time-base
                    let mut current_simulated: Array1<f64> = Array1::from_elem(n_time, f64::NAN);
                    for i_time in 0..n_time {
                        current_simulated[i_time] = model.pf_current_prescribed_current_interpolators[index_pf_current_counter]
                            .interpolate_scalar(calculated_times[i_time])
                            .map_err(|error: interpolation::Error| {
                                format!("cannot interpolate the prescribed current of PF coil `{circuit_name}` onto the integration's times: {error:?}")
                            })?;
                    }

                    // Non-adaptive time-stepping means we need to interpolate results onto `times_to_solve`
                    if !adaptive_time_stepping {
                        current_simulated = interpolation::Dim1Linear::new(calculated_times.clone(), current_simulated)
                            .and_then(|interpolator: interpolation::Dim1Linear| interpolator.interpolate_array1(times_to_solve))
                            .map_err(|error: interpolation::Error| {
                                format!("cannot interpolate the prescribed current of PF coil `{circuit_name}` onto `times_to_solve`: {error:?}")
                            })?;
                    }

                    // Store the "simulated" current, on the calculated times, or on `times_to_solve` when it has been interpolated onto them
                    for i_pf in 0..n_pf {
                        if pf_active_results[i_pf].name == *circuit_name {
                            pf_active_results[i_pf].current = current_simulated.clone();
                        }
                    }

                    // TODO: calculate and store voltage

                    // Increment counter
                    index_pf_current_counter += 1;
                }
                CurrentSourceType::Beta => {
                    // TODO
                }
            }
        }

        self.results = CircuitEquationsResults {
            time: simulated_time,
            pf_active: pf_active_results,
            pf_passive: pf_passive_results,
        };

        Ok(())
    }
}

// IDEAS FOR TESTING:
// * If we have some PF coils voltage prescribed = 0V; this will be the same as passives.
// * Control a PF coil using current, then switch to voltage prescribed using voltage from current prescribed case.

#[cfg(test)]
mod tests {
    use super::*;
    use imas::ids::pf_active::{Outline2dGeometryStatic as PfActiveOutline2dGeometryStatic, PfCoilsElements as PfActiveElements, RectangleStatic, SignalFlt1d};
    use imas::ids::pf_passive::{Outline2dGeometryStatic as PfPassiveOutline2dGeometryStatic, PfCoilsElements as PfPassiveElements};

    /// How fast the PF coil's current ramps [ampere / second]
    const RAMP_RATE: f64 = 1.0e7;
    /// How long the PF coil's current ramps for [second]
    const RAMP_DURATION: f64 = 0.02;
    /// The passive conductor's resistivity [ohm * metre]
    const RESISTIVITY: f64 = 7.0e-7;

    /// One PF coil, `COIL`, one square filament 5 centimetres across, at a major radius of 1 metre and 0.5 metre above the midplane,
    /// whose current ramps up from zero at `RAMP_RATE`, for `RAMP_DURATION`
    fn pf_active_ramping() -> PfActiveIds {
        let current_time: Array1<f64> = Array1::linspace(0.0, RAMP_DURATION, 201);
        let current_data: Array1<f64> = RAMP_RATE * &current_time;

        PfActiveIds {
            coil: vec![PfCoils {
                name: "COIL".to_string(),
                element: vec![PfActiveElements {
                    turns_with_sign: 1.0,
                    geometry: PfActiveOutline2dGeometryStatic {
                        geometry_type: 2, // rectangle
                        rectangle: RectangleStatic {
                            r: 1.0,
                            z: 0.5,
                            width: 0.05,
                            height: 0.05,
                        },
                        ..Default::default()
                    },
                    ..Default::default()
                }],
                current: SignalFlt1d {
                    data: current_data,
                    time: current_time,
                },
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// One passive conductor, `PLATE`, one square element 5 centimetres across, centred at a major radius of 1 metre on the midplane
    fn pf_passive_one_element() -> PfPassiveIds {
        PfPassiveIds {
            r#loop: vec![PfPassiveLoops {
                name: "PLATE".to_string(),
                resistivity: RESISTIVITY,
                element: vec![PfPassiveElements {
                    turns_with_sign: 1.0,
                    geometry: PfPassiveOutline2dGeometryStatic {
                        geometry_type: 3, // oblique
                        oblique: ObliqueStatic {
                            r: 0.975,
                            z: -0.025,
                            length_alpha: 0.05,
                            length_beta: 0.05,
                            alpha: 0.0,
                            beta: 0.0,
                        },
                        ..Default::default()
                    },
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn a_passive_element_follows_its_l_over_r_response_to_a_pf_coil_ramp() {
        let mut circuit_equations: CircuitEquations =
            CircuitEquations::new(&pf_active_ramping(), &pf_passive_one_element(), &ConductorModel::Point).expect("the circuit model can be made");
        let times_to_solve: Array1<f64> = Array1::linspace(0.0, RAMP_DURATION, 101);

        circuit_equations
            .solve(&times_to_solve, false)
            .expect("the circuit equations can be integrated");

        // The element's self-inductance, its mutual inductance with the coil, and its resistance, as the circuit model makes them
        let passive_conductor: Conductor = Conductor::from_oblique(
            &Array1::from_elem(1, 0.975),
            &Array1::from_elem(1, -0.025),
            &Array1::from_elem(1, 0.05),
            &Array1::from_elem(1, 0.05),
            &Array1::zeros(1),
            &Array1::zeros(1),
        )
        .expect("the element is a parallelogram");
        let coil_conductor: Conductor = Conductor::from_oblique(
            &Array1::from_elem(1, 0.975),
            &Array1::from_elem(1, 0.475),
            &Array1::from_elem(1, 0.05),
            &Array1::from_elem(1, 0.05),
            &Array1::zeros(1),
            &Array1::zeros(1),
        )
        .expect("the coil's filament is a parallelogram");
        let self_inductance: f64 = Greens::conductor_to_self(&passive_conductor, ConductorModel::Point)
            .and_then(|greens_calculator: Greens| greens_calculator.psi())
            .expect("the self-inductance can be calculated")[[0, 0]]; // [henry]
        let mutual_inductance: f64 = Greens::conductor_to_conductor(&coil_conductor, &passive_conductor, ConductorModel::Point)
            .and_then(|greens_calculator: Greens| greens_calculator.psi())
            .expect("the mutual inductance can be calculated")[[0, 0]]; // [henry]
        let resistance: f64 = RESISTIVITY * 2.0 * PI * passive_conductor.centroid_r[0] / passive_conductor.area[0]; // [ohm]

        // `L dI/dt + R I = -M dI_coil/dt`, from no current, gives `I = -(M * RAMP_RATE / R) * (1 - exp(-R t / L))`
        let current_final: f64 = -mutual_inductance * RAMP_RATE / resistance; // [ampere]
        assert!(
            current_final < -1.0e3,
            "the test needs a large current, far above the absolute tolerance: {current_final}"
        );
        let element_current: &Array2<f64> = &circuit_equations.results.pf_passive[0].element_current;
        let n_time: usize = times_to_solve.len();
        assert_eq!(element_current.shape(), &[1, n_time]);
        assert_eq!(circuit_equations.results.time, times_to_solve);
        for i_time in 0..n_time {
            let current_expected: f64 = current_final * (1.0 - (-resistance * times_to_solve[i_time] / self_inductance).exp());
            assert!(
                (element_current[[0, i_time]] - current_expected).abs() < 1.0e-2 * current_final.abs(),
                "at {} second the element's current is {} ampere, but {current_expected} ampere is expected",
                times_to_solve[i_time],
                element_current[[0, i_time]]
            );
        }

        // The coil's current is prescribed, so it is the ramp, on the same timebase
        let coil_current: &Array1<f64> = &circuit_equations.results.pf_active[0].current;
        for i_time in 0..n_time {
            assert!((coil_current[i_time] - RAMP_RATE * times_to_solve[i_time]).abs() < 1.0e-6 * RAMP_RATE * RAMP_DURATION);
        }
        assert_eq!(circuit_equations.results.pf_active[0].name, "COIL");
        assert_eq!(circuit_equations.results.pf_passive[0].name, "PLATE");
    }

    #[test]
    fn times_which_cannot_be_solved_at_are_an_error() {
        let mut circuit_equations: CircuitEquations =
            CircuitEquations::new(&pf_active_ramping(), &pf_passive_one_element(), &ConductorModel::Point).expect("the circuit model can be made");

        let times_to_solve_cases: Vec<Array1<f64>> = vec![
            // Fewer than 2 times
            Array1::from_vec(vec![0.0]),
            // Not increasing
            Array1::from_vec(vec![0.0, 0.01, 0.005]),
            // Not finite
            Array1::from_vec(vec![0.0, f64::NAN]),
            // Beyond the end of the coil's prescribed current
            Array1::from_vec(vec![0.0, 2.0 * RAMP_DURATION]),
        ];
        let n_case: usize = times_to_solve_cases.len();
        for i_case in 0..n_case {
            assert!(
                circuit_equations.solve(&times_to_solve_cases[i_case], false).is_err(),
                "{}",
                times_to_solve_cases[i_case]
            );
        }
        // Nothing was solved
        assert!(circuit_equations.results.time.is_empty());
    }

    #[test]
    fn a_prescribed_current_with_fewer_than_two_times_is_an_error() {
        let mut pf_active_ids: PfActiveIds = pf_active_ramping();
        pf_active_ids.coil[0].current = SignalFlt1d {
            data: Array1::from_vec(vec![1.0e3]),
            time: Array1::from_vec(vec![0.0]),
        };

        let result: Result<CircuitEquations, String> = CircuitEquations::new(&pf_active_ids, &pf_passive_one_element(), &ConductorModel::Point);

        assert!(result.is_err());
    }
}
