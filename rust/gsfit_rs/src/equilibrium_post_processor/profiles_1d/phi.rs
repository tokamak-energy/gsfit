//! `time_slice(itime)/profiles_1d/phi`

use super::super::constant_values::ConstantValues;
use super::super::intermediate_values::IntermediateValues;
use imas_rs::EquilibriumTimeSlice;
use ndarray::Array1;

/// Calculate the toroidal flux profile, and store it in the time-slice.
///
/// The toroidal flux follows from the definition of the safety factor, `q = d(phi) / d(psi)`,
/// integrated outwards from the magnetic axis where the enclosed toroidal flux is zero.
/// For a diverted plasma `profiles_1d/q` is NaN at exactly `psi_norm = 1`, but its singularity at
/// the separatrix is integrable. The final interval is therefore integrated from the last two finite
/// `q` values without manufacturing a finite boundary value in the stored `q` profile.
///
/// # Arguments
/// * `time_slice` - the solved time-slice; `profiles_1d/phi` is written into it
pub fn calculate(time_slice: &mut EquilibriumTimeSlice, _constant_values: &ConstantValues, _intermediate_values: &mut IntermediateValues) {
    let q_profile: &Array1<f64> = &time_slice.profiles_1d.q;
    let psi_profile: &Array1<f64> = &time_slice.profiles_1d.psi;

    let boundary_diverted: bool = time_slice.boundary.r#type == 1;
    let flux_toroidal_profile: Array1<f64> = flux_toroidal_profile(q_profile, psi_profile, boundary_diverted);

    time_slice.profiles_1d.phi = flux_toroidal_profile;
}

/// Integrate `q` to give the toroidal flux profile.
///
/// Kept separate from the writer above because it is evaluated twice: once with the reconstructed
/// `q`, and once with the vacuum `q`, which is what the diamagnetic flux is measured against.
///
/// Finite intervals use the trapezoidal rule. When the final `q` is NaN, as it is at the
/// separatrix of a diverted plasma, the last interval uses `q(x) = a + b * ln(1 - x)`, fitted to the
/// last two finite points. This is the logarithmic separatrix asymptote, whose integral remains
/// finite at `x = 1`. Here `x = psi_norm`, recovered from the linear `psi` profile.
///
/// A limited plasma's `q` is finite at `psi_norm = 1`, so a NaN there means its boundary surface
/// could not be found. Then, or if the fit cannot be formed, the final toroidal-flux value remains
/// NaN rather than silently using an arbitrary endpoint.
///
/// # Arguments
/// * `q_profile` - the safety factor profile [dimensionless]
/// * `psi_profile` - the poloidal flux profile [weber]
/// * `boundary_diverted` - whether the plasma boundary passes through an X-point
///
/// # Returns
/// * `flux_toroidal_profile` - the enclosed toroidal flux profile [weber]
pub(in crate::equilibrium_post_processor) fn flux_toroidal_profile(q_profile: &Array1<f64>, psi_profile: &Array1<f64>, boundary_diverted: bool) -> Array1<f64> {
    let n_psi_norm: usize = psi_profile.len();
    assert_eq!(q_profile.len(), n_psi_norm);

    let mut flux_toroidal_profile: Array1<f64> = Array1::from_elem(n_psi_norm, f64::NAN);
    if n_psi_norm == 0 {
        return flux_toroidal_profile;
    }

    flux_toroidal_profile[0] = 0.0; // no toroidal flux at the magnetic axis
    for i_psi_norm in 1..n_psi_norm.saturating_sub(1) {
        let avg_y: f64 = (q_profile[i_psi_norm] + q_profile[i_psi_norm - 1]) / 2.0;
        let dx: f64 = psi_profile[i_psi_norm] - psi_profile[i_psi_norm - 1];
        flux_toroidal_profile[i_psi_norm] = flux_toroidal_profile[i_psi_norm - 1] - avg_y * dx;
    }

    if n_psi_norm >= 2 {
        let i_boundary: usize = n_psi_norm - 1;
        if q_profile[i_boundary].is_finite() {
            let avg_q: f64 = 0.5 * (q_profile[i_boundary - 1] + q_profile[i_boundary]);
            let delta_psi: f64 = psi_profile[i_boundary] - psi_profile[i_boundary - 1];
            flux_toroidal_profile[i_boundary] = flux_toroidal_profile[i_boundary - 1] - avg_q * delta_psi;
        } else if boundary_diverted && n_psi_norm >= 3 && flux_toroidal_profile[i_boundary - 1].is_finite() {
            let integral_q_d_psi: Option<f64> = separatrix_interval_q_integral(q_profile, psi_profile);
            if let Some(integral_q_d_psi) = integral_q_d_psi {
                flux_toroidal_profile[i_boundary] = flux_toroidal_profile[i_boundary - 1] - integral_q_d_psi;
            }
        }
    }

    flux_toroidal_profile
}

/// Integrate `q d(psi)` over the final profile interval of a diverted plasma, where `q(psi_norm = 1)` is NaN.
fn separatrix_interval_q_integral(q_profile: &Array1<f64>, psi_profile: &Array1<f64>) -> Option<f64> {
    let n_psi_norm: usize = q_profile.len();
    let i_before: usize = n_psi_norm - 2;
    let i_before_previous: usize = n_psi_norm - 3;

    let psi_span: f64 = psi_profile[n_psi_norm - 1] - psi_profile[0];
    if psi_span == 0.0 || !psi_span.is_finite() || !q_profile[i_before].is_finite() || !q_profile[i_before_previous].is_finite() {
        return None;
    }

    let psi_norm_before: f64 = (psi_profile[i_before] - psi_profile[0]) / psi_span;
    let psi_norm_before_previous: f64 = (psi_profile[i_before_previous] - psi_profile[0]) / psi_span;
    let delta_psi_norm: f64 = 1.0 - psi_norm_before;
    if !(0.0..1.0).contains(&psi_norm_before_previous) || !(psi_norm_before_previous..1.0).contains(&psi_norm_before) || delta_psi_norm == 0.0 {
        return None;
    }

    let log_distance_before: f64 = delta_psi_norm.ln();
    let log_distance_before_previous: f64 = (1.0 - psi_norm_before_previous).ln();
    let log_coefficient: f64 = (q_profile[i_before] - q_profile[i_before_previous]) / (log_distance_before - log_distance_before_previous);
    let integral_q_d_psi_norm: f64 = delta_psi_norm * (q_profile[i_before] - log_coefficient);

    let integral_q_d_psi: f64 = psi_span * integral_q_d_psi_norm;
    integral_q_d_psi.is_finite().then_some(integral_q_d_psi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn diverted_boundary_integrates_a_logarithmic_q_singularity() {
        let psi_profile: Array1<f64> = array![2.0, 1.5, 1.25, 1.0];
        let psi_norm: Array1<f64> = (&psi_profile - psi_profile[0]) / (psi_profile[psi_profile.len() - 1] - psi_profile[0]);
        let intercept: f64 = 1.2;
        let log_coefficient: f64 = -0.4;
        let mut q_profile: Array1<f64> = psi_norm.mapv(|psi_norm_here| intercept + log_coefficient * (1.0 - psi_norm_here).ln());
        let i_boundary: usize = q_profile.len() - 1;
        q_profile[i_boundary] = f64::NAN;

        let flux_toroidal_profile: Array1<f64> = flux_toroidal_profile(&q_profile, &psi_profile, true);
        let i_before: usize = q_profile.len() - 2;
        let delta_psi_norm: f64 = 1.0 - psi_norm[i_before];
        let final_interval_expected: f64 = (psi_profile[psi_profile.len() - 1] - psi_profile[0]) * delta_psi_norm * (q_profile[i_before] - log_coefficient);

        assert_abs_diff_eq!(
            flux_toroidal_profile[flux_toroidal_profile.len() - 1] - flux_toroidal_profile[i_before],
            -final_interval_expected,
            epsilon = 1e-14
        );
        assert!(flux_toroidal_profile[flux_toroidal_profile.len() - 1].is_finite());
    }

    /// A limited plasma's `q` is finite on its boundary, and integrated with the trapezoidal rule like every other interval; a NaN
    /// there is not extrapolated over, so the boundary's toroidal flux is NaN too
    #[test]
    fn limited_boundary_uses_the_trapezoidal_rule_and_does_not_extrapolate() {
        let psi_profile: Array1<f64> = array![0.0, 0.4, 0.7, 1.0];
        let mut q_profile: Array1<f64> = psi_profile.mapv(|psi| 2.0 + 3.0 * psi);
        let i_boundary: usize = q_profile.len() - 1;

        let flux_toroidal_profile_finite: Array1<f64> = flux_toroidal_profile(&q_profile, &psi_profile, false);
        // q is linear in psi, so the trapezoidal rule is exact
        assert_abs_diff_eq!(flux_toroidal_profile_finite[i_boundary], -(2.0 + 1.5), epsilon = 1e-14);

        q_profile[i_boundary] = f64::NAN;
        let flux_toroidal_profile_nan: Array1<f64> = flux_toroidal_profile(&q_profile, &psi_profile, false);
        assert!(flux_toroidal_profile_nan[i_boundary - 1].is_finite());
        assert!(flux_toroidal_profile_nan[i_boundary].is_nan());
    }
}
