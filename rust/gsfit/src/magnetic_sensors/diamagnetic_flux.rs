//! `magnetics/diamagnetic_flux(i1)`: the diamagnetic flux. The data dictionary allows one for each method of calculating it, but GSFit
//! accepts only one, `magnetics/diamagnetic_flux(0)`, as the Equilibrium IDS has a single diamagnetic flux constraint. The signals of
//! several diamagnetic loops are averaged into one before it is added

use crate::grad_shafranov::GradShafranov;
use imas::EquilibriumConstraints0dB0Like;
use imas::ids::magnetics::{Magnetics as MagneticsIds, MagneticsMethodDistinct};
use ndarray::Array1;

/// Rust only methods, copying the diamagnetic flux into the Equilibrium IDS
impl GradShafranov {
    /// Copy the diamagnetic flux from the Magnetics IDS, `magnetics/diamagnetic_flux(0)`, onto every time-slice of the Equilibrium IDS,
    /// as `equilibrium/time_slice(itime)/constraints/diamagnetic_flux`. This does part of the work of
    /// `GradShafranov::copy_from_magnetics_ids`; see it for what is stored.
    ///
    /// # Arguments
    /// * `magnetics` - the magnetic sensors, holding the diamagnetic flux in `magnetics/diamagnetic_flux`
    ///
    /// A time-slice the diamagnetic flux cannot be interpolated onto, e.g. because its timebase does not cover it, gets the
    /// diamagnetic flux constraint with a `weight` and `measured` of 0, so it is not fitted to it.
    ///
    /// When the fit settings do not include the diamagnetic flux, `include` is false, it may be missing from the Magnetics IDS, in which
    /// case every time-slice gets a NaN diamagnetic flux constraint.
    ///
    /// # Errors
    /// The diamagnetic flux is included in the fit settings but not in the Magnetics IDS, the Magnetics IDS holds more than one diamagnetic flux,
    /// or the diamagnetic flux cannot be made into an interpolator, e.g. because its time and data differ in length.
    pub fn copy_from_magnetics_ids_diamagnetic_flux(&mut self, magnetics: &MagneticsIds) -> Result<(), String> {
        let times_to_reconstruct: Array1<f64> = self.equilibrium_ids.time_slice(..).time.to_array();
        let n_time: usize = times_to_reconstruct.len();

        // The diamagnetic flux is only copied if it is in the fit settings: `equilibrium_settings/constraints/diamagnetic_flux`
        // The constraint is always assigned, so that calling this twice replaces it.
        let Some(settings_diamagnetic_flux) = &self.settings_equilibrium.constraints.diamagnetic_flux else {
            for i_time in 0..n_time {
                self.equilibrium_ids.time_slice[i_time].constraints.diamagnetic_flux = EquilibriumConstraints0dB0Like::default();
            }
            return Ok(());
        };
        let weight: f64 = settings_diamagnetic_flux.weight;
        let expected_value: f64 = settings_diamagnetic_flux.expected_value;
        let include: bool = settings_diamagnetic_flux.include;

        // The Equiliibrium IDS has a single diamagnetic flux constraint
        let diamagnetic_fluxes: &Vec<MagneticsMethodDistinct> = &magnetics.diamagnetic_flux;
        let n_diamagnetic_flux: usize = diamagnetic_fluxes.len();
        // If the diamagnetic flux is missing from the Magnetics IDS
        if n_diamagnetic_flux == 0 {
            // Raise exception if the diamagnetic flux is requuired
            if include {
                return Err(
                    "the diamagnetic flux is included in the fit settings, `equilibrium_settings/constraints/diamagnetic_flux`, but not in the magnetics IDS, `magnetics/diamagnetic_flux`"
                        .to_string(),
                );
            }
            // Set diamagnetic flux in the Equilibrium IDS to default values (=NAN) if not included
            for i_time in 0..n_time {
                self.equilibrium_ids.time_slice[i_time].constraints.diamagnetic_flux = EquilibriumConstraints0dB0Like::default();
            }
            return Ok(());
        }

        // Presently we only support one diamagnetic flux in the Magnetics IDS.
        // Perhaps in the future we should take an average?
        if n_diamagnetic_flux > 1 {
            return Err(format!(
                "the magnetics IDS holds {n_diamagnetic_flux} diamagnetic fluxes, `magnetics/diamagnetic_flux`, but GSFit accepts only one, as the \
                 equilibrium IDS has a single diamagnetic flux constraint: average the diamagnetic loops' signals into one before adding it"
            ));
        }

        // Take the diamagnetic flux from the Magnetics IDS
        let diamagnetic_flux: &MagneticsMethodDistinct = &diamagnetic_fluxes[0];

        // Create an interpolator from experimental time onto the equilibrium timebase.
        let interpolator: interpolation::Dim1Linear =
            interpolation::Dim1Linear::new(diamagnetic_flux.time.clone(), diamagnetic_flux.data.clone()).map_err(|error: interpolation::Error| {
                format!(
                    "cannot interpolate `magnetics/diamagnetic_flux(0)/data` ({}): {error:?}",
                    diamagnetic_flux.method_name
                )
            })?;

        // Loop over Equilibrium IDS time-slices
        for i_time in 0..n_time {
            self.equilibrium_ids.time_slice[i_time].constraints.diamagnetic_flux.source = "magnetics/diamagnetic_flux(0)/data".to_string();
            self.equilibrium_ids.time_slice[i_time].constraints.diamagnetic_flux.time_measurement = times_to_reconstruct[i_time];

            // A time-slice the diamagnetic flux cannot be interpolated onto, e.g. one outside its timebase, is not fitted to it: its weight is 0.
            // The weight is set in both cases, so that calling this twice replaces it
            let measured_or_error: Result<f64, interpolation::Error> = interpolator.interpolate_scalar(times_to_reconstruct[i_time]);
            match measured_or_error {
                Ok(measured) => {
                    self.equilibrium_ids.time_slice[i_time].constraints.diamagnetic_flux.measured = measured;
                    self.equilibrium_ids.time_slice[i_time].constraints.diamagnetic_flux.weight = weight;
                    self.equilibrium_ids.time_slice[i_time].constraints.diamagnetic_flux.expected_value = expected_value;
                }
                Err(_) => {
                    // Sometimes the diamagnetic measurement ends early.
                    // In that case set the measured value to 0 and the weight to 0, so it is not fitted.
                    self.equilibrium_ids.time_slice[i_time].constraints.diamagnetic_flux.measured = 0.0;
                    self.equilibrium_ids.time_slice[i_time].constraints.diamagnetic_flux.weight = 0.0;
                    self.equilibrium_ids.time_slice[i_time].constraints.diamagnetic_flux.expected_value = 0.0;
                }
            }
        }

        Ok(())
    }
}
