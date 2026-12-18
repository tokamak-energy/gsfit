//! `magnetics/ip(i1)`: the plasma current, one for each method of calculating it

use crate::grad_shafranov::GradShafranov;
use imas::EquilibriumConstraints0dIpLike;
use imas::ids::magnetics::{Magnetics as MagneticsIds, MagneticsMethodDistinct};
use ndarray::Array1;

/// Rust only methods, copying the plasma current into the Equilibrium IDS
impl GradShafranov {
    /// Copy the plasma current from the Magnetics IDS onto every time-slice of the Equilibrium IDS, as
    /// `equilibrium/time_slice(itime)/constraints/ip`. This does part of the work of `GradShafranov::copy_from_magnetics_ids`;
    /// see it for what is stored.
    ///
    /// # Arguments
    /// * `magnetics` - the magnetic sensors, holding the plasma current in `magnetics/ip`
    ///
    /// # Errors
    /// Why the plasma current cannot be interpolated onto the reconstruction times, e.g. because its timebase does not cover them.
    pub fn copy_from_magnetics_ids_ip(&mut self, magnetics: &MagneticsIds) -> Result<(), String> {
        let times_to_reconstruct: Array1<f64> = self.equilibrium_ids.time_slice(..).time.to_array();
        let n_time: usize = times_to_reconstruct.len();

        // The data dictionary has one plasma current constraint, whereas the Magnetics IDS has one plasma current for each method of
        // calculating it, the generally recommended method first. So that one is copied
        let ip_methods: &Vec<MagneticsMethodDistinct> = &magnetics.ip;

        // Without one, the constraint is left unset. Assigned, so that calling this twice replaces it
        if ip_methods.is_empty() {
            for i_time in 0..n_time {
                self.equilibrium_ids.time_slice[i_time].constraints.ip = EquilibriumConstraints0dIpLike::default();
            }
            return Ok(());
        }

        // The plasma current is on the experimental timebase, so it is interpolated onto the times of the time-slices
        // of the Equilibrium IDS
        let method_name: &str = &ip_methods[0].method_name;
        let interpolator: interpolation::Dim1Linear = interpolation::Dim1Linear::new(ip_methods[0].time.clone(), ip_methods[0].data.clone())
            .map_err(|error: interpolation::Error| format!("cannot interpolate `magnetics/ip(0)/data` ({method_name}): {error:?}"))?;
        let measured: Array1<f64> = interpolator.interpolate_array1(&times_to_reconstruct).map_err(|error: interpolation::Error| {
            format!("cannot interpolate `magnetics/ip(0)/data` ({method_name}) onto the reconstruction times: {error:?}")
        })?;

        // Assigned, so that calling this twice replaces the plasma current
        for i_time in 0..n_time {
            self.equilibrium_ids.time_slice[i_time].constraints.ip = EquilibriumConstraints0dIpLike {
                name: method_name.to_string(),
                measured: measured[i_time],
                source: "magnetics/ip(0)/data".to_string(),
                time_measurement: times_to_reconstruct[i_time],
                ..Default::default()
            };
        }

        Ok(())
    }
}
