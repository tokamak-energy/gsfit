//! `calculate_plasma_current_components`, which calculates every component of the plasma current from the IDSs.

use super::collisionality::electrons_collisionality_norm;
use super::current_beam_driven::current_beam_driven;
use super::current_bootstrap::current_bootstrap;
use super::current_diamagnetic::current_diamagnetic;
use super::current_ohmic::current_ohmic;
use super::current_pfirsch_schluter::current_pfirsch_schluter;
use super::plasma_current_components::PlasmaCurrentComponents;
use imas::Equilibrium as EquilibriumIds;
use imas::ids::core_profiles::CoreProfiles as CoreProfilesIds;
use imas::ids::core_sources::CoreSources as CoreSourcesIds;

/// The neutral beams' `core_sources/source(i1)/identifier/index`, from the data dictionary's `core_source_identifier.xml`
const NBI_IDENTIFIER_INDEX: i32 = 2;

/// Calculate the components of the toroidal plasma current on every time-slice of the equilibrium, from the IDSs.
///
/// In this order:
/// * the diamagnetic and Pfirsch-Schlüter currents, from the equilibrium's `p'` and flux surfaces
/// * the bootstrap current, from the kinetic profiles, written to `core_sources` as the source "bootstrap_current"
/// * the ohmic current, from the kinetic profiles' parallel electric field, written to `core_sources` as the source "ohmic", with the
///   neoclassical conductivity
/// * the beam-driven current, only when `core_sources` has the neutral beams' source ("NBI"): its fast ions' current, shielded by the
///   electrons, which is not written to `core_sources`
///
/// and the electron collisionality, which the bootstrap current and the neoclassical conductivity take, is written to the kinetic profiles,
/// as `core_profiles/profiles_1d(:)/electrons/collisionality_norm`, at the points of their own grid.
///
/// A time-slice the solver could not use, or without the kinetic profiles, or the neutral beams' source, which a component needs at its
/// time, has NaN in that component. The sources written are on the equilibrium's flux surfaces and times, and every source of `core_sources`
/// shares its times and `vacuum_toroidal_field`, so any source already in `core_sources`, such as the neutral beams', must be at the
/// equilibrium's times, with the equilibrium's `vacuum_toroidal_field`.
///
/// # Arguments
/// * `equilibrium` - the post-processed Equilibrium IDS
/// * `core_profiles` - the core_profiles IDS: the kinetic profiles, on `core_profiles/profiles_1d(:)`, which the electron collisionality is
///   written into
/// * `core_sources` - the core_sources IDS: the plasma's sources, which the bootstrap and ohmic currents are written into, and which may hold
///   the neutral beams' source, `core_sources/source(i1)` with `identifier/index` 2, from a fast-ion code: `species/ion/z_ion`, the beam ions'
///   charge, and `profiles_1d(:)/time`, `/grid/rho_pol_norm` and `/j_parallel`, normalised by `core_sources/vacuum_toroidal_field/b0`, one
///   per `profiles_1d(:)`; see `current_beam_driven`
///
/// # Returns
/// The components
///
/// # Errors
/// A component or the electron collisionality cannot be calculated, with the reason; `core_profiles` and `core_sources` are not changed
/// then.
pub fn calculate_plasma_current_components(
    equilibrium: &EquilibriumIds,
    core_profiles: &mut CoreProfilesIds,
    core_sources: &mut CoreSourcesIds,
) -> Result<PlasmaCurrentComponents, String> {
    // The kinetic profiles and the sources are written into copies, which replace `core_profiles` and `core_sources` once everything has
    // been calculated, so that they are not changed when something cannot be
    let mut core_profiles_written: CoreProfilesIds = core_profiles.clone();
    let mut core_sources_written: CoreSourcesIds = core_sources.clone();
    let mut plasma_current_components: PlasmaCurrentComponents = PlasmaCurrentComponents::new(equilibrium);

    current_diamagnetic(equilibrium, &mut plasma_current_components)?;
    current_pfirsch_schluter(equilibrium, &mut plasma_current_components)?;
    current_bootstrap(equilibrium, &core_profiles_written, &mut core_sources_written, &mut plasma_current_components)?;
    current_ohmic(equilibrium, &core_profiles_written, &mut core_sources_written, &mut plasma_current_components)?;
    let n_source: usize = core_sources_written.source.len();
    let mut with_source_nbi: bool = false;
    for i_source in 0..n_source {
        if core_sources_written.source[i_source].identifier.index == NBI_IDENTIFIER_INDEX {
            with_source_nbi = true;
        }
    }
    if with_source_nbi {
        current_beam_driven(equilibrium, &core_profiles_written, &core_sources_written, &mut plasma_current_components)?;
    }
    electrons_collisionality_norm(equilibrium, &mut core_profiles_written)?;

    *core_profiles = core_profiles_written;
    *core_sources = core_sources_written;

    Ok(plasma_current_components)
}
