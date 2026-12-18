import typing
from typing import Protocol

from gsfit_rs import GradShafranov
from gsfit_rs.imas import CoreProfiles
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import PfActive
from gsfit_rs.imas import PfPassive
from gsfit_rs.imas import PulseSchedule
from gsfit_rs.imas import Tf
from gsfit_rs.imas import Wall

from ..settings_schema.python.core_profiles.core_profiles import CoreProfilesSettings
from ..settings_schema.python.equilibrium.equilibrium import EquilibriumSettings
from ..settings_schema.python.magnetics.magnetics import MagneticsSettings
from ..settings_schema.python.pf_active.pf_active import PfActiveSettings
from ..settings_schema.python.pf_passive.pf_passive import PfPassiveSettings
from ..settings_schema.python.pulse_schedule.pulse_schedule import PulseScheduleSettings
from ..settings_schema.python.tf.tf import TfSettings
from ..settings_schema.python.timeslices import Timeslices
from ..settings_schema.python.wall.wall import WallSettings


class DatabaseReaderProtocol(Protocol):
    """
    Protocol for reading experimental data.
    Each method makes one of the objects GSFit reads:
    the Rust `GradShafranov` class, and the IMAS `pf_active`, `pf_passive`, `tf`, `wall` and `magnetics` IDSs.

    The Protocol defines the inputs and outputs of each method.
    New database readers should be implemented **all** methods.

    The one exception is `setup_pulse_schedule`, which initialises the optional `pulse_schedule`.
    It has a default here, returning `None`, so a reader for a machine with no gaps to measure need not implement it.
    """

    def setup_equilibrium(
        self,
        pulseNo: int,
        settings: EquilibriumSettings,
        timeslices: Timeslices,
        **kwargs: dict[str, typing.Any],
    ) -> GradShafranov:
        """
        This method makes the empty IMAS `equilibrium` IDS, `gsfit_rs.imas.Equilibrium`, with one time-slice for each time to reconstruct,
        and initialises the Rust `GradShafranov` class with it, which fills its own copy from GSFit's own settings.

        :param pulseNo: Pulse number, used to read from the database
        :param settings: `EquilibriumSettings` object containing the XML settings read from the `settings` directory
        :param timeslices: The times to reconstruct, `timeslices.xml`, which `GSFIT_code_settings.xml` links to
        :param kwargs: Additional objects, such as FreeGNSKE object

        Which times to reconstruct is the reader's to choose: `empty_equilibrium_ids` makes the empty IDS with the times `timeslices` gives,
        and a reader for a database which says which times to reconstruct can make it with those instead. Each time-slice holds only its
        `time`, and the times increase.

        Everything else is made from GSFit's own settings. `equilibrium/code/parameters` holds them as XML: `equilibrium.xml`, with
        each file it links to written in its link's place. `GradShafranov` validates the XML against its XML schema, reads it into structs
        generated from that XML schema, and makes everything else from them: on every time-slice, the grid and the magnetic sensors'
        weights, and alongside the IDS, the Greens tables between the grid points, `greens_tables/grid/plasma`, and the p' and ff' source
        functions. So **pass all the settings**: settings which leave out a required element do not follow their XML schema, and are refused.

        The output of this method must always be a `GradShafranov` object.

        At a minimum this method should look like this:
        ```python
        # The empty Equilibrium IDS, with one time-slice for each time to reconstruct
        equilibrium_ids = empty_equilibrium_ids(timeslices)

        # Initialise the GradShafranov Rust class, with the settings it fills the IDS from, which it records in `equilibrium/code/parameters`,
        # and reads into structs. See `serialise_python_dataclass_to_imas_parameters_input`
        equilibrium = GradShafranov(parameters_input, equilibrium_ids)

        return equilibrium
        ```
        """
        ...

    def setup_pf_active(self, pulseNo: int, settings: PfActiveSettings, **kwargs: dict[str, typing.Any]) -> PfActive:
        """
        This method makes the IMAS `pf_active` IDS, `gsfit_rs.imas.PfActive`.

        :param pulseNo: Pulse number, used to read from the database
        :param settings: `PfActiveSettings` object containing the XML settings read from the `settings` directory
        :param kwargs: Additional objects, such as FreeGSNKE object

        Initialising requires reading data from:
        1. Database reading (e.g. MDSplus, or FreeGSNKE object): Which contains the coil geometry and current measurements

        One `pf_active/coil(i1)` is added for each poloidal field (PF) coil, with one rectangular `element(i2)` per filament.
        Each filament is a single turn, so `coil(i1)/current` is the current per turn.

        **Each coil's `name` must be unique**: the sensors and the solver match up the PF coils by name.

        **Store the experimental signal**, on its own timebase, not one interpolated onto the reconstruction times.
        `GradShafranov.copy_from_pf_active_ids` interpolates it itself, so the timebase must cover every time being reconstructed.

        **`current` is signed**: positive means counter-clockwise viewed from above.

        **Each filament's `width` and `height` must be positive.**
        The Greens functions treat each filament as a conductor of that size, unless the equilibrium's `numerics/greens/conductor_model` is
        `point`, and the circuit equations calculate the inductances between the coils from them.

        **A coil whose voltage is prescribed has a `voltage` too**, which `CircuitEquations` reads; every other coil's current is prescribed.

        Different machines will use different data stores for the coil geometry and currents.
        This Protocol allows different database readers to be selected.
        The output of this method must always be a `gsfit_rs.imas.PfActive`.
        GSFit checks the PF coils when it reads them: each needs a `name` of its own, at least one element, and a `current` with one value for
        each time, and each element a rectangle, `geometry_type` = 2, at a positive major radius `r`, of a positive `width` and `height`, at a
        finite height `z`.

        At a minimum this method should look like this:
        ```python
        pf_active_ids: PfActive = PfActive()

        # The settings the PF coils are built from, where IMAS records the parameters of the code which made an IDS.
        # See `serialise_python_dataclass_to_imas_parameters_input`
        pf_active_ids.set(pf_active_paths.code.parameters, parameters_input.parameters_value)

        # All of the PF coils
        pf_coil_names: list[str] = [...]  # read from a database
        pf_coil_element_r: list[npt.NDArray[np.float64]] = [...]  # read from a database, one array per coil, one value per filament [metre]
        ...  # and likewise `pf_coil_element_z`, `pf_coil_element_width`, `pf_coil_element_height`, and each coil's current, per turn,
        # `pf_coil_current_time` and `pf_coil_current_data`
        n_pf_coil: int = len(pf_coil_names)
        pf_active_ids.allocate(pf_active_paths.coil, n_pf_coil)
        pf_active_ids.set(pf_active_paths.coil[:].name, pf_coil_names)
        # The coils have different numbers of filaments, so they are written one coil at a time
        for i_pf_coil in range(n_pf_coil):
            n_element: int = len(pf_coil_element_r[i_pf_coil])
            pf_active_ids.allocate(pf_active_paths.coil[i_pf_coil].element, n_element)
            pf_active_ids.set(pf_active_paths.coil[i_pf_coil].element[:].turns_with_sign, np.ones(n_element))
            pf_active_ids.set(pf_active_paths.coil[i_pf_coil].element[:].geometry.geometry_type, np.full(n_element, 2))  # rectangle
            pf_active_ids.set(pf_active_paths.coil[i_pf_coil].element[:].geometry.rectangle.r, pf_coil_element_r[i_pf_coil])
            ...  # and likewise `z`, `width` and `height`
            pf_active_ids.set(pf_active_paths.coil[i_pf_coil].current.time, pf_coil_current_time[i_pf_coil])
            pf_active_ids.set(pf_active_paths.coil[i_pf_coil].current.data, pf_coil_current_data[i_pf_coil])

        return pf_active_ids
        ```
        """
        ...

    def setup_pf_passive(self, pulseNo: int, settings: PfPassiveSettings, **kwargs: dict[str, typing.Any]) -> PfPassive:
        """
        This method makes the IMAS `pf_passive` IDS, `gsfit_rs.imas.PfPassive`: the passive toroidal conductors.

        :param pulseNo: Pulse number, used to read from the database
        :param settings: `PfPassiveSettings` object containing the XML settings read from the `settings` directory
        :param kwargs: Additional objects, such as FreeGSNKE object

        The passive conductors are machine data only: where they are and their resistivity, read from a database (e.g. MDSplus, or a
        FreeGSNKE object). **Add every passive conductor the database holds**: which of them to fit, and how (e.g. a constant current density,
        or an eigenmode decomposition), is the equilibrium's, `equilibrium/pf_passive_dof.xml`, which `GradShafranov.copy_from_pf_passive_ids`
        reads, finding each passive conductor by its `name`.

        One `pf_passive/loop(i1)` is added for each passive conductor, with one `element(i2)` per filament.

        **Each loop's `name` must be unique**, and is the name `pf_passive_dof.xml` gives it: the equilibrium, the sensors and the solver match up
        the passive conductors by name.

        **Each filament is a parallelogram, described as the data dictionary's `oblique`**: from one of its corners, the reference point `r`, `z`,
        with the lengths of the two sides which meet there, `length_alpha` and `length_beta`, and their angles, `alpha` counter-clockwise from the
        R axis, and `beta` counter-clockwise from the Z axis. A database which describes filaments in another way, e.g. ST40's ELMAG, which uses
        EFIT's centre, widths and angles, must be converted.

        Each element's area is calculated from its geometry wherever GSFit needs it, so `element(i2)/area` need not be filled.

        Different machines will use different data stores for the passive conductor coordinates.
        This Protocol allows different database readers to be selected.
        The output of this method must always be a `gsfit_rs.imas.PfPassive`.
        GSFit checks the passive conductors when it reads them: each needs a `name` of its own and at least one element, and each element an
        oblique parallelogram, `geometry_type` = 3, at a positive major radius `r`, with sides of positive length, at a finite height `z`, and
        with finite angles. A passive conductor fitted with eigenmodes, or in the circuit equations, needs a positive `resistivity` too.

        At a minimum this method should look like this:
        ```python
        pf_passive_ids: PfPassive = PfPassive()

        # The settings the passive conductors are built from, where IMAS records the parameters of the code which made an IDS.
        # See `serialise_python_dataclass_to_imas_parameters_input`
        pf_passive_ids.set(pf_passive_paths.code.parameters, parameters_input.parameters_value)

        # All of the passive toroidal conductors
        loop_names: list[str] = [...]  # need to be same in database and `pf_passive_dof.xml` file
        loop_resistivity: list[float] = [...]  # read from a database [ohm * metre]
        loop_oblique_r: list[npt.NDArray[np.float64]] = [...]  # read from a database, one array per loop, one value per filament [metre]
        ...  # and likewise `loop_oblique_z`, `loop_oblique_length_alpha`, `loop_oblique_length_beta`, `loop_oblique_alpha` and `loop_oblique_beta`
        n_loop: int = len(loop_names)
        pf_passive_ids.allocate(pf_passive_paths.loop, n_loop)
        pf_passive_ids.set(pf_passive_paths.loop[:].name, loop_names)
        pf_passive_ids.set(pf_passive_paths.loop[:].resistivity, np.array(loop_resistivity))
        # The loops have different numbers of filaments, so they are written one loop at a time
        for i_loop in range(n_loop):
            n_element: int = len(loop_oblique_r[i_loop])
            pf_passive_ids.allocate(pf_passive_paths.loop[i_loop].element, n_element)
            pf_passive_ids.set(pf_passive_paths.loop[i_loop].element[:].turns_with_sign, np.ones(n_element))
            pf_passive_ids.set(pf_passive_paths.loop[i_loop].element[:].geometry.geometry_type, np.full(n_element, 3))  # oblique
            pf_passive_ids.set(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.r, loop_oblique_r[i_loop])
            ...  # and likewise `z`, `length_alpha`, `length_beta`, `alpha` and `beta`

        return pf_passive_ids
        ```
        """
        ...

    def setup_tf(self, pulseNo: int, settings: TfSettings, **kwargs: dict[str, typing.Any]) -> Tf:
        """
        This method makes the IMAS `tf` IDS, `gsfit_rs.imas.Tf`.

        :param pulseNo: Pulse number, used to read from the database
        :param settings: `TfSettings` object containing the XML settings read from the `settings` directory
        :param kwargs: Additional objects, such as FreeGNSKE object

        Initialising requires reading data from:
        1. Database reading (e.g. MDSplus, or FreeGSNKE object): Which contains the toroidal field measurement

        Two nodes are filled, with the settings the toroidal field is built from in `tf/code/parameters`.
        `tf/r0` is the machine's reference major radius, the settings' `vacuum_toroidal_field_reference_radius`, which
        `GradShafranov.copy_from_tf_ids` copies onto `equilibrium/vacuum_toroidal_field/r0` so that the two IDSs cannot disagree.
        `tf/b_field_phi_vacuum_r` is the vacuum field times major radius, which is the vacuum
        poloidal-current function `f_vac = R0 * B_phi0 = mu_0 * i_rod / (2 * pi)`. The rod current
        is not stored separately: the solver recovers it as `i_rod = 2 * pi * f_vac / mu_0`.

        **Store the experimental signal**, on its own timebase, not one interpolated onto the
        reconstruction times. `GradShafranov.copy_from_tf_ids` interpolates it itself.

        **`b_field_phi_vacuum_r` is signed**: positive means counter-clockwise viewed from above.
        A reader which passes a magnitude will silently reverse the toroidal field, and with it
        `f`, `q`, `profiles_2d/b_field_phi` and the diamagnetic flux constraint.

        Different machines will use different data stores for the toroidal field.
        This Protocol allows different database readers to be selected.
        The output of this method must always be a `gsfit_rs.imas.Tf`.
        `GradShafranov.copy_from_tf_ids` checks the toroidal field when it reads it: `tf/r0` must be a positive major radius, and
        `tf/b_field_phi_vacuum_r` must have at least 2 points, with one `data` for each `time`, on a timebase which covers the
        reconstruction times.

        At a minimum this method should look like this:
        ```python
        tf_ids: Tf = Tf()

        # The settings the toroidal field is built from, where IMAS records the parameters of the code which made an IDS.
        # See `serialise_python_dataclass_to_imas_parameters_input`
        tf_ids.set(tf_paths.code.parameters, parameters_input.parameters_value)

        # The machine's reference major radius, from the settings
        tf_ids.set(tf_paths.r0, settings.vacuum_toroidal_field_reference_radius)  # [metre]

        # A machine holding a rod current converts it, `mu_0 * i_rod / (2 * pi)`; one holding `R * B_phi` writes it straight
        tf_ids.set(tf_paths.b_field_phi_vacuum_r.time, ...)  # read from a database [second]
        tf_ids.set(tf_paths.b_field_phi_vacuum_r.data, ...)  # read from a database [tesla * metre]

        return tf_ids
        ```
        """
        ...

    def setup_wall(self, pulseNo: int, settings: WallSettings, **kwargs: dict[str, typing.Any]) -> Wall:
        """
        This method makes the IMAS `wall` IDS, `gsfit_rs.imas.Wall`.

        :param pulseNo: Pulse number, used to read from the database
        :param settings: `WallSettings` object containing the XML settings read from the `settings` directory
        :param kwargs: Additional objects, such as FreeGNSKE object

        Initialising requires reading data from:
        1. Database reading (e.g. MDSplus, or FreeGSNKE object): Which contains the limiter geometry

        Only `wall/description_2d(0)/limiter` is filled, with the settings the wall is built from in
        `wall/code/parameters`. Each limiter unit is a plasma facing component, and every point of every
        unit is a candidate limit point.

        **The order the units are added in is part of the contract**: `unit(0)` is the vacuum
        vessel contour, and the solver uses that one, and only that one, as the region the
        plasma is allowed to occupy. Later units are components which protrude inside it, such
        as tiles.

        Different machines will use different data stores for the limiter geometry.
        This Protocol allows different database readers to be selected.
        The output of this method must always be a `gsfit_rs.imas.Wall`.
        `GradShafranov.copy_from_wall_ids` checks the limiter when it reads it: there must be at least one unit, and each unit's
        outline must have points, with one `z` for each `r`.

        At a minimum this method should look like this:
        ```python
        wall_ids: Wall = Wall()

        # The settings the wall is built from, where IMAS records the parameters of the code which made an IDS.
        # See `serialise_python_dataclass_to_imas_parameters_input`
        wall_ids.set(wall_paths.code.parameters, parameters_input.parameters_value)

        # One 2D description: the limiter, as a set of units, with no description of the mechanical vessel
        wall_ids.allocate(wall_paths.description_2d, 1)
        wall_ids.set(wall_paths.description_2d[0].type.index, 1)
        wall_ids.set(wall_paths.description_2d[0].type.name, "multiple_units_no_vessel")
        wall_ids.set(wall_paths.description_2d[0].type.description, "Limiter is described with multiple units, no vessel description")

        # The limiter units: the vacuum vessel contour first, then any other plasma facing components
        limiter_unit_names: list[str] = ["vacuum_vessel", ...]  # a short identifier for each unit
        limiter_unit_r: list[npt.NDArray[np.float64]] = [...]  # read from a database [metre]
        limiter_unit_z: list[npt.NDArray[np.float64]] = [...]  # read from a database [metre]
        n_limiter_unit: int = len(limiter_unit_names)
        wall_ids.allocate(wall_paths.description_2d[0].limiter.unit, n_limiter_unit)
        wall_ids.set(wall_paths.description_2d[0].limiter.unit[:].name, limiter_unit_names)
        # The outlines have different numbers of points, so they are written one unit at a time
        for i_limiter_unit in range(n_limiter_unit):
            wall_ids.set(wall_paths.description_2d[0].limiter.unit[i_limiter_unit].outline.r, limiter_unit_r[i_limiter_unit])
            wall_ids.set(wall_paths.description_2d[0].limiter.unit[i_limiter_unit].outline.z, limiter_unit_z[i_limiter_unit])

        return wall_ids
        ```
        """
        ...

    def setup_magnetics(self, pulseNo: int, settings: MagneticsSettings, **kwargs: dict[str, typing.Any]) -> Magnetics:
        """
        This method makes the IMAS `magnetics` IDS, `gsfit_rs.imas.Magnetics`.

        :param pulseNo: Pulse number, used to read from the database
        :param settings: `MagneticsSettings` object containing the XML settings read from the `settings` directory
        :param kwargs: Additional objects, such as FreeGNSKE object

        Initialising requires reading data from:
        1. Database reading (e.g. MDSplus, or FreeGSNKE object): Which contains the sensors' geometry and measurements

        Every sensor is added, whether or not it is fitted: which sensors are fitted, and their weights, are the equilibrium's constraints.
        **Each sensor's `name` must be unique, and the same as in the equilibrium's fit settings**, e.g. `constraints_b_field_pol_probe.xml`:
        GSFit finds the sensors by name.

        **Each flux loop goes all the way around the machine**: a `poloidal_flux` loop, `type/index` 1, with one `position`.

        **A Rogowski coil's contour is its `position` points**, at least 3. The stretches of the contour without a winding are its gaps,
        `rogowski_coil(i1)/gap(i2)`, a custom key, as the data dictionary has none: each runs straight from `position/first_point` to
        `position/second_point`, in the direction of the contour. A coil whose winding goes all the way around has none.

        The constraints at points which can move are added here too, as custom keys of the Magnetics IDS: the isoflux constraints, two points
        on the same flux surface, the isoflux boundary constraints, a point on the plasma boundary, and the stationary point constraints, an
        X-point or the magnetic axis. Each point is a time trace on the constraint's own timebase, which need not be the reconstruction
        times; NaN where it is not known. A reader with none of them adds none. A reader given them, rather than reading them, can add them
        with the functions in `python/gsfit/database_readers/add_to_magnetics_moving_points.py`.

        **Store the experimental signals**, each on its own timebase, not interpolated onto the reconstruction times.

        **The probes' `poloidal_angle` keeps GSFit's present definition, COCOS 13**: counter-clockwise from `grad(R)`, in the usual plot with `R` to the
        right and `Z` upwards, so an angle of `pi / 2` points towards `+Z`.
        This is not yet the data dictionary's COCOS 17, which measures it clockwise; see `rust/gsfit/src/magnetics.rs`.

        **A flux loop's `flux` is GSFit's `psi`**, the total poloidal flux, with no factor of `2 * pi`.

        **GSFit accepts only one diamagnetic flux**, `diamagnetic_flux(0)`, as the Equilibrium IDS has a single diamagnetic flux constraint, so
        the signals of several diamagnetic loops are averaged into one before it is added.

        Different machines will use different data stores for the magnetic sensors.
        This Protocol allows different database readers to be selected.
        The output of this method must always be a `gsfit_rs.imas.Magnetics`.
        GSFit checks the magnetics IDS when it reads it: each probe, flux loop and Rogowski coil needs a `name` of its own, and each of its
        positions a positive major radius `r` and a finite height `z`; each probe a finite `poloidal_angle`; each Rogowski coil's gap a `name`
        of its own within the coil, and ends at positive major radii and finite heights, which are not the same point; each measurement at
        least one time, and one value per time; and each constraint at points which can move an increasing, finite timebase, with one value
        of each point per time.

        At a minimum this method should look like this:
        ```python
        magnetics_ids: Magnetics = Magnetics()

        # The settings the magnetic sensors are built from, where IMAS records the parameters of the code which made an IDS.
        # See `serialise_python_dataclass_to_imas_parameters_input`
        magnetics_ids.set(magnetics_paths.code.parameters, parameters_input.parameters_value)

        # The poloidal field probes
        b_field_pol_probes_name: list[str] = [...]  # read from a database
        ...  # and likewise `b_field_pol_probes_r`, `b_field_pol_probes_z` and `b_field_pol_probes_poloidal_angle`, one value per probe, and each
        # probe's field, `b_field_pol_probes_time` and `b_field_pol_probes_field`, shape = [n_b_field_pol_probe, n_time]
        n_b_field_pol_probe: int = len(b_field_pol_probes_name)
        magnetics_ids.allocate(magnetics_paths.b_field_pol_probe, n_b_field_pol_probe)
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].name, b_field_pol_probes_name)
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.r, b_field_pol_probes_r)  # [metre]
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.z, b_field_pol_probes_z)  # [metre]
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].poloidal_angle, b_field_pol_probes_poloidal_angle)  # counter-clockwise from `grad(R)` [radian]
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].field.time, b_field_pol_probes_time)  # [second]
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].field.data, b_field_pol_probes_field)  # [tesla]

        # The flux loops, each with one position
        flux_loops_name: list[str] = [...]  # read from a database
        ...  # and likewise `flux_loops_r`, `flux_loops_z`, `flux_loops_time` and `flux_loops_flux`
        n_flux_loop: int = len(flux_loops_name)
        magnetics_ids.allocate(magnetics_paths.flux_loop, n_flux_loop)
        for i_flux_loop in range(n_flux_loop):
            magnetics_ids.allocate(magnetics_paths.flux_loop[i_flux_loop].position, 1)
        magnetics_ids.set(magnetics_paths.flux_loop[:].name, flux_loops_name)
        magnetics_ids.set(magnetics_paths.flux_loop[:].type.name, ["poloidal_flux"] * n_flux_loop)
        magnetics_ids.set(magnetics_paths.flux_loop[:].type.index, np.full(n_flux_loop, 1))
        magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].r, flux_loops_r)  # [metre]
        magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].z, flux_loops_z)  # [metre]
        magnetics_ids.set(magnetics_paths.flux_loop[:].flux.time, flux_loops_time)  # [second]
        magnetics_ids.set(magnetics_paths.flux_loop[:].flux.data, flux_loops_flux)  # GSFit's `psi` [weber]

        # The Rogowski coils have different numbers of points in their contours, so they are written one coil at a time
        rogowski_coils_name: list[str] = [...]  # read from a database
        ...  # and likewise each coil's contour, `rogowski_coils_r` and `rogowski_coils_z`, and current, `rogowski_coils_time` and
        # `rogowski_coils_current`
        n_rogowski_coil: int = len(rogowski_coils_name)
        magnetics_ids.allocate(magnetics_paths.rogowski_coil, n_rogowski_coil)
        for i_rogowski_coil in range(n_rogowski_coil):
            rogowski_coil_path = magnetics_paths.rogowski_coil[i_rogowski_coil]
            magnetics_ids.set(rogowski_coil_path.name, rogowski_coils_name[i_rogowski_coil])
            magnetics_ids.allocate(rogowski_coil_path.position, len(rogowski_coils_r[i_rogowski_coil]))
            magnetics_ids.set(rogowski_coil_path.position[:].r, rogowski_coils_r[i_rogowski_coil])  # [metre]
            magnetics_ids.set(rogowski_coil_path.position[:].z, rogowski_coils_z[i_rogowski_coil])  # [metre]
            magnetics_ids.set(rogowski_coil_path.current.time, rogowski_coils_time[i_rogowski_coil])  # [second]
            magnetics_ids.set(rogowski_coil_path.current.data, rogowski_coils_current[i_rogowski_coil])  # [ampere]
            # Only for a coil with gaps in its winding, read from a database: their names, `gaps_name`, and ends, e.g. `gaps_first_point_r`
            magnetics_ids.allocate(rogowski_coil_path.gap, n_gap)
            magnetics_ids.set(rogowski_coil_path.gap[:].name, gaps_name)
            magnetics_ids.set(rogowski_coil_path.gap[:].position.first_point.r, gaps_first_point_r)  # [metre]
            ...  # and likewise `position/first_point/z`, `position/second_point/r` and `position/second_point/z`

        # The diamagnetic flux
        magnetics_ids.allocate(magnetics_paths.diamagnetic_flux, 1)
        magnetics_ids.set(magnetics_paths.diamagnetic_flux[0].method_name, ...)  # how it is calculated, e.g. "DIALOOP"
        magnetics_ids.set(magnetics_paths.diamagnetic_flux[0].time, ...)  # [second]
        magnetics_ids.set(magnetics_paths.diamagnetic_flux[0].data, ...)  # [weber]

        # The constraints at points which can move, e.g. an isoflux boundary point, whose `name` is the same as in
        # `constraints_isoflux_boundary.xml`
        add_to_magnetics_isoflux_boundary(
            magnetics_ids,
            name=...,
            description=...,  # e.g. where the point is read from
            time=...,  # [second]
            position_r=...,  # NaN where not known [metre]
            position_z=...,  # [metre]
        )

        return magnetics_ids
        ```
        """
        ...

    def setup_core_profiles(self, pulseNo: int, settings: CoreProfilesSettings, **kwargs: dict[str, typing.Any]) -> CoreProfiles | None:
        """
        This method makes the IMAS `core_profiles` IDS, `gsfit_rs.imas.CoreProfiles`: the kinetic profiles which the pressure constraints
        are made from.

        :param pulseNo: Pulse number, used to read from the database
        :param settings: `CoreProfilesSettings` object containing the XML settings read from the `settings` directory
        :param kwargs: Additional objects, such as FreeGNSKE object

        **This method is optional.**
        Like `setup_pulse_schedule` it has a default, which returns `None`: the equilibrium then cannot fit pressure. `Gsfit` only calls
        it when the equilibrium fits pressure, with the `core_profiles.xml` which `GSFIT_code_settings.xml` links, and then calls
        `GradShafranov.copy_from_core_profiles_ids` with what it returns.

        Initialising requires reading data from:
        1. Database reading (e.g. MDSplus): Which contains the kinetic measurements, e.g. the Thomson scattering

        `core_profiles/profiles_2d(itime)` is filled at a list of points in the poloidal cross-section, the irregular (R, Z) grid
        `irregular_rz_na`, index 91, one time per measurement time: the points, `grid/dim1` and `grid/dim2`, the electron pressure,
        `electrons/pressure`, a custom key, and the thermal pressure, `pressure_thermal`, each of shape (n_point, 1), which
        `GradShafranov.copy_from_core_profiles_ids` makes one pressure constraint per point from. A value which was not measured, or is not
        physical, is NaN, which the equilibrium does not fit.

        **Store the experimental times**, not the reconstruction times. `GradShafranov.copy_from_core_profiles_ids` interpolates onto them
        itself.

        Different machines will use different data stores for the kinetic measurements.
        This Protocol allows different database readers to be selected.
        The output of this method must always be a `gsfit_rs.imas.CoreProfiles`, or `None`.
        GSFit checks the kinetic profiles when it reads them: each `profiles_2d(itime)` at a finite time, later than the one before it, on
        the irregular grid, at the same points, each at a positive major radius and a finite height, with one `pressure_thermal` for each.

        At a minimum this method should look like this:
        ```python
        core_profiles_ids: CoreProfiles = CoreProfiles()

        # The settings the kinetic profiles are built from, where IMAS records the parameters of the code which made an IDS.
        # See `serialise_python_dataclass_to_imas_parameters_input`
        core_profiles_ids.set(core_profiles_paths.code.parameters, parameters_input.parameters_value)

        time: npt.NDArray[np.float64] = ...  # read from a database, shape = [n_time] [second]
        point_r: npt.NDArray[np.float64] = ...  # read from a database, shape = [n_point] [metre]
        point_z: npt.NDArray[np.float64] = ...  # read from a database, shape = [n_point] [metre]
        electrons_pressure: npt.NDArray[np.float64] = ...  # read from a database, shape = [n_time, n_point] [pascal]
        pressure_thermal: npt.NDArray[np.float64] = ...  # e.g. 2 * electrons_pressure, shape = [n_time, n_point] [pascal]

        # One `profiles_2d` for each time, on the irregular (R, Z) grid `irregular_rz_na`, index 91, whose fields are on `values(i_point, 0)`
        n_time: int = len(time)
        core_profiles_ids.allocate(core_profiles_paths.profiles_2d, n_time)
        core_profiles_ids.set(core_profiles_paths.profiles_2d[:].time, time)
        core_profiles_ids.set(core_profiles_paths.profiles_2d[:].grid_type.name, ["irregular_rz_na"] * n_time)
        core_profiles_ids.set(core_profiles_paths.profiles_2d[:].grid_type.index, np.full(n_time, 91))
        core_profiles_ids.set(core_profiles_paths.profiles_2d[:].grid.dim1, np.tile(point_r, (n_time, 1)))
        core_profiles_ids.set(core_profiles_paths.profiles_2d[:].grid.dim2, np.tile(point_z, (n_time, 1)))
        core_profiles_ids.set(core_profiles_paths.profiles_2d[:].electrons.pressure, electrons_pressure[:, :, np.newaxis])
        core_profiles_ids.set(core_profiles_paths.profiles_2d[:].pressure_thermal, pressure_thermal[:, :, np.newaxis])

        return core_profiles_ids
        ```
        """

        return None

    def setup_pulse_schedule(self, pulseNo: int, settings: PulseScheduleSettings, **kwargs: dict[str, typing.Any]) -> PulseSchedule | None:
        """
        This method makes the IMAS `pulse_schedule` IDS, `gsfit_rs.imas.PulseSchedule`.

        :param pulseNo: Pulse number, used to read from the database
        :param settings: `PulseScheduleSettings` object containing the XML settings read from the `settings` directory
        :param kwargs: Additional objects, such as FreeGNSKE object

        **This method is optional.**
        Unlike every other method it has a default, which returns `None`: `GradShafranov.copy_from_pulse_schedule_ids` is then not called, and the equilibrium has no gaps.

        Initialising requires reading data from:
        1. Database reading (e.g. MDSplus): Which contains the gap definitions

        Only the gap definitions are filled, `pulse_schedule/position_control/gap(i)`, with the settings the pulse schedule is built from in
        `pulse_schedule/code/parameters`.
        A gap is a reference point and a direction, and its value is the distance from the reference point to the plasma boundary along that direction.
        `GradShafranov.copy_from_pulse_schedule_ids` copies the definitions onto every time-slice's `equilibrium/time_slice(itime)/boundary/gap`, and the equilibrium post-processor calculates each value.

        **The angle is clockwise from `grad(R)`**, in the usual plot with `R` to the right and `Z` upwards, which is the Equilibrium IDS's convention.
        So an angle of `pi / 2` points towards `-Z`.
        A machine which stores the angle counter-clockwise has to negate it.

        Different machines will use different data stores for the gap definitions.
        This Protocol allows different database readers to be selected.
        The output of this method must always be a `gsfit_rs.imas.PulseSchedule`, or `None`.
        `GradShafranov.copy_from_pulse_schedule_ids` checks the gaps when it reads them: each must have a `name` of its own, a reference point at a
        positive major radius `r` and a finite `z`, and a finite `angle`.

        At a minimum this method should look like this:
        ```python
        pulse_schedule_ids: PulseSchedule = PulseSchedule()

        # The settings the pulse schedule is built from, where IMAS records the parameters of the code which made an IDS.
        # See `serialise_python_dataclass_to_imas_parameters_input`
        pulse_schedule_ids.set(pulse_schedule_paths.code.parameters, parameters_input.parameters_value)

        # All of the gaps; a machine with no gaps allocates none
        gaps_name: list[str] = [...]  # read from a database, a short identifier for each gap
        gaps_r: npt.NDArray[np.float64] = ...  # read from a database [metre]
        gaps_z: npt.NDArray[np.float64] = ...  # read from a database [metre]
        gaps_angle: npt.NDArray[np.float64] = ...  # read from a database, clockwise from `grad(R)` [radian]
        n_gaps: int = len(gaps_name)
        pulse_schedule_ids.allocate(pulse_schedule_paths.position_control.gap, n_gaps)
        pulse_schedule_ids.set(pulse_schedule_paths.position_control.gap[:].name, gaps_name)
        pulse_schedule_ids.set(pulse_schedule_paths.position_control.gap[:].r, gaps_r)
        pulse_schedule_ids.set(pulse_schedule_paths.position_control.gap[:].z, gaps_z)
        pulse_schedule_ids.set(pulse_schedule_paths.position_control.gap[:].angle, gaps_angle)

        return pulse_schedule_ids
        ```
        """

        return None
