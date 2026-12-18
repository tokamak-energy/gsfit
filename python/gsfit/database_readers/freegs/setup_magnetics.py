import typing
from typing import TYPE_CHECKING

import freegs
import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import magnetics_paths

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.magnetics.magnetics import MagneticsSettings
from ..add_to_magnetics_moving_points import add_to_magnetics_isoflux
from ..add_to_magnetics_moving_points import add_to_magnetics_isoflux_boundary
from ..add_to_magnetics_moving_points import add_to_magnetics_stationary_point

if TYPE_CHECKING:
    from . import DatabaseReader


def setup_magnetics(
    self: "DatabaseReader",
    pulseNo: int,
    settings: MagneticsSettings,
    time: npt.NDArray[np.float64],
    freegs_eqs: list[freegs.equilibrium.Equilibrium],
    isofluxes: list[dict[str, typing.Any]] | None = None,
    isoflux_boundaries: list[dict[str, typing.Any]] | None = None,
    stationary_points: list[dict[str, typing.Any]] | None = None,
    **kwargs: typing.Any,
) -> Magnetics:
    """
    This method makes the IMAS `magnetics` IDS, `gsfit_rs.imas.Magnetics`.

    :param pulseNo: Pulse number. Not used: the magnetic sensors are read from the FreeGS equilibria
    :param settings: `MagneticsSettings` object containing the XML settings read from the `settings` directory. Not used: the magnetic sensors
        are read from the FreeGS equilibria
    :param time: The timebase of `freegs_eqs` [second]
    :param freegs_eqs: The FreeGS equilibria the synthetic measurements are made from, one for each time
    :param isofluxes: (optional) The isoflux constraints, each a dictionary of the keyword arguments of `add_to_magnetics_isoflux`
    :param isoflux_boundaries: (optional) The isoflux boundary constraints, each a dictionary of the keyword arguments of
        `add_to_magnetics_isoflux_boundary`
    :param stationary_points: (optional) The stationary point constraints, each a dictionary of the keyword arguments of
        `add_to_magnetics_stationary_point`
    :param kwargs: The other keyword arguments of `Gsfit.run`, which this method does not use

    **This method is specific to FreeGS.**

    The sensors are FreeGS's, `tokamak.sensors`, and their measurements are what `tokamak.takeMeasurements` stored on each equilibrium's sensors:
    1. `magnetics/b_field_pol_probe`: the `freegs.machine.PoloidalFieldSensor`s. FreeGS's `theta` is GSFit's angle, counter-clockwise from `grad(R)`
    2. `magnetics/flux_loop`: the `freegs.machine.FluxLoopSensor`s. FreeGS's flux is per radian, so it is multiplied by `2 * pi` to give GSFit's `psi`
    3. `magnetics/rogowski_coil`: one Rogowski coil, `plasma_current_rogowski`, goes around FreeGS's wall, measuring the plasma current

    There is no diamagnetic loop.
    The constraints at points which can move, `magnetics/isoflux`, `magnetics/isoflux_boundary` and `magnetics/stationary_point`, are not FreeGS's,
    so they are passed to `Gsfit.run`, e.g. `gsfit_controller.run(time=time, freegs_eqs=freegs_eqs, isofluxes=isofluxes)`, and added by the functions
    in `python/gsfit/database_readers/add_to_magnetics_moving_points.py`. Each needs its fit settings in the equilibrium's settings, e.g.
    `equilibrium/constraints_isoflux.xml`, with the same `name`.

    Every signal is stored on the timebase of `freegs_eqs`.
    Every sensor is added, whether or not it is fitted: which sensors are fitted, and their weights, are the equilibrium's constraints.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # Serialise the settings, which the magnetic sensors record in `magnetics/code/parameters`: none, as the sensors are read from the FreeGS
    # equilibria
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=MagneticsSettings(),
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )
    magnetics_ids: Magnetics = Magnetics()
    magnetics_ids.set(magnetics_paths.code.parameters, settings_xml.parameters_value)

    # The machine does not change in time, so the sensors are read from the first equilibrium, and only their measurements from each one
    freegs_tokamak = freegs_eqs[0].tokamak
    n_time: int = len(time)
    n_sensor: int = len(freegs_tokamak.sensors)
    sensors_measurement: npt.NDArray[np.float64] = np.full((n_time, n_sensor), np.nan)
    for i_time in range(n_time):
        for i_sensor in range(n_sensor):
            sensors_measurement[i_time, i_sensor] = freegs_eqs[i_time].tokamak.sensors[i_sensor].measurement

    # Each sensor is a poloidal field probe or a flux loop, which are kept in FreeGS's order
    i_sensors_b_field_pol_probe: list[int] = []
    i_sensors_flux_loop: list[int] = []
    for i_sensor in range(n_sensor):
        sensor = freegs_tokamak.sensors[i_sensor]
        if isinstance(sensor, freegs.machine.PoloidalFieldSensor):
            i_sensors_b_field_pol_probe.append(i_sensor)
        elif isinstance(sensor, freegs.machine.FluxLoopSensor):
            i_sensors_flux_loop.append(i_sensor)
        else:
            raise TypeError(f"FreeGS's sensor `{sensor.name}` is a `{type(sensor).__name__}`, which is not read")

    # The poloidal field probes
    n_b_field_pol_probe: int = len(i_sensors_b_field_pol_probe)
    b_field_pol_probes_name: list[str] = []
    b_field_pol_probes_r: npt.NDArray[np.float64] = np.full(n_b_field_pol_probe, np.nan)  # [metre]
    b_field_pol_probes_z: npt.NDArray[np.float64] = np.full(n_b_field_pol_probe, np.nan)  # [metre]
    b_field_pol_probes_poloidal_angle: npt.NDArray[np.float64] = np.full(n_b_field_pol_probe, np.nan)  # [radian]
    for i_b_field_pol_probe in range(n_b_field_pol_probe):
        b_field_pol_probe = freegs_tokamak.sensors[i_sensors_b_field_pol_probe[i_b_field_pol_probe]]
        b_field_pol_probes_name.append(b_field_pol_probe.name)
        b_field_pol_probes_r[i_b_field_pol_probe] = b_field_pol_probe.R
        b_field_pol_probes_z[i_b_field_pol_probe] = b_field_pol_probe.Z
        b_field_pol_probes_poloidal_angle[i_b_field_pol_probe] = b_field_pol_probe.theta
    magnetics_ids.allocate(magnetics_paths.b_field_pol_probe, n_b_field_pol_probe)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].name, b_field_pol_probes_name)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.r, b_field_pol_probes_r)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.z, b_field_pol_probes_z)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].poloidal_angle, b_field_pol_probes_poloidal_angle)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].field.time, np.tile(time, (n_b_field_pol_probe, 1)))
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].field.data, sensors_measurement[:, i_sensors_b_field_pol_probe].T)

    # The flux loops, each a loop all the way around the machine, `poloidal_flux`, with one position
    n_flux_loop: int = len(i_sensors_flux_loop)
    flux_loops_name: list[str] = []
    flux_loops_r: npt.NDArray[np.float64] = np.full(n_flux_loop, np.nan)  # [metre]
    flux_loops_z: npt.NDArray[np.float64] = np.full(n_flux_loop, np.nan)  # [metre]
    for i_flux_loop in range(n_flux_loop):
        flux_loop = freegs_tokamak.sensors[i_sensors_flux_loop[i_flux_loop]]
        flux_loops_name.append(flux_loop.name)
        flux_loops_r[i_flux_loop] = flux_loop.R
        flux_loops_z[i_flux_loop] = flux_loop.Z
    magnetics_ids.allocate(magnetics_paths.flux_loop, n_flux_loop)
    for i_flux_loop in range(n_flux_loop):
        magnetics_ids.allocate(magnetics_paths.flux_loop[i_flux_loop].position, 1)
    magnetics_ids.set(magnetics_paths.flux_loop[:].name, flux_loops_name)
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.name, ["poloidal_flux"] * n_flux_loop)
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.index, np.full(n_flux_loop, 1))
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.description, ["Poloidal flux loop"] * n_flux_loop)
    magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].r, flux_loops_r)
    magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].z, flux_loops_z)
    magnetics_ids.set(magnetics_paths.flux_loop[:].flux.time, np.tile(time, (n_flux_loop, 1)))
    # Converted from FreeGS's "weber / radian" to "weber"
    magnetics_ids.set(magnetics_paths.flux_loop[:].flux.data, 2.0 * np.pi * sensors_measurement[:, i_sensors_flux_loop].T)

    # One Rogowski coil goes around FreeGS's wall, measuring the plasma current
    wall_r: npt.NDArray[np.float64] = np.asarray(freegs_tokamak.wall.R, dtype=np.float64)  # [metre]
    wall_z: npt.NDArray[np.float64] = np.asarray(freegs_tokamak.wall.Z, dtype=np.float64)  # [metre]
    plasma_current: npt.NDArray[np.float64] = np.full(n_time, np.nan)  # [ampere]
    for i_time in range(n_time):
        plasma_current[i_time] = freegs_eqs[i_time].plasmaCurrent()
    magnetics_ids.allocate(magnetics_paths.rogowski_coil, 1)
    magnetics_ids.set(magnetics_paths.rogowski_coil[0].name, "plasma_current_rogowski")
    magnetics_ids.allocate(magnetics_paths.rogowski_coil[0].position, len(wall_r))
    magnetics_ids.set(magnetics_paths.rogowski_coil[0].position[:].r, wall_r)
    magnetics_ids.set(magnetics_paths.rogowski_coil[0].position[:].z, wall_z)
    magnetics_ids.set(magnetics_paths.rogowski_coil[0].current.time, time)
    magnetics_ids.set(magnetics_paths.rogowski_coil[0].current.data, plasma_current)

    # The constraints at points which can move, passed to `Gsfit.run`
    if isofluxes is not None:
        for isoflux in isofluxes:
            add_to_magnetics_isoflux(magnetics_ids, **isoflux)
    if isoflux_boundaries is not None:
        for isoflux_boundary in isoflux_boundaries:
            add_to_magnetics_isoflux_boundary(magnetics_ids, **isoflux_boundary)
    if stationary_points is not None:
        for stationary_point in stationary_points:
            add_to_magnetics_stationary_point(magnetics_ids, **stationary_point)

    return magnetics_ids
