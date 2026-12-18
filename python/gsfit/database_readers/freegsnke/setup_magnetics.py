import typing
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from freegsnke.equilibrium_update import Equilibrium as FreeGsnkeEquilibrium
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
    freegsnke_eqs: list[FreeGsnkeEquilibrium],
    isofluxes: list[dict[str, typing.Any]] | None = None,
    isoflux_boundaries: list[dict[str, typing.Any]] | None = None,
    stationary_points: list[dict[str, typing.Any]] | None = None,
    **kwargs: typing.Any,
) -> Magnetics:
    """
    This method makes the IMAS `magnetics` IDS, `gsfit_rs.imas.Magnetics`.

    :param pulseNo: Pulse number. Not used: the magnetic sensors are read from the FreeGSNKE equilibria
    :param settings: `MagneticsSettings` object containing the XML settings read from the `settings` directory
    :param time: The timebase of `freegsnke_eqs` [second]
    :param freegsnke_eqs: The FreeGSNKE equilibria the synthetic measurements are made from, one for each time
    :param isofluxes: (optional) The isoflux constraints, each a dictionary of the keyword arguments of `add_to_magnetics_isoflux`
    :param isoflux_boundaries: (optional) The isoflux boundary constraints, each a dictionary of the keyword arguments of
        `add_to_magnetics_isoflux_boundary`
    :param stationary_points: (optional) The stationary point constraints, each a dictionary of the keyword arguments of
        `add_to_magnetics_stationary_point`
    :param kwargs: The other keyword arguments of `Gsfit.run`, which this method does not use

    **This method is specific to FreeGSNKE.**

    The sensors are FreeGSNKE's, and their measurements are what FreeGSNKE calculates from each equilibrium:
    1. `magnetics/b_field_pol_probe`: the pickup coils measuring the field in the poloidal plane, those whose `orientation` is "PARALLEL"
    2. `magnetics/flux_loop`: the flux loops. FreeGSNKE's flux is per radian, so it is multiplied by `2 * pi` to give GSFit's `psi`
    3. `magnetics/rogowski_coil`: FreeGSNKE has no Rogowski coils, so one, `plasma_current_rogowski`, goes around the limiter, measuring the
       plasma current

    There is no diamagnetic loop.
    The constraints at points which can move, `magnetics/isoflux`, `magnetics/isoflux_boundary` and `magnetics/stationary_point`, are not FreeGSNKE's,
    so they are passed to `Gsfit.run`, e.g. `gsfit_controller.run(time=time, freegsnke_eqs=freegsnke_eqs, isofluxes=isofluxes)`, and added by the
    functions in `python/gsfit/database_readers/add_to_magnetics_moving_points.py`. Each needs its fit settings in the equilibrium's settings,
    e.g. `equilibrium/constraints_isoflux.xml`, with the same `name`.

    Every signal is stored on the timebase of `freegsnke_eqs`.
    Every sensor is added, whether or not it is fitted: which sensors are fitted, and their weights, are the equilibrium's constraints.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # Serialise the settings, which the magnetic sensors record in `magnetics/code/parameters`
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=settings,
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )
    magnetics_ids: Magnetics = Magnetics()
    magnetics_ids.set(magnetics_paths.code.parameters, settings_xml.parameters_value)

    # The machine does not change in time, so the sensors are read from the first equilibrium, and only their measurements from each one
    freegsnke_tokamak = freegsnke_eqs[0].tokamak
    n_time: int = len(time)

    # Poloidal field probes: the pickup coils in the poloidal plane. `position` is (R, phi, Z), and `orientation_vector` is (R, phi, Z)
    pickups: list[dict[str, typing.Any]] = freegsnke_tokamak.probes.pickups
    n_pickup: int = len(pickups)
    pickups_field: npt.NDArray[np.float64] = np.full((n_time, n_pickup), np.nan)  # [tesla]
    for i_time in range(n_time):
        pickups_field[i_time, :] = freegsnke_tokamak.probes.calculate_pickup_value(freegsnke_eqs[i_time])
    i_pickups_b_field_pol_probe: list[int] = []
    b_field_pol_probes_name: list[str] = []
    b_field_pol_probes_r: list[float] = []  # [metre]
    b_field_pol_probes_z: list[float] = []  # [metre]
    b_field_pol_probes_poloidal_angle: list[float] = []  # [radian]
    for i_pickup in range(n_pickup):
        pickup: dict[str, typing.Any] = pickups[i_pickup]
        if pickup["orientation"] != "PARALLEL":
            continue
        orientation_r: float = float(pickup["orientation_vector"][0])
        orientation_z: float = float(pickup["orientation_vector"][2])
        if orientation_r == 0.0 and orientation_z == 0.0:
            raise ValueError(f"FreeGSNKE's pickup coil `{pickup['name']}` has no component in the poloidal plane")
        i_pickups_b_field_pol_probe.append(i_pickup)
        b_field_pol_probes_name.append(pickup["name"])
        b_field_pol_probes_r.append(float(pickup["position"][0]))
        b_field_pol_probes_z.append(float(pickup["position"][2]))
        # Counter-clockwise from `grad(R)`, GSFit's COCOS 13
        b_field_pol_probes_poloidal_angle.append(float(np.arctan2(orientation_z, orientation_r)))
    n_b_field_pol_probe: int = len(i_pickups_b_field_pol_probe)
    magnetics_ids.allocate(magnetics_paths.b_field_pol_probe, n_b_field_pol_probe)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].name, b_field_pol_probes_name)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.r, np.array(b_field_pol_probes_r, dtype=np.float64))
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.z, np.array(b_field_pol_probes_z, dtype=np.float64))
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].poloidal_angle, np.array(b_field_pol_probes_poloidal_angle, dtype=np.float64))
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].field.time, np.tile(time, (n_b_field_pol_probe, 1)))
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].field.data, pickups_field[:, i_pickups_b_field_pol_probe].T)

    # Flux loops, each a loop all the way around the machine, `poloidal_flux`, with one position. `position` is (R, Z)
    floops: list[dict[str, typing.Any]] = freegsnke_tokamak.probes.floops
    n_floop: int = len(floops)
    floops_flux: npt.NDArray[np.float64] = np.full((n_time, n_floop), np.nan)  # [weber]
    for i_time in range(n_time):
        # Converted from FreeGSNKE's "weber / radian" to "weber"
        floops_flux[i_time, :] = 2.0 * np.pi * freegsnke_tokamak.probes.calculate_fluxloop_value(freegsnke_eqs[i_time])
    flux_loops_name: list[str] = []
    flux_loops_r: npt.NDArray[np.float64] = np.full(n_floop, np.nan)  # [metre]
    flux_loops_z: npt.NDArray[np.float64] = np.full(n_floop, np.nan)  # [metre]
    for i_floop in range(n_floop):
        flux_loops_name.append(floops[i_floop]["name"])
        flux_loops_r[i_floop] = float(floops[i_floop]["position"][0])
        flux_loops_z[i_floop] = float(floops[i_floop]["position"][1])
    magnetics_ids.allocate(magnetics_paths.flux_loop, n_floop)
    for i_floop in range(n_floop):
        magnetics_ids.allocate(magnetics_paths.flux_loop[i_floop].position, 1)
    magnetics_ids.set(magnetics_paths.flux_loop[:].name, flux_loops_name)
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.name, ["poloidal_flux"] * n_floop)
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.index, np.full(n_floop, 1))
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.description, ["Poloidal flux loop"] * n_floop)
    magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].r, flux_loops_r)
    magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].z, flux_loops_z)
    magnetics_ids.set(magnetics_paths.flux_loop[:].flux.time, np.tile(time, (n_floop, 1)))
    magnetics_ids.set(magnetics_paths.flux_loop[:].flux.data, floops_flux.T)

    # FreeGSNKE has no Rogowski coils, so one goes around the limiter, measuring the plasma current
    limiter_r: npt.NDArray[np.float64] = np.asarray(freegsnke_tokamak.limiter.R, dtype=np.float64)  # [metre]
    limiter_z: npt.NDArray[np.float64] = np.asarray(freegsnke_tokamak.limiter.Z, dtype=np.float64)  # [metre]
    plasma_current: npt.NDArray[np.float64] = np.full(n_time, np.nan)  # [ampere]
    for i_time in range(n_time):
        plasma_current[i_time] = freegsnke_eqs[i_time].plasmaCurrent()
    magnetics_ids.allocate(magnetics_paths.rogowski_coil, 1)
    magnetics_ids.set(magnetics_paths.rogowski_coil[0].name, "plasma_current_rogowski")
    magnetics_ids.allocate(magnetics_paths.rogowski_coil[0].position, len(limiter_r))
    magnetics_ids.set(magnetics_paths.rogowski_coil[0].position[:].r, limiter_r)
    magnetics_ids.set(magnetics_paths.rogowski_coil[0].position[:].z, limiter_z)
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
