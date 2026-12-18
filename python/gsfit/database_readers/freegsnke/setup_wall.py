import typing
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from freegsnke.equilibrium_update import Equilibrium as FreeGsnkeEquilibrium
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import Wall
from gsfit_rs.imas import wall_paths

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.wall.wall import WallSettings

if TYPE_CHECKING:
    from . import DatabaseReader


def setup_wall(
    self: "DatabaseReader",
    pulseNo: int,
    settings: WallSettings,
    time: npt.NDArray[np.float64],
    freegsnke_eqs: list[FreeGsnkeEquilibrium],
    **kwargs: typing.Any,
) -> Wall:
    """
    This method makes the IMAS `wall` IDS, `gsfit_rs.imas.Wall`.

    :param pulseNo: Pulse number. Not used: the limiter is read from the FreeGSNKE equilibria
    :param settings: `WallSettings` object containing the XML settings read from the `settings` directory
    :param time: The timebase of `freegsnke_eqs` [second]
    :param freegsnke_eqs: The FreeGSNKE equilibria the synthetic measurements are made from, one for each time
    :param kwargs: The other keyword arguments of `Gsfit.run`, e.g. `isofluxes`, which only `setup_magnetics` reads

    **This method is specific to FreeGSNKE.**

    FreeGSNKE describes the limiter with a single contour, so it is the one limiter unit, the vacuum vessel contour.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # Serialise the settings, which the wall records in `wall/code/parameters`
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=settings,
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )

    # Vacuum vessel contour, which bounds the region the plasma is allowed to occupy. The machine does not change in time, so it is read from
    # the first equilibrium
    freegsnke_tokamak = freegsnke_eqs[0].tokamak
    vacuum_vessel_r: npt.NDArray[np.float64] = np.asarray(freegsnke_tokamak.limiter.R, dtype=np.float64)  # [metre]
    vacuum_vessel_z: npt.NDArray[np.float64] = np.asarray(freegsnke_tokamak.limiter.Z, dtype=np.float64)  # [metre]

    # The wall IDS, with the settings it is built from in `wall/code/parameters`, where IMAS records the parameters of the code which made
    # an IDS
    wall_ids: Wall = Wall()
    wall_ids.set(wall_paths.code.parameters, settings_xml.parameters_value)

    # One 2D description: the limiter, as a set of units, with no description of the mechanical vessel
    wall_ids.allocate(wall_paths.description_2d, 1)
    wall_ids.set(wall_paths.description_2d[0].type.index, 1)
    wall_ids.set(wall_paths.description_2d[0].type.name, "multiple_units_no_vessel")
    wall_ids.set(wall_paths.description_2d[0].type.description, "Limiter is described with multiple units, no vessel description")

    # `unit(0)` must be the vacuum vessel contour: the solver reads the limiter units by position, and uses the first one, and only the
    # first one, as the region the plasma is allowed to occupy. Every unit contributes candidate limit points
    limiter_unit_names: list[str] = ["vacuum_vessel"]
    limiter_unit_r: list[npt.NDArray[np.float64]] = [vacuum_vessel_r]  # [metre]
    limiter_unit_z: list[npt.NDArray[np.float64]] = [vacuum_vessel_z]  # [metre]
    n_limiter_unit: int = len(limiter_unit_names)
    wall_ids.allocate(wall_paths.description_2d[0].limiter.unit, n_limiter_unit)
    wall_ids.set(wall_paths.description_2d[0].limiter.unit[:].name, limiter_unit_names)
    # The outlines have different numbers of points, so they are written one unit at a time
    for i_limiter_unit in range(n_limiter_unit):
        wall_ids.set(wall_paths.description_2d[0].limiter.unit[i_limiter_unit].outline.r, limiter_unit_r[i_limiter_unit])
        wall_ids.set(wall_paths.description_2d[0].limiter.unit[i_limiter_unit].outline.z, limiter_unit_z[i_limiter_unit])

    return wall_ids
