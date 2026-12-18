import typing
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import CoreProfiles
from gsfit_rs.imas import core_profiles_paths

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.core_profiles.core_profiles import CoreProfilesSettings

if TYPE_CHECKING:
    from . import DatabaseReader


def setup_core_profiles(
    self: "DatabaseReader",
    pulseNo: int,
    settings: CoreProfilesSettings,
    profiles_2d_irregular_rz: dict[str, typing.Any] | None = None,
    **kwargs: typing.Any,
) -> CoreProfiles:
    """
    This method makes the IMAS `core_profiles` IDS, `gsfit_rs.imas.CoreProfiles`: the kinetic profiles which the pressure constraints are
    made from.

    :param pulseNo: Pulse number. Not used: the kinetic profiles are passed to `Gsfit.run`
    :param settings: `CoreProfilesSettings` object containing the XML settings read from the `settings` directory. Not used: the kinetic
        profiles are passed to `Gsfit.run`
    :param profiles_2d_irregular_rz: The kinetic profiles at a list of points, a dictionary of: `time`, the times, shape = [n_time]
        [second]; `r` and `z`, the major radius and height of each point, shape = [n_point] [metre]; and `electrons_pressure` and
        `pressure_thermal`, the electron and thermal pressures, shape = [n_time, n_point] [pascal]
    :param kwargs: The other keyword arguments of `Gsfit.run`, e.g. `freegs_eqs`, which this method does not use

    **This method is specific to FreeGS.**

    `Gsfit` only calls this method when the equilibrium fits pressure.
    FreeGS has no kinetic diagnostics, so the kinetic profiles are passed to `Gsfit.run`, e.g. FreeGS's pressure at the Thomson scattering's
    channels: `gsfit_controller.run(time=time, freegs_eqs=freegs_eqs, profiles_2d_irregular_rz=profiles_2d_irregular_rz)`.
    FreeGS only has the total pressure, so the electron pressure is NaN, as it was not measured.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    if profiles_2d_irregular_rz is None:
        raise ValueError(
            "The equilibrium fits pressure, but `Gsfit.run` was not given `profiles_2d_irregular_rz`, the kinetic profiles which the pressure constraints are made from"
        )

    # Serialise the settings, which the kinetic profiles record in `core_profiles/code/parameters`: none, as the profiles are passed to `Gsfit.run`
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=CoreProfilesSettings(),
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )

    time: npt.NDArray[np.float64] = np.asarray(profiles_2d_irregular_rz["time"], dtype=np.float64)  # [second]
    point_r: npt.NDArray[np.float64] = np.asarray(profiles_2d_irregular_rz["r"], dtype=np.float64)  # [metre]
    point_z: npt.NDArray[np.float64] = np.asarray(profiles_2d_irregular_rz["z"], dtype=np.float64)  # [metre]
    electrons_pressure: npt.NDArray[np.float64] = np.asarray(profiles_2d_irregular_rz["electrons_pressure"], dtype=np.float64)  # [pascal]
    pressure_thermal: npt.NDArray[np.float64] = np.asarray(profiles_2d_irregular_rz["pressure_thermal"], dtype=np.float64)  # [pascal]

    # The core_profiles IDS, with the settings it is built from in `core_profiles/code/parameters`, where IMAS records the parameters of the
    # code which made an IDS
    core_profiles_ids: CoreProfiles = CoreProfiles()
    core_profiles_ids.set(core_profiles_paths.code.parameters, settings_xml.parameters_value)

    # One `profiles_2d` for each time, at the points: the irregular (R, Z) grid `irregular_rz_na`, index 91 of the data dictionary's poloidal plane
    # coordinates, whose fields are on `values(i_point, 0)`
    n_time: int = len(time)
    core_profiles_ids.allocate(core_profiles_paths.profiles_2d, n_time)
    core_profiles_ids.set(core_profiles_paths.profiles_2d[:].time, time)  # [second]
    core_profiles_ids.set(core_profiles_paths.profiles_2d[:].grid_type.name, ["irregular_rz_na"] * n_time)
    core_profiles_ids.set(core_profiles_paths.profiles_2d[:].grid_type.index, np.full(n_time, 91))
    core_profiles_ids.set(core_profiles_paths.profiles_2d[:].grid.dim1, np.tile(point_r, (n_time, 1)))  # [metre]
    core_profiles_ids.set(core_profiles_paths.profiles_2d[:].grid.dim2, np.tile(point_z, (n_time, 1)))  # [metre]
    core_profiles_ids.set(core_profiles_paths.profiles_2d[:].electrons.pressure, electrons_pressure[:, :, np.newaxis])  # [pascal]
    core_profiles_ids.set(core_profiles_paths.profiles_2d[:].pressure_thermal, pressure_thermal[:, :, np.newaxis])  # [pascal]

    return core_profiles_ids
