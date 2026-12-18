import typing
from typing import TYPE_CHECKING

import freegs
import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import Tf
from gsfit_rs.imas import tf_paths

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.tf.tf import TfSettings

if TYPE_CHECKING:
    from . import DatabaseReader


def setup_tf(
    self: "DatabaseReader",
    pulseNo: int,
    settings: TfSettings,
    time: npt.NDArray[np.float64],
    freegs_eqs: list[freegs.equilibrium.Equilibrium],
    **kwargs: typing.Any,
) -> Tf:
    """
    This method makes the IMAS `tf` IDS, `gsfit_rs.imas.Tf`.

    :param pulseNo: Pulse number. Not used: the toroidal field is read from the FreeGS equilibria
    :param settings: `TfSettings` object containing the XML settings read from the `settings` directory, of which only
        `vacuum_toroidal_field_reference_radius` is used
    :param time: The timebase of `freegs_eqs` [second]
    :param freegs_eqs: The FreeGS equilibria the synthetic measurements are made from, one for each time
    :param kwargs: The other keyword arguments of `Gsfit.run`, e.g. `isofluxes`, which only `setup_magnetics` reads

    **This method is specific to FreeGS.**

    Two nodes are filled:
    1. `tf/r0`, the reference major radius the vacuum toroidal field is quoted at, from the settings
    2. `tf/b_field_phi_vacuum_r`, the vacuum field times major radius, on the timebase of `freegs_eqs`. `GradShafranov.copy_from_tf_ids`
       interpolates it onto the reconstruction times itself, so do not interpolate it here.

    `b_field_phi_vacuum_r` is each equilibrium's vacuum poloidal-current function, `f_vac = R * B_phi`, which FreeGS's profiles hold. It is
    signed: positive means counter-clockwise viewed from above, as in FreeGS.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # Serialise the settings, which the toroidal field records in `tf/code/parameters`: only the reference radius, as the field is read from
    # the FreeGS equilibria
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=TfSettings(vacuum_toroidal_field_reference_radius=settings.vacuum_toroidal_field_reference_radius),
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )

    # The vacuum `f_vac = R * B_phi` of each equilibrium
    n_time: int = len(time)
    f_vac: npt.NDArray[np.float64] = np.full(n_time, np.nan)  # [tesla * metre]
    for i_time in range(n_time):
        f_vac[i_time] = freegs_eqs[i_time].fvac()

    # The tf IDS, with the settings it is built from in `tf/code/parameters`, where IMAS records the parameters of the code which made an IDS
    tf_ids: Tf = Tf()
    tf_ids.set(tf_paths.code.parameters, settings_xml.parameters_value)
    tf_ids.set(tf_paths.r0, settings.vacuum_toroidal_field_reference_radius)  # [metre]
    tf_ids.set(tf_paths.b_field_phi_vacuum_r.time, time)  # [second]
    tf_ids.set(tf_paths.b_field_phi_vacuum_r.data, f_vac)  # [tesla * metre]

    return tf_ids
