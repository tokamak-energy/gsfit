import typing
from typing import TYPE_CHECKING

import freegs
import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import PfPassive
from gsfit_rs.imas import pf_passive_paths

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.pf_passive.pf_passive import PfPassiveSettings

if TYPE_CHECKING:
    from . import DatabaseReader


def setup_pf_passive(
    self: "DatabaseReader",
    pulseNo: int,
    settings: PfPassiveSettings,
    time: npt.NDArray[np.float64],
    freegs_eqs: list[freegs.equilibrium.Equilibrium],
    **kwargs: typing.Any,
) -> PfPassive:
    """
    This method makes the IMAS `pf_passive` IDS, `gsfit_rs.imas.PfPassive`.

    :param pulseNo: Pulse number. Not used: there is nothing to read
    :param settings: `PfPassiveSettings` object containing the XML settings read from the `settings` directory. Not used: there is nothing to read
    :param time: The timebase of `freegs_eqs` [second]
    :param freegs_eqs: The FreeGS equilibria the synthetic measurements are made from, one for each time
    :param kwargs: The other keyword arguments of `Gsfit.run`, e.g. `isofluxes`, which only `setup_magnetics` reads

    **This method is specific to FreeGS.**

    FreeGS has no passive structures, so the pf_passive IDS is empty, and `equilibrium/pf_passive_dof.xml` must list no passive conductors.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # Serialise the settings, which the passive structures record in `pf_passive/code/parameters`: none, as there is nothing to read
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=PfPassiveSettings(),
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )

    # The pf_passive IDS, with the settings it is built from in `pf_passive/code/parameters`, where IMAS records the parameters of the code
    # which made an IDS
    pf_passive_ids: PfPassive = PfPassive()
    pf_passive_ids.set(pf_passive_paths.code.parameters, settings_xml.parameters_value)

    return pf_passive_ids
