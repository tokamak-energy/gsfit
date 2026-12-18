import typing
from typing import TYPE_CHECKING

from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit_rs import GradShafranov
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import Equilibrium

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.equilibrium.equilibrium import EquilibriumSettings
from ...settings_schema.python.timeslices import Timeslices
from ..empty_equilibrium_ids import empty_equilibrium_ids

if TYPE_CHECKING:
    from . import DatabaseReader


def setup_equilibrium(
    self: "DatabaseReader",
    pulseNo: int,
    settings: EquilibriumSettings,
    timeslices: Timeslices,
    **kwargs: typing.Any,
) -> GradShafranov:
    """
    This method makes the empty IMAS `equilibrium` IDS, with one time-slice for each time to reconstruct, and initialises the Rust
    `GradShafranov` class with it, which fills its own copy from GSFit's own settings.

    :param pulseNo: Pulse number. Not used: the times to reconstruct are those of `timeslices`
    :param settings: `EquilibriumSettings` object containing the XML settings read from the `settings` directory
    :param timeslices: The times to reconstruct, `timeslices.xml`, which `GSFIT_code_settings.xml` links to
    :param kwargs: The keyword arguments of `Gsfit.run`, e.g. `freegsnke_eqs`. Not used: the times to reconstruct are those of `timeslices`

    **This method is specific to FreeGSNKE.**

    The times to reconstruct are those of `timeslices`. GSFit's own settings are recorded in `equilibrium/code/parameters`, as XML:
    `equilibrium.xml`, with each file it links to written in its link's place. `GradShafranov` validates them against their XML schema,
    reads them into structs, and makes everything else from them: on every time-slice, the grid and the magnetic sensors' weights, and
    alongside the IDS, the Greens tables between the grid points, and the p' and ff' source functions

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # Serialise the settings to be stored inside the IDS: all of them, as GSFit's own settings are what fill the equilibrium
    parameters_input: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=settings,
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )

    # The empty Equilibrium IDS, with one time-slice for each time to reconstruct
    equilibrium_ids: Equilibrium = empty_equilibrium_ids(timeslices)

    # Initialise the GradShafranov Rust class, which validates the settings, reads them into structs, and fills its own copy of the IDS from them
    equilibrium: GradShafranov = GradShafranov(parameters_input, equilibrium_ids)

    return equilibrium
