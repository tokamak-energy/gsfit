from typing import TYPE_CHECKING

from diagnostic_and_simulation_base.xml_reader_and_writer import KeyedList
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import magnetics_paths

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.magnetics.magnetics import MagneticsSettings
from ...settings_schema.python.workflow import Workflow
from ...settings_schema.python.workflow import WorkflowTree
from .add_to_magnetics_bp_probe import add_to_magnetics_bp_probe
from .add_to_magnetics_diamagnetic_flux import add_to_magnetics_diamagnetic_flux
from .add_to_magnetics_flux_loop import add_to_magnetics_flux_loop
from .add_to_magnetics_rogowski_coil import add_to_magnetics_rogowski_coil

if TYPE_CHECKING:
    from . import DatabaseReader
    from . import MdsplusTreeRun


def setup_magnetics(
    self: "DatabaseReader",
    pulseNo: int,
    settings: MagneticsSettings,
) -> Magnetics:
    """
    This method makes the IMAS `magnetics` IDS, `gsfit_rs.imas.Magnetics`.

    :param pulseNo: Pulse number, used to read from the database
    :param settings: `MagneticsSettings` object containing the XML settings read from the `settings` directory, whose `workflow` says which MAG run
        to read the poloidal field probes, flux loops and Rogowski coils from, and, optionally, which DIALOOP run to read the diamagnetic flux from

    **This method is specific to ST40's experimental MDSplus database.**

    Each kind of sensor is written by its own function:
    1. `add_to_magnetics_bp_probe` fills `magnetics/b_field_pol_probe`
    2. `add_to_magnetics_flux_loop` fills `magnetics/flux_loop`
    3. `add_to_magnetics_rogowski_coil` fills `magnetics/rogowski_coil`
    4. `add_to_magnetics_diamagnetic_flux` fills `magnetics/diamagnetic_flux`, when `workflow.xml` holds a DIALOOP `tree` and the pulse has
       that DIALOOP run

    Which of MAG's signals are read, the digitally filtered ones or those before the filter, is set by the reader: see `DatabaseReader`.

    No constraints at points which can move are read for ST40 yet, so `magnetics/isoflux`, `magnetics/isoflux_boundary` and
    `magnetics/stationary_point` are left empty, and the equilibrium's fit settings must not list any.

    Every signal is stored on its **experimental** timebase.
    Every sensor is added, whether or not it is fitted: which sensors are fitted, and their weights, are the equilibrium's constraints.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # The MAG run, and the optional DIALOOP run, to read, from the `workflow.xml` which `magnetics.xml` links to
    workflow: Workflow | None = settings.workflow
    if workflow is None or not workflow.tree.contains_key("MAG"):
        raise ValueError(
            "`magnetics.xml` must link to a `workflow.xml` holding the MAG `tree`, which says which MAG run to read the poloidal field probes, "
            "flux loops and Rogowski coils from"
        )
    # A nil `pulseNo` reads the pulse being reconstructed
    mag_settings: WorkflowTree = workflow.tree["MAG"]
    if mag_settings.pulseNo is None:
        mag_pulseNo: int = pulseNo
    else:
        mag_pulseNo = mag_settings.pulseNo
    dialoop_settings: WorkflowTree | None = None
    if workflow.tree.contains_key("DIALOOP"):
        dialoop_settings = workflow.tree["DIALOOP"]

    # Serialise the settings, which the magnetic sensors record in `magnetics/code/parameters`: `magnetics.xml` holding only the runs which built
    # the magnetic sensors
    workflow_trees: list[WorkflowTree] = [mag_settings]
    if dialoop_settings is not None:
        workflow_trees = [dialoop_settings, mag_settings]
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=MagneticsSettings(workflow=Workflow(tree=KeyedList(workflow_trees))),
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )

    magnetics_ids: Magnetics = Magnetics()
    magnetics_ids.set(magnetics_paths.code.parameters, settings_xml.parameters_value)

    # The poloidal field probes, flux loops and Rogowski coils are all read from the one MAG run
    mag: MdsplusTreeRun = self.get_data(mag_pulseNo, "MAG", mag_settings.run_name)
    add_to_magnetics_bp_probe(self, magnetics_ids, mag)
    add_to_magnetics_flux_loop(self, magnetics_ids, mag)
    add_to_magnetics_rogowski_coil(self, magnetics_ids, mag)

    # The diamagnetic flux
    if dialoop_settings is not None:
        if dialoop_settings.pulseNo is None:
            dialoop_pulseNo: int = pulseNo
        else:
            dialoop_pulseNo = dialoop_settings.pulseNo
        dialoop: MdsplusTreeRun = self.get_data(dialoop_pulseNo, "DIALOOP", dialoop_settings.run_name)
        add_to_magnetics_diamagnetic_flux(magnetics_ids, dialoop)

    return magnetics_ids
