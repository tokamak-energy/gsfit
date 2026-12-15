from typing import TYPE_CHECKING

from .workflow_names import workflow_names_from_settings

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterTokamakEnergyMDSplusNew


def stage_1_prepare_database(self: "DatabaseWriterTokamakEnergyMDSplusNew", gsfit_controller: "Gsfit") -> None:
    """
    Start creating the MDSplus nodes, in a separate process, so that it runs concurrently with the main algorithm.
    The MDSplus trees the `database_reader` reads, e.g. `["ELMAG", "MAG", "PSU2COIL"]`, are stored under `INPUT.WORKFLOW`, so their nodes are
    created too.

    Nothing is created unless `gsfit_controller.write_to_mds`.

    :param gsfit_controller: the `Gsfit` controller, whose settings are those in force for the whole run
    """

    if not gsfit_controller.write_to_mds:
        return

    gsfit_controller.logger.info(f"Creating the {self.script_name} MDSplus nodes in a separate process")
    self._mdsplus_script = gsfit_controller.mdsplus_script(
        script_name=self.script_name,
        workflows=workflow_names_from_settings(gsfit_controller.settings_xml),
    )
    self._mdsplus_script.start_node_creation()
