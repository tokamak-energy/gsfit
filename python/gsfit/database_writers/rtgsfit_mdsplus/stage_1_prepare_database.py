from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterRTGSFitMDSplus


def stage_1_prepare_database(self: "DatabaseWriterRTGSFitMDSplus", gsfit_controller: "Gsfit") -> None:
    """
    Start creating the MDSplus nodes, in a separate process, so that it runs concurrently with the main algorithm.
    This writer stores no `INPUT.WORKFLOW`, so there are no workflow nodes to create.

    Nothing is created unless `gsfit_controller.write_to_mds`.

    :param gsfit_controller: the `Gsfit` controller, whose settings are those in force for the whole run
    """

    if not gsfit_controller.write_to_mds:
        return

    gsfit_controller.logger.info(f"Creating the {self.script_name} MDSplus nodes in a separate process")
    self._mdsplus_script = gsfit_controller.mdsplus_script(script_name=self.script_name, workflows=[])
    self._mdsplus_script.start_node_creation()
