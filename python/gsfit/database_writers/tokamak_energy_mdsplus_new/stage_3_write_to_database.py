from typing import TYPE_CHECKING

from .create_mdsplus_links import create_mdsplus_links
from .workflow_names import workflow_names_from_settings

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterTokamakEnergyMDSplusNew


def stage_3_write_to_database(self: "DatabaseWriterTokamakEnergyMDSplusNew", gsfit_controller: "Gsfit") -> None:
    """
    Write `self.results` into the run's nodes, once they have been created, then make the `ALL` nodes of the constraints, which gather each
    kind of constraint's nodes. The nodes are created now if `stage_1_prepare_database` was not called.

    Nothing is written unless `gsfit_controller.write_to_mds`.

    :param gsfit_controller: the `Gsfit` controller
    """

    if not gsfit_controller.write_to_mds:
        return

    if self._mdsplus_script is None:
        self._mdsplus_script = gsfit_controller.mdsplus_script(
            script_name=self.script_name,
            workflows=workflow_names_from_settings(gsfit_controller.settings_xml),
        )
    self._mdsplus_script.write(self.results)

    create_mdsplus_links(pulseNo_write=gsfit_controller.pulseNo_write, run_name=gsfit_controller.run_name, tree_name=self.script_name)
