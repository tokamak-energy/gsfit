from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterRTGSFitMDSplus


def stage_3_write_to_database(self: "DatabaseWriterRTGSFitMDSplus", gsfit_controller: "Gsfit") -> None:
    """
    Write `self.results` into the run's nodes, once they have been created. The nodes are created now if `stage_1_prepare_database` was not called.

    Nothing is written unless `gsfit_controller.write_to_mds`.

    :param gsfit_controller: the `Gsfit` controller
    """

    if not gsfit_controller.write_to_mds:
        return

    if self._mdsplus_script is None:
        self._mdsplus_script = gsfit_controller.mdsplus_script(script_name=self.script_name, workflows=[])
    self._mdsplus_script.write(self.results)
