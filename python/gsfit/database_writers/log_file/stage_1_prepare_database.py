from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterLogFile


def stage_1_prepare_database(self: "DatabaseWriterLogFile", gsfit_controller: "Gsfit") -> None:
    """
    Nothing to prepare: the file is chosen, and the log taken, at the end of the run, by `stage_2_map_results_to_database`, so that the log
    holds every message logged until then.

    :param gsfit_controller: the `Gsfit` controller
    """
