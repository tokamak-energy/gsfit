from typing import TYPE_CHECKING

from ..interface import DatabaseWriterProtocol
from .map_results_to_database import map_results_to_database

if TYPE_CHECKING:
    from ...gsfit import Gsfit

__all__ = ["DatabaseWriterLogFile"]


class DatabaseWriterLogFile(DatabaseWriterProtocol):
    """
    Writes GSFit's log to a text file, e.g. `gsfit_shot=14928_date=2026_12_07_time=21_09.log`,
    into the directory set in `database_writer/log_file/directory`.
    """

    writes_to_mdsplus: bool = False

    def map_results_to_database(self, gsfit_controller: "Gsfit") -> None:
        map_results_to_database(self, gsfit_controller)

    def get_workflow_names(self, gsfit_controller: "Gsfit") -> list[str]:
        """This writer stores no `INPUT.WORKFLOW`, so there are no workflow nodes to create"""

        return []
