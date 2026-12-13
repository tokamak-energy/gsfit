from diagnostic_and_simulation_base import MdsplusScript
from diagnostic_and_simulation_base import NestedDict

from ...settings_schema.python.database_writer import RtgsfitMdsplus
from ..interface import DatabaseWriterProtocol
from .stage_1_prepare_database import stage_1_prepare_database
from .stage_2_map_results_to_database import stage_2_map_results_to_database
from .stage_3_write_to_database import stage_3_write_to_database

__all__ = ["DatabaseWriterRTGSFitMDSplus"]


class DatabaseWriterRTGSFitMDSplus(DatabaseWriterProtocol[NestedDict]):
    """
    Writes what RTGSFit (real-time GSFit) needs, such as its Greens functions and Poisson matrix, under PRESHOT, as the script in
    `database_writer/rtgsfit_mdsplus/script_name`, e.g. "RTGSFIT", which sets the tree.

    `results` is a 1:1 mapping to the nodes of the run it writes, e.g. `results["PRESHOT"]["N_R"]` is `\\RTGSFIT::TOP.<run_name>.PRESHOT:N_R`.

    Nothing is written to MDSplus unless `gsfit_controller.write_to_mds`. The results are mapped either way, so that they can be looked at.
    """

    def __init__(self, settings: RtgsfitMdsplus | None) -> None:
        """
        :param settings: `database_writer/rtgsfit_mdsplus`, which is needed
        """

        if settings is None:
            raise ValueError("`database_writer/rtgsfit_mdsplus` is needed when `database_writer/method` includes rtgsfit_mdsplus")
        self.script_name: str = settings.script_name
        self.results: NestedDict = NestedDict()

        # The run the results are written into: made by `stage_1_prepare_database`, which starts creating its nodes, or by
        # `stage_3_write_to_database` if `stage_1_prepare_database` was not called
        self._mdsplus_script: MdsplusScript | None = None

    stage_1_prepare_database = stage_1_prepare_database

    stage_2_map_results_to_database = stage_2_map_results_to_database

    stage_3_write_to_database = stage_3_write_to_database
