from imas.ids_toplevel import IDSToplevel

from ..interface import DatabaseWriterProtocol
from .stage_1_prepare_database import stage_1_prepare_database
from .stage_2_map_results_to_database import stage_2_map_results_to_database
from .stage_3_write_to_database import stage_3_write_to_database

__all__ = ["DatabaseWriterIMAS"]


class DatabaseWriterIMAS(DatabaseWriterProtocol[IDSToplevel]):
    """
    Builds an IMAS `equilibrium` IDS from the GSFit results, using the official `imas-python` package, as `results`, e.g.
    `gsfit_controller.database_writers.imas.results`. Nothing is written to a database.
    """

    # The IDS: made empty by `stage_1_prepare_database`, and filled by `stage_2_map_results_to_database`
    results: IDSToplevel

    stage_1_prepare_database = stage_1_prepare_database

    stage_2_map_results_to_database = stage_2_map_results_to_database

    stage_3_write_to_database = stage_3_write_to_database
