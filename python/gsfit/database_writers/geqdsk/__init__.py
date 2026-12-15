from ...settings_schema.python.database_writer import Geqdsk
from ..interface import DatabaseWriterProtocol
from .stage_1_prepare_database import stage_1_prepare_database
from .stage_2_map_results_to_database import stage_2_map_results_to_database
from .stage_3_write_to_database import stage_3_write_to_database

__all__ = ["DatabaseWriterGeqdsk"]


class DatabaseWriterGeqdsk(DatabaseWriterProtocol[dict[str, str]]):
    """
    Writes G EQDSK files, EFIT's equilibrium file format, from GSFit's Equilibrium IDS: one file for each time-slice selected in
    `database_writer/geqdsk/timeslices`, written to the current working directory.

    `results` is the contents of each file, by its name, e.g. `shot=14928__code_name=gsfit__run_name=RUN01__time=120ms.geqdsk`.
    """

    def __init__(self, settings: Geqdsk | None) -> None:
        """
        :param settings: `database_writer/geqdsk`, which is needed
        """

        if settings is None:
            raise ValueError("`database_writer/geqdsk` is needed when `database_writer/method` includes geqdsk")
        self.settings: Geqdsk = settings
        self.results: dict[str, str] = {}

    stage_1_prepare_database = stage_1_prepare_database

    stage_2_map_results_to_database = stage_2_map_results_to_database

    stage_3_write_to_database = stage_3_write_to_database
