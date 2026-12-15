from pathlib import Path

from ...settings_schema.python.database_writer import LogFile
from ..interface import DatabaseWriterProtocol
from .stage_1_prepare_database import stage_1_prepare_database
from .stage_2_map_results_to_database import stage_2_map_results_to_database
from .stage_3_write_to_database import stage_3_write_to_database

__all__ = ["DatabaseWriterLogFile"]


class DatabaseWriterLogFile(DatabaseWriterProtocol[str]):
    """
    Writes GSFit's log to a text file, e.g. `gsfit_shot=14928_date=2026_12_07_time=21_09.log`, into `database_writer/log_file/directory`;
    see `stage_2_map_results_to_database.py`.

    `results` is the log, and `file_path` the file it is written to, which `stage_2_map_results_to_database` chooses.
    """

    def __init__(self, settings: LogFile | None) -> None:
        """
        :param settings: `database_writer/log_file`, which is needed
        """

        if settings is None:
            raise ValueError("`database_writer/log_file` is needed when `database_writer/method` includes log_file")
        self.settings: LogFile = settings
        self.results: str = ""
        self.file_path: Path | None = None

    stage_1_prepare_database = stage_1_prepare_database

    stage_2_map_results_to_database = stage_2_map_results_to_database

    stage_3_write_to_database = stage_3_write_to_database
