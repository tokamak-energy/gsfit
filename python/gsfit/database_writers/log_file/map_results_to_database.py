"""
Write GSFit's log to a text file, so that there is a record of every run, e.g. when running over many shots, which can be searched for errors, e.g. with `rg ERROR`.

The file is named from the shot, and the date and time it is written, e.g. `gsfit_shot=14928_date=2026_12_07_time=21_09.log`,
and is written into the directory set in `database_writer/log_file/directory`.
The year, month, day, hour and minute are zero-padded, so sorting the files alphabetically sorts each shot's files by when they were written.

The log is written when this writer is called, at the end of `Gsfit.run`, so it holds every message logged until then.
The database writers are called in the order they are listed in `database_writer.xml`, so list `log_file` last to include the other writers' messages.
A run which fails before the database writers are called writes no log file.

The file name has a resolution of one minute, so a second run of the same shot in the same minute is added to the end of the same file, rather than overwriting it.
"""

import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ...settings_schema.python.database_writer import LogFile

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterLogFile


def map_results_to_database(
    self: "DatabaseWriterLogFile",
    gsfit_controller: "Gsfit",
) -> None:
    """
    Write the log of this run to a text file.

    :param gsfit_controller: the `Gsfit` controller, whose `log_string` is written
    """

    settings_log_file: LogFile | None = gsfit_controller.settings_xml.database_writer.log_file
    if settings_log_file is None:
        raise ValueError("`database_writer/log_file` is needed when `database_writer/method` includes log_file")

    # `~` is the home directory, and a relative path is relative to the current working directory
    directory_path: Path = Path(settings_log_file.directory).expanduser()
    directory_path.mkdir(parents=True, exist_ok=True)

    now: datetime.datetime = datetime.datetime.now()
    file_path: Path = directory_path / f"gsfit_shot={gsfit_controller.pulseNo}_date={now:%Y_%m_%d}_time={now:%H_%M}.log"

    # Logged before the log is written, so that the log records where it was written
    gsfit_controller.logger.info(f"Writing the log to: {file_path}")

    # Appended to, so that a second run of the same shot in the same minute does not overwrite the first
    with file_path.open("a", encoding="utf-8") as log_file:
        log_file.write(gsfit_controller.log_string + "\n")
