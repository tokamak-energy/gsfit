"""
Write GSFit's log to a text file, so that there is a record of every run, e.g. when running over many shots, which can be searched for errors, e.g. with `rg ERROR`.

The file is named from the shot, and the date and time it is written, e.g. `gsfit_shot=14928_date=2026_12_07_time=21_09.log`,
and is written into the directory set in `database_writer/log_file/directory`.
The year, month, day, hour and minute are zero-padded, so sorting the files alphabetically sorts each shot's files by when they were written.

The log is taken when this writer is called, at the end of `Gsfit.run`, so it holds every message logged until then.
The database writers are called in the order they are listed in `database_writer.xml`, so list `log_file` last to include the other writers' messages.
A run which fails before the database writers are called writes no log file.

The file name has a resolution of one minute, so a second run of the same shot in the same minute is added to the end of the same file, rather than overwriting it.
"""

import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterLogFile


def stage_2_map_results_to_database(self: "DatabaseWriterLogFile", gsfit_controller: "Gsfit") -> None:
    """
    Choose the file, `self.file_path`, from the shot and the date and time now, and take the log, into `self.results`. Nothing is written.

    :param gsfit_controller: the `Gsfit` controller, whose `log_string` is taken
    """

    # `~` is the home directory, and a relative path is relative to the current working directory
    directory_path: Path = Path(self.settings.directory).expanduser()
    now: datetime.datetime = datetime.datetime.now()
    self.file_path = directory_path / f"gsfit_shot={gsfit_controller.pulseNo}_date={now:%Y_%m_%d}_time={now:%H_%M}.log"

    # Logged before the log is taken, so that the log records where it was written
    gsfit_controller.logger.info(f"Writing the log to: {self.file_path}")
    self.results = gsfit_controller.log_string
