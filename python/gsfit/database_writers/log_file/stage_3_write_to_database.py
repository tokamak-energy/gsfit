from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterLogFile


def stage_3_write_to_database(self: "DatabaseWriterLogFile", gsfit_controller: "Gsfit") -> None:
    """
    Add the log, `self.results`, to the end of the file, `self.file_path`, creating it, and its directory, if they do not exist.

    :param gsfit_controller: the `Gsfit` controller
    """

    if self.file_path is None:
        raise RuntimeError("`stage_2_map_results_to_database` chooses the log file, so it must be called before `stage_3_write_to_database`")

    self.file_path.parent.mkdir(parents=True, exist_ok=True)

    # Appended to, so that a second run of the same shot in the same minute does not overwrite the first
    with self.file_path.open("a", encoding="utf-8") as log_file:
        log_file.write(self.results + "\n")
