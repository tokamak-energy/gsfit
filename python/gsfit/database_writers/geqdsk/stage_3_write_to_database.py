from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterGeqdsk


def stage_3_write_to_database(self: "DatabaseWriterGeqdsk", gsfit_controller: "Gsfit") -> None:
    """
    Write each file of `self.results` into the current working directory.

    :param gsfit_controller: the `Gsfit` controller
    """

    for file_name, content in self.results.items():
        file_path: Path = Path.cwd() / file_name
        file_path.write_text(content)
        gsfit_controller.logger.info(f"G EQDSK written: {file_path}")
