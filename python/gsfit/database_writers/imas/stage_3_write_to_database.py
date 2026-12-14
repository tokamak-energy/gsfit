from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterIMAS


def stage_3_write_to_database(self: "DatabaseWriterIMAS", gsfit_controller: "Gsfit") -> None:
    """
    Nothing is written: the IDS is kept as `self.results`.

    :param gsfit_controller: the `Gsfit` controller
    """

    gsfit_controller.logger.info("IMAS `equilibrium` IDS populated; it is the `results` of the `imas` writer in `gsfit_controller.database_writers`")
