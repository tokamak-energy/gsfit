from typing import TYPE_CHECKING

import imas

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterIMAS


def stage_1_prepare_database(self: "DatabaseWriterIMAS", gsfit_controller: "Gsfit") -> None:
    """
    Make the empty IMAS `equilibrium` IDS, `self.results`, which `stage_2_map_results_to_database` fills.

    :param gsfit_controller: the `Gsfit` controller
    """

    self.results = imas.IDSFactory().equilibrium()
