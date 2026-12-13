from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterGeqdsk


def stage_1_prepare_database(self: "DatabaseWriterGeqdsk", gsfit_controller: "Gsfit") -> None:
    """
    Nothing to prepare: the G EQDSK files are made from the solved equilibrium, by `stage_2_map_results_to_database`.

    :param gsfit_controller: the `Gsfit` controller
    """
