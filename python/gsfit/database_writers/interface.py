import typing
from typing import TYPE_CHECKING
from typing import Protocol

if TYPE_CHECKING:
    from ..gsfit import Gsfit

# What a database writer writes, e.g. the MDSplus nodes, as a `NestedDict`, or an IMAS `equilibrium` IDS
ResultsT = typing.TypeVar("ResultsT")


class DatabaseWriterProtocol(Protocol[ResultsT]):
    """
    Protocol for writing GSFit's results.

    Each database writer holds what it writes, its `results`, and writes it to its own destination, e.g. its own MDSplus tree.
    `Gsfit.run` calls, for each writer selected in `database_writer/method`:
    1. `stage_1_prepare_database`, before the reconstruction, e.g. to start creating the MDSplus nodes alongside it;
    2. `stage_2_map_results_to_database`, after the reconstruction, to fill `results` from the solved Rust objects;
    3. `stage_3_write_to_database`, to write `results` to the writer's destination.

    Every writer has all three stages, each in its own file, e.g. `stage_1_prepare_database.py`, even when a stage has nothing to do.
    Mapping does not write anything, so `results` can be looked at, or tested, without a database.
    """

    # What this writer writes, filled by `stage_2_map_results_to_database`
    results: ResultsT

    def stage_1_prepare_database(self, gsfit_controller: "Gsfit") -> None:
        """
        Get ready to write, before the reconstruction. Only the settings are known, so nothing can be mapped yet.
        E.g. create the MDSplus nodes alongside the reconstruction, or the empty IMAS IDS.

        :param gsfit_controller: the `Gsfit` controller, whose settings are those in force for the whole run
        """
        ...

    def stage_2_map_results_to_database(self, gsfit_controller: "Gsfit") -> None:
        """
        Fill `results` from the solved Rust objects. Nothing is written.

        :param gsfit_controller: the `Gsfit` controller, holding the solved Rust objects
        """
        ...

    def stage_3_write_to_database(self, gsfit_controller: "Gsfit") -> None:
        """
        Write `results` to this writer's destination, e.g. an MDSplus tree or a file.
        A writer whose `results` are only kept, such as the `imas` writer's IDS, writes nothing.

        :param gsfit_controller: the `Gsfit` controller
        """
        ...
