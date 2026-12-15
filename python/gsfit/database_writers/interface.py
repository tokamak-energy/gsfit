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
    1. `stage_1_prepare_database`, concurrently with the main algorithm, e.g. to create the MDSplus nodes;
    2. `stage_2_map_results_to_database`, after the reconstruction, to fill `results` from the solved Rust objects;
    3. `stage_3_write_to_database`, to write `results` to the writer's destination.

    Every writer has all three stages, each in its own file, e.g. `stage_1_prepare_database.py`, even when a stage has nothing to do.
    Mapping does not write anything, so `results` can be looked at, or tested, without a database.
    """

    # What this writer writes, filled by `stage_2_map_results_to_database`
    results: ResultsT

    def stage_1_prepare_database(self, gsfit_controller: "Gsfit") -> None:
        """
        Get's the database ready to write to. Runs concurrently with the main algorithm.
        When this runs we only know the settings, so nothing can be mapped yet.
        Example: create empty MDSplus nodes (which takes a long time), or create empty IMAS IDS.
        Note: some writers might not need to do anything in this stage.

        :param gsfit_controller: the `Gsfit` controller, whose settings are those in force for the whole run
        """
        ...

    def stage_2_map_results_to_database(self, gsfit_controller: "Gsfit") -> None:
        """
        Fill `results` from the solved Rust objects. Nothing is written.
        The `results` data type depends on the writer:
        * MDSplus writers use `NestedDict`, a nested dictionary which maps 1:1 to the MDSplus nodes.
        * IMAS writer stores an `equilibrium` IDS
        * G-EQDSK files store a `dict[str, str]` of their contents
        * Logs store a `str`

        :param gsfit_controller: the `Gsfit` controller, holding the solved Rust objects
        """
        ...

    def stage_3_write_to_database(self, gsfit_controller: "Gsfit") -> None:
        """
        Write `results` to this writer's destination.
        Example: writing to an MDSplus tree or writing to a file.
        Note: some writers might not need to do anything in this stage.

        :param gsfit_controller: the `Gsfit` controller
        """
        ...
