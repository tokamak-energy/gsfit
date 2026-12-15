"""
Writing one run of an MDSplus "script": the tree, and the structure of the nodes in it, which `standard_utility` defines for each script
name, e.g. "GSFIT", "GSFIT_TS" or "RTGSFIT".

Creating the nodes needs nothing but the settings, so it can be started before the analysis, and run concurrently with the main algorithm, in a
separate process; see `MdsplusScript.start_node_creation`. The results are written into the nodes at the end, by `MdsplusScript.write`.
"""

import logging
import multiprocessing
import sys
import traceback
import typing
from multiprocessing.connection import Connection
from time import time as time_py

from .nested_dictionary import NestedDict
from .utility.make_best_links import make_best_links


def _create_script_nodes(
    script_name: str,
    pulseNo_write: int,
    pulseNo_cal: int | None,
    run_name: str,
    run_description: str,
    workflows: list[str],
    link_best: bool,
) -> float:
    """Creates the MDSplus nodes, and, when `link_best`, links `BEST` to the run. Returns how long the creation took
    [second].

    A module level function taking nothing but primitives, because it is also the body of the
    child process started by `MdsplusScript.start_node_creation`, which must not reach back into the parent.

    `BEST` is made by `make_best_links`, with the `LINK_TO_BEST` TDI function as `make_BEST_links2` in
    `st40_mds_trees` makes it, not by `standard_utility`, whose `link_best` writes fixed references to the run's nodes
    and keeps the nodes of the runs `BEST` was linked to before.
    """

    # Lazy loading of `standard_utility` because it's specific to Tokamak Energy.
    import standard_utility as util

    tic = time_py()
    util.create_script_nodes(
        script_name=script_name,
        pulseNo_write=pulseNo_write,
        pulseNo_cal=pulseNo_cal,
        run_name=run_name,
        run_info=run_description,
        workflows=workflows,
        link_best=False,
    )
    if link_best:
        # The MDSplus tree the script writes to, and the server `standard_utility` writes to
        tree_name: str = util.load_script_data_from_json(script_name)["tree"]
        server: str = util.mdswrapper.config.mdsplus_server_ip
        make_best_links(server=server, tree_name=tree_name, pulseNo=pulseNo_write, run_name=run_name)
    toc = time_py()

    return toc - tic


def _create_script_nodes_in_child(connection: Connection, **keyword_arguments: typing.Any) -> None:
    """Runs `_create_script_nodes` in the child process, and reports the outcome to the parent.

    The outcome goes back down `connection` because raising in a child process only prints to
    stderr and sets an exit code, which does not tell the parent what went wrong. A traceback can be
    longer than the pipe holds, 64 KiB on Linux, and then `send` blocks until the parent reads it, so
    the parent reads the outcome before it waits for the child to exit; see
    `MdsplusScript.wait_for_node_creation`.
    """

    try:
        connection.send({"seconds": _create_script_nodes(**keyword_arguments)})
    except BaseException:
        connection.send({"traceback": traceback.format_exc()})
    finally:
        connection.close()


class MdsplusScript:
    """One run of an MDSplus script: its nodes are created, then the results are written into them.

    Everything it needs is given when it is made, from the settings as they stand then. The settings
    belong to the user right up until the analysis starts - which `MAG` or `PSU2COIL` run to read from,
    for example - so the node creation has to use the values that were in force when it was started,
    not whatever they become afterwards. Once the analysis is running they are fixed, which is what
    makes it safe to hand them to another process and not look at them again.
    """

    def __init__(
        self,
        script_name: str,
        pulseNo_write: int,
        pulseNo_cal: int | None,
        run_name: str,
        run_description: str,
        workflows: list[str],
        link_best: bool,
        logger: logging.Logger,
    ) -> None:
        """
        :param script_name: the script, e.g. "GSFIT", which sets the MDSplus tree and the structure of the nodes in it
        :param pulseNo_write: pulse number the run is written to
        :param pulseNo_cal: calibration pulse number, or `None` when there is none
        :param run_name: run name, e.g. "RUN01"
        :param run_description: help string for the MDSplus tree
        :param workflows: names of the input codes to create the `INPUT.WORKFLOW` structure for, e.g. `["ELMAG", "MAG", "PSU2COIL"]`
        :param link_best: whether `BEST` is linked to the run
        :param logger: where the progress is logged
        """

        self.script_name = script_name
        self.pulseNo_write = pulseNo_write
        self.pulseNo_cal = pulseNo_cal
        self.run_name = run_name
        self.run_description = run_description
        self.workflows = workflows
        self.link_best = link_best
        self.logger = logger

        # State for the background node creation, see `start_node_creation`
        self._node_creation_process: multiprocessing.process.BaseProcess | None = None
        self._node_creation_connection: Connection | None = None
        self._nodes_created: bool = False

    def _node_arguments(self) -> dict[str, typing.Any]:
        """The arguments of `_create_script_nodes`"""

        return {
            "script_name": self.script_name,
            "pulseNo_write": self.pulseNo_write,
            "pulseNo_cal": self.pulseNo_cal,
            "run_name": self.run_name,
            "run_description": self.run_description,
            "workflows": self.workflows,
            "link_best": self.link_best,
        }

    def create_nodes(self) -> None:
        """Creates the MDSplus nodes which `write` later writes the results into, here, in this process.

        See `start_node_creation` to create them concurrently with the main algorithm instead.
        """

        seconds: float = _create_script_nodes(**self._node_arguments())
        self._nodes_created = True

        # Logged so that we can see how much of the node creation was hidden behind the analysis
        self.logger.info(msg=f"{self.script_name} MDSplus nodes created;  {seconds * 1e3:,.2f}ms")

    def start_node_creation(self) -> None:
        """Starts creating the MDSplus nodes in a separate process.

        Creating the nodes is talking to the MDSplus server, and needs none of the results, so it
        can run while the analysis is still computing. `wait_for_node_creation` must be called
        before writing, both to make sure the nodes exist and to check that the creation worked;
        `write` does that.

        **A separate process, not a thread.** The analysis spends most of its wall time inside
        `gsfit_rs`, which holds the GIL for the whole call, so a thread makes no progress during
        exactly the part of the run we want to hide the node creation behind. Measured on a
        480 time-slice run: as a thread the node creation ran for 279 s of wall clock but only
        progressed for about 95 s of it, all of it during the database reads.

        **`fork`, not `spawn`.** `spawn` re-imports the main module in the child, and GSFit's entry
        scripts run the analysis at module level with no `if __name__ == "__main__"` guard, so the
        child would start a second reconstruction. `forkserver` re-imports it too, so it is no help
        either. `fork` does not re-import, and is safe here because nothing has started a thread yet
        at the point the analysis calls this.

        **Only where `fork` can be used.** Windows has no `fork` at all, and on macOS forking a
        process which has already initialised Apple's frameworks can abort the child. On those
        platforms the nodes are created here and now instead, which costs the overlap with the
        analysis but is correct everywhere.

        **Why the test is written the way it is.** The obvious spelling - ask
        `multiprocessing.get_all_start_methods()` whether `fork` is available, and return early
        when it is not - is wrong twice over. It lists `fork` on macOS, because the kernel has it,
        so it does not answer the question we actually care about; and type checkers cannot see
        through it. Typeshed declares the `fork` half of `multiprocessing` under
        `if sys.platform != "win32"`, so on a Windows run `get_context("fork")` resolves to plain
        `BaseContext`, which has no `Process`.

        Hence a `sys.platform` test, which every checker narrows on. It is written as a positive
        `if <fork is usable>: ... else: ...` rather than as an early return for the platforms which
        cannot, because `mypy --warn-unreachable` suppresses its complaint for a block that is
        unreachable *because of* a platform check, but reports the code following an early return
        it knows is always taken. The two spellings behave identically at run time; only this one
        type-checks cleanly on all three platforms, with no suppressions.

        Note that `sys.platform == "win32" or sys.platform == "darwin"` is deliberate in place of
        the tidier `sys.platform in ("win32", "darwin")`. `mypy` narrows on `==`, `!=` and
        `.startswith()` only, not on `in`, so the tuple form silently stops working for it.
        """

        if sys.platform != "win32" and sys.platform != "darwin":
            context = multiprocessing.get_context("fork")
            self._node_creation_connection, connection_child = context.Pipe(duplex=False)

            # `daemon=True`, so that an analysis which fails before it reaches the writing cannot
            # leave a process behind that nobody is going to wait for
            self._node_creation_process = context.Process(
                target=_create_script_nodes_in_child,
                args=(connection_child,),
                kwargs=self._node_arguments(),
                name=f"mds_node_creation_{self.script_name}",
                daemon=True,
            )
            self._node_creation_process.start()

            # The child now holds the only sending end. Closing ours means that if the child dies
            # without sending anything, the pipe reports end-of-file rather than waiting for a
            # writer which no longer exists
            connection_child.close()
        else:
            self.create_nodes()

    def wait_for_node_creation(self) -> None:
        """Waits for the MDSplus node creation to finish, and raises if it did not succeed.
        The results must not be written unless this returns without raising.

        If `start_node_creation` was never called then the nodes are created here instead, so
        this is always safe to call before writing. The same applies when it was called but had to
        create them synchronously, in which case there is nothing left to wait for.
        """

        if self._nodes_created:
            return

        process = self._node_creation_process
        connection = self._node_creation_connection
        self._node_creation_process = None
        self._node_creation_connection = None

        if process is None:
            self.create_nodes()
            return

        # The result is read before the child is joined. A result longer than the pipe holds, such as
        # a long traceback, keeps the child in `send` until it is read, so joining first would leave
        # each waiting for the other. `recv` waits for the result, or raises `EOFError` if the child
        # exits without sending one, e.g. because it was killed: `start_node_creation` closed the
        # parent's copy of the sending end, so the pipe then reports its end
        result: dict[str, typing.Any] = {}
        if connection is not None:
            try:
                result = connection.recv()
            except EOFError:
                pass
            connection.close()

        process.join()

        if "traceback" in result:
            self.logger.error(msg=f"Creating the {self.script_name} MDSplus nodes failed; not writing\n{result['traceback']}")
            raise RuntimeError(f"Creating the {self.script_name} MDSplus nodes failed:\n{result['traceback']}")

        if "seconds" not in result:
            # Killed, or died without managing to say why. Either way the nodes are not trustworthy
            self.logger.error(msg=f"Creating the {self.script_name} MDSplus nodes failed; not writing")
            raise RuntimeError(
                f"Creating the {self.script_name} MDSplus nodes failed: the process exited with code {process.exitcode} without reporting a result"
            )

        self._nodes_created = True

        # Logged so that we can see how much of the node creation was hidden behind the analysis
        self.logger.info(msg=f"{self.script_name} MDSplus nodes created;  {result['seconds'] * 1e3:,.2f}ms")

    def write(self, results: NestedDict) -> None:
        """Writes `results` into the run's nodes, once they have been created; see `wait_for_node_creation`.

        :param results: a 1:1 mapping to the nodes of the run, e.g. `results["GLOBAL"]["IP"]` is `\\GSFIT::TOP.<run_name>.GLOBAL:IP`
        """

        # Lazy loading of `standard_utility` because it's specific to Tokamak Energy.
        import standard_utility as util

        self.wait_for_node_creation()

        self.logger.info(msg=f"Writing to the {self.script_name} MDSplus tree: pulseNo_write = {self.pulseNo_write}, run_name = {self.run_name}")
        util.write_script_data(
            script_name=self.script_name,
            pulseNo_write=self.pulseNo_write,
            data_to_write=results.to_dictionary(),
            pulseNo_cal=self.pulseNo_cal,
            run_name=self.run_name,
            run_description=self.run_description,
            force_write=True,
        )
