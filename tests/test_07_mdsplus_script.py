"""
`MdsplusScript` creates the MDSplus nodes in a child process, which reports how it went to the parent through a pipe.

`_create_script_nodes` is replaced, before the child is forked, so nothing talks to MDSplus. The child inherits the replacement, as `fork`
copies the parent.
"""

import logging
import os
import sys
import threading
from unittest.mock import patch

import pytest
from diagnostic_and_simulation_base import MdsplusScript

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or sys.platform == "darwin",
    reason="the nodes are only created in a child process where `fork` can be used",
)

# The longest the parent may wait for the child, which does nothing slow here, before the wait is taken to have hung [second]
WAIT_TIME_LIMIT: float = 60.0


def make_mdsplus_script() -> MdsplusScript:
    return MdsplusScript(
        script_name="GSFIT",
        pulseNo_write=99_000_001,
        pulseNo_cal=None,
        run_name="RUN01",
        run_description="test_07_mdsplus_script",
        workflows=[],
        link_best=False,
        logger=logging.getLogger("test_07_mdsplus_script"),
    )


def wait_for_node_creation_with_time_limit(mdsplus_script: MdsplusScript) -> RuntimeError | None:
    """
    Wait for the node creation, in a thread, so that a wait which hangs fails the test rather than hanging it.

    :return: the error the wait raised, or `None` if it returned
    """

    errors: list[RuntimeError] = []

    def wait() -> None:
        try:
            mdsplus_script.wait_for_node_creation()
        except RuntimeError as error:
            errors.append(error)

    # A daemon, so that a thread left waiting on a hung child does not stop the tests from exiting
    waiting_thread: threading.Thread = threading.Thread(target=wait, daemon=True)
    waiting_thread.start()
    waiting_thread.join(timeout=WAIT_TIME_LIMIT)
    assert not waiting_thread.is_alive(), f"waiting for the node creation did not finish within {WAIT_TIME_LIMIT} second"

    if len(errors) == 0:
        return None
    return errors[0]


def test_a_failure_with_a_traceback_larger_than_the_pipe_is_reported() -> None:
    # A message longer than a pipe holds, 64 KiB on Linux, so the child cannot finish sending it until the parent reads
    long_message: str = "x" * 200_000

    def fail_with_a_long_message(**keyword_arguments: object) -> float:
        raise ValueError(long_message)

    mdsplus_script: MdsplusScript = make_mdsplus_script()
    with patch("diagnostic_and_simulation_base.mdsplus_script._create_script_nodes", fail_with_a_long_message):
        mdsplus_script.start_node_creation()

    error: RuntimeError | None = wait_for_node_creation_with_time_limit(mdsplus_script)

    assert error is not None
    assert "Creating the GSFIT MDSplus nodes failed" in str(error)
    assert long_message in str(error)


def test_a_child_which_exits_without_reporting_is_a_failure() -> None:
    def exit_without_reporting(**keyword_arguments: object) -> float:
        os._exit(3)

    mdsplus_script: MdsplusScript = make_mdsplus_script()
    with patch("diagnostic_and_simulation_base.mdsplus_script._create_script_nodes", exit_without_reporting):
        mdsplus_script.start_node_creation()

    error: RuntimeError | None = wait_for_node_creation_with_time_limit(mdsplus_script)

    assert error is not None
    assert "exited with code 3 without reporting a result" in str(error)


def test_a_successful_node_creation_is_waited_for() -> None:
    def succeed(**keyword_arguments: object) -> float:
        return 0.25  # [second]

    mdsplus_script: MdsplusScript = make_mdsplus_script()
    with patch("diagnostic_and_simulation_base.mdsplus_script._create_script_nodes", succeed):
        mdsplus_script.start_node_creation()

    error: RuntimeError | None = wait_for_node_creation_with_time_limit(mdsplus_script)

    assert error is None
