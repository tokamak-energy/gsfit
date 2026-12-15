"""
`mock_st40_mdsplus` database reader.

Reads a mock of ST40's MDSplus database, frozen around a single time, instead of the live database.
This lets a reconstruction run in CI, with no database, network, `st40_database` or `mdsthin`.

It is the `st40_mdsplus` reader, which it inherits, with every read from MDSplus replaced by a lookup into the mock, through `MockGetData`.

The mock is of pulse 12050, 31 samples around 130 ms, and holds what `st40_mdsplus` reads of:
* ELMAG#RUN16, the PF coils, passive structures, limiter and gaps
* MAG#BEST, the poloidal field probes, flux loops and Rogowski coils, before the digital filter
* MAG#RUN14C at the machine description pulse 11010605, the gaps in the Rogowski coil INIVC000
* PSU2COIL#RUN02, the PF and TF currents

There is no diamagnetic flux (DIALOOP) or Thomson scattering (PPTS, TS) in the mock, so `workflow.xml` must not hold a DIALOOP `tree`, and the
equilibrium can fit neither the diamagnetic flux nor the pressure. See `tests/test_02_delta_z_shift_greater_than_d_z` for an example.

Each (tree, pulse) is mocked by a single `.npz` file in `data/`, e.g. `mdsplus_mock_mag_12050.npz`; see `MockGetData` for the format, and
each file's `__metadata__` for when and how it was captured.
"""

import typing
from pathlib import Path

from ..st40_mdsplus import DatabaseReader as St40MdsplusDatabaseReader
from .mock_get_data import MockGetData


class DatabaseReader(St40MdsplusDatabaseReader):
    """
    The `st40_mdsplus` reader, reading a mock of ST40's MDSplus database instead of the live database.

    See `python/gsfit/database_readers/interface.py` for the interface definitions.
    """

    # The directory holding the mock's `.npz` files
    mock_directory_path: Path = Path(__file__).resolve().parent / "data"

    def get_data(self, pulseNo: int, tree_name: str, run_name: str) -> MockGetData:
        """
        Open one run of one MDSplus tree, from the mock.

        :param pulseNo: Pulse number to read
        :param tree_name: The MDSplus tree, e.g. "MAG"
        :param run_name: The run of the tree, e.g. "BEST", which must be the run the mock was captured from
        """

        return MockGetData(self.mock_directory_path, pulseNo, tree_name, run_name)

    def get_nodes(self, pulseNo: int, tree_name: str, run_name: str, nodes: list[str]) -> list[typing.Any]:
        """
        Read nodes from the mock.

        :param pulseNo: Pulse number to read
        :param tree_name: The MDSplus tree, e.g. "MAG"
        :param run_name: The run of the tree, e.g. "RUN14C", which must be the run the mock was captured from
        :param nodes: Each node's path below `\\<tree_name>::TOP.<run_name>`, e.g. "ROG.INIVC000.GAPS:R"
        :return: The data of each node, in the order of `nodes`
        """

        tree_run: MockGetData = self.get_data(pulseNo, tree_name, run_name)

        nodes_data: list[typing.Any] = []
        for node in nodes:
            # The mock names every node as `GetData` does, with `.` rather than MDSplus's `:` before the last node, e.g. `ROG.INIVC000.GAPS.R`
            nodes_data.append(tree_run.get(node.replace(":", ".")))

        return nodes_data

    def setup_core_profiles(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        """
        The mock holds no Thomson scattering, so no kinetic profiles are read, and the equilibrium cannot fit pressure.
        """
