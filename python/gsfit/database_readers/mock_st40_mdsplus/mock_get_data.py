import json
import typing
from pathlib import Path

import numpy as np
import numpy.typing as npt

# Files are named `{FILE_PREFIX}_{tree_name}_{pulseNo}.npz`, with the tree name lowercased
FILE_PREFIX: str = "mdsplus_mock"

# Archive member holding the capture provenance; not an MDSplus node
METADATA_KEY: str = "__metadata__"


class MockGetData:
    """
    Stands in for `st40_database.GetData`, reading one run of one MDSplus tree, for one pulse, from a mock of ST40's MDSplus database.

    Each (tree, pulse) is mocked by a single `.npz` file, mirroring how MDSplus itself stores one tree per pulse:
        `mdsplus_mock_mag_12050.npz`

    Each archive member is named for the bare node path, as `GetData` names it, e.g. `BPPROBE.P101.B`, because the tree and pulse are carried
    by the file name. The provenance of the capture is stored in the same archive, under `__metadata__`, so it cannot drift away from the data
    it describes; read it with `get_metadata()`, or from a shell with:
        python -c "import numpy as np; print(np.load('<file>.npz')['__metadata__'])"

    Each file holds a single run of its tree. The run asked for is checked against the run the mock was captured from, so asking for a run
    which was never captured is an error rather than silently wrong data.
    """

    # Each file is read once, and shared by every `MockGetData` reading it
    _cache: typing.ClassVar[dict[Path, typing.Any]] = {}

    def __init__(self, mock_directory_path: Path, pulseNo: int, tree_name: str, run_name: str) -> None:
        """
        :param mock_directory_path: Directory holding the `mdsplus_mock_*.npz` files
        :param pulseNo: Pulse number, which selects the file to read
        :param tree_name: The MDSplus tree, e.g. "MAG", which selects the file to read
        :param run_name: The run of the tree, e.g. "BEST", which must be the run the file was captured from
        """

        self.pulseNo: int = pulseNo
        self.tree_name: str = tree_name
        self.run_name: str = run_name

        npz_path: Path = mock_directory_path / f"{FILE_PREFIX}_{tree_name.lower()}_{pulseNo}.npz"
        if npz_path not in MockGetData._cache:
            if not npz_path.exists():
                raise FileNotFoundError(f"mock_st40_mdsplus: no mock of the MDSplus tree {tree_name} for pulseNo={pulseNo}; expected {npz_path}")
            MockGetData._cache[npz_path] = np.load(npz_path)
        self._nodes: typing.Any = MockGetData._cache[npz_path]

        # Guard against reading a mock which was captured from a different run
        captured_run_name: str = self.get_metadata()["run_name"]
        if run_name != captured_run_name:
            raise ValueError(
                f"mock_st40_mdsplus: {tree_name}#{run_name} was asked for, for pulseNo={pulseNo}, but the mock was captured from {tree_name}#{captured_run_name}"
            )

    def get(self, node: str) -> typing.Any:
        """
        :param node: MDSplus node path, below the run, e.g. `"BPPROBE.ALL.NAMES"`
        """

        if node == METADATA_KEY or node not in self._nodes:
            raise KeyError(f"mock_st40_mdsplus: node not found in the mock of {self.tree_name}#{self.run_name} for pulseNo={self.pulseNo}: {node}")

        value: npt.NDArray[typing.Any] = self._nodes[node]

        # `st40_database.GetData` hands back Python lists of `str` for string nodes, never numpy arrays, so match that here.
        # `.tolist()` also un-nests, e.g. for `PF.ALL.COILS`
        if value.dtype.kind == "U":
            return value.tolist()

        return value

    def get_metadata(self) -> dict[str, typing.Any]:
        """Return the provenance recorded when this tree was captured"""

        return typing.cast(dict[str, typing.Any], json.loads(str(self._nodes[METADATA_KEY])))
