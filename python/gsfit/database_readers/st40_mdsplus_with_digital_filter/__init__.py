import typing

from gsfit_rs import GradShafranov
from gsfit_rs.imas import CoreProfiles
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import PfActive
from gsfit_rs.imas import PfPassive
from gsfit_rs.imas import PulseSchedule
from gsfit_rs.imas import Tf
from gsfit_rs.imas import Wall

from ..interface import DatabaseReaderProtocol
from .setup_core_profiles import setup_core_profiles
from .setup_equilibrium import setup_equilibrium
from .setup_magnetics import setup_magnetics
from .setup_pf_active import setup_pf_active
from .setup_pf_passive import setup_pf_passive
from .setup_pulse_schedule import setup_pulse_schedule
from .setup_tf import setup_tf
from .setup_wall import setup_wall


class MdsplusTreeRun(typing.Protocol):
    """
    One run of one MDSplus tree, for one pulse, as `st40_database.GetData` opens it, e.g. `GetData(12050, "MAG#BEST")`.
    `get` reads a node below the run, e.g. `"BPPROBE.ALL.NAMES"`.
    """

    def get(self, node: str) -> typing.Any: ...


class DatabaseReader(DatabaseReaderProtocol):
    """
    This class inherits from the DatabaseReaderProtocol, which defines the inputs and outputs to the class methods.
    The methods in this class are used to initialise the Rust implementations.
    Here we are binding the methods to the class.

    Every read from MDSplus goes through `get_data` or `get_nodes`, apart from the Thomson scattering in `setup_core_profiles`.
    So `st40_database` and `mdsthin` are only imported when MDSplus is read, and a reader can inherit this one and read elsewhere by overriding
    them: `mock_st40_mdsplus` reads a mock of MDSplus instead.

    The magnetic sensors are read from MAG's digitally filtered signals, `*_PROCESSED`. `st40_mdsplus` inherits this reader, and reads the
    signals before the filter instead, by overriding `bp_probe_field_node`, `flux_loop_flux_node` and `rogowski_coil_current_node`.

    See `python/gsfit/database_readers/interface.py` for the interface definitions.
    """

    # The MAG nodes holding each magnetic sensor's signal, below the sensor's own node, e.g. `BPPROBE.P101.B_PROCESSED`
    bp_probe_field_node: str = "B_PROCESSED"  # [tesla]
    flux_loop_flux_node: str = "PSI_PROCESSED"  # [weber]
    rogowski_coil_current_node: str = "I_PROCESSED"  # [ampere]

    def get_data(self, pulseNo: int, tree_name: str, run_name: str) -> MdsplusTreeRun:
        """
        Open one run of one MDSplus tree, with `st40_database.GetData`.

        :param pulseNo: Pulse number to read
        :param tree_name: The MDSplus tree, e.g. "MAG"
        :param run_name: The run of the tree, e.g. "BEST"

        A node which cannot be read raises an error, rather than returning `None`.
        """

        from st40_database import GetData

        tree_run: MdsplusTreeRun = GetData(pulseNo, f"{tree_name}#{run_name}", is_fail_quiet=False)
        return tree_run

    def get_nodes(self, pulseNo: int, tree_name: str, run_name: str, nodes: list[str]) -> list[typing.Any]:
        """
        Read nodes which `GetData` does not know, e.g. the Rogowski coil gaps, directly with `mdsthin`, through the `st40` tree, which holds
        every ST40 tree.

        :param pulseNo: Pulse number to read
        :param tree_name: The MDSplus tree, e.g. "MAG"
        :param run_name: The run of the tree, e.g. "RUN14C"
        :param nodes: Each node's path below `\\<tree_name>::TOP.<run_name>`, e.g. "ROG.INIVC000.GAPS:R"
        :return: The data of each node, in the order of `nodes`
        """

        import mdsthin

        nodes_data: list[typing.Any] = []
        with mdsthin.Connection("smaug") as conn:
            conn.openTree("st40", pulseNo)
            for node in nodes:
                nodes_data.append(conn.get(f"\\{tree_name}::TOP.{run_name}.{node}").data())

        return nodes_data

    def setup_pf_active(self, *args: typing.Any, **kwargs: typing.Any) -> PfActive:
        return setup_pf_active(self, *args, **kwargs)

    def setup_equilibrium(self, *args: typing.Any, **kwargs: typing.Any) -> GradShafranov:
        return setup_equilibrium(self, *args, **kwargs)

    def setup_magnetics(self, *args: typing.Any, **kwargs: typing.Any) -> Magnetics:
        return setup_magnetics(self, *args, **kwargs)

    def setup_tf(self, *args: typing.Any, **kwargs: typing.Any) -> Tf:
        return setup_tf(self, *args, **kwargs)

    def setup_wall(self, *args: typing.Any, **kwargs: typing.Any) -> Wall:
        return setup_wall(self, *args, **kwargs)

    def setup_pf_passive(self, *args: typing.Any, **kwargs: typing.Any) -> PfPassive:
        return setup_pf_passive(self, *args, **kwargs)

    def setup_core_profiles(self, *args: typing.Any, **kwargs: typing.Any) -> CoreProfiles | None:
        return setup_core_profiles(self, *args, **kwargs)

    def setup_pulse_schedule(self, *args: typing.Any, **kwargs: typing.Any) -> PulseSchedule:
        return setup_pulse_schedule(self, *args, **kwargs)
