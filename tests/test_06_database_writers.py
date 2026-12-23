"""
The database writers: each one selected in `database_writer/method` is made with its own settings, holds what it writes, its `results`, and
writes them to its own destination.

In particular, two MDSplus writers can be selected together: each writes only its own nodes, into its own tree. Before each writer held its
own `results`, both filled one shared dictionary, which was written whole into one tree, twice.

Nothing here reads from, or writes to, a database: `Gsfit` is stood in for by the parts of it the writers use, and MDSplus by a record of
what would have been sent to it.
"""

import logging
import typing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest
from diagnostic_and_simulation_base import NestedDict
from gsfit import Gsfit
from gsfit.database_writers import DatabaseWriterProtocol
from gsfit.database_writers import get_database_writers
from gsfit.database_writers.geqdsk import DatabaseWriterGeqdsk
from gsfit.database_writers.log_file import DatabaseWriterLogFile
from gsfit.database_writers.rtgsfit_mdsplus import DatabaseWriterRTGSFitMDSplus
from gsfit.database_writers.rtgsfit_mdsplus.greens_with_boundary_points import self_inductance_rectangle_cross_section
from gsfit.database_writers.tokamak_energy_mdsplus_new import DatabaseWriterTokamakEnergyMDSplusNew
from gsfit.settings_schema.python.database_writer import DatabaseWriter
from gsfit.settings_schema.python.database_writer import Geqdsk
from gsfit.settings_schema.python.database_writer import LogFile
from gsfit.settings_schema.python.database_writer import RtgsfitMdsplus
from gsfit.settings_schema.python.database_writer import Timeslices
from gsfit.settings_schema.python.database_writer import TokamakEnergyMdsplusNew


class RecordedMdsplusScript:
    """Stands in for `MdsplusScript`: records what would have been sent to MDSplus"""

    def __init__(self, script_name: str, workflows: list[str]) -> None:
        self.script_name: str = script_name
        self.workflows: list[str] = workflows
        self.node_creation_started: bool = False
        self.results_written: list[NestedDict] = []

    def start_node_creation(self) -> None:
        self.node_creation_started = True

    def write(self, results: NestedDict) -> None:
        self.results_written.append(results)


def make_gsfit_controller(settings: DatabaseWriter, write_to_mds: bool, recorded_mdsplus_scripts: list[RecordedMdsplusScript]) -> Gsfit:
    """
    The parts of `Gsfit` which the MDSplus writers use. Each MDSplus script made is added to `recorded_mdsplus_scripts`.

    :param settings: `database_writer.xml`
    :param write_to_mds: whether the MDSplus writers write
    :param recorded_mdsplus_scripts: the MDSplus scripts made, which this adds to
    """

    def mdsplus_script(script_name: str, workflows: list[str]) -> RecordedMdsplusScript:
        recorded_mdsplus_script: RecordedMdsplusScript = RecordedMdsplusScript(script_name=script_name, workflows=workflows)
        recorded_mdsplus_scripts.append(recorded_mdsplus_script)
        return recorded_mdsplus_script

    def new_mdsplus_results() -> NestedDict:
        results: NestedDict = NestedDict()
        results["CODE_VERSION"]["VERSION"] = "test_06"
        return results

    return typing.cast(
        Gsfit,
        SimpleNamespace(
            settings_xml=SimpleNamespace(database_writer=settings),
            write_to_mds=write_to_mds,
            pulseNo_write=99_000_001,
            run_name="RUN01",
            logger=logging.getLogger("test_06_database_writers"),
            mdsplus_script=mdsplus_script,
            new_mdsplus_results=new_mdsplus_results,
        ),
    )


def map_tokamak_energy_results(self: DatabaseWriterTokamakEnergyMDSplusNew, gsfit_controller: Gsfit) -> None:
    """Stands in for the `tokamak_energy_mdsplus_new` writer's mapping, which needs a solved equilibrium"""

    results: NestedDict = gsfit_controller.new_mdsplus_results()
    results["GLOBAL"]["IP"] = 400.0e3
    self.results = results


def map_rtgsfit_results(self: DatabaseWriterRTGSFitMDSplus, gsfit_controller: Gsfit) -> None:
    """Stands in for the `rtgsfit_mdsplus` writer's mapping, which needs a solved equilibrium"""

    results: NestedDict = gsfit_controller.new_mdsplus_results()
    results["PRESHOT"]["N_R"] = 3
    self.results = results


def both_mdsplus_writers_settings() -> DatabaseWriter:
    """`database_writer.xml` selecting both MDSplus writers, each with its own tree"""

    return DatabaseWriter(
        method=["tokamak_energy_mdsplus_new", "rtgsfit_mdsplus"],
        tokamak_energy_mdsplus_new=TokamakEnergyMdsplusNew(script_name="GSFIT"),
        rtgsfit_mdsplus=RtgsfitMdsplus(script_name="RTGSFIT"),
    )


def test_each_selected_writer_is_made_with_its_own_settings(tmp_path: Path) -> None:
    settings: DatabaseWriter = DatabaseWriter(
        method=["rtgsfit_mdsplus", "geqdsk", "tokamak_energy_mdsplus_new", "log_file"],
        tokamak_energy_mdsplus_new=TokamakEnergyMdsplusNew(script_name="GSFIT_TS"),
        rtgsfit_mdsplus=RtgsfitMdsplus(script_name="RTGSFIT"),
        geqdsk=Geqdsk(timeslices=Timeslices(method="all", user_defined=[])),
        log_file=LogFile(directory=str(tmp_path)),
    )

    database_writers: list[DatabaseWriterProtocol[typing.Any]] = get_database_writers(settings)

    # In the order they are listed, which is the order they write in
    assert len(database_writers) == 4
    database_writer_rtgsfit_mdsplus = database_writers[0]
    database_writer_geqdsk = database_writers[1]
    database_writer_tokamak_energy_mdsplus_new = database_writers[2]
    database_writer_log_file = database_writers[3]
    assert isinstance(database_writer_rtgsfit_mdsplus, DatabaseWriterRTGSFitMDSplus)
    assert isinstance(database_writer_geqdsk, DatabaseWriterGeqdsk)
    assert isinstance(database_writer_tokamak_energy_mdsplus_new, DatabaseWriterTokamakEnergyMDSplusNew)
    assert isinstance(database_writer_log_file, DatabaseWriterLogFile)

    # Each MDSplus writer writes into the tree of its own script, and holds its own results
    assert database_writer_tokamak_energy_mdsplus_new.script_name == "GSFIT_TS"
    assert database_writer_rtgsfit_mdsplus.script_name == "RTGSFIT"
    assert database_writer_tokamak_energy_mdsplus_new.results is not database_writer_rtgsfit_mdsplus.results

    assert database_writer_geqdsk.settings == settings.geqdsk
    assert database_writer_log_file.settings == settings.log_file


def test_no_writer_is_made_when_none_is_selected() -> None:
    database_writers: list[DatabaseWriterProtocol[typing.Any]] = get_database_writers(DatabaseWriter(method=[]))

    assert database_writers == []


@pytest.mark.parametrize("method", ["tokamak_energy_mdsplus_new", "rtgsfit_mdsplus", "geqdsk", "log_file"])
def test_a_writer_needs_its_settings(method: typing.Literal["tokamak_energy_mdsplus_new", "rtgsfit_mdsplus", "geqdsk", "log_file"]) -> None:
    with pytest.raises(ValueError, match=f"`database_writer/{method}` is needed"):
        get_database_writers(DatabaseWriter(method=[method]))


def test_two_mdsplus_writers_write_their_own_results_into_their_own_trees() -> None:
    recorded_mdsplus_scripts: list[RecordedMdsplusScript] = []
    gsfit_controller: Gsfit = make_gsfit_controller(both_mdsplus_writers_settings(), write_to_mds=True, recorded_mdsplus_scripts=recorded_mdsplus_scripts)
    create_mdsplus_links: MagicMock = MagicMock()

    with (
        patch.object(DatabaseWriterTokamakEnergyMDSplusNew, "stage_2_map_results_to_database", map_tokamak_energy_results),
        patch("gsfit.database_writers.tokamak_energy_mdsplus_new.stage_1_prepare_database.workflow_names_from_settings", return_value=["MAG"]),
        patch("gsfit.database_writers.tokamak_energy_mdsplus_new.stage_3_write_to_database.create_mdsplus_links", create_mdsplus_links),
        patch.object(DatabaseWriterRTGSFitMDSplus, "stage_2_map_results_to_database", map_rtgsfit_results),
    ):
        # As `Gsfit.run` does: the writers are made, and their nodes start being created, before the reconstruction, then written after it
        gsfit_controller.database_writers = get_database_writers(both_mdsplus_writers_settings())
        for database_writer in gsfit_controller.database_writers:
            database_writer.stage_1_prepare_database(gsfit_controller)
        assert [recorded_mdsplus_script.script_name for recorded_mdsplus_script in recorded_mdsplus_scripts] == ["GSFIT", "RTGSFIT"]
        for recorded_mdsplus_script in recorded_mdsplus_scripts:
            assert recorded_mdsplus_script.node_creation_started
            assert recorded_mdsplus_script.results_written == []

        for database_writer in gsfit_controller.database_writers:
            database_writer.stage_2_map_results_to_database(gsfit_controller)
            database_writer.stage_3_write_to_database(gsfit_controller)

    recorded_gsfit: RecordedMdsplusScript = recorded_mdsplus_scripts[0]
    recorded_rtgsfit: RecordedMdsplusScript = recorded_mdsplus_scripts[1]

    # Only the GSFIT tree stores which runs of the input trees were read
    assert recorded_gsfit.workflows == ["MAG"]
    assert recorded_rtgsfit.workflows == []

    # Each tree is written once, with its own nodes, and the nodes every script stores, and nothing of the other's
    assert len(recorded_gsfit.results_written) == 1
    assert len(recorded_rtgsfit.results_written) == 1
    results_gsfit: NestedDict = recorded_gsfit.results_written[0]
    results_rtgsfit: NestedDict = recorded_rtgsfit.results_written[0]
    assert sorted(results_gsfit.keys()) == ["CODE_VERSION", "GLOBAL"]
    assert sorted(results_rtgsfit.keys()) == ["CODE_VERSION", "PRESHOT"]

    # What each writer wrote is what it holds
    database_writer_tokamak_energy_mdsplus_new = gsfit_controller.database_writers[0]
    database_writer_rtgsfit_mdsplus = gsfit_controller.database_writers[1]
    assert isinstance(database_writer_tokamak_energy_mdsplus_new, DatabaseWriterTokamakEnergyMDSplusNew)
    assert isinstance(database_writer_rtgsfit_mdsplus, DatabaseWriterRTGSFitMDSplus)
    assert database_writer_tokamak_energy_mdsplus_new.results is results_gsfit
    assert database_writer_rtgsfit_mdsplus.results is results_rtgsfit

    # The `ALL` nodes of the constraints are made in the GSFIT tree only
    create_mdsplus_links.assert_called_once_with(pulseNo_write=99_000_001, run_name="RUN01", tree_name="GSFIT")


def test_mdsplus_writers_map_but_do_not_write_without_write_to_mds() -> None:
    recorded_mdsplus_scripts: list[RecordedMdsplusScript] = []
    gsfit_controller: Gsfit = make_gsfit_controller(both_mdsplus_writers_settings(), write_to_mds=False, recorded_mdsplus_scripts=recorded_mdsplus_scripts)
    create_mdsplus_links: MagicMock = MagicMock()

    with (
        patch.object(DatabaseWriterTokamakEnergyMDSplusNew, "stage_2_map_results_to_database", map_tokamak_energy_results),
        patch("gsfit.database_writers.tokamak_energy_mdsplus_new.stage_3_write_to_database.create_mdsplus_links", create_mdsplus_links),
        patch.object(DatabaseWriterRTGSFitMDSplus, "stage_2_map_results_to_database", map_rtgsfit_results),
    ):
        gsfit_controller.database_writers = get_database_writers(both_mdsplus_writers_settings())
        for database_writer in gsfit_controller.database_writers:
            database_writer.stage_1_prepare_database(gsfit_controller)
        for database_writer in gsfit_controller.database_writers:
            database_writer.stage_2_map_results_to_database(gsfit_controller)
            database_writer.stage_3_write_to_database(gsfit_controller)

    # Nothing is sent to MDSplus
    assert recorded_mdsplus_scripts == []
    create_mdsplus_links.assert_not_called()

    # But the results are mapped, so they can be looked at
    database_writer_tokamak_energy_mdsplus_new = gsfit_controller.database_writers[0]
    database_writer_rtgsfit_mdsplus = gsfit_controller.database_writers[1]
    assert isinstance(database_writer_tokamak_energy_mdsplus_new, DatabaseWriterTokamakEnergyMDSplusNew)
    assert isinstance(database_writer_rtgsfit_mdsplus, DatabaseWriterRTGSFitMDSplus)
    assert database_writer_tokamak_energy_mdsplus_new.results["GLOBAL"]["IP"] == 400.0e3
    assert database_writer_rtgsfit_mdsplus.results["PRESHOT"]["N_R"] == 3


@pytest.mark.parametrize(
    ("delta_r", "delta_z", "reference_h"),
    [
        pytest.param(0.03, 0.0, 1.463802416912804e-6, id="horizontal"),
        pytest.param(0.0, 0.03, 1.464035123882343e-6, id="vertical"),
    ],
)
def test_rtgsfit_boundary_segment_self_inductance(delta_r: float, delta_z: float, reference_h: float) -> None:
    # Reference values in H: the full elliptic Green's function averaged numerically over both source and receiver segments.
    inductance = self_inductance_rectangle_cross_section(r=0.3, delta_r=delta_r, delta_z=delta_z)

    assert inductance == pytest.approx(reference_h, rel=2e-7, abs=0.0)


@pytest.mark.parametrize(
    ("delta_r", "delta_z", "reference_h", "relative_tolerance"),
    [
        pytest.param(0.03, 0.03, 1.2023396742819062e-6, 2e-7, id="square"),
        pytest.param(0.03, 0.01, 1.3545120376458807e-6, 2e-7, id="wider-than-tall"),
        pytest.param(0.01, 0.03, 1.3547121353169627e-6, 2e-7, id="taller-than-wide"),
    ],
)
def test_rtgsfit_rectangle_self_inductance(
    delta_r: float,
    delta_z: float,
    reference_h: float,
    relative_tolerance: float,
) -> None:
    # References are full elliptic Green's-function averages; Eq. (88) is an approximation to them.
    inductance = self_inductance_rectangle_cross_section(r=0.3, delta_r=delta_r, delta_z=delta_z)

    assert inductance == pytest.approx(reference_h, rel=relative_tolerance, abs=0.0)


def test_geqdsk_writer_writes_each_file_into_the_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    database_writer: DatabaseWriterGeqdsk = DatabaseWriterGeqdsk(settings=Geqdsk(timeslices=Timeslices(method="all", user_defined=[])))
    database_writer.results = {
        "shot=14928__code_name=gsfit__run_name=RUN01__time=80ms.geqdsk": "the first file\n",
        "shot=14928__code_name=gsfit__run_name=RUN01__time=120ms.geqdsk": "the second file\n",
    }
    gsfit_controller: Gsfit = typing.cast(Gsfit, SimpleNamespace(logger=logging.getLogger("test_06_database_writers")))

    database_writer.stage_3_write_to_database(gsfit_controller)

    for file_name, content in database_writer.results.items():
        assert (tmp_path / file_name).read_text() == content
