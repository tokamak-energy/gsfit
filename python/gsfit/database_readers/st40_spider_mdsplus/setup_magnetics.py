import typing
from typing import TYPE_CHECKING

import mdsthin
import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base.xml_reader_and_writer import KeyedList
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import magnetics_paths
from st40_database import GetData

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.magnetics.magnetics import MagneticsSettings
from ...settings_schema.python.workflow import Workflow
from ...settings_schema.python.workflow import WorkflowTree
from .get_workflow_tree import get_workflow_tree
from .spider_coils import read_spider_psus_current
from .spider_coils import spider_coil_current

if TYPE_CHECKING:
    from . import DatabaseReader

# SPIDER does not calculate the Rogowski coils' currents: its `ROG.ALL:I` is zero. These Rogowski coils' currents are calculated instead from the
# currents SPIDER's equilibrium was made with: the PF coils each Rogowski coil encloses, through every turn, and the plasma current, `GLOBAL:IP`,
# for those which enclose the plasma. The passive structures' currents, `PASSIVES:I`, are not added, so these are only right for a SPIDER run
# without passive currents, e.g. RUN4. Every other Rogowski coil keeps SPIDER's `ROG.ALL:I`, of zero
ROGOWSKI_COILS_ENCLOSED_PF_COILS: dict[str, list[str]] = {
    "BVLB": ["BVLB"],
    "BVLT": ["BVLT"],
    "DIVB": ["DIVB"],
    "DIVT": ["DIVT"],
    "INIVC000": ["MCT", "MCB"],
}
ROGOWSKI_COILS_ENCLOSING_PLASMA: list[str] = ["INIVC000"]


def find_spider_sensor(
    spider_names: list[str],
    name_long: str,
    node_path: str,
) -> int:
    """
    Find a magnetic sensor among SPIDER's synthetic measurements.

    :param spider_names: The sensors' names, as SPIDER stores them in `node_path`, e.g. "BPPROBE_101"
    :param name_long: The sensor's name, as MAG stores it, e.g. "BPPROBE_101"
    :param node_path: The SPIDER node the names are read from, e.g. "\\SPIDER::TOP.RUN4.BPPROBE.ALL:NAME", for the error message
    :return: The sensor's index in SPIDER's measurements
    """

    if name_long not in spider_names:
        raise ValueError(f"MAG has the sensor {name_long}, which SPIDER's `{node_path}` does not have")
    i_spider_sensor: int = spider_names.index(name_long)

    return i_spider_sensor


def setup_magnetics(
    self: "DatabaseReader",
    pulseNo: int,
    settings: MagneticsSettings,
) -> Magnetics:
    """
    This method makes the IMAS `magnetics` IDS, `gsfit_rs.imas.Magnetics`.

    :param pulseNo: Pulse number, used to read from the database
    :param settings: `MagneticsSettings` object containing the XML settings read from the `settings` directory, whose `workflow` says which SPIDER
        run to read the synthetic measurements from, and which MAG run to read the sensors' geometry from

    **This method is specific to ST40's SPIDER runs on MDSplus.**

    SPIDER's synthetic measurements, which it makes at ST40's magnetic sensors. The sensors, and their geometry, are MAG's, named as ST40's MAG names
    them, so that the equilibrium's settings find them, and each sensor's measurement is SPIDER's of the same name:
    1. the poloidal field probes, MAG's `BPPROBE.ALL`, named "P" and their number, e.g. "BPPROBE_101" is "P101", whose field is SPIDER's
       `BPPROBE.ALL:B`;
    2. the flux loops, MAG's `FLOOP.ALL`, named "L" and their number, e.g. "FLOOP_001" is "L001", whose flux is SPIDER's `FLOOP.ALL:PSI`;
    3. the Rogowski coils, MAG's `ROG.ALL`, without "ROG_", e.g. "ROG_INIVC000" is "INIVC000", whose current is SPIDER's `ROG.ALL:I`, except for
       those in `ROGOWSKI_COILS_ENCLOSED_PF_COILS`, as SPIDER does not calculate the Rogowski coils' currents. A Rogowski coil with a path of 4 points
       or fewer is not a real one, e.g. the MC supports, and is not added. The Rogowski coils have no gaps: each measures all the current its
       path encloses.

    No diamagnetic flux is added, and no constraints at points which can move, so `magnetics/diamagnetic_flux`, `magnetics/isoflux`,
    `magnetics/isoflux_boundary` and `magnetics/stationary_point` are left empty, and the equilibrium's fit settings must not list any.

    Their conventions are GSFit's, as MAG's and SPIDER's are:
    * the probes' angles, MAG's `BPPROBE.ALL.THETA`, are counter-clockwise from `grad(R)`, COCOS 13;
    * the flux loops' `FLOOP.ALL:PSI` is GSFit's `psi`, the total poloidal flux.

    Every signal is stored on SPIDER's timebase, `TIME`. Every sensor is added, whether or not it is fitted: which sensors are fitted, and their
    weights, are the equilibrium's constraints.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # The SPIDER run to read the measurements from, and the MAG run to read the sensors' geometry from, from the `workflow.xml` which
    # `magnetics.xml` links to
    spider_settings: WorkflowTree
    spider_pulseNo: int
    spider_settings, spider_pulseNo = get_workflow_tree(
        pulseNo=pulseNo,
        workflow=settings.workflow,
        tree_name="SPIDER",
        settings_file_name="magnetics.xml",
        data_description="the magnetic sensors' synthetic measurements",
    )
    mag_settings: WorkflowTree
    mag_pulseNo: int
    mag_settings, mag_pulseNo = get_workflow_tree(
        pulseNo=pulseNo,
        workflow=settings.workflow,
        tree_name="MAG",
        settings_file_name="magnetics.xml",
        data_description="the magnetic sensors' geometry",
    )

    # Serialise the settings, which the magnetic sensors record in `magnetics/code/parameters`: `magnetics.xml` holding only the runs which built
    # the magnetic sensors
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=MagneticsSettings(workflow=Workflow(tree=KeyedList([mag_settings, spider_settings]))),
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )

    magnetics_ids: Magnetics = Magnetics()
    magnetics_ids.set(magnetics_paths.code.parameters, settings_xml.parameters_value)

    # The sensors' geometry
    mag: GetData = GetData(mag_pulseNo, f"MAG#{mag_settings.run_name}", is_fail_quiet=False)

    # SPIDER's synthetic measurements
    conn: mdsthin.Connection = mdsthin.Connection("smaug")
    conn.openTree("SPIDER", spider_pulseNo)
    run_path: str = f"\\SPIDER::TOP.{spider_settings.run_name}"
    # SPIDER stores these as float32; GSFit uses float64
    time: npt.NDArray[np.float64] = conn.get(f"{run_path}:TIME").data().astype(np.float64)  # [second]

    # 1. The poloidal field probes
    probes_name_long: list[str] = typing.cast(list[str], mag.get("BPPROBE.ALL.NAMES"))
    # MAG stores these as float32; GSFit uses float64
    probes_r: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("BPPROBE.ALL.R")).astype(np.float64)  # [metre]
    probes_z: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("BPPROBE.ALL.Z")).astype(np.float64)  # [metre]
    probes_poloidal_angle: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("BPPROBE.ALL.THETA")).astype(np.float64)  # [radian]
    spider_probes_name: list[str] = []
    for spider_probe_name in conn.get(f"{run_path}.BPPROBE.ALL:NAME").data():
        spider_probes_name.append(str(spider_probe_name).strip())
    spider_probes_field: npt.NDArray[np.float64] = conn.get(f"{run_path}.BPPROBE.ALL:B").data().astype(np.float64)  # [n_time, n_probe] [tesla]
    n_probe: int = len(probes_name_long)
    probes_name: list[str] = []
    probes_field: npt.NDArray[np.float64] = np.full((n_probe, len(time)), np.nan)  # [tesla]
    for i_probe in range(n_probe):
        probe_name_long: str = str(probes_name_long[i_probe]).strip()
        i_spider_probe: int = find_spider_sensor(spider_names=spider_probes_name, name_long=probe_name_long, node_path=f"{run_path}.BPPROBE.ALL:NAME")
        probes_name.append(probe_name_long.replace("BPPROBE_", "P"))
        probes_field[i_probe, :] = spider_probes_field[:, i_spider_probe]
    magnetics_ids.allocate(magnetics_paths.b_field_pol_probe, n_probe)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].name, probes_name)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.r, probes_r)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.z, probes_z)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].poloidal_angle, probes_poloidal_angle)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].field.time, np.tile(time, (n_probe, 1)))
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].field.data, probes_field)

    # 2. The flux loops, each a loop all the way around the machine, `poloidal_flux`, with one position
    flux_loops_name_long: list[str] = typing.cast(list[str], mag.get("FLOOP.ALL.NAMES"))
    flux_loops_r: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("FLOOP.ALL.R")).astype(np.float64)  # [metre]
    flux_loops_z: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("FLOOP.ALL.Z")).astype(np.float64)  # [metre]
    spider_flux_loops_name: list[str] = []
    for spider_flux_loop_name in conn.get(f"{run_path}.FLOOP.ALL:NAME").data():
        spider_flux_loops_name.append(str(spider_flux_loop_name).strip())
    spider_flux_loops_flux: npt.NDArray[np.float64] = conn.get(f"{run_path}.FLOOP.ALL:PSI").data().astype(np.float64)  # [n_time, n_flux_loop] [weber]
    n_flux_loop: int = len(flux_loops_name_long)
    flux_loops_name: list[str] = []
    flux_loops_flux: npt.NDArray[np.float64] = np.full((n_flux_loop, len(time)), np.nan)  # [weber]
    for i_flux_loop in range(n_flux_loop):
        flux_loop_name_long: str = str(flux_loops_name_long[i_flux_loop]).strip()
        i_spider_flux_loop: int = find_spider_sensor(
            spider_names=spider_flux_loops_name,
            name_long=flux_loop_name_long,
            node_path=f"{run_path}.FLOOP.ALL:NAME",
        )
        flux_loops_name.append(flux_loop_name_long.replace("FLOOP_", "L"))
        flux_loops_flux[i_flux_loop, :] = spider_flux_loops_flux[:, i_spider_flux_loop]
    magnetics_ids.allocate(magnetics_paths.flux_loop, n_flux_loop)
    for i_flux_loop in range(n_flux_loop):
        magnetics_ids.allocate(magnetics_paths.flux_loop[i_flux_loop].position, 1)
    magnetics_ids.set(magnetics_paths.flux_loop[:].name, flux_loops_name)
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.name, ["poloidal_flux"] * n_flux_loop)
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.index, np.full(n_flux_loop, 1))
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.description, ["Poloidal flux loop"] * n_flux_loop)
    magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].r, flux_loops_r)
    magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].z, flux_loops_z)
    magnetics_ids.set(magnetics_paths.flux_loop[:].flux.time, np.tile(time, (n_flux_loop, 1)))
    magnetics_ids.set(magnetics_paths.flux_loop[:].flux.data, flux_loops_flux)

    # 3. The Rogowski coils
    rogowski_coils_name_long: list[str] = typing.cast(list[str], mag.get("ROG.ALL.NAMES"))
    # MDSplus "ALL" does not allow jagged arrays, so the shorter paths are padded with NaN
    rogowski_coils_path_r: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("ROG.ALL.R_PATH")).astype(np.float64)  # [metre]
    rogowski_coils_path_z: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("ROG.ALL.Z_PATH")).astype(np.float64)  # [metre]
    spider_rogowski_coils_name: list[str] = []
    for spider_rogowski_coil_name in conn.get(f"{run_path}.ROG.ALL:NAME").data():
        spider_rogowski_coils_name.append(str(spider_rogowski_coil_name).strip())
    spider_rogowski_coils_current: npt.NDArray[np.float64] = conn.get(f"{run_path}.ROG.ALL:I").data().astype(np.float64)  # [n_time, n_rogowski_coil] [ampere]
    # The currents SPIDER's equilibrium was made with, from which the currents of the Rogowski coils in `ROGOWSKI_COILS_ENCLOSED_PF_COILS` are calculated
    ip: npt.NDArray[np.float64] = conn.get(f"{run_path}.GLOBAL:IP").data().astype(np.float64)  # [ampere]
    psus_current: dict[str, npt.NDArray[np.float64]] = read_spider_psus_current(conn=conn, run_path=run_path)  # [ampere]
    n_rogowski_coil: int = len(rogowski_coils_name_long)
    for i_rogowski_coil in range(n_rogowski_coil):
        rogowski_coil_name_long: str = str(rogowski_coils_name_long[i_rogowski_coil]).strip()
        rogowski_coil_name: str = rogowski_coil_name_long.replace("ROG_", "")
        path_r: npt.NDArray[np.float64] = rogowski_coils_path_r[i_rogowski_coil, :]  # [metre]
        path_z: npt.NDArray[np.float64] = rogowski_coils_path_z[i_rogowski_coil, :]  # [metre]
        path_r = path_r[~np.isnan(path_r)]
        path_z = path_z[~np.isnan(path_z)]

        # Don't add the "fake" Rogowski coils (e.g. the MC supports)
        if len(path_r) <= 4:
            continue

        if rogowski_coil_name in ROGOWSKI_COILS_ENCLOSED_PF_COILS:
            current: npt.NDArray[np.float64] = np.zeros(len(time))  # [ampere]
            if rogowski_coil_name in ROGOWSKI_COILS_ENCLOSING_PLASMA:
                current = current + ip
            for coil_name in ROGOWSKI_COILS_ENCLOSED_PF_COILS[rogowski_coil_name]:
                current = current + spider_coil_current(coil_name=coil_name, psus_current=psus_current)
        else:
            i_spider_rogowski_coil: int = find_spider_sensor(
                spider_names=spider_rogowski_coils_name,
                name_long=rogowski_coil_name_long,
                node_path=f"{run_path}.ROG.ALL:NAME",
            )
            current = spider_rogowski_coils_current[:, i_spider_rogowski_coil]

        # The coils have different numbers of points in their paths, so they are added one coil at a time
        i_magnetics_rogowski_coil: int = len(magnetics_ids.get(magnetics_paths.rogowski_coil[:].name))
        magnetics_ids.allocate(magnetics_paths.rogowski_coil, i_magnetics_rogowski_coil + 1)
        rogowski_coil_path = magnetics_paths.rogowski_coil[i_magnetics_rogowski_coil]
        magnetics_ids.set(rogowski_coil_path.name, rogowski_coil_name)
        magnetics_ids.allocate(rogowski_coil_path.position, len(path_r))
        magnetics_ids.set(rogowski_coil_path.position[:].r, path_r)
        magnetics_ids.set(rogowski_coil_path.position[:].z, path_z)
        magnetics_ids.set(rogowski_coil_path.current.time, time)
        magnetics_ids.set(rogowski_coil_path.current.data, current)

    return magnetics_ids
