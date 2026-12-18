from typing import TYPE_CHECKING

import mdsthin
import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base.xml_reader_and_writer import KeyedList
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import PfActive
from gsfit_rs.imas import pf_active_paths

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.pf_active.pf_active import PfActiveSettings
from ...settings_schema.python.workflow import Workflow
from ...settings_schema.python.workflow import WorkflowTree
from .get_workflow_tree import get_workflow_tree
from .spider_coils import SPIDER_COILS
from .spider_coils import divide_spider_coil
from .spider_coils import read_spider_psus_current
from .spider_coils import spider_coil_current

if TYPE_CHECKING:
    from . import DatabaseReader


def setup_pf_active(
    self: "DatabaseReader",
    pulseNo: int,
    settings: PfActiveSettings,
) -> PfActive:
    """
    This method makes the IMAS `pf_active` IDS, `gsfit_rs.imas.PfActive`.

    :param pulseNo: Pulse number, used to read from the database
    :param settings: `PfActiveSettings` object containing the XML settings read from the `settings` directory, whose `workflow` says which SPIDER
        run to read

    **This method is specific to ST40's SPIDER runs on MDSplus.**

    The coils are SPIDER's, `SPIDER_COILS`, from SPIDER's `EFIT/coil.dat`: each coil's cross-section, number of turns, and the power supply which
    feeds it. Each coil is divided into cells as SPIDER does (`divide_spider_coil`), one filament each.
    The power supplies' currents are SPIDER's `COILS.PSU2PF:I`, on SPIDER's timebase, `TIME`.
    A coil of `turns` turns, fed by a current `I`, carries `turns * I`, shared equally by its filaments. The filaments are not the turns, so
    `coil(i1)/current`, the current of each filament, is `turns * I / n_cell`, not `I`, and the inductances which the circuit equations calculate
    from the filaments are not the coil's.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # The SPIDER run to read, from the `workflow.xml` which `pf_active.xml` links to
    spider_settings: WorkflowTree
    spider_pulseNo: int
    spider_settings, spider_pulseNo = get_workflow_tree(
        pulseNo=pulseNo,
        workflow=settings.workflow,
        tree_name="SPIDER",
        settings_file_name="pf_active.xml",
        data_description="the PF coils' currents",
    )

    # Serialise the settings, which the PF coils record in `pf_active/code/parameters`: `pf_active.xml` holding only the run which built the PF coils
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=PfActiveSettings(workflow=Workflow(tree=KeyedList([spider_settings]))),
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )

    # Each PF coil's filaments, and its current per turn, on the experimental timebase
    pf_coil_names: list[str] = []
    pf_coil_element_r: list[npt.NDArray[np.float64]] = []  # [metre]
    pf_coil_element_z: list[npt.NDArray[np.float64]] = []  # [metre]
    pf_coil_element_width: list[npt.NDArray[np.float64]] = []  # [metre]
    pf_coil_element_height: list[npt.NDArray[np.float64]] = []  # [metre]
    pf_coil_current_time: list[npt.NDArray[np.float64]] = []  # [second]
    pf_coil_current_data: list[npt.NDArray[np.float64]] = []  # [ampere]

    conn: mdsthin.Connection = mdsthin.Connection("smaug")
    conn.openTree("SPIDER", spider_pulseNo)
    run_path: str = f"\\SPIDER::TOP.{spider_settings.run_name}"
    # SPIDER stores the time as float32; GSFit uses float64
    time: npt.NDArray[np.float64] = conn.get(f"{run_path}:TIME").data().astype(np.float64)  # [second]
    psus_current: dict[str, npt.NDArray[np.float64]] = read_spider_psus_current(conn=conn, run_path=run_path)  # [ampere]

    for coil_name in SPIDER_COILS:
        cells_r: npt.NDArray[np.float64]
        cells_z: npt.NDArray[np.float64]
        cells_width: npt.NDArray[np.float64]
        cells_height: npt.NDArray[np.float64]
        cells_r, cells_z, cells_width, cells_height = divide_spider_coil(SPIDER_COILS[coil_name])
        n_cell: int = len(cells_r)

        pf_coil_names.append(coil_name)
        pf_coil_element_r.append(cells_r)
        pf_coil_element_z.append(cells_z)
        pf_coil_element_width.append(cells_width)
        pf_coil_element_height.append(cells_height)
        pf_coil_current_time.append(time)
        pf_coil_current_data.append(spider_coil_current(coil_name=coil_name, psus_current=psus_current) / n_cell)

    # The pf_active IDS, with the settings it is built from in `pf_active/code/parameters`, where IMAS records the parameters of the code which
    # made an IDS
    pf_active_ids: PfActive = PfActive()
    pf_active_ids.set(pf_active_paths.code.parameters, settings_xml.parameters_value)

    # One coil for each PF coil
    n_pf_coil: int = len(pf_coil_names)
    pf_active_ids.allocate(pf_active_paths.coil, n_pf_coil)
    pf_active_ids.set(pf_active_paths.coil[:].name, pf_coil_names)
    # With one element for each filament, a rectangle of one turn, and the current per turn. The coils have different numbers of filaments, so
    # they are written one coil at a time
    for i_pf_coil in range(n_pf_coil):
        n_element: int = len(pf_coil_element_r[i_pf_coil])
        pf_active_ids.allocate(pf_active_paths.coil[i_pf_coil].element, n_element)
        pf_active_ids.set(pf_active_paths.coil[i_pf_coil].element[:].turns_with_sign, np.ones(n_element))
        pf_active_ids.set(pf_active_paths.coil[i_pf_coil].element[:].geometry.geometry_type, np.full(n_element, 2))  # rectangle
        pf_active_ids.set(pf_active_paths.coil[i_pf_coil].element[:].geometry.rectangle.r, pf_coil_element_r[i_pf_coil])  # [metre]
        pf_active_ids.set(pf_active_paths.coil[i_pf_coil].element[:].geometry.rectangle.z, pf_coil_element_z[i_pf_coil])  # [metre]
        pf_active_ids.set(pf_active_paths.coil[i_pf_coil].element[:].geometry.rectangle.width, pf_coil_element_width[i_pf_coil])  # [metre]
        pf_active_ids.set(pf_active_paths.coil[i_pf_coil].element[:].geometry.rectangle.height, pf_coil_element_height[i_pf_coil])  # [metre]
        pf_active_ids.set(pf_active_paths.coil[i_pf_coil].current.time, pf_coil_current_time[i_pf_coil])  # [second]
        pf_active_ids.set(pf_active_paths.coil[i_pf_coil].current.data, pf_coil_current_data[i_pf_coil])  # [ampere]

    return pf_active_ids
