from typing import TYPE_CHECKING

import mdsthin
import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base.xml_reader_and_writer import KeyedList
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import Tf
from gsfit_rs.imas import tf_paths

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.tf.tf import TfSettings
from ...settings_schema.python.workflow import Workflow
from ...settings_schema.python.workflow import WorkflowTree
from .get_workflow_tree import get_workflow_tree

if TYPE_CHECKING:
    from . import DatabaseReader


def setup_tf(
    self: "DatabaseReader",
    pulseNo: int,
    settings: TfSettings,
) -> Tf:
    """
    This method makes the IMAS `tf` IDS, `gsfit_rs.imas.Tf`.

    :param pulseNo: Pulse number, used to read from the database
    :param settings: `TfSettings` object containing the XML settings read from the `settings` directory, whose `workflow` says which SPIDER run to read

    **This method is specific to ST40's SPIDER runs on MDSplus.**

    Two nodes are filled:
    1. `tf/r0`, the reference major radius the vacuum toroidal field is quoted at, from the settings
    2. `tf/b_field_phi_vacuum_r`, the vacuum field times major radius, on SPIDER's timebase, `TIME`. `GradShafranov.copy_from_tf_ids` interpolates it
       onto the reconstruction times itself, so it is not interpolated here.

    SPIDER's vacuum toroidal field, `GLOBAL:BTVAC_GEO`, is quoted at the plasma's geometric axis, `GLOBAL:RGEO`. `b_field_phi_vacuum_r = R * B_phi`
    is the same at every `R` in vacuum, so it is `BTVAC_GEO * RGEO`, whatever `tf/r0` is. It is signed: positive means counter-clockwise viewed from
    above.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # The SPIDER run to read, from the `workflow.xml` which `tf.xml` links to
    spider_settings: WorkflowTree
    spider_pulseNo: int
    spider_settings, spider_pulseNo = get_workflow_tree(
        pulseNo=pulseNo,
        workflow=settings.workflow,
        tree_name="SPIDER",
        settings_file_name="tf.xml",
        data_description="the toroidal field",
    )

    # Serialise the settings to be stored inside the IDS: `tf.xml` holding only the settings which built the toroidal field
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=TfSettings(
            vacuum_toroidal_field_reference_radius=settings.vacuum_toroidal_field_reference_radius,
            workflow=Workflow(tree=KeyedList([spider_settings])),
        ),
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )

    conn: mdsthin.Connection = mdsthin.Connection("smaug")
    conn.openTree("SPIDER", spider_pulseNo)
    run_path: str = f"\\SPIDER::TOP.{spider_settings.run_name}"
    # SPIDER stores these as float32; GSFit uses float64
    time: npt.NDArray[np.float64] = conn.get(f"{run_path}:TIME").data().astype(np.float64)  # [second]
    b_field_phi_vacuum_geometric_axis: npt.NDArray[np.float64] = conn.get(f"{run_path}.GLOBAL:BTVAC_GEO").data().astype(np.float64)  # [tesla]
    geometric_axis_r: npt.NDArray[np.float64] = conn.get(f"{run_path}.GLOBAL:RGEO").data().astype(np.float64)  # [metre]

    # The tf IDS, with the settings it is built from in `tf/code/parameters`, where IMAS records the parameters of the code which made an IDS
    tf_ids: Tf = Tf()
    tf_ids.set(tf_paths.code.parameters, settings_xml.parameters_value)
    tf_ids.set(tf_paths.r0, settings.vacuum_toroidal_field_reference_radius)  # [metre]
    tf_ids.set(tf_paths.b_field_phi_vacuum_r.time, time)  # [second]
    tf_ids.set(tf_paths.b_field_phi_vacuum_r.data, b_field_phi_vacuum_geometric_axis * geometric_axis_r)  # [tesla * metre]

    return tf_ids
