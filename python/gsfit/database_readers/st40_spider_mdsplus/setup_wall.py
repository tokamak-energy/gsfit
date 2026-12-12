import typing
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base.xml_reader_and_writer import KeyedList
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit_rs import Wall
from gsfit_rs.dd_support import ParametersInput
from st40_database import GetData

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.wall.wall import WallSettings
from ...settings_schema.python.workflow import Workflow
from ...settings_schema.python.workflow import WorkflowTree
from .get_workflow_tree import get_workflow_tree

if TYPE_CHECKING:
    from . import DatabaseReader


# Merging-compression tiles. These protrude inside the vacuum vessel contour, so the plasma can be limited on them. `MCT` is the top tile and `MCB`
# the bottom, named after the merging-compression coils they sit in front of
MCT_TILES_R: npt.NDArray[np.float64] = np.array([0.7103])  # [metre]
MCT_TILES_Z: npt.NDArray[np.float64] = np.array([0.3031])  # [metre]
MCB_TILES_R: npt.NDArray[np.float64] = np.array([0.7103])  # [metre]
MCB_TILES_Z: npt.NDArray[np.float64] = np.array([-0.3131])  # [metre]


def setup_wall(
    self: "DatabaseReader",
    pulseNo: int,
    settings: WallSettings,
) -> Wall:
    """
    This method initialises the Rust `Wall` class, which holds an IMAS `wall` IDS.

    :param pulseNo: Pulse number, used to read from the database
    :param settings: `WallSettings` object containing the XML settings read from the `settings` directory, whose `workflow` says which ELMAG run to read

    **This method is specific to ST40's SPIDER runs on MDSplus.**

    The wall is ST40's, from ELMAG, not SPIDER's own limiter:
    * `unit(0)` is the vacuum vessel's contour, ELMAG's `LIMITER.LIMIT_PTS`, which is closed, as the solver takes it as the region the plasma is
      allowed to occupy;
    * `unit(1)` and `unit(2)` are the merging-compression tiles, `MCT_TILES_R` and `MCB_TILES_R`, which protrude inside the contour.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # The ELMAG run to read, from the `workflow.xml` which `wall.xml` links to
    elmag_settings: WorkflowTree
    elmag_pulseNo: int
    elmag_settings, elmag_pulseNo = get_workflow_tree(
        pulseNo=pulseNo,
        workflow=settings.workflow,
        tree_name="ELMAG",
        settings_file_name="wall.xml",
        data_description="the limiter",
    )

    # Serialise the settings, which the wall records in `wall/code/parameters`: `wall.xml` holding only the run which built the wall
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=WallSettings(workflow=Workflow(tree=KeyedList([elmag_settings]))),
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )

    # Vacuum vessel contour, which bounds the region the plasma is allowed to occupy
    elmag: GetData = GetData(elmag_pulseNo, f"ELMAG#{elmag_settings.run_name}", is_fail_quiet=False)
    vacuum_vessel_r: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], elmag.get("LIMITER.LIMIT_PTS.R"))  # [metre]
    vacuum_vessel_z: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], elmag.get("LIMITER.LIMIT_PTS.Z"))  # [metre]

    # Initialise the Wall Rust class
    wall: Wall = Wall(settings_xml)

    # `unit(0)` must be the vacuum vessel contour: the solver reads the limiter units by position, and uses the first one, and only the first one,
    # as the region the plasma is allowed to occupy. Every unit contributes candidate limit points
    wall.add_limiter_unit(name="vacuum_vessel", r=vacuum_vessel_r, z=vacuum_vessel_z)
    wall.add_limiter_unit(name="mct_tiles", r=MCT_TILES_R, z=MCT_TILES_Z)
    wall.add_limiter_unit(name="mcb_tiles", r=MCB_TILES_R, z=MCB_TILES_Z)

    return wall
