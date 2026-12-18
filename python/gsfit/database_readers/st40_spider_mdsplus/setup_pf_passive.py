import typing
from typing import TYPE_CHECKING

import mdsthin
import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base.xml_reader_and_writer import KeyedList
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import PfPassive
from gsfit_rs.imas import pf_passive_paths
from st40_database import GetData

from ...settings_schema import XSD_DIRECTORY_PATH
from ...settings_schema.python.pf_passive.pf_passive import PfPassiveSettings
from ...settings_schema.python.workflow import Workflow
from ...settings_schema.python.workflow import WorkflowTree
from .get_workflow_tree import get_workflow_tree

if TYPE_CHECKING:
    from . import DatabaseReader

# A temporary fix, so that the in-vessel coil's eigenmodes are PFIT's: the in-vessel coil's filaments are read from the top of ELMAG's tree at this
# pulse, `\ELMAG::TOP.VESSEL`, not from the ELMAG run of `workflow.xml`. They are the filaments SPIDER's passive structures start with, 480 of them,
# each a rectangle, rather than the run's 388
IVC_ELMAG_PULSENO: int = 206
IVC_NAME: str = "IVC"


def elmag_filaments_to_oblique(
    filaments_r: npt.NDArray[np.float64],
    filaments_z: npt.NDArray[np.float64],
    filaments_d_r: npt.NDArray[np.float64],
    filaments_d_z: npt.NDArray[np.float64],
    filaments_angle_1: npt.NDArray[np.float64],
    filaments_angle_2: npt.NDArray[np.float64],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """
    Convert filaments from ELMAG's description into the data dictionary's `oblique` description.

    ELMAG describes each filament as EFIT does: by its centre, its radial width and vertical height, and the angles of its sides from the R axis,
    where an angle of zero means that pair of sides is not sheared (see `python/gsfit/plotting/filament_corners.py`). The data dictionary describes
    a parallelogram instead from one of its corners, the reference point, with the lengths of the two sides which meet there and their angles.
    The reference point is the bottom left corner, corner 1 in `filament_corners`. The side at angle `alpha`, counter-clockwise from the R axis, is
    the bottom side, from corner 1 to corner 2; the side at angle `beta`, counter-clockwise from the Z axis, is the left side, from corner 1 to
    corner 4.

    :param filaments_r: Major radius of each filament's centre [metre]
    :param filaments_z: Height of each filament's centre [metre]
    :param filaments_d_r: Radial width of each filament [metre]
    :param filaments_d_z: Vertical height of each filament [metre]
    :param filaments_angle_1: Angle between the R axis and each filament's left and right sides, zero for sides along Z [radian]
    :param filaments_angle_2: Angle between the R axis and each filament's top and bottom sides [radian]
    :return: Each filament's reference point, R and Z [metre], the lengths of its sides at `alpha` and at `beta` [metre], and `alpha` and `beta`
        [radian]
    """

    n_filament: int = len(filaments_r)
    oblique_r: npt.NDArray[np.float64] = np.full(n_filament, np.nan)  # [metre]
    oblique_z: npt.NDArray[np.float64] = np.full(n_filament, np.nan)  # [metre]
    oblique_length_alpha: npt.NDArray[np.float64] = np.full(n_filament, np.nan)  # [metre]
    oblique_length_beta: npt.NDArray[np.float64] = np.full(n_filament, np.nan)  # [metre]
    oblique_alpha: npt.NDArray[np.float64] = np.full(n_filament, np.nan)  # [radian]
    oblique_beta: npt.NDArray[np.float64] = np.full(n_filament, np.nan)  # [radian]
    for i_filament in range(n_filament):
        # How far the left side leans in R over its height, `angle_1` being its angle from the R axis
        if filaments_angle_1[i_filament] == 0.0:
            side_beta_r: float = 0.0  # [metre]
        else:
            side_beta_r = filaments_d_z[i_filament] / np.tan(filaments_angle_1[i_filament])

        # How far the bottom side rises in Z over its width, `angle_2` being its angle from the R axis
        if filaments_angle_2[i_filament] == 0.0:
            side_alpha_z: float = 0.0  # [metre]
        else:
            side_alpha_z = filaments_d_r[i_filament] * np.tan(filaments_angle_2[i_filament])

        # The bottom left corner, half of each side back from the centre
        oblique_r[i_filament] = filaments_r[i_filament] - filaments_d_r[i_filament] / 2.0 - side_beta_r / 2.0
        oblique_z[i_filament] = filaments_z[i_filament] - filaments_d_z[i_filament] / 2.0 - side_alpha_z / 2.0

        # The bottom side, from (d_r, side_alpha_z)
        oblique_length_alpha[i_filament] = np.hypot(filaments_d_r[i_filament], side_alpha_z)
        if filaments_angle_2[i_filament] == 0.0:
            oblique_alpha[i_filament] = 0.0
        else:
            oblique_alpha[i_filament] = np.arctan2(side_alpha_z, filaments_d_r[i_filament])

        # The left side, from (side_beta_r, d_z): `beta` is measured from the Z axis, so a side leaning outwards has a negative `beta`
        oblique_length_beta[i_filament] = np.hypot(side_beta_r, filaments_d_z[i_filament])
        if filaments_angle_1[i_filament] == 0.0:
            oblique_beta[i_filament] = 0.0
        else:
            oblique_beta[i_filament] = np.arctan2(-side_beta_r, filaments_d_z[i_filament])

    return oblique_r, oblique_z, oblique_length_alpha, oblique_length_beta, oblique_alpha, oblique_beta


def setup_pf_passive(
    self: "DatabaseReader",
    pulseNo: int,
    settings: PfPassiveSettings,
) -> PfPassive:
    """
    This method makes the IMAS `pf_passive` IDS, `gsfit_rs.imas.PfPassive`.

    :param pulseNo: Pulse number, used to read from the database
    :param settings: `PfPassiveSettings` object containing the XML settings read from the `settings` directory, whose `workflow` says which ELMAG
        run to read

    **This method is specific to ST40's SPIDER runs on MDSplus.**

    One `loop(i1)` is added for each passive structure in ELMAG's `VESSEL.PASSIVE_NAME`, in its order, with one `element(i2)` per filament, from
    `VESSEL.FILS2PASSIVE`, and the resistivity `VESSEL.RESISTIVITY`. These are machine data only: which of them to fit, and how, is the
    equilibrium's, `equilibrium/pf_passive_dof.xml`, which `GradShafranov.copy_from_pf_passive_ids` reads.

    The in-vessel coil, IVC, keeps the run's resistivity, but its filaments are those of the top of ELMAG's tree at pulse `IVC_ELMAG_PULSENO`,
    `\\ELMAG::TOP.VESSEL`, which `VESSEL:CIRCUITS` assigns to it: see `IVC_ELMAG_PULSENO`. That pulse is not recorded in `pf_passive/code/parameters`,
    which holds only the ELMAG run of `workflow.xml`.

    ELMAG describes each filament as EFIT does, which `elmag_filaments_to_oblique` converts into the data dictionary's `oblique`. The top of ELMAG's
    tree has no angles, so the in-vessel coil's filaments are rectangles.

    See `python/gsfit/database_readers/interface.py` for more details on how a new database_reader should be implemented.
    """

    # The ELMAG run to read, from the `workflow.xml` which `pf_passive.xml` links to
    elmag_settings: WorkflowTree
    elmag_pulseNo: int
    elmag_settings, elmag_pulseNo = get_workflow_tree(
        pulseNo=pulseNo,
        workflow=settings.workflow,
        tree_name="ELMAG",
        settings_file_name="pf_passive.xml",
        data_description="the passive structures",
    )

    # Serialise the settings, which the passive structures record in `pf_passive/code/parameters`: `pf_passive.xml` holding only the run which
    # built the passive structures
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=PfPassiveSettings(workflow=Workflow(tree=KeyedList([elmag_settings]))),
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )

    # The passive structures of the ELMAG run
    elmag: GetData = GetData(elmag_pulseNo, f"ELMAG#{elmag_settings.run_name}", is_fail_quiet=False)
    vessel_r: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], elmag.get("VESSEL.R"))  # [metre]
    vessel_z: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], elmag.get("VESSEL.Z"))  # [metre]
    vessel_d_r: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], elmag.get("VESSEL.DR"))  # [metre]
    vessel_d_z: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], elmag.get("VESSEL.DZ"))  # [metre]
    vessel_angle_1: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], elmag.get("VESSEL.ANGLE1"))  # [radian]
    vessel_angle_2: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], elmag.get("VESSEL.ANGLE2"))  # [radian]
    vessel_resistivity: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], elmag.get("VESSEL.RESISTIVITY"))  # [ohm * metre]
    vessel_filaments_to_passives: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], elmag.get("VESSEL.FILS2PASSIVE"))
    passive_names: list[str] = typing.cast(list[str], elmag.get("VESSEL.PASSIVE_NAME"))
    vessel_oblique_r: npt.NDArray[np.float64]
    vessel_oblique_z: npt.NDArray[np.float64]
    vessel_oblique_length_alpha: npt.NDArray[np.float64]
    vessel_oblique_length_beta: npt.NDArray[np.float64]
    vessel_oblique_alpha: npt.NDArray[np.float64]
    vessel_oblique_beta: npt.NDArray[np.float64]
    vessel_oblique_r, vessel_oblique_z, vessel_oblique_length_alpha, vessel_oblique_length_beta, vessel_oblique_alpha, vessel_oblique_beta = (
        elmag_filaments_to_oblique(
            filaments_r=vessel_r,
            filaments_z=vessel_z,
            filaments_d_r=vessel_d_r,
            filaments_d_z=vessel_d_z,
            filaments_angle_1=vessel_angle_1,
            filaments_angle_2=vessel_angle_2,
        )
    )

    # The in-vessel coil's filaments, from the top of ELMAG's tree at `IVC_ELMAG_PULSENO`, which `VESSEL:CIRCUITS` assigns to it
    conn: mdsthin.Connection = mdsthin.Connection("smaug")
    conn.openTree("ELMAG", IVC_ELMAG_PULSENO)
    ivc_circuits_name: list[str] = []
    for ivc_circuit_name in conn.get("\\ELMAG::TOP.VESSEL:NAMES").data():
        ivc_circuits_name.append(str(ivc_circuit_name).strip())
    if IVC_NAME not in ivc_circuits_name:
        raise ValueError(f"`\\ELMAG::TOP.VESSEL:NAMES` of pulse {IVC_ELMAG_PULSENO} has no {IVC_NAME}")
    ivc_filaments_to_circuits: npt.NDArray[np.float64] = conn.get("\\ELMAG::TOP.VESSEL:CIRCUITS").data().astype(np.float64)
    in_ivc: npt.NDArray[np.bool_] = ivc_filaments_to_circuits[:, ivc_circuits_name.index(IVC_NAME)].astype(bool)
    ivc_r: npt.NDArray[np.float64] = conn.get("\\ELMAG::TOP.VESSEL:R").data().astype(np.float64)[in_ivc]  # [metre]
    ivc_z: npt.NDArray[np.float64] = conn.get("\\ELMAG::TOP.VESSEL:Z").data().astype(np.float64)[in_ivc]  # [metre]
    ivc_d_r: npt.NDArray[np.float64] = conn.get("\\ELMAG::TOP.VESSEL:DR").data().astype(np.float64)[in_ivc]  # [metre]
    ivc_d_z: npt.NDArray[np.float64] = conn.get("\\ELMAG::TOP.VESSEL:DZ").data().astype(np.float64)[in_ivc]  # [metre]
    n_ivc_filament: int = len(ivc_r)
    ivc_oblique_r: npt.NDArray[np.float64]
    ivc_oblique_z: npt.NDArray[np.float64]
    ivc_oblique_length_alpha: npt.NDArray[np.float64]
    ivc_oblique_length_beta: npt.NDArray[np.float64]
    ivc_oblique_alpha: npt.NDArray[np.float64]
    ivc_oblique_beta: npt.NDArray[np.float64]
    ivc_oblique_r, ivc_oblique_z, ivc_oblique_length_alpha, ivc_oblique_length_beta, ivc_oblique_alpha, ivc_oblique_beta = elmag_filaments_to_oblique(
        filaments_r=ivc_r,
        filaments_z=ivc_z,
        filaments_d_r=ivc_d_r,
        filaments_d_z=ivc_d_z,
        filaments_angle_1=np.zeros(n_ivc_filament),
        filaments_angle_2=np.zeros(n_ivc_filament),
    )

    # Each passive structure's filaments, which `VESSEL.FILS2PASSIVE` assigns to it, except for the in-vessel coil's
    loop_names: list[str] = []
    loop_resistivity: list[float] = []  # [ohm * metre]
    loop_oblique_r: list[npt.NDArray[np.float64]] = []  # [metre]
    loop_oblique_z: list[npt.NDArray[np.float64]] = []  # [metre]
    loop_oblique_length_alpha: list[npt.NDArray[np.float64]] = []  # [metre]
    loop_oblique_length_beta: list[npt.NDArray[np.float64]] = []  # [metre]
    loop_oblique_alpha: list[npt.NDArray[np.float64]] = []  # [radian]
    loop_oblique_beta: list[npt.NDArray[np.float64]] = []  # [radian]
    n_passive: int = len(passive_names)
    for i_passive in range(n_passive):
        passive_name: str = str(passive_names[i_passive]).strip()
        loop_names.append(passive_name)
        loop_resistivity.append(float(vessel_resistivity[i_passive]))
        if passive_name == IVC_NAME:
            loop_oblique_r.append(ivc_oblique_r)
            loop_oblique_z.append(ivc_oblique_z)
            loop_oblique_length_alpha.append(ivc_oblique_length_alpha)
            loop_oblique_length_beta.append(ivc_oblique_length_beta)
            loop_oblique_alpha.append(ivc_oblique_alpha)
            loop_oblique_beta.append(ivc_oblique_beta)
        else:
            in_passive: npt.NDArray[np.bool_] = vessel_filaments_to_passives[:, i_passive].astype(bool)
            loop_oblique_r.append(vessel_oblique_r[in_passive])
            loop_oblique_z.append(vessel_oblique_z[in_passive])
            loop_oblique_length_alpha.append(vessel_oblique_length_alpha[in_passive])
            loop_oblique_length_beta.append(vessel_oblique_length_beta[in_passive])
            loop_oblique_alpha.append(vessel_oblique_alpha[in_passive])
            loop_oblique_beta.append(vessel_oblique_beta[in_passive])

    # The pf_passive IDS, with the settings it is built from in `pf_passive/code/parameters`, where IMAS records the parameters of the code
    # which made an IDS
    pf_passive_ids: PfPassive = PfPassive()
    pf_passive_ids.set(pf_passive_paths.code.parameters, settings_xml.parameters_value)

    # One loop for each passive structure
    n_loop: int = len(loop_names)
    pf_passive_ids.allocate(pf_passive_paths.loop, n_loop)
    pf_passive_ids.set(pf_passive_paths.loop[:].name, loop_names)
    pf_passive_ids.set(pf_passive_paths.loop[:].resistivity, np.array(loop_resistivity))  # [ohm * metre]
    # With one element for each filament, a parallelogram of one turn, described from one of its corners, `oblique`. The loops have different
    # numbers of filaments, so they are written one loop at a time
    for i_loop in range(n_loop):
        n_element: int = len(loop_oblique_r[i_loop])
        pf_passive_ids.allocate(pf_passive_paths.loop[i_loop].element, n_element)
        pf_passive_ids.set(pf_passive_paths.loop[i_loop].element[:].turns_with_sign, np.ones(n_element))
        pf_passive_ids.set(pf_passive_paths.loop[i_loop].element[:].geometry.geometry_type, np.full(n_element, 3))  # oblique
        pf_passive_ids.set(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.r, loop_oblique_r[i_loop])  # [metre]
        pf_passive_ids.set(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.z, loop_oblique_z[i_loop])  # [metre]
        pf_passive_ids.set(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.length_alpha, loop_oblique_length_alpha[i_loop])  # [metre]
        pf_passive_ids.set(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.length_beta, loop_oblique_length_beta[i_loop])  # [metre]
        pf_passive_ids.set(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.alpha, loop_oblique_alpha[i_loop])  # [radian]
        pf_passive_ids.set(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.beta, loop_oblique_beta[i_loop])  # [radian]

    return pf_passive_ids
