import typing
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from gsfit_rs import Magnetics

if TYPE_CHECKING:
    from . import DatabaseReader
    from . import MdsplusTreeRun


def add_to_magnetics_rogowski_coil(
    self: "DatabaseReader",
    magnetics: Magnetics,
    mag: "MdsplusTreeRun",
) -> None:
    """
    Add every Rogowski coil to `magnetics/rogowski_coil`.

    :param magnetics: the `Magnetics` the Rogowski coils are added to
    :param mag: the MAG run the Rogowski coils are read from, opened with `DatabaseReader.get_data`

    Each Rogowski coil's current is read from its node `self.rogowski_coil_current_node`, e.g. `ROG.INIVC000.I_PROCESSED`.
    The gaps in INIVC000 are read from MAG#RUN14C of the machine description pulse 11010605, with `DatabaseReader.get_nodes`, as `GetData`
    does not know them.

    The rogowski coil measures ∮ B·dl.
    A current into the page (counter clockwise when viewed from above) means the poloidal field
    rotates clockwise in the poloidal plane:
       →  →  →
     ↑         ↓
    ↑     ⊗    ↓       ⊗ = Ip into the page
     ↑         ↓       B circulates clockwise
       ←  ←  ←
    So:
    * Clockwise integral: ∮ B·dl = +μ0 Ip
    * Anti-clockwise integral: ∮ B·dl = -μ0 Ip
    Therefore on ST40 we are performing a **CLOCKWISE** integral.

    If we represent the gaps as, gap = ∫ B·dl, with these signs:
    Z
    ↑                    INIVC000
    │                   ┌──────────────────────────┐
    │ inboard_upper_gap ↑                          ↓ outboard_upper_gap
    │                   │                          │
    │                   │          plasma          │
    │                   │                          │
    │ inboard_lower_gap ↑                          ↓ outboard_lower_gap
    │                   └──────────────────────────┘
    └───────────────────────────────────────────────────────────→ R

    Then:
    `I_INIVC000 = Ip - ∑gaps`
    """

    names_long: list[str] = typing.cast(list[str], mag.get("ROG.ALL.NAMES"))
    sensors_name: npt.NDArray[np.str_] = np.char.replace(names_long, "ROG_", "")
    paths_r: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("ROG.ALL.R_PATH")).astype(np.float64)  # [metre]
    paths_z: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("ROG.ALL.Z_PATH")).astype(np.float64)  # [metre]

    # Every Rogowski coil is measured on MAG's timebase
    time: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("TIME")).astype(np.float64)  # [second]

    n_sensors: int = len(sensors_name)
    for i_sensor in range(n_sensors):
        sensor_name: str = str(sensors_name[i_sensor])

        # MDSplus "ALL" does not allow jagged arrays, so the shorter contours are padded with NaN
        path_r: npt.NDArray[np.float64] = paths_r[i_sensor, :]
        path_z: npt.NDArray[np.float64] = paths_z[i_sensor, :]
        path_r = path_r[~np.isnan(path_r)]
        path_z = path_z[~np.isnan(path_z)]

        # Don't add the "fake" Rogowski coils (e.g. the MC supports)
        if len(path_r) <= 4:
            continue

        current_mds_path: str = f"ROG.{sensor_name}.{self.rogowski_coil_current_node}"
        current: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get(current_mds_path)).astype(np.float64)  # [ampere]

        # Only INIVC000 has gaps
        gaps_name: list[str] = []
        gaps_r_start: npt.NDArray[np.float64] = np.array([])  # [metre]
        gaps_r_end: npt.NDArray[np.float64] = np.array([])  # [metre]
        gaps_z_start: npt.NDArray[np.float64] = np.array([])  # [metre]
        gaps_z_end: npt.NDArray[np.float64] = np.array([])  # [metre]
        if sensor_name == "INIVC000":
            gaps_nodes: list[typing.Any] = self.get_nodes(
                pulseNo=11010605,
                tree_name="MAG",
                run_name="RUN14C",
                nodes=["ROG.INIVC000.GAPS:R", "ROG.INIVC000.GAPS:Z", "ROG.INIVC000.GAPS:DR", "ROG.INIVC000.GAPS:DZ", "ROG.INIVC000.GAPS:NAME"],
            )
            gaps_centre_r: npt.NDArray[np.float64] = np.asarray(gaps_nodes[0]).astype(np.float64)  # [metre]
            gaps_centre_z: npt.NDArray[np.float64] = np.asarray(gaps_nodes[1]).astype(np.float64)  # [metre]
            gaps_half_width: npt.NDArray[np.float64] = np.asarray(gaps_nodes[2]).astype(np.float64)  # [metre]
            gaps_half_height: npt.NDArray[np.float64] = np.asarray(gaps_nodes[3]).astype(np.float64)  # [metre]
            gaps_name_raw: npt.NDArray[np.str_] = np.asarray(gaps_nodes[4])

            gaps_r_start = gaps_centre_r - gaps_half_width
            gaps_r_end = gaps_centre_r + gaps_half_width
            gaps_z_start = gaps_centre_z - gaps_half_height
            gaps_z_end = gaps_centre_z + gaps_half_height
            n_gaps: int = len(gaps_name_raw)
            for i_gap in range(n_gaps):
                # mdsthin returns the names as strings, e.g. "INIVC000_gap_outboard_upper"; `strip` removes any padding
                gaps_name.append(str(gaps_name_raw[i_gap]).strip())

        magnetics.add_rogowski_coil(
            name=sensor_name,
            r=path_r,
            z=path_z,
            time=time,
            current=current,
            gaps_name=gaps_name,
            gaps_r_start=gaps_r_start,
            gaps_r_end=gaps_r_end,
            gaps_z_start=gaps_z_start,
            gaps_z_end=gaps_z_end,
        )
