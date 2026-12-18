import typing
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import magnetics_paths

if TYPE_CHECKING:
    from . import DatabaseReader
    from . import MdsplusTreeRun


def add_to_magnetics_bp_probe(
    self: "DatabaseReader",
    magnetics_ids: Magnetics,
    mag: "MdsplusTreeRun",
) -> None:
    """
    Write every poloidal field probe (Mirnov coil) to `magnetics/b_field_pol_probe`.

    :param magnetics_ids: the magnetics IDS, `gsfit_rs.imas.Magnetics`, the probes are written to
    :param mag: the MAG run the probes are read from, opened with `DatabaseReader.get_data`

    Each probe's field is read from its node `self.bp_probe_field_node`, e.g. `BPPROBE.P101.B_PROCESSED`.

    **This method is specific to ST40's experimental MDSplus database.**

    **The angle keeps GSFit's present definition, COCOS 13, as MDSplus stores it.**
    MAG stores `BPPROBE.ALL.THETA` counter-clockwise from `grad(R)`, in the usual plot with `R` to the right and `Z` upwards, which is the
    angle GSFit has always called `angle_pol`.
    It is stored in `poloidal_angle` unchanged, although the data dictionary's COCOS 17 measures it clockwise; see `rust/gsfit/src/magnetics.rs`.
    """

    names_long: list[str] = typing.cast(list[str], mag.get("BPPROBE.ALL.NAMES"))
    sensors_name: npt.NDArray[np.str_] = np.char.replace(names_long, "BPPROBE_", "P")
    # MAG stores these as float32; GSFit uses float64
    sensors_r: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("BPPROBE.ALL.R")).astype(np.float64)  # [metre]
    sensors_z: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("BPPROBE.ALL.Z")).astype(np.float64)  # [metre]
    sensors_poloidal_angle: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("BPPROBE.ALL.THETA")).astype(np.float64)  # [radian]

    # Every probe is measured on MAG's timebase
    time: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("TIME")).astype(np.float64)  # [second]

    n_sensors: int = len(sensors_name)
    magnetics_ids.allocate(magnetics_paths.b_field_pol_probe, n_sensors)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].name, sensors_name.tolist())
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.r, sensors_r)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.z, sensors_z)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].poloidal_angle, sensors_poloidal_angle)
    for i_sensor in range(n_sensors):
        sensor_name: str = str(sensors_name[i_sensor])
        field_mds_path: str = f"BPPROBE.{sensor_name.upper()}.{self.bp_probe_field_node}"
        field: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get(field_mds_path)).astype(np.float64)  # [tesla]
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[i_sensor].field.time, time)
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[i_sensor].field.data, field)
