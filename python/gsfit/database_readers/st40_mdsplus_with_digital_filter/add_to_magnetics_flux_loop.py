import typing
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import magnetics_paths

if TYPE_CHECKING:
    from . import DatabaseReader
    from . import MdsplusTreeRun


def add_to_magnetics_flux_loop(
    self: "DatabaseReader",
    magnetics_ids: Magnetics,
    mag: "MdsplusTreeRun",
) -> None:
    """
    Write every flux loop to `magnetics/flux_loop`.

    :param magnetics_ids: the magnetics IDS, `gsfit_rs.imas.Magnetics`, the flux loops are written to
    :param mag: the MAG run the flux loops are read from, opened with `DatabaseReader.get_data`

    Each flux loop's flux is read from its node `self.flux_loop_flux_node`, e.g. `FLOOP.L001.PSI_PROCESSED`.

    **This method is specific to ST40's experimental MDSplus database.**

    Every ST40 flux loop goes all the way around the machine, at one major radius and height: a `poloidal_flux` loop with one position.
    MAG stores the flux as GSFit's `psi`, the total poloidal flux, which is what the data dictionary's `flux_loop(i1)/flux` holds.
    """

    names_long: list[str] = typing.cast(list[str], mag.get("FLOOP.ALL.NAMES"))
    sensors_name: npt.NDArray[np.str_] = np.char.replace(names_long, "FLOOP_", "L")
    # MAG stores these as float32; GSFit uses float64
    sensors_r: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("FLOOP.ALL.R")).astype(np.float64)  # [metre]
    sensors_z: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("FLOOP.ALL.Z")).astype(np.float64)  # [metre]

    # Every flux loop is measured on MAG's timebase
    time: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get("TIME")).astype(np.float64)  # [second]

    n_sensors: int = len(sensors_name)
    magnetics_ids.allocate(magnetics_paths.flux_loop, n_sensors)
    for i_sensor in range(n_sensors):
        magnetics_ids.allocate(magnetics_paths.flux_loop[i_sensor].position, 1)
    magnetics_ids.set(magnetics_paths.flux_loop[:].name, sensors_name.tolist())
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.name, ["poloidal_flux"] * n_sensors)
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.index, np.full(n_sensors, 1))
    magnetics_ids.set(magnetics_paths.flux_loop[:].type.description, ["Poloidal flux loop"] * n_sensors)
    magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].r, sensors_r)
    magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].z, sensors_z)
    for i_sensor in range(n_sensors):
        sensor_name: str = str(sensors_name[i_sensor])
        flux_mds_path: str = f"FLOOP.{sensor_name.upper()}.{self.flux_loop_flux_node}"
        flux: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float32], mag.get(flux_mds_path)).astype(np.float64)  # [weber]
        magnetics_ids.set(magnetics_paths.flux_loop[i_sensor].flux.time, time)
        magnetics_ids.set(magnetics_paths.flux_loop[i_sensor].flux.data, flux)
