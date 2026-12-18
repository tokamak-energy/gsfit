import typing
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import magnetics_paths

if TYPE_CHECKING:
    from . import MdsplusTreeRun


def add_to_magnetics_diamagnetic_flux(
    magnetics_ids: Magnetics,
    dialoop: "MdsplusTreeRun",
) -> None:
    """
    Write the diamagnetic flux to `magnetics/diamagnetic_flux(0)`, as the method `DIALOOP`.

    :param magnetics_ids: the magnetics IDS, `gsfit_rs.imas.Magnetics`, the diamagnetic flux is written to
    :param dialoop: the DIALOOP run the diamagnetic flux is read from, opened with `DatabaseReader.get_data`

    **This method is specific to ST40's experimental MDSplus database.**

    GSFit accepts only one diamagnetic flux, as the Equilibrium IDS has a single diamagnetic flux constraint, so a machine with several
    diamagnetic loops averages their signals into one before adding it. The DIALOOP run holds a single diamagnetic flux, `GLOBAL.PHI_DIA`,
    which is added as it is.

    Not every pulse has a DIALOOP run. When MDSplus cannot read it, nothing is added, so the reconstruction can only run without the diamagnetic
    flux: `equilibrium/constraints_diamagnetic_flux.xml` must then have no `diamagnetic_flux` element, as `GradShafranov.copy_from_magnetics_ids`
    raises a `ValueError` for a diamagnetic flux in the fit settings which the Magnetics IDS does not have.

    The diamagnetic loop's path is not added: `magnetics/diamagnetic_flux` has no node for it.
    """

    # Imported here, rather than at the top, so the reader can be imported without `mdsthin`, e.g. by `mock_st40_mdsplus`
    import mdsthin

    # Measured signal: \DIALOOP::TOP.<run_name>.GLOBAL:PHI_DIA
    try:
        time: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], dialoop.get("TIME")).astype(np.float64)  # [second]
        data: npt.NDArray[np.float64] = typing.cast(npt.NDArray[np.float64], dialoop.get("GLOBAL.PHI_DIA")).astype(np.float64)  # [weber]
    except mdsthin.MdsException as exception:
        print(f"DIALOOP could not be read, so `magnetics/diamagnetic_flux` is left empty: {exception}")
        return

    magnetics_ids.allocate(magnetics_paths.diamagnetic_flux, 1)
    magnetics_ids.set(magnetics_paths.diamagnetic_flux[0].method_name, "DIALOOP")
    magnetics_ids.set(magnetics_paths.diamagnetic_flux[0].time, time)
    magnetics_ids.set(magnetics_paths.diamagnetic_flux[0].data, data)
