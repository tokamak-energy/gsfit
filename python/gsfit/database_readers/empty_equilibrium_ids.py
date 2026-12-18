"""
The empty Equilibrium IDS which a database reader's `setup_equilibrium` gives to `GradShafranov`: one time-slice for each time to reconstruct,
holding only its `time`. `GradShafranov` fills the rest from GSFit's own settings.
"""

import numpy as np
import numpy.typing as npt
from gsfit_rs.imas import Equilibrium
from gsfit_rs.imas import equilibrium_paths

from ..settings_schema.python.timeslices import Timeslices


def empty_equilibrium_ids(timeslices: Timeslices) -> Equilibrium:
    """
    Make the empty Equilibrium IDS, with one time-slice for each time to reconstruct.

    :param timeslices: The times to reconstruct, `timeslices.xml`, which `GSFIT_code_settings.xml` links to
    :return: The Equilibrium IDS, `gsfit_rs.imas.Equilibrium`, holding only `time_slice(:)/time` [second]
    :raises ValueError: When `timeslices/method` is not recognized, or `timeslices/arange` has `time_end` before `time_start`
    """

    times: npt.NDArray[np.float64]  # [second]
    match timeslices.method:
        case "arange":
            time_start: float = timeslices.arange.time_start  # [second]
            time_end: float = timeslices.arange.time_end  # [second]
            dt: float = timeslices.arange.dt  # [second]
            # The XML schema cannot compare two of its values, so this is checked here
            if time_end < time_start:
                raise ValueError(f"`timeslices/arange` has time_end = {time_end} before time_start = {time_start}")
            # Each time is `time_start + i * dt`, rounded once, rather than `numpy.arange`'s, whose step, `(time_start + dt) - time_start`,
            # is itself rounded
            n_time: int = int(np.ceil((time_end - time_start) / dt))
            times = time_start + dt * np.arange(n_time, dtype=np.float64)
        case "linspace":
            times = np.linspace(timeslices.linspace.time_start, timeslices.linspace.time_end, timeslices.linspace.n_time)
        case "user_defined":
            times = np.array(timeslices.user_defined, dtype=np.float64)
        case _:
            raise ValueError(f'`timeslices/method` = "{timeslices.method}" is not recognized')

    equilibrium_ids: Equilibrium = Equilibrium()
    equilibrium_ids.allocate(equilibrium_paths.time_slice, len(times))
    equilibrium_ids.set(equilibrium_paths.time_slice[:].time, times)

    return equilibrium_ids
