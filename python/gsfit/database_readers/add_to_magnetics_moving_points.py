"""
Add the constraints at points which can move to the magnetics IDS: `magnetics/isoflux`, `magnetics/isoflux_boundary` and
`magnetics/stationary_point`, custom keys, as the data dictionary has none.

A database reader of synthetic data, e.g. FreeGS's, has none of its own, so they are passed to `Gsfit.run`, each a dictionary of the keyword
arguments of `add_to_magnetics_isoflux`, `add_to_magnetics_isoflux_boundary` or `add_to_magnetics_stationary_point`, e.g.
`gsfit_controller.run(time=time, freegs_eqs=freegs_eqs, isofluxes=[{"name": "ISOFLUX01", "description": ..., "time": ..., ...}])`.

Each point is a time trace on the constraint's own timebase, which need not be the reconstruction times: `GradShafranov.copy_from_magnetics_ids`
interpolates it onto them. A time where a point is NaN, or which is not valid, is not fitted.
"""

import numpy as np
import numpy.typing as npt
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import magnetics_paths


def add_to_magnetics_isoflux(
    magnetics_ids: Magnetics,
    name: str,
    description: str,
    time: npt.NDArray[np.float64],
    position_1_r: npt.NDArray[np.float64],
    position_1_z: npt.NDArray[np.float64],
    position_2_r: npt.NDArray[np.float64],
    position_2_z: npt.NDArray[np.float64],
    validity_timed: npt.NDArray[np.int32] | None = None,
    validity: int | None = None,
) -> None:
    """
    Append an isoflux constraint to `magnetics/isoflux`: two points which lie on the same flux surface, so that the poloidal flux at the
    first minus the poloidal flux at the second is zero.

    :param magnetics_ids: the magnetics IDS the constraint is added to
    :param name: short identifier for the constraint, unique within the isoflux constraints, e.g. `"ISOFLUX01"`, matching its fit settings,
        `equilibrium/constraints_isoflux.xml`
    :param description: description, e.g. where the two points are read from
    :param time: the constraint's timebase, increasing [second]
    :param position_1_r: the first point's major radius, positive, or NaN where it is not known [metre]
    :param position_1_z: the first point's height [metre]
    :param position_2_r: the second point's major radius, positive, or NaN where it is not known [metre]
    :param position_2_z: the second point's height [metre]
    :param validity_timed: (optional) the validity at each time, as a magnetic sensor's `validity_timed`: negative is not valid [dimensionless]
    :param validity: (optional) the validity of the whole time trace: negative is not valid [dimensionless]
    """

    i_isoflux: int = len(magnetics_ids.get(magnetics_paths.isoflux[:].name))
    magnetics_ids.allocate(magnetics_paths.isoflux, i_isoflux + 1)
    isoflux_path = magnetics_paths.isoflux[i_isoflux]
    magnetics_ids.set(isoflux_path.name, name)
    magnetics_ids.set(isoflux_path.description, description)
    magnetics_ids.set(isoflux_path.time, time)
    magnetics_ids.set(isoflux_path.position_1.r, position_1_r)
    magnetics_ids.set(isoflux_path.position_1.z, position_1_z)
    magnetics_ids.set(isoflux_path.position_2.r, position_2_r)
    magnetics_ids.set(isoflux_path.position_2.z, position_2_z)
    if validity_timed is not None:
        magnetics_ids.set(isoflux_path.validity_timed, validity_timed)
    if validity is not None:
        magnetics_ids.set(isoflux_path.validity, validity)


def add_to_magnetics_isoflux_boundary(
    magnetics_ids: Magnetics,
    name: str,
    description: str,
    time: npt.NDArray[np.float64],
    position_r: npt.NDArray[np.float64],
    position_z: npt.NDArray[np.float64],
    validity_timed: npt.NDArray[np.int32] | None = None,
    validity: int | None = None,
) -> None:
    """
    Append an isoflux boundary constraint to `magnetics/isoflux_boundary`: a point which lies on the plasma boundary, so that the poloidal flux
    there minus the poloidal flux at the boundary is zero.

    :param magnetics_ids: the magnetics IDS the constraint is added to
    :param name: short identifier for the constraint, unique within the isoflux boundary constraints, matching its fit settings,
        `equilibrium/constraints_isoflux_boundary.xml`
    :param description: description, e.g. where the point is read from
    :param time: the constraint's timebase, increasing [second]
    :param position_r: the point's major radius, positive, or NaN where it is not known [metre]
    :param position_z: the point's height [metre]
    :param validity_timed: (optional) the validity at each time, as a magnetic sensor's `validity_timed`: negative is not valid [dimensionless]
    :param validity: (optional) the validity of the whole time trace: negative is not valid [dimensionless]
    """

    i_isoflux_boundary: int = len(magnetics_ids.get(magnetics_paths.isoflux_boundary[:].name))
    magnetics_ids.allocate(magnetics_paths.isoflux_boundary, i_isoflux_boundary + 1)
    isoflux_boundary_path = magnetics_paths.isoflux_boundary[i_isoflux_boundary]
    magnetics_ids.set(isoflux_boundary_path.name, name)
    magnetics_ids.set(isoflux_boundary_path.description, description)
    magnetics_ids.set(isoflux_boundary_path.time, time)
    magnetics_ids.set(isoflux_boundary_path.position.r, position_r)
    magnetics_ids.set(isoflux_boundary_path.position.z, position_z)
    if validity_timed is not None:
        magnetics_ids.set(isoflux_boundary_path.validity_timed, validity_timed)
    if validity is not None:
        magnetics_ids.set(isoflux_boundary_path.validity, validity)


def add_to_magnetics_stationary_point(
    magnetics_ids: Magnetics,
    name: str,
    description: str,
    time: npt.NDArray[np.float64],
    position_r: npt.NDArray[np.float64],
    position_z: npt.NDArray[np.float64],
    validity_timed: npt.NDArray[np.int32] | None = None,
    validity: int | None = None,
) -> None:
    """
    Append a stationary point constraint to `magnetics/stationary_point`: a point where both derivatives of the poloidal flux, `d(psi)/d(r)`
    and `d(psi)/d(z)`, are zero, an X-point or the magnetic axis.

    :param magnetics_ids: the magnetics IDS the constraint is added to
    :param name: short identifier for the constraint, unique within the stationary point constraints, e.g. `"MAGNETIC_AXIS"` or
        `"X_POINT_LOWER"`, matching its fit settings, `equilibrium/constraints_stationary_point.xml`
    :param description: description, e.g. whether the point is the magnetic axis or an X-point, and where it is read from
    :param time: the constraint's timebase, increasing [second]
    :param position_r: the point's major radius, positive, or NaN where it is not known [metre]
    :param position_z: the point's height [metre]
    :param validity_timed: (optional) the validity at each time, as a magnetic sensor's `validity_timed`: negative is not valid [dimensionless]
    :param validity: (optional) the validity of the whole time trace: negative is not valid [dimensionless]
    """

    i_stationary_point: int = len(magnetics_ids.get(magnetics_paths.stationary_point[:].name))
    magnetics_ids.allocate(magnetics_paths.stationary_point, i_stationary_point + 1)
    stationary_point_path = magnetics_paths.stationary_point[i_stationary_point]
    magnetics_ids.set(stationary_point_path.name, name)
    magnetics_ids.set(stationary_point_path.description, description)
    magnetics_ids.set(stationary_point_path.time, time)
    magnetics_ids.set(stationary_point_path.position.r, position_r)
    magnetics_ids.set(stationary_point_path.position.z, position_z)
    if validity_timed is not None:
        magnetics_ids.set(stationary_point_path.validity_timed, validity_timed)
    if validity is not None:
        magnetics_ids.set(stationary_point_path.validity, validity)
