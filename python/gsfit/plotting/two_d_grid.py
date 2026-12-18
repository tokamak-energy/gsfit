import matplotlib.axes
import numpy as np
import numpy.typing as npt
from gsfit_rs import GradShafranov
from gsfit_rs.imas import equilibrium_paths

from ..gsfit import Gsfit


def plot(
    gsfit_controller: Gsfit,
    ax: matplotlib.axes.Axes,
    show_lines: bool = True,
) -> None:
    """
    Plot GSFit's (R, Z) grid: a point at every grid point, and optionally the lines joining them.

    :param gsfit_controller: the Gsfit controller holding the populated `equilibrium` object
    :param ax: the matplotlib axes to draw on
    :param show_lines: whether to draw the lines joining the grid points, along each row and column; the points are always drawn
    """
    equilibrium: GradShafranov = gsfit_controller.equilibrium

    # `profiles_2d(0)` because GSFit solves on a single rectangular (R, Z) grid
    if show_lines:
        r: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[0].profiles_2d[0].grid.dim1)  # [metre]
        z: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[0].profiles_2d[0].grid.dim2)  # [metre]
        n_r: int = len(r)
        n_z: int = len(z)

        for i_z in range(n_z):
            ax.plot([r[0], r[-1]], [z[i_z], z[i_z]], color="black", linestyle="solid", linewidth=0.5)
        for i_r in range(n_r):
            ax.plot([r[i_r], r[i_r]], [z[0], z[-1]], color="black", linestyle="solid", linewidth=0.5)

    # `profiles_2d/r` and `/z` are the (R, Z) mesh; flattening them row-major gives the flat grid
    flat_r: npt.NDArray[np.float64] = np.asarray(equilibrium.get(equilibrium_paths.time_slice[0].profiles_2d[0].r)).flatten()  # [metre]
    flat_z: npt.NDArray[np.float64] = np.asarray(equilibrium.get(equilibrium_paths.time_slice[0].profiles_2d[0].z)).flatten()  # [metre]
    ax.plot(flat_r, flat_z, color="black", linestyle="none", marker="o", markersize=0.5)
