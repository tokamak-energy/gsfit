import math

import gsfit_rs
import numpy as np
import numpy.typing as npt
from gsfit_rs.imas import equilibrium_paths


def greens_with_boundary_points(equilibrium: gsfit_rs.Equilibrium) -> npt.NDArray[np.float64]:
    """
    Calculate the Greens table with the boundary points.
    In this context "boundary" means the 2D (R, Z) grid, not the plasma boundary.

    :param equilibrium: Equilibrium object containing the grid information.

    Boundary points are ordered clockwise from the bottom left, i.e.
    * (bottom, left) = (r_min, z_min)
    * (top, left) = (r_min, z_max)
    * (top, right) = (r_max, z_max)
    * (bottom, right) = (r_max, z_min)

    Note: need to be careful not to double count the corner points
    """

    # `profiles_2d(0)` because GSFit solves on a single rectangular (R, Z) grid
    r = equilibrium.get(equilibrium_paths.time_slice[0].profiles_2d[0].grid.dim1)
    z = equilibrium.get(equilibrium_paths.time_slice[0].profiles_2d[0].grid.dim2)
    r_min = np.min(r)
    r_max = np.max(r)
    z_min = np.min(z)
    z_max = np.max(z)
    r_inner = r[1:-1]  # Exclude the first and last points to avoid double counting corners
    z_inner = z[1:-1]  # Exclude the first and last points to avoid double counting corners
    ones_len_r_inner = np.ones_like(r_inner)
    ones_len_z_inner = np.ones_like(z_inner)

    d_r = np.mean(np.diff(r)).astype(np.float64)
    d_z = np.mean(np.diff(z)).astype(np.float64)

    r_ltrb = np.concatenate(
        (
            [r_min],  # (bottom, left)
            r_min * ones_len_z_inner,  # traverse (bottom, left)-delta to (top, left)-delta
            [r_min],  # (top, left)
            r_inner,  # traverse (top, left)-delta to (top, right)-delta
            [r_max],  # (top, right)
            r_max * ones_len_z_inner,  # traverse (top, right)-delta to (bottom, right)-delta
            [r_max],  # (bottom, right)
            np.flip(r_inner),  # traverse (bottom, right)-delta to (bottom, left)-delta
        )
    )
    z_ltrb = np.concatenate(
        (
            [z_min],  # (bottom, left)
            z_inner,  # traverse (bottom, left)-delta to (top, left)-delta
            [z_max],  # (top, left)
            z_max * ones_len_r_inner,  # traverse (top, left)-delta to (top, right)-delta
            [z_max],  # (top, right)
            np.flip(z_inner),  # traverse (top, right)-delta to (bottom, right)-delta
            [z_min],  # (bottom, right)
            z_min * ones_len_r_inner,  # traverse (bottom, right)-delta to (bottom, left)-delta
        )
    )

    n_ltrb = len(r_ltrb)

    d_r_vec = np.ones(n_ltrb) * d_r
    d_z_vec = np.ones(n_ltrb) * d_z

    # Calculate the inductance matrix between boundary points
    g_ltrb = gsfit_rs.greens_py(
        r_ltrb,
        z_ltrb,
        r_ltrb,
        z_ltrb,
        d_r_vec,  # Needed for self-inductance
        d_z_vec,  # Needed for self-inductance
    )

    # The diagonal self-inductance values returned by greens_py are evaluated at the centre of the
    # rectangular cross-section. Here we instead need the average over the cross-section, since g_ltrb
    # is used to compute a line integral for which the cross-section average is more accurate. We
    # therefore overwrite the diagonals below rather than validating them against greens_py.

    # Need to overwrite the diagonals of the matrix with the self-inductance for a surface current on
    # the computational boundary. Excluding the corners, which are not used by RTGSFIT
    # Note the corners are at the following indicdes:
    # 0, len(z) - 1, len(z) + len(r) - 2, 2 * len(z) + len(r) - 3, 2 * len(z) + 2 * len(r) - 4
    tl_corner_idx = len(z) - 1
    tr_corner_idx = len(z) + len(r) - 2
    br_corner_idx = 2 * len(z) + len(r) - 3
    bl_corner_idx = 2 * len(z) + 2 * len(r) - 4
    # Left side
    for i in range(tl_corner_idx):
        g_ltrb[i, i] = self_inductance_rectangle_cross_section(r_ltrb[i], 0, d_z)
    # Top side
    for i in range(tl_corner_idx + 1, tr_corner_idx):
        g_ltrb[i, i] = self_inductance_rectangle_cross_section(r_ltrb[i], d_r, 0)
    # Right side
    for i in range(tr_corner_idx + 1, br_corner_idx):
        g_ltrb[i, i] = self_inductance_rectangle_cross_section(r_ltrb[i], 0, d_z)
    # Bottom side
    for i in range(br_corner_idx + 1, bl_corner_idx):
        g_ltrb[i, i] = self_inductance_rectangle_cross_section(r_ltrb[i], d_r, 0)
    # Note: g_ltrb.shape = (n_ltrb, n_ltrb) = (2 * n_r + 2 * n_z - 4, 2 * n_r + 2 * n_z - 4)
    # The -4 is so that we don't double count corners

    # Divide through by 2pi
    g_ltrb /= 2 * np.pi

    return g_ltrb.flatten()


def self_inductance_rectangle_cross_section(r: float, delta_r: float, delta_z: float) -> float:
    """
    Approximate the cross-section averaged self-inductance of a circular loop carrying uniform current,
    using Weinstein's formula in Rosa and Grover's Eq. (88).

    E. B. Rosa and F. W. Grover, "Formulas and tables for the calculation of mutual and self-inductance",
    Bulletin of the Bureau of Standards 8(1), p. 137, Eq. (88).
    J.-M. Moret et al., Fusion Engineering and Design 91 (2015), Eq. (52),
    https://doi.org/10.1016/j.fusengdes.2014.09.019, uses a simpler approximation; in particular, its
    horizontal limit omits Rosa's non-logarithmic correction without explaining why.

    :param r: Mean radius of the loop in m.
    :param delta_r: Radial width of the cross-section in m.
    :param delta_z: Vertical height of the cross-section in m.
    :return: Self-inductance in H.
    """

    mu_0 = 4e-7 * np.pi  # Vacuum permeability in H/m
    if delta_r == 0:
        delta_z_over_r = delta_z / r
        vertical_logarithm = math.log(8 * r / delta_z)
        return mu_0 * r * ((1 + delta_z_over_r**2 / 32) * vertical_logarithm - 0.5 + delta_z_over_r**2 / 128)

    if delta_z == 0:
        delta_r_over_r = delta_r / r
        horizontal_logarithm = math.log(8 * r / delta_r)
        return mu_0 * r * ((1 + delta_r_over_r**2 / 96) * horizontal_logarithm - 0.5 + 43 * delta_r_over_r**2 / 1152)

    delta_r_over_r = delta_r / r
    delta_z_over_r = delta_z / r
    logarithm = math.log(8 * r / math.hypot(delta_r, delta_z))

    # The leading shape function is symmetric in the two cross-section dimensions.
    aspect_ratio = min(delta_r, delta_z) / max(delta_r, delta_z)
    aspect_ratio_squared = aspect_ratio**2
    if aspect_ratio_squared == 0:
        lambda_shape = -0.5
    else:
        lambda_shape = (
            1 / 12
            - np.pi * aspect_ratio / 3
            + math.log1p(aspect_ratio_squared) / (12 * aspect_ratio_squared)
            + aspect_ratio_squared / 12 * (-2 * math.log(aspect_ratio) + math.log1p(aspect_ratio_squared))
            + 2 / 3 * (aspect_ratio_squared - 1) * (math.atan(aspect_ratio) / aspect_ratio)
        )
    lambda_value = logarithm + lambda_shape

    if delta_z <= delta_r:
        x = delta_z / delta_r
        x_squared = x**2
        f = (
            69 / 20 * x_squared
            + 221 / 60
            - 8 * np.pi / 5 * x**3
            + 16 / 5 * x**3 * math.atan(x)
            - math.log1p(x_squared) / (10 * x_squared)
            + x**4 / 2 * (-2 * math.log(x) + math.log1p(x_squared))
        )
        correction = delta_r_over_r**2 * ((1 + 3 * x_squared) * logarithm + f) / 96
    else:
        inverse_x = delta_r / delta_z
        inverse_x_squared = inverse_x**2
        f_over_x_squared = (
            69 / 20
            + 221 / 60 * inverse_x_squared
            - 16 / 5 * (math.atan(inverse_x) / inverse_x)
            - inverse_x**4 / 10 * (2 * math.log(delta_z / delta_r) + math.log1p(inverse_x_squared))
            + math.log1p(inverse_x_squared) / (2 * inverse_x_squared)
        )
        correction = (
            (delta_r_over_r**2 + 3 * delta_z_over_r**2) * logarithm + delta_z_over_r**2 * f_over_x_squared
        ) / 96

    return mu_0 * r * (lambda_value + correction)
