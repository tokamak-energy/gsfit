import typing
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from diagnostic_and_simulation_base import NestedDict
from gsfit_rs.imas import equilibrium_paths
from gsfit_rs.imas import pf_passive_paths
from scipy.constants import mu_0

from ...settings_schema.python.equilibrium.constraints_diamagnetic_flux import DiamagneticFlux
from ...settings_schema.python.equilibrium.equilibrium import EquilibriumConstraints
from .workflow_names import workflow_from_settings

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from . import DatabaseWriterTokamakEnergyMDSplusNew


# Pairs of (MDSplus node path, IMAS path) for everything which comes out of the `equilibrium` IDS
# one value per time-slice. An IMAS path is a value: it holds no data, so the table below can be
# built once, at import, and read against any IDS.
#
# `time_slice[:]` gathers over every time-slice, giving the `[n_time, ...]` arrays MDSplus expects.
_TIME_SERIES_PATH_PAIRS: list[tuple[tuple[str, ...], typing.Any]] = [
    # Time
    (("TIME",), equilibrium_paths.time_slice[:].time),
    # Plasma boundary
    (("BOUNDARY", "GEO_AXIS", "R"), equilibrium_paths.time_slice[:].boundary.geometric_axis.r),
    (("BOUNDARY", "GEO_AXIS", "Z"), equilibrium_paths.time_slice[:].boundary.geometric_axis.z),
    (("BOUNDARY", "MINOR_RADIUS"), equilibrium_paths.time_slice[:].boundary.minor_radius),
    (("BOUNDARY", "ELONGATION"), equilibrium_paths.time_slice[:].boundary.elongation),
    (("BOUNDARY", "TRIANG"), equilibrium_paths.time_slice[:].boundary.triangularity),
    (("BOUNDARY", "TRIANG_L"), equilibrium_paths.time_slice[:].boundary.triangularity_lower),
    (("BOUNDARY", "TRIANG_U"), equilibrium_paths.time_slice[:].boundary.triangularity_upper),
    (("BOUNDARY", "SQUARE_L_I"), equilibrium_paths.time_slice[:].boundary.squareness_lower_inner),
    (("BOUNDARY", "SQUARE_L_O"), equilibrium_paths.time_slice[:].boundary.squareness_lower_outer),
    (("BOUNDARY", "SQUARE_U_I"), equilibrium_paths.time_slice[:].boundary.squareness_upper_inner),
    (("BOUNDARY", "SQUARE_U_O"), equilibrium_paths.time_slice[:].boundary.squareness_upper_outer),
    (("BOUNDARY", "PSI"), equilibrium_paths.time_slice[:].boundary.psi),
    (("BOUNDARY", "PHI"), equilibrium_paths.time_slice[:].boundary.phi),
    (("BOUNDARY", "PHI_POL_CUR"), equilibrium_paths.time_slice[:].boundary.phi_poloidal_current),
    (("BOUNDARY", "RHO_TOR"), equilibrium_paths.time_slice[:].boundary.rho_tor),
    (("BOUNDARY", "OUTLINE", "R"), equilibrium_paths.time_slice[:].boundary.outline.r),
    (("BOUNDARY", "OUTLINE", "Z"), equilibrium_paths.time_slice[:].boundary.outline.z),
    (("BOUNDARY", "BOUNDING", "R"), equilibrium_paths.time_slice[:].boundary.bounding.r),
    (("BOUNDARY", "BOUNDING", "Z"), equilibrium_paths.time_slice[:].boundary.bounding.z),
    # Convergence
    (("CONVERGENCE", "GS_ERROR"), equilibrium_paths.time_slice[:].convergence.grad_shafranov_deviation_value),
    (("CONVERGENCE", "ITERATIONS_N"), equilibrium_paths.time_slice[:].convergence.iterations_n),
    # Global
    (("GLOBAL", "CURRENT_CENT", "R"), equilibrium_paths.time_slice[:].global_quantities.current_centre.r),
    (("GLOBAL", "CURRENT_CENT", "VELOCITY_Z"), equilibrium_paths.time_slice[:].global_quantities.current_centre.velocity_z),
    (("GLOBAL", "CURRENT_CENT", "Z"), equilibrium_paths.time_slice[:].global_quantities.current_centre.z),
    (("GLOBAL", "MAG_AXIS", "R"), equilibrium_paths.time_slice[:].global_quantities.magnetic_axis.r),
    (("GLOBAL", "MAG_AXIS", "B_FIELD_PHI"), equilibrium_paths.time_slice[:].global_quantities.magnetic_axis.b_field_phi),
    (("GLOBAL", "MAG_AXIS", "Z"), equilibrium_paths.time_slice[:].global_quantities.magnetic_axis.z),
    (("GLOBAL", "Q_MIN", "VALUE"), equilibrium_paths.time_slice[:].global_quantities.q_min.value),
    (("GLOBAL", "Q_MIN", "RHO_TOR_NORM"), equilibrium_paths.time_slice[:].global_quantities.q_min.rho_tor_norm),
    (("GLOBAL", "Q_MIN", "PSI_NORM"), equilibrium_paths.time_slice[:].global_quantities.q_min.psi_norm),
    (("GLOBAL", "Q_MIN", "PSI"), equilibrium_paths.time_slice[:].global_quantities.q_min.psi),
    (("GLOBAL", "AREA"), equilibrium_paths.time_slice[:].global_quantities.area),
    (("GLOBAL", "BETA_N"), equilibrium_paths.time_slice[:].global_quantities.beta_tor_norm),
    (("GLOBAL", "BETA_P_1"), equilibrium_paths.time_slice[:].global_quantities.beta_pol_1),
    (("GLOBAL", "BETA_P_2"), equilibrium_paths.time_slice[:].global_quantities.beta_pol_2),
    (("GLOBAL", "BETA_P_3"), equilibrium_paths.time_slice[:].global_quantities.beta_pol_3),
    (("GLOBAL", "BP_OMP"), equilibrium_paths.time_slice[:].global_quantities.bp_omp),
    (("GLOBAL", "BT_VAC_RGEO"), equilibrium_paths.time_slice[:].global_quantities.bt_vac_at_r_geo),
    (("GLOBAL", "DELTA_R_SEP"), equilibrium_paths.time_slice[:].global_quantities.delta_r_sep),
    (("GLOBAL", "DELTA_Z"), equilibrium_paths.time_slice[:].convergence.delta_z),
    (("GLOBAL", "ENERGY_MHD"), equilibrium_paths.time_slice[:].global_quantities.energy_mhd),
    (("GLOBAL", "FX"), equilibrium_paths.time_slice[:].global_quantities.f_x),
    (("GLOBAL", "IP"), equilibrium_paths.time_slice[:].global_quantities.ip),
    (("GLOBAL", "LI_1"), equilibrium_paths.time_slice[:].global_quantities.li_1),
    (("GLOBAL", "LI_2"), equilibrium_paths.time_slice[:].global_quantities.li_2),
    (("GLOBAL", "LI_3"), equilibrium_paths.time_slice[:].global_quantities.li_3),
    (("GLOBAL", "LENGTH_POL"), equilibrium_paths.time_slice[:].global_quantities.length_pol),
    (("GLOBAL", "PHI_DIA"), equilibrium_paths.time_slice[:].constraints.diamagnetic_flux.reconstructed),
    (("GLOBAL", "PSI_MAG_AXIS"), equilibrium_paths.time_slice[:].global_quantities.psi_magnetic_axis),
    (("GLOBAL", "Q_AXIS"), equilibrium_paths.time_slice[:].global_quantities.q_axis),
    (("GLOBAL", "Q_95"), equilibrium_paths.time_slice[:].global_quantities.q_95),
    (("GLOBAL", "SURFACE"), equilibrium_paths.time_slice[:].global_quantities.surface),
    (("GLOBAL", "V_LOOP"), equilibrium_paths.time_slice[:].global_quantities.v_loop),
    (("GLOBAL", "VOLUME"), equilibrium_paths.time_slice[:].global_quantities.volume),
    (("GLOBAL", "XPT_DIVERTED"), equilibrium_paths.time_slice[:].boundary.type),
    # Profiles_1d, on the psi_norm grid
    (("PROFILES_1D", "PSI_NORM", "GEO_AXIS", "R"), equilibrium_paths.time_slice[:].profiles_1d.geometric_axis.r),
    (("PROFILES_1D", "PSI_NORM", "GEO_AXIS", "Z"), equilibrium_paths.time_slice[:].profiles_1d.geometric_axis.z),
    (("PROFILES_1D", "PSI_NORM", "AREA"), equilibrium_paths.time_slice[:].profiles_1d.area),
    (("PROFILES_1D", "PSI_NORM", "DAREA_DPSI"), equilibrium_paths.time_slice[:].profiles_1d.darea_dpsi),
    (("PROFILES_1D", "PSI_NORM", "DAREA_DRHO_T"), equilibrium_paths.time_slice[:].profiles_1d.darea_drho_tor),
    (("PROFILES_1D", "PSI_NORM", "ELONGATION"), equilibrium_paths.time_slice[:].profiles_1d.elongation),
    (("PROFILES_1D", "PSI_NORM", "F"), equilibrium_paths.time_slice[:].profiles_1d.f),
    (("PROFILES_1D", "PSI_NORM", "FF_PRIME"), equilibrium_paths.time_slice[:].profiles_1d.f_df_dpsi),
    (("PROFILES_1D", "PSI_NORM", "MAG_SHEAR"), equilibrium_paths.time_slice[:].profiles_1d.magnetic_shear),
    (("PROFILES_1D", "PSI_NORM", "P_PRIME"), equilibrium_paths.time_slice[:].profiles_1d.dpressure_dpsi),
    (("PROFILES_1D", "PSI_NORM", "PRESSURE"), equilibrium_paths.time_slice[:].profiles_1d.pressure),
    (("PROFILES_1D", "PSI_NORM", "PSI"), equilibrium_paths.time_slice[:].profiles_1d.psi),
    (("PROFILES_1D", "PSI_NORM", "PHI"), equilibrium_paths.time_slice[:].profiles_1d.phi),
    (("PROFILES_1D", "PSI_NORM", "J_PHI"), equilibrium_paths.time_slice[:].profiles_1d.j_phi),
    (("PROFILES_1D", "PSI_NORM", "J_PARALLEL"), equilibrium_paths.time_slice[:].profiles_1d.j_parallel),
    (("PROFILES_1D", "PSI_NORM", "Q"), equilibrium_paths.time_slice[:].profiles_1d.q),
    (("PROFILES_1D", "PSI_NORM", "RHO_POL"), equilibrium_paths.time_slice[:].profiles_1d.rho_pol),
    (("PROFILES_1D", "PSI_NORM", "R_INBOARD"), equilibrium_paths.time_slice[:].profiles_1d.r_inboard),
    (("PROFILES_1D", "PSI_NORM", "R_OUTBOARD"), equilibrium_paths.time_slice[:].profiles_1d.r_outboard),
    (("PROFILES_1D", "PSI_NORM", "R_INBOARD_0"), equilibrium_paths.time_slice[:].profiles_1d.r_inboard_z_0),
    (("PROFILES_1D", "PSI_NORM", "R_OUTBOARD_0"), equilibrium_paths.time_slice[:].profiles_1d.r_outboard_z_0),
    (("PROFILES_1D", "PSI_NORM", "RHO_TOR"), equilibrium_paths.time_slice[:].profiles_1d.rho_tor),
    (("PROFILES_1D", "PSI_NORM", "RHO_TOR_NORM"), equilibrium_paths.time_slice[:].profiles_1d.rho_tor_norm),
    (("PROFILES_1D", "PSI_NORM", "SQUARE_L_I"), equilibrium_paths.time_slice[:].profiles_1d.squareness_lower_inner),
    (("PROFILES_1D", "PSI_NORM", "SQUARE_L_O"), equilibrium_paths.time_slice[:].profiles_1d.squareness_lower_outer),
    (("PROFILES_1D", "PSI_NORM", "SQUARE_U_I"), equilibrium_paths.time_slice[:].profiles_1d.squareness_upper_inner),
    (("PROFILES_1D", "PSI_NORM", "SQUARE_U_O"), equilibrium_paths.time_slice[:].profiles_1d.squareness_upper_outer),
    (("PROFILES_1D", "PSI_NORM", "TRIANG"), equilibrium_paths.time_slice[:].profiles_1d.triangularity),
    (("PROFILES_1D", "PSI_NORM", "TRIANG_L"), equilibrium_paths.time_slice[:].profiles_1d.triangularity_lower),
    (("PROFILES_1D", "PSI_NORM", "TRIANG_U"), equilibrium_paths.time_slice[:].profiles_1d.triangularity_upper),
    (("PROFILES_1D", "PSI_NORM", "VOL"), equilibrium_paths.time_slice[:].profiles_1d.volume),
    (("PROFILES_1D", "PSI_NORM", "RHO_VOL_NORM"), equilibrium_paths.time_slice[:].profiles_1d.rho_volume_norm),
    (("PROFILES_1D", "PSI_NORM", "DVOL_DPSI"), equilibrium_paths.time_slice[:].profiles_1d.dvolume_dpsi),
    (("PROFILES_1D", "PSI_NORM", "DVOL_DPSI_N"), equilibrium_paths.time_slice[:].profiles_1d.dvolume_dpsi_norm),
    (("PROFILES_1D", "PSI_NORM", "DVOL_DRHO_T"), equilibrium_paths.time_slice[:].profiles_1d.dvolume_drho_tor),
    (("PROFILES_1D", "PSI_NORM", "SURFACE"), equilibrium_paths.time_slice[:].profiles_1d.surface),
    (("PROFILES_1D", "PSI_NORM", "GM1"), equilibrium_paths.time_slice[:].profiles_1d.gm1),
    (("PROFILES_1D", "PSI_NORM", "GM2"), equilibrium_paths.time_slice[:].profiles_1d.gm2),
    (("PROFILES_1D", "PSI_NORM", "GM3"), equilibrium_paths.time_slice[:].profiles_1d.gm3),
    (("PROFILES_1D", "PSI_NORM", "GM4"), equilibrium_paths.time_slice[:].profiles_1d.gm4),
    (("PROFILES_1D", "PSI_NORM", "GM5"), equilibrium_paths.time_slice[:].profiles_1d.gm5),
    (("PROFILES_1D", "PSI_NORM", "GM6"), equilibrium_paths.time_slice[:].profiles_1d.gm6),
    (("PROFILES_1D", "PSI_NORM", "GM7"), equilibrium_paths.time_slice[:].profiles_1d.gm7),
    (("PROFILES_1D", "PSI_NORM", "GM8"), equilibrium_paths.time_slice[:].profiles_1d.gm8),
    (("PROFILES_1D", "PSI_NORM", "GM9"), equilibrium_paths.time_slice[:].profiles_1d.gm9),
    (("PROFILES_1D", "PSI_NORM", "B_FIELD_AV"), equilibrium_paths.time_slice[:].profiles_1d.b_field_average),
    (("PROFILES_1D", "PSI_NORM", "B_FIELD_MIN"), equilibrium_paths.time_slice[:].profiles_1d.b_field_min),
    (("PROFILES_1D", "PSI_NORM", "B_FIELD_MAX"), equilibrium_paths.time_slice[:].profiles_1d.b_field_max),
    # Mid-plane profiles
    (("PROFILES_1D", "R_MIDPLANE", "P_PRIME"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane.dpressure_dpsi),
    (("PROFILES_1D", "R_MIDPLANE", "F"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane.f),
    (("PROFILES_1D", "R_MIDPLANE", "FF_PRIME"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane.f_df_dpsi),
    (("PROFILES_1D", "R_MIDPLANE", "J_PHI"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane.j_phi),
    (("PROFILES_1D", "R_MIDPLANE", "PRESSURE"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane.pressure),
    (("PROFILES_1D", "R_MIDPLANE", "PSI_NORM"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane.psi_norm),
    (("PROFILES_1D", "R_MIDPLANE", "PSI"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane.psi),
    (("PROFILES_1D", "R_MIDPLANE", "Q"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane.q),
    # SOL
    (("PROFILES_1D", "R_MIDPLANE_H", "PSI_NORM"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane_h.psi_norm),
    (("PROFILES_1D", "R_MIDPLANE_H", "PSI"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane_h.psi),
    # Profiles_2d. `profiles_2d(0)` because GSFit solves on a single rectangular (R, Z) grid
    (("PROFILES_2D", "R_Z", "B_FIELD_PHI"), equilibrium_paths.time_slice[:].profiles_2d[0].b_field_phi),
    (("PROFILES_2D", "R_Z", "B_FIELD_R"), equilibrium_paths.time_slice[:].profiles_2d[0].b_field_r),
    (("PROFILES_2D", "R_Z", "B_FIELD_Z"), equilibrium_paths.time_slice[:].profiles_2d[0].b_field_z),
    (("PROFILES_2D", "R_Z", "MASK"), equilibrium_paths.time_slice[:].profiles_2d[0].mask),
    (("PROFILES_2D", "R_Z", "PRESSURE"), equilibrium_paths.time_slice[:].profiles_2d[0].pressure),
    (("PROFILES_2D", "R_Z", "PSI"), equilibrium_paths.time_slice[:].profiles_2d[0].psi),
    (("PROFILES_2D", "R_Z", "PHI"), equilibrium_paths.time_slice[:].profiles_2d[0].phi),
    (("PROFILES_2D", "R_Z", "THETA"), equilibrium_paths.time_slice[:].profiles_2d[0].theta),
    (("PROFILES_2D", "R_Z", "J_PHI"), equilibrium_paths.time_slice[:].profiles_2d[0].j_phi),
    (("PROFILES_2D", "R_Z", "J_PARALLEL"), equilibrium_paths.time_slice[:].profiles_2d[0].j_parallel),
    # Constraints
    (("CONSTRAINTS", "CHI_SQ_MAG"), equilibrium_paths.time_slice[:].constraints.chi_squared_reduced),
    # Scrape off layer (SOL)
    (("SOL", "HFS", "CONTOUR", "R"), equilibrium_paths.time_slice[:].sol.hfs.contour.r),
    (("SOL", "HFS", "CONTOUR", "Z"), equilibrium_paths.time_slice[:].sol.hfs.contour.z),
    (("SOL", "HFS", "STRIKE_POINT", "R"), equilibrium_paths.time_slice[:].sol.hfs.strike_point.r),
    (("SOL", "HFS", "STRIKE_POINT", "Z"), equilibrium_paths.time_slice[:].sol.hfs.strike_point.z),
    (("SOL", "LFS", "CONTOUR", "R"), equilibrium_paths.time_slice[:].sol.lfs.contour.r),
    (("SOL", "LFS", "CONTOUR", "Z"), equilibrium_paths.time_slice[:].sol.lfs.contour.z),
    (("SOL", "LFS", "STRIKE_POINT", "R"), equilibrium_paths.time_slice[:].sol.lfs.strike_point.r),
    (("SOL", "LFS", "STRIKE_POINT", "Z"), equilibrium_paths.time_slice[:].sol.lfs.strike_point.z),
]

# The same, for quantities which are the same on every time-slice. The IDS stores them per
# time-slice all the same, so the gather returns `[n_time, n_points]` and the first row is taken.
_TIME_INDEPENDENT_PATH_PAIRS: list[tuple[tuple[str, ...], typing.Any]] = [
    (("PROFILES_1D", "PSI_NORM", "PSI_NORM"), equilibrium_paths.time_slice[:].profiles_1d.psi_norm),
    (("PROFILES_1D", "R_MIDPLANE", "R"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane.r),
    (("PROFILES_1D", "R_MIDPLANE_H", "R"), equilibrium_paths.time_slice[:].profiles_1d_r_midplane_h.r),
    (("PROFILES_2D", "R_Z", "R"), equilibrium_paths.time_slice[:].profiles_2d[0].grid.dim1),
    (("PROFILES_2D", "R_Z", "Z"), equilibrium_paths.time_slice[:].profiles_2d[0].grid.dim2),
]


def _assign(results: typing.Any, mdsplus_path: tuple[str, ...], value: typing.Any) -> None:
    """Assign `value` into the nested `results` object at `mdsplus_path`."""
    node = results
    for key in mdsplus_path[:-1]:
        node = node[key]
    node[mdsplus_path[-1]] = value


def _n_points_per_time(padded: npt.NDArray[np.float64]) -> npt.NDArray[np.int32]:
    """Number of real points in each row of a NaN-padded `[n_time, n_points]` array.

    The IDS stores one contour per time-slice, each its own length; gathering over time pads the
    short rows with NaN to make a rectangle. MDSplus needs that rectangle plus a separate count of
    how much of each row is real, which is what this recovers. Contour coordinates are always
    finite, so a NaN can only be padding.
    """
    n_points: npt.NDArray[np.int32] = np.isfinite(padded).sum(axis=1).astype(np.int32)

    return n_points


def stage_2_map_results_to_database(self: "DatabaseWriterTokamakEnergyMDSplusNew", gsfit_controller: "Gsfit") -> None:
    """
    Map the results to the MDSplus structure, into `self.results`, a 1:1 mapping to the MDSplus nodes of the run.
    They start from what every MDSplus script stores, `CODE_VERSION` and `INPUT.SETTINGS`; see `DiagnosticAndSimulationBase.new_mdsplus_results`.
    Nothing is written.

    :param gsfit_controller: the `Gsfit` controller, holding the solved Rust objects
    """

    results: NestedDict = gsfit_controller.new_mdsplus_results()

    # Take class object out of the `gsfit_controller` object
    pulseNo = gsfit_controller.pulseNo
    equilibrium = gsfit_controller.equilibrium
    pf_passive = gsfit_controller.pf_passive

    # Everything below comes out of the `equilibrium` IDS through the (MDSplus path, IMAS path)
    # tables at the top of this file. `equilibrium.get` reads in place, so reading quantity by quantity
    # costs nothing extra

    for mdsplus_path, imas_path in _TIME_SERIES_PATH_PAIRS:
        _assign(results, mdsplus_path, equilibrium.get(imas_path))

    for mdsplus_path, imas_path in _TIME_INDEPENDENT_PATH_PAIRS:
        _assign(results, mdsplus_path, np.asarray(equilibrium.get(imas_path))[0])

    # The rest need something done to them on the way out, so they are not in the tables

    # Flux defining the LCFS. SPIDER has `psi_norm = 0.9999`
    results["BOUNDARY"]["PSI_NORM"] = np.ones_like(results["BOUNDARY"]["PSI"])

    # Contour lengths. The IDS stores each contour at its own length and the gather pads them into
    # a rectangle; MDSplus wants the rectangle plus the count of real points in each row
    results["BOUNDARY"]["OUTLINE"]["N"] = _n_points_per_time(results["BOUNDARY"]["OUTLINE"]["R"])
    results["SOL"]["HFS"]["CONTOUR"]["N"] = _n_points_per_time(results["SOL"]["HFS"]["CONTOUR"]["R"])
    results["SOL"]["LFS"]["CONTOUR"]["N"] = _n_points_per_time(results["SOL"]["LFS"]["CONTOUR"]["R"])

    # Contour tree: the stationary points of psi (O-points and X-points). How many there are changes
    # from one time-slice to the next, so `time_slice[:].contour_tree.node[:]` would be jagged, which
    # the IDS refuses to gather. Each time-slice is read on its own, and its nodes are padded with NaN
    # to the most found on any time-slice. `N` counts the real nodes, with an entry for every
    # time-slice: 0 for one without nodes, e.g. one which failed. `CRIT_TYPE` is an integer in the
    # IDS, but is stored as a float so that it can be padded with NaN like the others
    n_time: int = len(results["TIME"])
    contour_tree_node_n: npt.NDArray[np.int32] = np.zeros(n_time, dtype=np.int32)
    for i_time in range(n_time):
        contour_tree_node_n[i_time] = len(equilibrium.get(equilibrium_paths.time_slice[i_time].contour_tree.node[:].r))
    n_node_max: int = int(np.max(contour_tree_node_n, initial=0))
    contour_tree_node_critical_type: npt.NDArray[np.float64] = np.full((n_time, n_node_max), np.nan)
    contour_tree_node_psi: npt.NDArray[np.float64] = np.full((n_time, n_node_max), np.nan)
    contour_tree_node_r: npt.NDArray[np.float64] = np.full((n_time, n_node_max), np.nan)
    contour_tree_node_z: npt.NDArray[np.float64] = np.full((n_time, n_node_max), np.nan)
    for i_time in range(n_time):
        n_node: int = int(contour_tree_node_n[i_time])
        contour_tree_node_critical_type[i_time, :n_node] = equilibrium.get(equilibrium_paths.time_slice[i_time].contour_tree.node[:].critical_type)
        contour_tree_node_psi[i_time, :n_node] = equilibrium.get(equilibrium_paths.time_slice[i_time].contour_tree.node[:].psi)
        contour_tree_node_r[i_time, :n_node] = equilibrium.get(equilibrium_paths.time_slice[i_time].contour_tree.node[:].r)
        contour_tree_node_z[i_time, :n_node] = equilibrium.get(equilibrium_paths.time_slice[i_time].contour_tree.node[:].z)
    results["CONTOUR_TREE"]["NODE"]["CRIT_TYPE"] = contour_tree_node_critical_type  # shape = [n_time, n_node_max]
    results["CONTOUR_TREE"]["NODE"]["N"] = contour_tree_node_n  # shape = [n_time]
    results["CONTOUR_TREE"]["NODE"]["PSI"] = contour_tree_node_psi  # shape = [n_time, n_node_max]
    results["CONTOUR_TREE"]["NODE"]["R"] = contour_tree_node_r  # shape = [n_time, n_node_max]
    results["CONTOUR_TREE"]["NODE"]["Z"] = contour_tree_node_z  # shape = [n_time, n_node_max]

    # Secondary X-point: the four legs of its separatrix, each from the secondary X-point to where it
    # meets the limiter. The equilibrium post-processor stores them as the secondary X-point's
    # `contour_tree/node(i_node)/levelset`, the only node with a `levelset`, in GSFit's own order (see
    # `contour_tree/node_levelset__r__z.rs`): contours 0 and 1 leave away from the plasma core, and 2
    # and 3 towards it, the low field side first in each pair. Whether a leg goes up or down therefore
    # depends on which side of the magnetic axis the secondary X-point is, which can change during a
    # pulse, so each time-slice is mapped on its own. A time-slice without a secondary X-point, e.g. a
    # limited one, has no legs: its rows are all NaN and its `N` is 0. Each leg is padded with NaN to
    # its own longest, rather than all four to the longest of any, which keeps the padding down
    secondary_xpt_leg_names: list[str] = ["HFS_LOWER", "HFS_UPPER", "LFS_LOWER", "LFS_UPPER"]
    # The leg which each `levelset` contour is, when the secondary X-point is above the magnetic axis,
    # and when it is below
    levelset_leg_names_above_axis: list[str] = ["LFS_UPPER", "HFS_UPPER", "LFS_LOWER", "HFS_LOWER"]
    levelset_leg_names_below_axis: list[str] = ["LFS_LOWER", "HFS_LOWER", "LFS_UPPER", "HFS_UPPER"]
    n_levelset: int = len(levelset_leg_names_above_axis)
    mag_z: npt.NDArray[np.float64] = np.asarray(equilibrium.get(equilibrium_paths.time_slice[:].global_quantities.magnetic_axis.z))  # shape = [n_time] [metre]
    # Each leg on each time-slice, without padding; empty on a time-slice without legs
    secondary_xpt_leg_r: dict[str, list[npt.NDArray[np.float64]]] = {}  # [metre]
    secondary_xpt_leg_z: dict[str, list[npt.NDArray[np.float64]]] = {}  # [metre]
    for leg_name in secondary_xpt_leg_names:
        secondary_xpt_leg_r[leg_name] = [np.zeros(0)] * n_time
        secondary_xpt_leg_z[leg_name] = [np.zeros(0)] * n_time
    for i_time in range(n_time):
        n_node = int(contour_tree_node_n[i_time])
        for i_node in range(n_node):
            # One row per contour, the shorter ones padded with NaN; no rows for a node without a `levelset`
            levelset_r: npt.NDArray[np.float64] = np.asarray(
                equilibrium.get(equilibrium_paths.time_slice[i_time].contour_tree.node[i_node].levelset[:].r)
            )  # [metre]
            if levelset_r.shape[0] == 0:
                continue
            if levelset_r.shape[0] != n_levelset:
                raise ValueError(
                    f"`time_slice({i_time})/contour_tree/node({i_node})/levelset` has {levelset_r.shape[0]} contours, but the secondary "
                    f"X-point has {n_levelset} legs: see `contour_tree/node_levelset__r__z.rs`"
                )
            levelset_z: npt.NDArray[np.float64] = np.asarray(
                equilibrium.get(equilibrium_paths.time_slice[i_time].contour_tree.node[i_node].levelset[:].z)
            )  # [metre]
            secondary_xpt_z: float = equilibrium.get(equilibrium_paths.time_slice[i_time].contour_tree.node[i_node].z)  # [metre]
            if secondary_xpt_z > mag_z[i_time]:
                levelset_leg_names: list[str] = levelset_leg_names_above_axis
            else:
                levelset_leg_names = levelset_leg_names_below_axis
            for i_levelset in range(n_levelset):
                # Contour coordinates are always finite, so a NaN can only be padding
                is_point: npt.NDArray[np.bool_] = np.isfinite(levelset_r[i_levelset, :])
                secondary_xpt_leg_r[levelset_leg_names[i_levelset]][i_time] = levelset_r[i_levelset, is_point]
                secondary_xpt_leg_z[levelset_leg_names[i_levelset]][i_time] = levelset_z[i_levelset, is_point]
    # Each leg's strike point is where it meets the limiter, which is its last point. Not every leg meets it: the two legs of a pair which
    # closes on itself inside the limiter are both cut, by the post-processor, at the same point inside it (see
    # `contour_tree/node_levelset__r__z.rs`). So a leg's last point is its strike point only when it is on the limiter which the legs are
    # traced up to, `limiter/unit(0)/outline`; otherwise, and on a time-slice without the leg, the strike point is NaN.
    # The limiter is the segment from each of its points to the next, and from the last back to the first. A point repeated, as the first
    # is at the end of an outline which closes itself, makes a segment of no length, which is left out
    limiter_r: npt.NDArray[np.float64] = np.asarray(equilibrium.get(equilibrium_paths.limiter.unit[0].outline.r))  # [metre]
    limiter_z: npt.NDArray[np.float64] = np.asarray(equilibrium.get(equilibrium_paths.limiter.unit[0].outline.z))  # [metre]
    limiter_delta_r: npt.NDArray[np.float64] = np.roll(limiter_r, -1) - limiter_r  # [metre]
    limiter_delta_z: npt.NDArray[np.float64] = np.roll(limiter_z, -1) - limiter_z  # [metre]
    is_limiter_segment: npt.NDArray[np.bool_] = (limiter_delta_r != 0.0) | (limiter_delta_z != 0.0)
    limiter_segment_r: npt.NDArray[np.float64] = limiter_r[is_limiter_segment]  # [metre]
    limiter_segment_z: npt.NDArray[np.float64] = limiter_z[is_limiter_segment]  # [metre]
    limiter_segment_delta_r: npt.NDArray[np.float64] = limiter_delta_r[is_limiter_segment]  # [metre]
    limiter_segment_delta_z: npt.NDArray[np.float64] = limiter_delta_z[is_limiter_segment]  # [metre]
    # A last point nearer the limiter than this is on it: far above rounding, and far below the size of a grid cell [metre]
    strike_point_tolerance: float = 1.0e-6
    for leg_name in secondary_xpt_leg_names:
        leg_n: npt.NDArray[np.int32] = np.zeros(n_time, dtype=np.int32)
        for i_time in range(n_time):
            leg_n[i_time] = len(secondary_xpt_leg_r[leg_name][i_time])
        n_point_max: int = int(np.max(leg_n, initial=0))
        leg_r: npt.NDArray[np.float64] = np.full((n_time, n_point_max), np.nan)
        leg_z: npt.NDArray[np.float64] = np.full((n_time, n_point_max), np.nan)
        leg_strike_point_r: npt.NDArray[np.float64] = np.full(n_time, np.nan)
        leg_strike_point_z: npt.NDArray[np.float64] = np.full(n_time, np.nan)
        for i_time in range(n_time):
            n_point: int = int(leg_n[i_time])
            leg_r[i_time, :n_point] = secondary_xpt_leg_r[leg_name][i_time]
            leg_z[i_time, :n_point] = secondary_xpt_leg_z[leg_name][i_time]
            if n_point == 0:
                continue
            leg_end_r: float = float(leg_r[i_time, n_point - 1])  # [metre]
            leg_end_z: float = float(leg_z[i_time, n_point - 1])  # [metre]
            # The distance from the leg's last point to each limiter segment: to the point on the segment nearest it, which is
            # `limiter_segment_fraction` of the way along
            limiter_segment_fraction: npt.NDArray[np.float64] = np.clip(
                ((leg_end_r - limiter_segment_r) * limiter_segment_delta_r + (leg_end_z - limiter_segment_z) * limiter_segment_delta_z)
                / (limiter_segment_delta_r**2 + limiter_segment_delta_z**2),
                0.0,
                1.0,
            )
            limiter_segment_distance: npt.NDArray[np.float64] = np.hypot(
                limiter_segment_r + limiter_segment_fraction * limiter_segment_delta_r - leg_end_r,
                limiter_segment_z + limiter_segment_fraction * limiter_segment_delta_z - leg_end_z,
            )  # [metre]
            if np.min(limiter_segment_distance) < strike_point_tolerance:
                leg_strike_point_r[i_time] = leg_end_r
                leg_strike_point_z[i_time] = leg_end_z
        results["SEC_XPT"][leg_name]["CONTOUR"]["N"] = leg_n  # shape = [n_time]
        results["SEC_XPT"][leg_name]["CONTOUR"]["R"] = leg_r  # shape = [n_time, n_point_max]
        results["SEC_XPT"][leg_name]["CONTOUR"]["Z"] = leg_z  # shape = [n_time, n_point_max]
        results["SEC_XPT"][leg_name]["STRIKE_POINT"]["R"] = leg_strike_point_r  # shape = [n_time]
        results["SEC_XPT"][leg_name]["STRIKE_POINT"]["Z"] = leg_strike_point_z  # shape = [n_time]

    # The data dictionary defines `beta_tor` as a fraction, but this MDSplus node has always held a
    # percentage, so the factor of 100 is put back here rather than changing what consumers read
    results["GLOBAL"]["BETA_T"] = 100.0 * np.asarray(equilibrium.get(equilibrium_paths.time_slice[:].global_quantities.beta_tor))

    # The rod current is not a data dictionary node. It is recovered from the vacuum toroidal
    # field, `f_vac = r0 * b0 = mu_0 * i_rod / (2 * pi)`
    r0 = equilibrium.get(equilibrium_paths.vacuum_toroidal_field.r0)
    b0 = np.asarray(equilibrium.get(equilibrium_paths.vacuum_toroidal_field.b0))
    results["GLOBAL"]["I_ROD"] = 2.0 * np.pi * r0 * b0 / mu_0

    # The magnetic sensors, from `constraints/b_field_pol_probe`, `constraints/flux_loop` and `constraints/rogowski_coil`, which
    # `GradShafranov.copy_from_magnetics_ids` filled on every time-slice with each sensor in the fit settings, in the order of the Magnetics IDS:
    # `measured`, the measurement interpolated onto the time-slice's time, `reconstructed`, the reconstruction's value of it, and `weight`,
    # which `GradShafranov` set from the fit settings. MDSplus holds one weight for each sensor, so the first time-slice's is written.
    # Whether each sensor is fitted is its fit settings' `include`, in the equilibrium's settings, which the equilibrium was built from
    constraints_settings: EquilibriumConstraints = gsfit_controller.settings_xml.ids.equilibrium.constraints
    b_field_pol_probe_include: dict[str, np.int32] = {}
    for b_field_pol_probe_settings in constraints_settings.b_field_pol_probe:
        b_field_pol_probe_include[b_field_pol_probe_settings.name] = np.int32(b_field_pol_probe_settings.include)
    b_field_pol_probe_names: npt.NDArray[np.str_] = equilibrium.get(equilibrium_paths.time_slice[0].constraints.b_field_pol_probe[:].name)
    b_field_pol_probe_weight: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[0].constraints.b_field_pol_probe[:].weight)
    # shape = [n_time, n_b_field_pol_probe]
    b_field_pol_probe_measured: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.b_field_pol_probe[:].measured)
    b_field_pol_probe_reconstructed: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.b_field_pol_probe[:].reconstructed)
    n_b_field_pol_probe: int = len(b_field_pol_probe_names)
    for i_b_field_pol_probe in range(n_b_field_pol_probe):
        sensor_name: str = str(b_field_pol_probe_names[i_b_field_pol_probe])
        # results["CONSTRAINTS"]["BP_PROBE"][pf_name]["EXACT"]
        results["CONSTRAINTS"]["BP_PROBE"][sensor_name]["INCLUDE"] = b_field_pol_probe_include[sensor_name]
        results["CONSTRAINTS"]["BP_PROBE"][sensor_name]["MEASURED"] = b_field_pol_probe_measured[:, i_b_field_pol_probe]
        results["CONSTRAINTS"]["BP_PROBE"][sensor_name]["RECONSTRUCT"] = b_field_pol_probe_reconstructed[:, i_b_field_pol_probe]
        results["CONSTRAINTS"]["BP_PROBE"][sensor_name]["WEIGHT"] = float(b_field_pol_probe_weight[i_b_field_pol_probe])

    flux_loop_include: dict[str, np.int32] = {}
    for flux_loop_settings in constraints_settings.flux_loop:
        flux_loop_include[flux_loop_settings.name] = np.int32(flux_loop_settings.include)
    flux_loop_names: npt.NDArray[np.str_] = equilibrium.get(equilibrium_paths.time_slice[0].constraints.flux_loop[:].name)
    flux_loop_weight: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[0].constraints.flux_loop[:].weight)
    # shape = [n_time, n_flux_loop]
    flux_loop_measured: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.flux_loop[:].measured)
    flux_loop_reconstructed: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.flux_loop[:].reconstructed)
    n_flux_loop: int = len(flux_loop_names)
    for i_flux_loop in range(n_flux_loop):
        sensor_name = str(flux_loop_names[i_flux_loop])
        # results["CONSTRAINTS"]["FLUX_LOOP"][pf_name]["EXACT"]
        results["CONSTRAINTS"]["FLUX_LOOP"][sensor_name]["INCLUDE"] = flux_loop_include[sensor_name]
        results["CONSTRAINTS"]["FLUX_LOOP"][sensor_name]["MEASURED"] = flux_loop_measured[:, i_flux_loop]
        results["CONSTRAINTS"]["FLUX_LOOP"][sensor_name]["RECONSTRUCT"] = flux_loop_reconstructed[:, i_flux_loop]
        results["CONSTRAINTS"]["FLUX_LOOP"][sensor_name]["WEIGHT"] = float(flux_loop_weight[i_flux_loop])

    # Every Rogowski coil on the MDSplus tree, as `GSFIT_new_format.csv` defines its nodes. `CONSTRAINTS.ROGOWSKI.ALL` stacks all of them,
    # so each needs data, but the equilibrium only fits those in its settings: every coil starts as not included, with NaN, and the
    # fitted ones are overwritten below
    # TODO: some Rogowski coils are not added to the Magnetics IDS
    rogowski_coil_names_on_mdsplus: list[str] = [
        "BVLB",
        "BVLT",
        "BVLWIRE",
        "BVUBWIRE",
        "BVUTWIRE",
        "DIVB",
        "DIVBWIRE",
        "DIVPSRB",
        "DIVPSRT",
        "DIVT",
        "DIVTWIRE",
        "GASBFLB",
        "GASBFLT",
        "GASBFLT_SPR",
        "HFSPSRB",
        "HFSPSRT",
        "INIVC000",
        "INIVC270",
        "INIVC270_SPR",
        "MCB",
        "MCT",
        "MCT_SPR",
        "MCWIRE",
        "PSHBWIRE",
        "PSHTWIRE",
        "SOLWIRE",
        "TFWIRE",
    ]
    for sensor_name in rogowski_coil_names_on_mdsplus:
        results["CONSTRAINTS"]["ROGOWSKI"][sensor_name]["INCLUDE"] = np.int32(0)
        results["CONSTRAINTS"]["ROGOWSKI"][sensor_name]["MEASURED"] = np.full(n_time, np.nan)
        results["CONSTRAINTS"]["ROGOWSKI"][sensor_name]["RECONSTRUCT"] = np.full(n_time, np.nan)
        results["CONSTRAINTS"]["ROGOWSKI"][sensor_name]["WEIGHT"] = np.nan
    # The fitted Rogowski coils, overwriting their placeholders
    rogowski_coil_include: dict[str, np.int32] = {}
    for rogowski_coil_settings in constraints_settings.rogowski_coil:
        rogowski_coil_include[rogowski_coil_settings.name] = np.int32(rogowski_coil_settings.include)
    rogowski_coil_names: npt.NDArray[np.str_] = equilibrium.get(equilibrium_paths.time_slice[0].constraints.rogowski_coil[:].name)
    for rogowski_coil_name in rogowski_coil_names:
        sensor_name = str(rogowski_coil_name)
        # results["CONSTRAINTS"]["ROGOWSKI"][sensor_name]["EXACT"]
        results["CONSTRAINTS"]["ROGOWSKI"][sensor_name]["INCLUDE"] = rogowski_coil_include[sensor_name]
        results["CONSTRAINTS"]["ROGOWSKI"][sensor_name]["MEASURED"] = equilibrium.get(
            equilibrium_paths.time_slice[:].constraints.rogowski_coil[sensor_name].measured
        )
        results["CONSTRAINTS"]["ROGOWSKI"][sensor_name]["RECONSTRUCT"] = equilibrium.get(
            equilibrium_paths.time_slice[:].constraints.rogowski_coil[sensor_name].reconstructed
        )
        results["CONSTRAINTS"]["ROGOWSKI"][sensor_name]["WEIGHT"] = float(
            equilibrium.get(equilibrium_paths.time_slice[0].constraints.rogowski_coil[sensor_name].weight)
        )

    # Diamagnetic flux, from `constraints/diamagnetic_flux`, whose `reconstructed` the equilibrium post-processor calculates. GSFit fits a
    # single diamagnetic flux, `magnetics/diamagnetic_flux(0)`, which `GradShafranov.copy_from_magnetics_ids` copies in only when the fit
    # settings have a diamagnetic flux, recording where from in `source`
    diamagnetic_flux_source: str = str(equilibrium.get(equilibrium_paths.time_slice[0].constraints.diamagnetic_flux.source))
    diamagnetic_flux_settings: DiamagneticFlux | None = constraints_settings.diamagnetic_flux
    if diamagnetic_flux_source != "" and diamagnetic_flux_settings is not None:
        results["CONSTRAINTS"]["DIAMAG_FLUX"]["INCLUDE"] = np.int32(diamagnetic_flux_settings.include)
        results["CONSTRAINTS"]["DIAMAG_FLUX"]["MEASURED"] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.diamagnetic_flux.measured)
        results["CONSTRAINTS"]["DIAMAG_FLUX"]["RECONSTRUCT"] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.diamagnetic_flux.reconstructed)
        results["CONSTRAINTS"]["DIAMAG_FLUX"]["WEIGHT"] = float(equilibrium.get(equilibrium_paths.time_slice[0].constraints.diamagnetic_flux.weight))

    # The PF coil currents, from `constraints/pf_current`, which `GradShafranov.copy_from_pf_active_ids` filled on every time-slice
    pf_current_names = [str(pf_name) for pf_name in equilibrium.get(equilibrium_paths.time_slice[0].constraints.pf_current[:].name)]
    for pf_name in pf_current_names:
        # results["CONSTRAINTS"]["PF_CURRENT"][pf_name]["EXACT"]
        # results["CONSTRAINTS"]["PF_CURRENT"][pf_name]["INCLUDE"]
        results["CONSTRAINTS"]["PF_CURRENT"][pf_name]["MEASURED"] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.pf_current[pf_name].measured)
        # results["CONSTRAINTS"]["PF_CURRENT"][pf_name]["RECONSTRUCT"] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.pf_current[i_pf].reconstructed)
        # results["CONSTRAINTS"]["PF_CURRENT"][pf_name]["WEIGHT"] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.pf_current[i_pf].weight)

    # pf_current_measured = equilibrium.get(equilibrium_paths.time_slice[:].constraints.pf_current[:].measured)  # shape = (n_time, n_pf)
    # for i_pf, pf_name in enumerate(pf_current_names):
    #     # results["CONSTRAINTS"]["PF_CURRENT"][pf_name]["EXACT"]
    #     # results["CONSTRAINTS"]["PF_CURRENT"][pf_name]["INCLUDE"]
    #     results["CONSTRAINTS"]["PF_CURRENT"][pf_name]["MEASURED"] = pf_current_measured[:, i_pf]
    #     # results["CONSTRAINTS"]["PF_CURRENT"][pf_name]["RECONSTRUCT"] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.pf_current[i_pf].reconstructed)
    #     # results["CONSTRAINTS"]["PF_CURRENT"][pf_name]["WEIGHT"] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.pf_current[i_pf].weight)
    # # # TODO: need to handle circuits vs coils better
    # # results["CONSTRAINTS"]["PF_CURRENT"]["BVL"]["MEASURED"] = pf_current_measured[:, pf_current_names.index("BVLT")]
    # # results["CONSTRAINTS"]["PF_CURRENT"]["DIV"]["MEASURED"] = pf_current_measured[:, pf_current_names.index("DIVT")]
    # # results["CONSTRAINTS"]["PF_CURRENT"]["PSH"]["MEASURED"] = pf_current_measured[:, pf_current_names.index("PSHT")]

    # Passive conductors: for each loop the equilibrium fits, its degrees of freedom, which are the amplitudes the reconstruction fitted and
    # their current distributions, and the geometry of its filaments.
    # The loops the equilibrium fits, and their degrees of freedom, are `constraints/pf_passive_current(:)/dof(:)`, which
    # `GradShafranov.copy_from_pf_passive_ids` made, the same on every time-slice. The fitted amplitudes are each time-slice's
    # `passive_dof_values`, NaN on a time-slice which failed, in that order, which is also the order of the Greens tables, `greens_tables/grid/pf_passive`
    passive_dof_values: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[:].passive_dof_values)  # shape = [n_time, n_dof_total]
    # Each name is gathered into a numpy array of strings, which `tolist` turns into a list of `str`
    loop_names: list[str] = pf_passive.get(pf_passive_paths.loop[:].name).tolist()
    fitted_loop_names: list[str] = equilibrium.get(equilibrium_paths.time_slice[0].constraints.pf_passive_current[:].name).tolist()
    n_fitted_loop: int = len(fitted_loop_names)
    i_dof_total: int = 0
    for i_fitted_loop in range(n_fitted_loop):
        passive_name: str = fitted_loop_names[i_fitted_loop]
        # The loop, found in the pf_passive IDS by its name, which holds its filaments
        i_loop: int = loop_names.index(passive_name)

        pf_passive_current = equilibrium_paths.time_slice[0].constraints.pf_passive_current[i_fitted_loop]
        dof_names: list[str] = equilibrium.get(pf_passive_current.dof[:].name).tolist()
        n_dof: int = len(dof_names)
        for i_dof in range(n_dof):
            # The MDSplus nodes are named `CONSTANT_J`, and `EIG_01`, `EIG_02`, ... for the eigenmodes
            if dof_names[i_dof] == "constant_current_density":
                dof_node_name: str = "CONSTANT_J"
            else:
                dof_node_name = dof_names[i_dof].upper()
            results["CONSTRAINTS"]["PF_PASSIVE"][passive_name]["DOF"][dof_node_name]["RECONSTRUCT"] = np.ascontiguousarray(passive_dof_values[:, i_dof_total])
            results["CONSTRAINTS"]["PF_PASSIVE"][passive_name]["DOF"][dof_node_name]["I_DIST"] = equilibrium.get(
                pf_passive_current.dof[i_dof].current_distribution
            )
            i_dof_total += 1

        # The filaments, which the pf_passive IDS describes as parallelograms from one corner (`oblique`), converted back into the centre, the
        # radial width and vertical height, and the angles of the sides from the R axis, zero for a side which is not sheared, which these nodes
        # have always held. This is the conversion `passive_filaments` does in `gsfit_rs`
        oblique_r: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.r)  # [metre]
        oblique_z: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.z)  # [metre]
        oblique_length_alpha: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.length_alpha)  # [metre]
        oblique_length_beta: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.length_beta)  # [metre]
        oblique_alpha: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.alpha)  # [radian]
        oblique_beta: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_loop].element[:].geometry.oblique.beta)  # [radian]
        # The bottom side, inclined at `alpha` from the R axis, and the left side, inclined at `beta` from the Z axis, from the reference point,
        # the bottom left corner
        side_alpha_r: npt.NDArray[np.float64] = oblique_length_alpha * np.cos(oblique_alpha)  # [metre]
        side_alpha_z: npt.NDArray[np.float64] = oblique_length_alpha * np.sin(oblique_alpha)  # [metre]
        side_beta_r: npt.NDArray[np.float64] = -oblique_length_beta * np.sin(oblique_beta)  # [metre]
        side_beta_z: npt.NDArray[np.float64] = oblique_length_beta * np.cos(oblique_beta)  # [metre]
        results["CONSTRAINTS"]["PF_PASSIVE"][passive_name]["GEOMETRY"]["ANGLE_1"] = np.where(oblique_beta == 0.0, 0.0, oblique_beta + np.pi / 2.0)
        results["CONSTRAINTS"]["PF_PASSIVE"][passive_name]["GEOMETRY"]["ANGLE_2"] = np.where(oblique_alpha == 0.0, 0.0, oblique_alpha)
        results["CONSTRAINTS"]["PF_PASSIVE"][passive_name]["GEOMETRY"]["D_R"] = side_alpha_r
        results["CONSTRAINTS"]["PF_PASSIVE"][passive_name]["GEOMETRY"]["D_Z"] = side_beta_z
        results["CONSTRAINTS"]["PF_PASSIVE"][passive_name]["GEOMETRY"]["R"] = oblique_r + 0.5 * (side_alpha_r + side_beta_r)
        results["CONSTRAINTS"]["PF_PASSIVE"][passive_name]["GEOMETRY"]["Z"] = oblique_z + 0.5 * (side_alpha_z + side_beta_z)

    # Pressure, from `constraints/pressure`, which `GradShafranov.copy_from_core_profiles_ids` makes from the core_profiles IDS when the fit
    # settings include pressure, one constraint per point of `core_profiles/profiles_2d`, the same on every time-slice. Their
    # `reconstructed` and `position/psi` the equilibrium post-processor calculates
    pressure_names: npt.NDArray[np.str_] = equilibrium.get(equilibrium_paths.time_slice[0].constraints.pressure[:].name)
    n_pressure: int = len(pressure_names)
    if n_pressure > 0:
        pressure_weight: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[0].constraints.pressure[:].weight)  # shape = [n_pressure]
        pressure_position_r: npt.NDArray[np.float64] = equilibrium.get(
            equilibrium_paths.time_slice[0].constraints.pressure[:].position.r
        )  # shape = [n_pressure]
        pressure_position_z: npt.NDArray[np.float64] = equilibrium.get(
            equilibrium_paths.time_slice[0].constraints.pressure[:].position.z
        )  # shape = [n_pressure]
        # shape = [n_time, n_pressure]
        pressure_measured: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.pressure[:].measured)
        pressure_reconstructed: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.pressure[:].reconstructed)
        pressure_position_psi: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[:].constraints.pressure[:].position.psi)

        # Per-constraint nodes (keyed by constraint name)
        for i_pressure in range(n_pressure):
            sensor_name = str(pressure_names[i_pressure])
            results["CONSTRAINTS"]["PRESSURE"][sensor_name]["MEASURED"] = pressure_measured[:, i_pressure]  # shape = [n_time]
            results["CONSTRAINTS"]["PRESSURE"][sensor_name]["RECONSTRUCT"] = pressure_reconstructed[:, i_pressure]  # shape = [n_time]
            results["CONSTRAINTS"]["PRESSURE"][sensor_name]["WEIGHT"] = float(pressure_weight[i_pressure])  # scalar
            results["CONSTRAINTS"]["PRESSURE"][sensor_name]["POSITION"]["R"] = float(pressure_position_r[i_pressure])  # scalar
            results["CONSTRAINTS"]["PRESSURE"][sensor_name]["POSITION"]["Z"] = float(pressure_position_z[i_pressure])  # scalar
            results["CONSTRAINTS"]["PRESSURE"][sensor_name]["POSITION"]["PSI"] = pressure_position_psi[:, i_pressure]  # shape = [n_time]

        # ALL aggregate node
        results["CONSTRAINTS"]["PRESSURE"]["ALL"]["MEASURED"] = pressure_measured  # shape = [n_time, n_pressure]
        results["CONSTRAINTS"]["PRESSURE"]["ALL"]["RECONSTRUCT"] = pressure_reconstructed  # shape = [n_time, n_pressure]
        results["CONSTRAINTS"]["PRESSURE"]["ALL"]["WEIGHT"] = pressure_weight  # shape = [n_pressure]
        results["CONSTRAINTS"]["PRESSURE"]["ALL"]["POSITION"]["R"] = pressure_position_r  # shape = [n_pressure]
        results["CONSTRAINTS"]["PRESSURE"]["ALL"]["POSITION"]["Z"] = pressure_position_z  # shape = [n_pressure]
        results["CONSTRAINTS"]["PRESSURE"]["ALL"]["POSITION"]["PSI"] = pressure_position_psi  # shape = [n_time, n_pressure]
        results["CONSTRAINTS"]["PRESSURE"]["ALL"]["NAMES"] = pressure_names

    # Store "WORKFLOW": which run of each MDSplus tree the database reader read, from the `workflow.xml` which each IDS's file links to
    for tree_name, workflow_tree in workflow_from_settings(gsfit_controller.settings_xml).items():
        # A nil `pulseNo` reads the pulse being reconstructed
        if workflow_tree.pulseNo is None:
            workflow_pulseNo: int = pulseNo
        else:
            workflow_pulseNo = workflow_tree.pulseNo
        results["INPUT"]["WORKFLOW"][tree_name]["PULSE"] = workflow_pulseNo
        # "BEST" is a link to whichever run we believe is the most accurate, and which run that is can change after GSFit has run.
        # So we store the run it pointed to, which the tree marks in the text node `BEST:BEST_RUN`, e.g. `\PSU2COIL::TOP.BEST:BEST_RUN` = "RUN06"
        if workflow_tree.run_name == "BEST":
            # Lazy loading of `mdsthin`, as only Tokamak Energy's MDSplus server is read
            import mdsthin

            with mdsthin.Connection("smaug") as conn:
                conn.openTree(tree_name, workflow_pulseNo)
                workflow_run_name: str = str(conn.get(f"\\{tree_name}::TOP.BEST:BEST_RUN").data()).strip()
        else:
            workflow_run_name = workflow_tree.run_name
        results["INPUT"]["WORKFLOW"][tree_name]["RUN"] = workflow_run_name
        results["INPUT"]["WORKFLOW"][tree_name]["USAGE"] = workflow_tree.usage

    self.results = results
