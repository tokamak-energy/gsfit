import copy
import typing
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import shapely.geometry
from diagnostic_and_simulation_base import NestedDict
from diagnostic_and_simulation_base.xml_reader_and_writer import KeyedList
from gsfit_rs.imas import equilibrium_paths
from gsfit_rs.imas import greens_tables_paths
from gsfit_rs.imas import pf_passive_paths
from gsfit_rs.imas import wall_paths
from scipy.constants import mu_0

from .greens_with_boundary_points import greens_with_boundary_points
from .poisson_matrix import compute_lup_bands

if TYPE_CHECKING:
    from ...gsfit import Gsfit
    from ...settings_schema.python.rtgsfit_code_settings import CoilCurrents
    from ...settings_schema.python.rtgsfit_code_settings import PowerSupply
    from ...settings_schema.python.rtgsfit_code_settings import RtgsfitCodeSettings
    from ...settings_schema.python.rtgsfit_initial_conditions import RtgsfitInitialConditions
    from . import DatabaseWriterRTGSFitMDSplus


# The power supplies RTGSFit controls, each with the PF coils it drives, in RTGSFit's order
# TODO: move this into RTGSFit's settings. This format hasn't yet settled down...
RTGSFIT_POWER_SUPPLIES: list[dict[str, typing.Any]] = [
    {"power_supply_name": "SOL", "coils": ["SOL"]},
    {"power_supply_name": "MCT", "coils": ["MCT"]},
    {"power_supply_name": "MCB", "coils": ["MCB"]},
    {"power_supply_name": "DIV", "coils": ["DIVT", "DIVB"]},
    {"power_supply_name": "BVL", "coils": ["BVLT", "BVLB"]},
    {"power_supply_name": "BVUT", "coils": ["BVUT"]},
    {"power_supply_name": "BVUB", "coils": ["BVUB"]},
    {"power_supply_name": "PSH", "coils": ["PSHT", "PSHB"]},
]

# The Rogowski coils, in the order RTGSFit reads them
ROGOWSKI_COIL_NAMES_RTGSFIT_ORDER: list[str] = [
    "INIVC000",
    "BVLT",
    "BVLB",
    "GASBFLT",
    "GASBFLB",
    "HFSPSRT",
    "HFSPSRB",
    "DIVPSRT",
    "DIVPSRB",
]


class SensorFitSettings(typing.Protocol):
    """The fit settings of one magnetic sensor, from the equilibrium's `constraints`, e.g. `FluxLoop`"""

    name: str
    expected_value: float
    weight: float
    include: bool


def stage_2_map_results_to_database(self: "DatabaseWriterRTGSFitMDSplus", gsfit_controller: "Gsfit") -> None:
    """
    Map the results to the MDSplus structure RTGSFit reads, into `self.results`, a 1:1 mapping to the MDSplus nodes of the run.
    They start from what every MDSplus script stores, `CODE_VERSION` and `INPUT.SETTINGS`; see `DiagnosticAndSimulationBase.new_mdsplus_results`.
    Nothing is written.

    Everything is read from the solved equilibrium and its settings:
    * the Greens tables, from `equilibrium.greens_tables`, read with `gsfit_rs.imas.greens_tables_paths`: between the (R, Z) grid and the PF
      coils and the passive degrees of freedom, and between each magnetic sensor and the grid, the PF coils and the passive degrees of freedom
    * which magnetic sensors are fitted, and their weights, from the equilibrium's fit settings, `constraints`
    * the passive degrees of freedom and their regularisations, from the Equilibrium IDS's `constraints/pf_passive_current`
    * RTGSFit's own settings, the equilibrium it starts from, and the sensors which replace broken ones, from the settings linked from
      `GSFIT_code_settings.xml`: `rtgsfit_code_settings`, `rtgsfit_initial_conditions` and the optional `sensor_replacement`

    :param gsfit_controller: the `Gsfit` controller, holding the solved Rust objects
    """

    results: NestedDict = gsfit_controller.new_mdsplus_results()

    logger = gsfit_controller.logger
    logger.info("rtgsfit_mdsplus running")

    # Get objects out of `gsfit_controller`
    equilibrium = gsfit_controller.equilibrium
    pf_passive = gsfit_controller.pf_passive
    wall = gsfit_controller.wall
    settings_xml = gsfit_controller.settings_xml
    constraints_settings = settings_xml.ids.equilibrium.constraints

    # A copy of every Greens table, taken once
    greens_tables = equilibrium.greens_tables

    rtgsfit_code_settings: RtgsfitCodeSettings | None = settings_xml.rtgsfit_code_settings
    rtgsfit_initial_conditions: RtgsfitInitialConditions | None = settings_xml.rtgsfit_initial_conditions
    if rtgsfit_code_settings is None or rtgsfit_initial_conditions is None:
        raise ValueError("The rtgsfit_mdsplus database writer needs `GSFIT_code_settings.xml` to link `rtgsfit_code_settings` and `rtgsfit_initial_conditions`")

    # Geometry. `profiles_2d(0)` because GSFit solves on a single rectangular (R, Z) grid
    r: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[0].profiles_2d[0].grid.dim1)  # [metre]
    z: npt.NDArray[np.float64] = equilibrium.get(equilibrium_paths.time_slice[0].profiles_2d[0].grid.dim2)  # [metre]
    n_z: int = len(z)
    n_r: int = len(r)
    d_r: float = float(np.mean(r[1:] - r[0:-1]))  # [metre]
    d_z: float = float(np.mean(z[1:] - z[0:-1]))  # [metre]

    # Number of power supplies
    n_psu: int = len(RTGSFIT_POWER_SUPPLIES)

    # Store geometry
    results["PRESHOT"]["DR"] = d_r
    results["PRESHOT"]["DZ"] = d_z
    results["PRESHOT"]["R_VEC"] = r
    results["PRESHOT"]["Z_VEC"] = z
    results["PRESHOT"]["N_R"] = np.int32(n_r)
    results["PRESHOT"]["N_Z"] = np.int32(n_z)

    r_grid, z_grid = np.meshgrid(r, z)
    r_flat: npt.NDArray[np.float64] = r_grid.flatten()  # [metre]
    z_flat: npt.NDArray[np.float64] = z_grid.flatten()  # [metre]
    results["PRESHOT"]["R_GRID"] = r_flat
    results["PRESHOT"]["Z_GRID"] = z_flat
    inv_r_mu0: npt.NDArray[np.float64] = 1.0 / (r_flat * mu_0)
    results["PRESHOT"]["INV_R_MU0"] = inv_r_mu0
    r_mu0_dz2: npt.NDArray[np.float64] = 2 * np.pi * r_flat * mu_0 * d_z**2
    results["PRESHOT"]["R_MU0_DZ2"] = r_mu0_dz2
    results["PRESHOT"]["N_COIL"] = np.int32(n_psu)
    n_grid: int = n_r * n_z
    results["PRESHOT"]["N_GRID"] = np.int32(n_grid)
    n_ltrb: int = 2 * n_r + 2 * n_z - 4  # Number of points on the boundary, removing the double counting at the 4 corners
    results["PRESHOT"]["N_LTRB"] = np.int32(n_ltrb)

    # The PF coils, in the order of the Greens tables: `greens_tables/grid/pf_active`, and each sensor's `pf_active`
    pf_active_names: list[str] = [str(pf_active_name) for pf_active_name in greens_tables.get(greens_tables_paths.grid.pf_active[:].name)]

    # Collect the greens for "grid-coils"
    g_grid_coil: npt.NDArray[np.float64] = np.zeros((n_z, n_r, n_psu))
    psu_names: list[str] = []
    for i_psu in range(n_psu):
        power_supply: dict[str, typing.Any] = RTGSFIT_POWER_SUPPLIES[i_psu]
        psu_names.append(power_supply["power_supply_name"])
        for coil_name in power_supply["coils"]:
            i_coil: int = pf_active_names.index(coil_name)
            g_grid_coil[:, :, i_psu] += greens_tables.get(greens_tables_paths.grid.pf_active[i_coil].psi)

    # Store in MDSplus
    results["PRESHOT"]["GREENS"]["GRID_COIL"] = g_grid_coil.flatten()
    results["PRESHOT"]["COIL_NAMES"] = np.array(psu_names)

    # How RTGSFit makes the current of each power supply from the PCS's signals: one row of the matrix for each power supply, in the order
    # of PRESHOT:COIL_NAMES, and one column for each signal of PRESHOT:COIL_SIGNALS
    coil_currents_settings: CoilCurrents = rtgsfit_code_settings.coil_currents
    coil_signal_names: list[str] = coil_currents_settings.signals
    n_coil_signal: int = len(coil_signal_names)
    for power_supply_listed in coil_currents_settings.power_supply:
        if power_supply_listed.name not in psu_names:
            raise ValueError(f'`rtgsfit_code_settings/coil_currents/power_supply` "{power_supply_listed.name}" is not a power supply RTGSFit controls')
    coil_matrix: npt.NDArray[np.float64] = np.zeros((n_psu, n_coil_signal))
    for i_psu in range(n_psu):
        psu_name: str = psu_names[i_psu]
        if not coil_currents_settings.power_supply.contains_key(psu_name):
            raise ValueError(f'`rtgsfit_code_settings/coil_currents` has no `power_supply` "{psu_name}", which RTGSFit controls')
        power_supply_settings: PowerSupply = coil_currents_settings.power_supply[psu_name]
        n_signal: int = len(power_supply_settings.signals)
        if len(power_supply_settings.coefficients) != n_signal:
            raise ValueError(
                f'`rtgsfit_code_settings/coil_currents/power_supply` "{psu_name}" has {n_signal} `signals`, '
                f"but {len(power_supply_settings.coefficients)} `coefficients`"
            )
        for i_signal in range(n_signal):
            signal_name: str = power_supply_settings.signals[i_signal]
            if signal_name not in coil_signal_names:
                raise ValueError(
                    f'`rtgsfit_code_settings/coil_currents/power_supply` "{psu_name}" has the signal "{signal_name}", which is not one of `coil_currents/signals`'
                )
            coil_matrix[i_psu, coil_signal_names.index(signal_name)] += power_supply_settings.coefficients[i_signal]
    results["PRESHOT"]["COIL_SIGNALS"] = np.array(coil_signal_names)
    # Transposed, as RTGSFit runs in Matlab/Simulink, which is column-major
    results["PRESHOT"]["COIL_MATRIX"] = coil_matrix.T  # shape = [n_coil_signal, n_psu]

    # The magnetic sensors in the fit settings, in the order of their Greens tables, which is the order of the Magnetics IDS
    flux_loop_names: list[str] = [str(name) for name in greens_tables.get(greens_tables_paths.flux_loop[:].name)]
    bp_probe_names: list[str] = [str(name) for name in greens_tables.get(greens_tables_paths.b_field_pol_probe[:].name)]
    rogowski_coil_names: list[str] = [str(name) for name in greens_tables.get(greens_tables_paths.rogowski_coil[:].name)]

    # Get the "included" sensors
    flux_loops_to_include: list[bool] = [constraints_settings.flux_loop[name].include for name in flux_loop_names]
    n_flux_loops_to_include: int = sum(flux_loops_to_include)
    bp_probes_to_include: list[bool] = [constraints_settings.b_field_pol_probe[name].include for name in bp_probe_names]
    n_bp_probes_to_include: int = sum(bp_probes_to_include)
    rogowski_coils_to_include: list[bool] = [constraints_settings.rogowski_coil[name].include for name in rogowski_coil_names]
    n_rogowski_coils_to_include: int = sum(rogowski_coils_to_include)

    # The passive conductors, and their degrees of freedom, in the order of the Greens tables: `greens_tables/grid/pf_passive(:)/dof(:)`, and
    # each sensor's `pf_passive`. Their regularisations are in the Equilibrium IDS's `constraints/pf_passive_current`, found by name
    passive_names: list[str] = [str(name) for name in greens_tables.get(greens_tables_paths.grid.pf_passive[:].name)]  # Note: this includes the IVC
    logger.info(f"rtgsfit_mdsplus: passive conductors {passive_names}")
    pf_passive_current_names: list[str] = [str(name) for name in equilibrium.get(equilibrium_paths.time_slice[0].constraints.pf_passive_current[:].name)]
    n_passive: int = len(passive_names)
    passives_dof_names: list[list[str]] = []
    passives_regularisations: list[npt.NDArray[np.float64]] = []  # each shape = [n_regularisations, n_dof]
    passives_regularisations_weight: list[npt.NDArray[np.float64]] = []  # each shape = [n_regularisations]
    for i_passive in range(n_passive):
        dof_names: list[str] = [str(name) for name in greens_tables.get(greens_tables_paths.grid.pf_passive[i_passive].dof[:].name)]
        passives_dof_names.append(dof_names)
        n_dof_local: int = len(dof_names)
        i_pf_passive_current: int = pf_passive_current_names.index(passive_names[i_passive])
        regularisations: npt.NDArray[np.float64] = np.asarray(
            equilibrium.get(equilibrium_paths.time_slice[0].constraints.pf_passive_current[i_pf_passive_current].regularisations), dtype=np.float64
        )
        regularisations_weight: npt.NDArray[np.float64] = np.asarray(
            equilibrium.get(equilibrium_paths.time_slice[0].constraints.pf_passive_current[i_pf_passive_current].regularisations_weight), dtype=np.float64
        )
        # A passive conductor without regularisations reads back as an empty array
        if regularisations.size == 0:
            regularisations = np.zeros((0, n_dof_local))
        passives_regularisations.append(regularisations)
        passives_regularisations_weight.append(regularisations_weight)

    # RTGSFit's passive conductors, and so their degrees of freedom and regularisations, are in alphabetical order, as they have always been,
    # whereas the Greens tables are in the order of the fit settings. `passive_order_greens` is the position of each passive conductor in the
    # Greens tables, in RTGSFit's order, and `i_dofs_greens_rtgsfit_order` the position of each degree of freedom in the Greens tables
    passive_names_rtgsfit_order: list[str] = sorted(passive_names)
    passive_order_greens: list[int] = [passive_names.index(passive_name) for passive_name in passive_names_rtgsfit_order]
    i_dofs_start_greens: list[int] = []
    n_dofs_greens: int = 0
    for i_passive in range(n_passive):
        i_dofs_start_greens.append(n_dofs_greens)
        n_dofs_greens += len(passives_dof_names[i_passive])
    i_dofs_greens_rtgsfit_order: list[int] = []
    for i_passive in passive_order_greens:
        n_dof_local = len(passives_dof_names[i_passive])
        for i_dof_local in range(n_dof_local):
            i_dofs_greens_rtgsfit_order.append(i_dofs_start_greens[i_passive] + i_dof_local)

    # Count the number of passive degrees of freedom, and regularisations
    n_passive_dofs: int = 0
    n_regularisations: int = 0
    for i_passive in range(n_passive):
        n_passive_dofs += len(passives_dof_names[i_passive])
        n_regularisations += passives_regularisations[i_passive].shape[0]

    # Total number of constraints
    n_constraints: int = n_flux_loops_to_include + n_bp_probes_to_include + n_rogowski_coils_to_include + n_regularisations

    # Store the number of constraints and regularisations
    results["PRESHOT"]["N_F_LOOPS"] = np.int32(n_flux_loops_to_include)
    results["PRESHOT"]["N_BP_PROBES"] = np.int32(n_bp_probes_to_include)
    results["PRESHOT"]["N_ROG_COILS"] = np.int32(n_rogowski_coils_to_include)
    results["PRESHOT"]["N_MEAS"] = np.int32(n_constraints)
    results["PRESHOT"]["N_REG"] = np.int32(n_regularisations)

    # Store number of plasma degrees of freedom
    n_p_prime: int = len(equilibrium.get(equilibrium_paths.time_slice[0].source_functions.p_prime.coefficients))
    n_ff_prime: int = len(equilibrium.get(equilibrium_paths.time_slice[0].source_functions.ff_prime.coefficients))
    n_delta_z: int = 1
    n_plasma_dof: int = n_p_prime + n_ff_prime + n_delta_z
    results["PRESHOT"]["N_PLS"] = np.int32(n_plasma_dof)
    # Total number of degrees of freedom
    n_coef: int = n_passive_dofs + n_plasma_dof
    results["PRESHOT"]["N_COEF"] = np.int32(n_coef)

    # Greens for "sensors-coils"
    g_measured_coil: npt.NDArray[np.float64] = np.zeros((n_constraints, n_psu))

    # Weights for the constraints
    constraints_weight: npt.NDArray[np.float64] = np.zeros(n_constraints)

    # List of constraint names
    constraint_names: list[str] = []

    # Greens between the measurements and the degrees of freedom
    # Note: the plasma's dof's are calculated during real-time and are set to zero.
    # So g_dof_meas[:, 0 : n_plasma_dof] will be zero.
    g_dof_meas: npt.NDArray[np.float64] = np.zeros((n_constraints, n_coef))

    # Collect the greens for "grid-measurements"
    g_grid_meas: npt.NDArray[np.float64] = np.zeros((n_constraints, n_r * n_z))

    def add_sensor_constraint(
        i_constraint: int,
        sensor_greens_tables_paths: typing.Any,
        sensor_fit_settings: SensorFitSettings,
    ) -> None:
        """
        Fill the row `i_constraint` of the constraints with one magnetic sensor.

        :param i_constraint: The row
        :param sensor_greens_tables_paths: The sensor's Greens tables, e.g. `greens_tables_paths.flux_loop[i_flux_loop]`
        :param sensor_fit_settings: The sensor's fit settings, from the equilibrium's `constraints`, whose weight is `weight / expected_value`
        """

        # The Greens between the sensor and the coils, summed over each power supply's coils
        g_with_pf_active: npt.NDArray[np.float64] = greens_tables.get(sensor_greens_tables_paths.pf_active)  # shape = [n_pf_active]
        for i_psu in range(n_psu):
            for coil_name in RTGSFIT_POWER_SUPPLIES[i_psu]["coils"]:
                g_measured_coil[i_constraint, i_psu] += g_with_pf_active[pf_active_names.index(coil_name)]
        # The weight
        constraints_weight[i_constraint] = sensor_fit_settings.weight / sensor_fit_settings.expected_value
        # The Greens between the sensor and the passive degrees of freedom, which come after the plasma's, in RTGSFit's order
        g_with_pf_passive: npt.NDArray[np.float64] = greens_tables.get(sensor_greens_tables_paths.pf_passive)  # shape = [n_passive_dofs]
        g_dof_meas[i_constraint, n_plasma_dof:] = g_with_pf_passive[i_dofs_greens_rtgsfit_order]
        # The Greens between the sensor and the plasma grid
        g_grid_meas[i_constraint, :] = greens_tables.get(sensor_greens_tables_paths.plasma).flatten()  # shape = [n_z, n_r] -> [n_z * n_r]

    # flux_loops are the first set of constraints.
    # Note: `main`'s `st40_mdsplus` reader divided the flux loop weights by 2 * pi, and this writer multiplied them back, so RTGSFit's flux loop
    # weight has always been the settings' `weight / expected_value`
    i_constraint: int = 0
    n_flux_loop: int = len(flux_loop_names)
    for i_flux_loop in range(n_flux_loop):
        if flux_loops_to_include[i_flux_loop]:
            floop_name: str = flux_loop_names[i_flux_loop]
            # Add flux loop name in PCS (Plasma Control System) format
            constraint_names.append(floop_name.replace("L", "PSI_FLOOP_"))
            add_sensor_constraint(i_constraint, greens_tables_paths.flux_loop[i_flux_loop], constraints_settings.flux_loop[floop_name])
            i_constraint += 1

    # bp_probes are the second set of constraints
    n_bp_probe: int = len(bp_probe_names)
    for i_bp_probe in range(n_bp_probe):
        if bp_probes_to_include[i_bp_probe]:
            bp_name: str = bp_probe_names[i_bp_probe]
            # Add bp probe name in PCS (Plasma Control System) format
            constraint_names.append(bp_name.replace("P", "B_BPPROBE_"))
            add_sensor_constraint(i_constraint, greens_tables_paths.b_field_pol_probe[i_bp_probe], constraints_settings.b_field_pol_probe[bp_name])
            i_constraint += 1

    # rogowski_coils are the third set of constraints, in RTGSFit's order
    for rogowski_coil_name in ROGOWSKI_COIL_NAMES_RTGSFIT_ORDER:
        if rogowski_coil_name not in rogowski_coil_names:
            raise ValueError(f"RTGSFit reads the Rogowski coil {rogowski_coil_name}, which is not in the equilibrium's fit settings")
        i_rogowski_coil: int = rogowski_coil_names.index(rogowski_coil_name)
        if rogowski_coils_to_include[i_rogowski_coil]:
            # Add Rogowski coil name in PCS (Plasma Control System) format
            constraint_names.append(f"I_ROG_{rogowski_coil_name}")
            add_sensor_constraint(i_constraint, greens_tables_paths.rogowski_coil[i_rogowski_coil], constraints_settings.rogowski_coil[rogowski_coil_name])
            i_constraint += 1

    # "passive regularisations" are the fourth set of constraints
    i_dof_start: int = n_plasma_dof
    for i_passive in passive_order_greens:
        n_dof_local = len(passives_dof_names[i_passive])
        i_dof_end: int = i_dof_start + n_dof_local
        n_reg_local: int = passives_regularisations[i_passive].shape[0]
        for i_reg in range(n_reg_local):
            g_dof_meas[i_constraint, i_dof_start:i_dof_end] = passives_regularisations[i_passive][i_reg, :]
            regularisation_scaling: float = 0.001 * np.pi
            constraints_weight[i_constraint] = regularisation_scaling * passives_regularisations_weight[i_passive][i_reg]

            # Set-up index for next sensor / constraint
            i_constraint += 1

        # Set-up index for next passive
        i_dof_start += n_dof_local

    # Store in MDSplus
    results["PRESHOT"]["GREENS"]["MEAS_COIL"] = g_measured_coil.flatten()
    results["PRESHOT"]["WEIGHT"] = constraints_weight
    g_dof_meas_weight: npt.NDArray[np.float64] = np.dot(np.diag(constraints_weight), g_dof_meas).T
    results["PRESHOT"]["GREENS"]["COEF_MEAS_W"] = g_dof_meas_weight.flatten()  # .reshape((n_coef, n_constraints))
    g_grid_meas_weight: npt.NDArray[np.float64] = np.dot(np.diag(constraints_weight), g_grid_meas).T * d_r * d_z
    results["PRESHOT"]["GREENS"]["GRID_MEAS_W"] = g_grid_meas_weight.flatten()

    # Collect the greens for "grid-vessel", in RTGSFit's order
    g_grid_vessel: npt.NDArray[np.float64] = np.zeros((n_z * n_r, n_passive_dofs))
    i_dof: int = 0
    for i_passive in passive_order_greens:
        n_dof_local = len(passives_dof_names[i_passive])
        for i_passive_dof in range(n_dof_local):
            g_grid_vessel[:, i_dof] = greens_tables.get(greens_tables_paths.grid.pf_passive[i_passive].dof[i_passive_dof].psi).flatten()
            i_dof += 1
    # Store in MDSplus
    results["PRESHOT"]["GREENS"]["GRID_VESSEL"] = g_grid_vessel.flatten()  # .reshape((n_z * n_r, n_passive_dofs))
    results["PRESHOT"]["N_VESS"] = np.int32(n_passive_dofs)

    # Store some settings
    results["PRESHOT"]["N_XPT_MAX"] = np.int32(rtgsfit_code_settings.n_xpt_max)
    results["PRESHOT"]["N_LCFS_MAX"] = np.int32(rtgsfit_code_settings.n_lcfs_max)
    results["PRESHOT"]["N_INTRP"] = np.int32(rtgsfit_code_settings.n_intrp)
    results["PRESHOT"]["THRESH"] = rtgsfit_code_settings.thresh
    results["PRESHOT"]["FRAC"] = rtgsfit_code_settings.frac

    # Add initial conditions
    results["PRESHOT"]["INITIAL_COND"]["FLUX_NORM"] = np.array(rtgsfit_initial_conditions.flux_norm).astype(np.float64)
    results["PRESHOT"]["INITIAL_COND"]["MASK"] = np.array(rtgsfit_initial_conditions.mask).astype(np.int32)
    results["PRESHOT"]["INITIAL_COND"]["PSI_TOTAL"] = np.array(rtgsfit_initial_conditions.psi_total).astype(np.float64)

    # Vessel
    # `unit(0)` is the vacuum vessel contour, which is the region the plasma is allowed to occupy
    vessel_r: npt.NDArray[np.float64] = wall.get(wall_paths.description_2d[0].limiter.unit[0].outline.r)  # [metre]
    vessel_z: npt.NDArray[np.float64] = wall.get(wall_paths.description_2d[0].limiter.unit[0].outline.z)  # [metre]
    vessel_polygon = shapely.geometry.Polygon(np.column_stack((vessel_r, vessel_z)))

    # Test if grid-points are inside the vessel polygon
    grid_points: list[shapely.geometry.Point] = []
    for i_z in range(n_z):
        for i_r in range(n_r):
            grid_points.append(shapely.geometry.Point(r[i_r], z[i_z]))
    mask_lim: npt.NDArray[np.bool_] = vessel_polygon.contains(grid_points)

    def compute_limit_idx_and_weights(
        r: npt.NDArray[np.float64],
        z: npt.NDArray[np.float64],
        lim_r: npt.NDArray[np.float64],
        lim_z: npt.NDArray[np.float64],
        n_intrp: int,
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]:
        n_r: int = len(r)
        n_lim: int = len(lim_r)
        limit_idx: npt.NDArray[np.int32] = np.zeros(n_lim * n_intrp, dtype=np.int32)
        limit_w: npt.NDArray[np.float64] = np.zeros(n_lim * n_intrp, dtype=np.float64)

        for i_lim in range(n_lim):
            lr: float = float(lim_r[i_lim])
            lz: float = float(lim_z[i_lim])
            if lr < r[0] or lr > r[-1] or lz < z[0] or lz > z[-1]:
                raise ValueError(f"Limiter point ({lr}, {lz}) is out of bounds of the grid.")
            r_idx: int = int(np.searchsorted(r, lr)) - 1
            z_idx: int = int(np.searchsorted(z, lz)) - 1

            limit_idx[n_intrp * i_lim + 0] = n_r * z_idx + r_idx  # (r_idx, z_idx)
            limit_idx[n_intrp * i_lim + 1] = n_r * z_idx + r_idx + 1  # (r_idx + 1, z_idx)
            limit_idx[n_intrp * i_lim + 2] = n_r * (z_idx + 1) + r_idx  # (r_idx, z_idx + 1)
            limit_idx[n_intrp * i_lim + 3] = n_r * (z_idx + 1) + r_idx + 1  # (r_idx + 1, z_idx + 1)

            r0, r1 = r[r_idx], r[r_idx + 1]
            z0, z1 = z[z_idx], z[z_idx + 1]
            dr = r1 - r0
            dz = z1 - z0
            limit_w[n_intrp * i_lim + 0] = (r1 - lr) * (z1 - lz) / (dr * dz)  # (r_idx, z_idx)
            limit_w[n_intrp * i_lim + 1] = (lr - r0) * (z1 - lz) / (dr * dz)  # (r_idx + 1, z_idx)
            limit_w[n_intrp * i_lim + 2] = (r1 - lr) * (lz - z0) / (dr * dz)  # (r_idx, z_idx + 1)
            limit_w[n_intrp * i_lim + 3] = (lr - r0) * (lz - z0) / (dr * dz)  # (r_idx + 1, z_idx + 1)

        return limit_idx, limit_w

    n_intrp: int = int(rtgsfit_code_settings.n_intrp)
    # Every limiter unit contributes candidate limit points, so they are concatenated
    n_limiter_unit: int = len(wall.get(wall_paths.description_2d[0].limiter.unit[:].name))
    lim_r_units: list[npt.NDArray[np.float64]] = []
    lim_z_units: list[npt.NDArray[np.float64]] = []
    for i_limiter_unit in range(n_limiter_unit):
        lim_r_units.append(wall.get(wall_paths.description_2d[0].limiter.unit[i_limiter_unit].outline.r))
        lim_z_units.append(wall.get(wall_paths.description_2d[0].limiter.unit[i_limiter_unit].outline.z))
    lim_r: npt.NDArray[np.float64] = np.concatenate(lim_r_units)  # [metre]
    lim_z: npt.NDArray[np.float64] = np.concatenate(lim_z_units)  # [metre]
    n_lim: int = len(lim_r)
    limit_idx, limit_w = compute_limit_idx_and_weights(r, z, lim_r, lim_z, n_intrp)
    results["PRESHOT"]["N_LIMIT"] = np.int32(n_lim)
    results["PRESHOT"]["LIMIT_IDX"] = limit_idx.astype(np.int32)
    results["PRESHOT"]["LIMIT_W"] = limit_w.astype(np.float64)
    results["PRESHOT"]["LIMIT_R"] = lim_r.astype(np.float64)
    results["PRESHOT"]["LIMIT_Z"] = lim_z.astype(np.float64)

    # If grid point is within sqrt(d_r^2 + d_z^2) of
    # a limiter point then include it in the mask_lim
    d_rz: float = float(np.sqrt(d_r**2 + d_z**2) / 2)
    for i_lim in range(n_lim):
        points_near_lim: npt.NDArray[np.bool_] = np.sqrt((lim_r[i_lim] - r_flat) ** 2 + (lim_z[i_lim] - z_flat) ** 2) < d_rz
        mask_lim = np.logical_or(mask_lim, points_near_lim)

    results["PRESHOT"]["MASK_LIM"] = mask_lim.astype(np.int32)

    r_ltrb: npt.NDArray[np.float64] = np.concatenate(
        (
            [r[0]],  # (bottom, left)
            r[0] * np.ones(len(z[1:-1])),  # traverse (bottom, left) to (top, left) (excluding corners)
            [r[0]],  # (top, left)
            r[1:-1],  # traverse (top, left) to (top, right) (excluding corners)
            [r[-1]],  # (top, right)
            r[-1] * np.ones(len(z[1:-1])),  # traverse (top, right) to (bottom, right) (excluding corners)
            [r[-1]],  # (bottom, right)
            np.flip(r[1:-1]),  # traverse (bottom, right) to (bottom, left) (excluding corners)
        )
    )
    inv_r_ltrb_mu0: npt.NDArray[np.float64] = 1.0 / (r_ltrb * mu_0)
    results["PRESHOT"]["INV_R_L_MU0"] = inv_r_ltrb_mu0.astype(np.float64)

    lower_band, upper_band, perm_idx = compute_lup_bands(r, z)
    results["PRESHOT"]["LOWER_BAND"] = lower_band.astype(np.float64)
    results["PRESHOT"]["UPPER_BAND"] = upper_band.astype(np.float64)
    results["PRESHOT"]["PERM_IDX"] = perm_idx.astype(np.int32)

    # Greens with the boundary points
    g_ltrb: npt.NDArray[np.float64] = greens_with_boundary_points(equilibrium)
    results["PRESHOT"]["GREENS"]["LTRB"] = g_ltrb

    # Sometimes important sensors are broken, mainly Rogowski coils which measure current in
    # passive plates. As a work around we can use the nearby flux loop voltage (V = I * R) as
    # a replacement. This section replaces the damaged "bad" sensors with working "good" sensors,
    # from `sensor_replacement.xml`: one `constraint` for each sensor to replace, with the sensors
    # to use instead, `replacements`, and their `coefficients`
    sensors_pcs_should_read: list[str] = copy.deepcopy(constraint_names)
    sensor_replacements: KeyedList[typing.Any] | None = None
    if settings_xml.sensor_replacement is not None:
        sensor_replacements = settings_xml.sensor_replacement.constraint
    if sensor_replacements is not None:
        # Remove the sensors that are being replaced
        for sensor_replacement in sensor_replacements:
            if sensor_replacement.name in sensors_pcs_should_read:
                sensors_pcs_should_read.remove(sensor_replacement.name)

        # Add the sensors that are replacing the removed sensors
        for sensor_replacement in sensor_replacements:
            for sensor_replacement_name in sensor_replacement.replacements:
                # Don't double add sensor names
                if sensor_replacement_name not in sensors_pcs_should_read:
                    sensors_pcs_should_read.append(sensor_replacement_name)

        # Construct a matrix where:
        # `sensors_rtgsfit_wants = sensor_replacement_matrix * sensors_pcs_should_read`
        sensor_replacement_matrix: npt.NDArray[np.float64] = np.zeros((len(constraint_names), len(sensors_pcs_should_read)), dtype=np.float64)
        n_constraint_name: int = len(constraint_names)
        for i_constraint_name in range(n_constraint_name):
            constraint_name: str = constraint_names[i_constraint_name]
            # If the sensor is being replaced, only use the replacement coefficients
            if sensor_replacements.contains_key(constraint_name):
                sensor_replacement = sensor_replacements[constraint_name]
                n_replacements: int = len(sensor_replacement.replacements)
                for i_replacement in range(n_replacements):
                    i_pcs_sensor: int = sensors_pcs_should_read.index(sensor_replacement.replacements[i_replacement])
                    sensor_replacement_matrix[i_constraint_name, i_pcs_sensor] = sensor_replacement.coefficients[i_replacement]
            elif constraint_name in sensors_pcs_should_read:
                # Sensor is not being replaced, set identity
                i_pcs_sensor = sensors_pcs_should_read.index(constraint_name)
                sensor_replacement_matrix[i_constraint_name, i_pcs_sensor] = 1.0
    else:
        # No sensor replacement, so the matrix is just the identity matrix
        sensor_replacement_matrix = np.eye(len(constraint_names), len(sensors_pcs_should_read), dtype=np.float64)

    results["PRESHOT"]["SENS_NAMES"] = np.array(sensors_pcs_should_read)
    results["PRESHOT"]["SENS_REP_MAT"] = sensor_replacement_matrix.flatten()
    results["PRESHOT"]["N_SENS_PCS"] = np.int32(len(sensors_pcs_should_read))

    # Save IVC geometry data. The pf_passive IDS describes each filament as a parallelogram from one corner (`oblique`); its centre is that
    # corner plus half of each of the two sides which meet there, and its radial width and vertical height are those sides' extents
    pf_passive_loop_names: list[str] = [str(name) for name in pf_passive.get(pf_passive_paths.loop[:].name)]
    i_ivc_loop: int = pf_passive_loop_names.index("IVC")
    oblique_r: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_ivc_loop].element[:].geometry.oblique.r)  # [metre]
    oblique_z: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_ivc_loop].element[:].geometry.oblique.z)  # [metre]
    oblique_length_alpha: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_ivc_loop].element[:].geometry.oblique.length_alpha)  # [metre]
    oblique_length_beta: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_ivc_loop].element[:].geometry.oblique.length_beta)  # [metre]
    oblique_alpha: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_ivc_loop].element[:].geometry.oblique.alpha)  # [radian]
    oblique_beta: npt.NDArray[np.float64] = pf_passive.get(pf_passive_paths.loop[i_ivc_loop].element[:].geometry.oblique.beta)  # [radian]
    side_alpha_r: npt.NDArray[np.float64] = oblique_length_alpha * np.cos(oblique_alpha)  # [metre]
    side_alpha_z: npt.NDArray[np.float64] = oblique_length_alpha * np.sin(oblique_alpha)  # [metre]
    side_beta_r: npt.NDArray[np.float64] = -oblique_length_beta * np.sin(oblique_beta)  # [metre]
    side_beta_z: npt.NDArray[np.float64] = oblique_length_beta * np.cos(oblique_beta)  # [metre]
    results["PASSIVES"]["IVC"]["GEOMETRY"]["R"] = oblique_r + 0.5 * (side_alpha_r + side_beta_r)
    results["PASSIVES"]["IVC"]["GEOMETRY"]["Z"] = oblique_z + 0.5 * (side_alpha_z + side_beta_z)
    results["PASSIVES"]["IVC"]["GEOMETRY"]["D_R"] = side_alpha_r
    results["PASSIVES"]["IVC"]["GEOMETRY"]["D_Z"] = side_beta_z
    results["PASSIVES"]["IVC"]["GEOMETRY"]["AREA"] = side_alpha_r * side_beta_z

    # The IVC's eigenmodes, the current distribution of each of its degrees of freedom
    i_ivc_pf_passive_current: int = pf_passive_current_names.index("IVC")
    ivc_dof_names: list[str] = [
        str(name) for name in equilibrium.get(equilibrium_paths.time_slice[0].constraints.pf_passive_current[i_ivc_pf_passive_current].dof[:].name)
    ]
    n_eigs: int = len(ivc_dof_names)
    current_dofs_rows: list[npt.NDArray[np.float64]] = []
    for eig_num in range(n_eigs):
        current_dofs_rows.append(
            equilibrium.get(equilibrium_paths.time_slice[0].constraints.pf_passive_current[i_ivc_pf_passive_current].dof[eig_num].current_distribution)
        )
    results["PASSIVES"]["IVC"]["GEOMETRY"]["CURRENT_DOFS"] = np.array(current_dofs_rows)  # shape = [n_eigs, n_segs]

    # Create coef names list and save it
    coef_names: list[str] = ["pls0", "pls1", "pls2"]
    for i_passive in passive_order_greens:
        for dof_name in passives_dof_names[i_passive]:
            if dof_name == "constant_current_density":
                coef_names.append(passive_names[i_passive])
            elif dof_name.startswith("eig_"):
                coef_names.append(dof_name)
            else:
                raise ValueError(f"Unknown DoF name: {dof_name}")
    results["PRESHOT"]["COEF_NAMES"] = np.array(coef_names)

    # create meas_names list and save it
    meas_names: list[str] = []
    for i_flux_loop in range(n_flux_loop):
        if flux_loops_to_include[i_flux_loop]:
            meas_names.append(flux_loop_names[i_flux_loop])
    for i_bp_probe in range(n_bp_probe):
        if bp_probes_to_include[i_bp_probe]:
            meas_names.append(bp_probe_names[i_bp_probe])
    # Every Rogowski coil RTGSFit reads, whether or not it is fitted, as before
    meas_names.extend(ROGOWSKI_COIL_NAMES_RTGSFIT_ORDER)
    for i_passive in passive_order_greens:
        n_reg_local = passives_regularisations[i_passive].shape[0]
        for i_reg in range(n_reg_local):
            meas_names.append(f"{passive_names[i_passive]}_reg_{i_reg}")
    results["PRESHOT"]["MEAS_NAMES"] = np.array(meas_names)

    self.results = results
