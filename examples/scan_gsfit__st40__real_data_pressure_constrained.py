# Note, this example will only run inside Tokamak Energy's network
#
# Scan: pressure-constrained GSFit for ST40, scanning the settings of the fit.
#
# Everything this scan needs lives inside GSFit and is driven by settings:
#   * Pressure constraints: made from the Thomson scattering by `database_readers/st40_mdsplus_with_digital_filter/setup_core_profiles.py`,
#     which reads it into the `core_profiles` IDS
#   * Good time-slices:     where the `BAD_MA` flag in the PPTS tree is false, read by `get_good_pressure_sensor_times`
#   * p' regularisations:   built from `regularisation_builder`, as `make_cubic_spline_regularisations` is true in
#                           `equilibrium/source_function_p_prime.xml`
#
# So a scan is just a list of settings changes.

import time
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from gsfit import Gsfit
from gsfit.database_readers.st40_mdsplus_with_digital_filter.setup_core_profiles import get_good_pressure_sensor_times
from gsfit.settings_schema.python.equilibrium.constraints_diamagnetic_flux import DiamagneticFlux
from gsfit.settings_schema.python.equilibrium.equilibrium import EquilibriumSettings
from gsfit.settings_schema.python.equilibrium.source_function_p_prime import BoundaryCondition
from gsfit.settings_schema.python.equilibrium.source_function_p_prime import SourceFunctionPPrime
from gsfit.settings_schema.python.equilibrium.source_function_p_prime import TensionedCubicBSpline
from gsfit.settings_schema.python.workflow import Workflow


@dataclass(frozen=True, kw_only=True)
class ScanConfig:
    """
    One run of the scan.

    :param run_name: The MDSplus run to write to
    :param run_description: Help string for the MDSplus run
    :param use_pressure: Whether to fit the pressure constraints
    :param use_dialoop: Whether to fit the diamagnetic flux, from the diamagnetic loop
    :param regularisation_scale: Multiplies the "second derivative = 0" regularisation rows of p' [dimensionless]
    :param right_boundary_condition: p' at psi_n = 1: "free" (unconstrained) or "dirichlet" (p' = 0)
    """

    run_name: str
    run_description: str
    use_pressure: bool
    use_dialoop: bool
    regularisation_scale: float  # [dimensionless]
    right_boundary_condition: BoundaryCondition


script_start_time: float = time.perf_counter()

# -- Pulse numbers -------------------------------------------------------------
pulse_num = 14_685
pulse_num_write = pulse_num + 52_000_000
# The PPTS run whose `BAD_MA` flag picks the good time-slices, which the pressure constraints are also made at
ppts_run_name = "BEST"
psu2coil_run_name = "RUN05"

# -- Scan configurations -------------------------------------------------------
scan_configs: list[ScanConfig] = [
    ScanConfig(
        run_name="SCAN04_01",
        run_description="Magnetics only, no pressure constraints.",
        use_pressure=False,
        use_dialoop=False,
        regularisation_scale=1e-6,
        right_boundary_condition="free",
    ),
    ScanConfig(
        run_name="SCAN04_02",
        run_description="Pressure constrained, high regs (x1e-6), free BC.",
        use_pressure=True,
        use_dialoop=False,
        regularisation_scale=1e-6,
        right_boundary_condition="free",
    ),
    ScanConfig(
        run_name="SCAN04_03",
        run_description="Pressure constrained, high regs (x1e-6), Dirichlet BC.",
        use_pressure=True,
        use_dialoop=False,
        regularisation_scale=1e-6,
        right_boundary_condition="dirichlet",
    ),
    ScanConfig(
        run_name="SCAN04_04",
        run_description="Pressure constrained, low regs (x1e-7), free BC.",
        use_pressure=True,
        use_dialoop=False,
        regularisation_scale=1e-7,
        right_boundary_condition="free",
    ),
    ScanConfig(
        run_name="SCAN04_05",
        run_description="Pressure constrained, high regs (x1e-6), free BC, with diamagnetic loop.",
        use_pressure=True,
        use_dialoop=True,
        regularisation_scale=1e-6,
        right_boundary_condition="free",
    ),
]

# The good time-slices are the same for every run of the scan, so they are read once
good_times: npt.NDArray[np.float64] = get_good_pressure_sensor_times(ppts_pulseNo=pulse_num, ppts_run_name=ppts_run_name)  # [second]

# -- Run scan ------------------------------------------------------------------
n_configs: int = len(scan_configs)
for i_config in range(n_configs):
    config: ScanConfig = scan_configs[i_config]
    print(f"\n{'=' * 60}")
    print(f"Running config {i_config + 1}/{n_configs}: {config.run_name}")
    print(f"  {config.run_description}")
    print(f"{'=' * 60}\n")

    config_start_time: float = time.perf_counter()

    gsfit_controller: Gsfit = Gsfit(
        pulseNo=pulse_num,
        run_name=config.run_name,
        run_description=config.run_description,
        write_to_mds=True,
        pulseNo_write=pulse_num_write,
    )
    equilibrium_settings: EquilibriumSettings = gsfit_controller.settings_xml.ids.equilibrium

    # Reconstruct only the time-slices where the pressure sensors are good (PPTS `BAD_MA` flag)
    gsfit_controller.settings_xml.timeslices.method = "user_defined"
    gsfit_controller.settings_xml.timeslices.user_defined = good_times.tolist()  # [second]

    # Every IDS's settings link to the same `workflow.xml`, so changing a tree's run here changes it for all of them
    workflow: Workflow | None = gsfit_controller.settings_xml.ids.pf_active.workflow
    assert workflow is not None
    workflow.tree["PSU2COIL"].run_name = psu2coil_run_name
    workflow.tree["PPTS"].run_name = ppts_run_name

    # Turn the pressure constraints (Thomson scattering) on / off
    equilibrium_settings.constraints.pressure.include = config.use_pressure

    # Turn the diamagnetic loop on / off
    diamagnetic_flux: DiamagneticFlux | None = equilibrium_settings.constraints.diamagnetic_flux
    assert diamagnetic_flux is not None
    diamagnetic_flux.include = config.use_dialoop

    if config.use_pressure:
        # Use a tensioned cubic B-spline for p', with regularisations built from settings
        p_prime_settings: SourceFunctionPPrime = equilibrium_settings.source_function_p_prime
        p_prime_settings.method = "tensioned_cubic_b_spline"
        tensioned_cubic_b_spline: TensionedCubicBSpline | None = p_prime_settings.tensioned_cubic_b_spline
        assert tensioned_cubic_b_spline is not None and tensioned_cubic_b_spline.regularisation_builder is not None
        tensioned_cubic_b_spline.regularisation_builder.regularisation_scale = config.regularisation_scale
        tensioned_cubic_b_spline.regularisation_builder.right_boundary_condition = config.right_boundary_condition

    # Run all of GSFit (read data & initialise, solve the Grad-Shafranov equation, and write the results)
    gsfit_controller.run()

    config_elapsed_time: float = time.perf_counter() - config_start_time
    print(f"[TIMING] {config.run_name} total: {config_elapsed_time:.3f} s")

total_elapsed_time: float = time.perf_counter() - script_start_time
print(f"\n[TIMING] Total scan runtime: {total_elapsed_time:.3f} s")
