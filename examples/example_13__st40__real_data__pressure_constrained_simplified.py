# Note, this example will only run inside Tokamak Energy's network
#
# Example 13: pressure-constrained GSFit for ST40, using the `Gsfit_Ts_1` class.
#
# This reproduces `scan_gsfit__st40__real_data_pressure_constrained.py` and
# `example_10__st40__real_data__pressure_constrained.ipynb`, but almost all of the boiler-plate now lives
# inside GSFit:
#   * The pressure constraints are made from the Thomson scattering (TS), which
#     `database_readers/st40_mdsplus_with_digital_filter/setup_core_profiles.py` reads into the `core_profiles` IDS.
#   * `Gsfit_Ts_1` turns the pressure constraints on, and reconstructs only the "good" time-slices,
#     where the `BAD_MA` flag in the PPTS tree is false. Its `run()` reads them, from the PPTS run in `workflow.xml`.
#   * The tensioned cubic B-spline's regularisations are built from `regularisation_builder`, because
#     `make_cubic_spline_regularisations` is true in `equilibrium/source_function_p_prime.xml`.
#
# So this example is now just a choice of class, one settings change, and `run()`.

from gsfit import Gsfit_Ts_1

pulse_num = 14_685  # A real experimental shot
pulse_num_write = pulse_num + 52_000_000  # Write to a "million" modelling pulse number

# Construct the GSFit object (uses the "default" settings, i.e. the `st40_mdsplus_with_digital_filter` reader).
# `Gsfit_Ts_1` writes to the `GSFIT_TS` tree, fits the pressure, and fixes the edge pressure to zero
gsfit_controller = Gsfit_Ts_1(
    pulseNo=pulse_num,
    run_name="EX13",
    run_description="Pressure constrained GSFit using the simplified settings-driven workflow.",
    write_to_mds=True,
    pulseNo_write=pulse_num_write,
)

# `Gsfit_Ts_1` uses the EFIT polynomial for p'. Use a tensioned cubic B-spline instead.
# The settings can be changed until `run()` is called
gsfit_controller.settings_xml.ids.equilibrium.source_function_p_prime.method = "tensioned_cubic_b_spline"

# Run all of GSFit (read the good time-slices, read data & initialise, solve the Grad-Shafranov equation, and write the results).
gsfit_controller.run()
