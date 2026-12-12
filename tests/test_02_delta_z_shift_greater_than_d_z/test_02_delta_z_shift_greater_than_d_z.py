"""
Regression test:
A vertical-feedback shift larger than the grid cell height must not destroy the
magnetic axis.

Background
----------
GSFit stabilises the vertical instability using a Taylor series expansion of the poloidal flux:
    `psi_shifted = psi_unshifted + delta_z * d_psi_unshifted_d_z`

A bug has been reported that when the vertical-feedback shift is greater than the cell height:
    `delta_z > d_z`
causes the magnetic-axis O-point to not be found, ending the iteration with `NoMagneticAxisFound`.

This test uses data from a real ST40 experimental shot (12050), but to reproduce the bug we have
deliberately created a fine vertical grid (`d_z = 0.00625 m = 6.25 mm`).

The shot data is read from a mock of ST40's MDSplus database, with the `mock_st40_mdsplus`
database_reader, so the test needs no database, network, `st40_database` or `mdsthin`.
"""

import numpy as np
import numpy.typing as npt
import pytest
from gsfit import Gsfit
from gsfit.settings_schema.python.workflow import Workflow
from gsfit_rs.imas import equilibrium_paths


def test_02_delta_z_shift_greater_than_d_z() -> None:
    gsfit_controller = Gsfit(
        pulseNo=12050,
        run_name="TEST_DELTA_Z",
        run_description="delta_z vertical shift greater than cell height",
        settings_path="default",
        write_to_mds=False,
    )
    settings_xml = gsfit_controller.settings_xml

    # Read the mock of ST40's MDSplus database, so no database is needed.
    # The mock holds the runs which `workflow.xml` names, as `st40_mdsplus` reads them: the signals from before the digital filter, in MAG#BEST.
    # Every IDS's settings link to the same `workflow.xml`, so changing it here changes it for all of them
    settings_xml.database_reader.method = "mock_st40_mdsplus"
    workflow: Workflow | None = settings_xml.ids.magnetics.workflow
    assert workflow is not None
    workflow.tree["MAG"].run_name = "BEST"
    workflow.tree["PSU2COIL"].run_name = "RUN02"
    # The mock holds no diamagnetic flux, so there is no DIALOOP run to read, and no diamagnetic flux to fit
    workflow.tree.remove(workflow.tree["DIALOOP"])
    settings_xml.ids.equilibrium.constraints.diamagnetic_flux = None

    # Nothing is written: the results are read from `gsfit_controller`.
    # The MDSplus database writers need `mdsthin`, which CI does not install
    settings_xml.database_writer.method = []

    # Fine vertical grid so the first vertical-feedback step exceeds one cell height
    settings_xml.ids.equilibrium.grid.n_z = 321

    # Reconstruct only the single frozen time-slice
    settings_xml.ids.equilibrium.timeslices.method = "user_defined"
    settings_xml.ids.equilibrium.timeslices.user_defined = [130e-3]  # [second]

    # Run the reconstruction, which should converge
    # Note: The only way we know that the first iteration's vertical shift exceeds the cell height is by adding print statements
    # into the Rust code.
    # TODO: This test checks that the reconstruction works when `delta_z > d_z`, but we don't check this!
    # To fix this we need to add more instrumentation into the Rust code "observability".
    gsfit_controller.run()

    grid_z: npt.NDArray[np.float64] = gsfit_controller.equilibrium.get(equilibrium_paths.time_slice[0].profiles_2d[0].grid.dim2)  # [metre]
    d_z: float = float(grid_z[1] - grid_z[0])  # [metre]
    print(f"test_02_delta_z_shift_greater_than_d_z:  d_z = {d_z} m")
    grad_shafranov_deviation_value: float = gsfit_controller.equilibrium.get(equilibrium_paths.time_slice[0].convergence.grad_shafranov_deviation_value)
    mag_r: float = gsfit_controller.equilibrium.get(equilibrium_paths.time_slice[0].global_quantities.magnetic_axis.r)  # [metre]
    mag_z: float = gsfit_controller.equilibrium.get(equilibrium_paths.time_slice[0].global_quantities.magnetic_axis.z)  # [metre]

    assert np.isfinite(grad_shafranov_deviation_value), "GS reconstruction failed, should have converged"
    assert np.isfinite(mag_r) and np.isfinite(mag_z), "magnetic axis position is not finite"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "--capture=no", "--verbose"]))
