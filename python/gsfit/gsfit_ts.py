import typing

import numpy as np
import numpy.typing as npt

from .database_readers.st40_mdsplus_with_digital_filter.setup_core_profiles import get_good_pressure_sensor_times
from .gsfit import Gsfit
from .settings_schema.python.core_profiles.core_profiles import CoreProfilesSettings
from .settings_schema.python.database_writer import TokamakEnergyMdsplusNew
from .settings_schema.python.equilibrium.equilibrium import EquilibriumSettings
from .settings_schema.python.workflow import WorkflowTree


class Gsfit_Ts(Gsfit):
    """Pressure-constrained ("Thomson scattering") GSFit, writing to the ``GSFIT_TS`` tree.

    This configures the simple EFIT-polynomial pressure workflow:
      1. only reconstruct time-slices where the pressure (TS) sensors are "good",
      2. turn the pressure (Thomson scattering) sensors on, and
      3. use the EFIT polynomial for p', with either fixed or free edge pressure.

    The "good" time-slices are those where the `BAD_MA` flag in ST40's PPTS tree is false. `run` reads them, and reconstructs them as
    `user_defined` times, so the settings record the exact times reconstructed. They are read by `run`, rather than when constructing, so
    that constructing reads no database, and the PPTS run read is the one in the settings when `run` is called.

    It also writes the results to the ``GSFIT_TS`` MDSplus tree rather than the default ``GSFIT`` tree, by setting the script of the
    ``tokamak_energy_mdsplus_new`` database writer, ``database_writer/tokamak_energy_mdsplus_new/script_name``, and names its logger
    ``GSFIT_TS``, with ``analysis_name``.
    """

    PRESSURE_EDGE_FREE: bool

    def __init__(
        self,
        pulseNo: int,
        run_name: str,
        run_description: str = "Pressure-constrained (Thomson scattering) GSFit",
        write_to_mds: bool = True,
        pulseNo_write: int | None = None,
        link_run_to_best: bool = False,
    ) -> None:
        super().__init__(
            pulseNo=pulseNo,
            run_name=run_name,
            run_description=run_description,
            write_to_mds=write_to_mds,
            pulseNo_write=pulseNo_write,
            analysis_name="GSFIT_TS",
            link_run_to_best=link_run_to_best,
        )

        equilibrium_settings: EquilibriumSettings = self.settings_xml.ids.equilibrium
        # 1. Only reconstruct the time-slices where the pressure (TS) sensors are "good".
        #    `run` reads them from the PPTS tree; until then there are none
        equilibrium_settings.timeslices.method = "user_defined"
        equilibrium_settings.timeslices.user_defined = []  # [second]
        # 2. Turn on the pressure (Thomson scattering) sensors.
        equilibrium_settings.constraints.pressure.include = True
        # 3. Use the EFIT polynomial for p' and select the edge-pressure constraint.
        equilibrium_settings.source_function_p_prime.method = "efit_polynomial"
        equilibrium_settings.source_function_p_prime.pressure_edge.free = self.PRESSURE_EDGE_FREE
        # 4. Write to the `GSFIT_TS` tree, rather than `GSFIT`
        self.settings_xml.database_writer.tokamak_energy_mdsplus_new = TokamakEnergyMdsplusNew(script_name="GSFIT_TS")

    def run(self, **kwargs: typing.Any) -> None:
        """
        Read the times at which the pressure (Thomson scattering) sensors are "good", then run all components of GSFit at those times.

        :param kwargs: Passed on to `Gsfit.run`
        """

        self.set_times_to_good_pressure_sensor_times()
        super().run(**kwargs)

    def set_times_to_good_pressure_sensor_times(self) -> None:
        """
        Set the times to reconstruct, `timeslices.user_defined`, to the times at which the pressure (Thomson scattering) sensors are "good",
        where the `BAD_MA` flag in the PPTS tree is false.

        The PPTS run, and its pulse, are those in the `workflow.xml` which `core_profiles.xml` links to: the same PPTS run which the
        pressure constraints are made from.

        **This method is specific to ST40's experimental MDSplus database.**
        """

        core_profiles_settings: CoreProfilesSettings | None = self.settings_xml.ids.core_profiles
        if core_profiles_settings is None or core_profiles_settings.workflow is None or not core_profiles_settings.workflow.tree.contains_key("PPTS"):
            raise ValueError(
                "`Gsfit_Ts` reconstructs the time-slices where the pressure sensors are good, which are read from the PPTS tree, so "
                "`GSFIT_code_settings.xml` must link a `core_profiles.xml`, which links a `workflow.xml` holding the PPTS `tree`"
            )
        ppts_settings: WorkflowTree = core_profiles_settings.workflow.tree["PPTS"]

        # A nil `pulseNo` reads the pulse being reconstructed
        if ppts_settings.pulseNo is None:
            ppts_pulseNo: int = self.pulseNo
        else:
            ppts_pulseNo = ppts_settings.pulseNo

        good_times: npt.NDArray[np.float64] = get_good_pressure_sensor_times(ppts_pulseNo=ppts_pulseNo, ppts_run_name=ppts_settings.run_name)  # [second]
        n_good_time: int = len(good_times)
        if n_good_time == 0:
            raise ValueError(
                f"The PPTS run {ppts_settings.run_name} of pulse {ppts_pulseNo} has no good time-slices, as `GLOBAL:BAD_MA` is true at every time, "
                "so there is nothing to reconstruct"
            )

        self.settings_xml.ids.equilibrium.timeslices.user_defined = good_times.tolist()  # [second]
        self.logger.info(msg=f"Reconstructing the {n_good_time} good time-slices of PPTS run {ppts_settings.run_name}, of pulse {ppts_pulseNo}")


class Gsfit_Ts_1(Gsfit_Ts):
    """Pressure-constrained GSFit with the edge pressure fixed to zero."""

    PRESSURE_EDGE_FREE = False


class Gsfit_Ts_2(Gsfit_Ts):
    """Pressure-constrained GSFit with a free edge pressure."""

    PRESSURE_EDGE_FREE = True
