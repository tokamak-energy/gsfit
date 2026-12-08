from .gsfit import Gsfit


class Gsfit_Ts(Gsfit):
    """Pressure-constrained ("Thomson scattering") GSFit, writing to the ``GSFIT_TS`` tree.

    This configures the simple EFIT-polynomial pressure workflow:
      1. only reconstruct time-slices where the pressure (TS) sensors are "good",
      2. turn the pressure (Thomson scattering) sensors on, and
      3. use the EFIT polynomial for p', with either fixed or free edge pressure.

    It also forces ``analysis_name="GSFIT_TS"`` so the results are written to the
    ``GSFIT_TS`` MDSplus tree rather than the default ``GSFIT`` tree (the tree name is
    derived from ``analysis_name`` in ``DiagnosticAndSimulationBase``).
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

        equilibrium_settings = self.settings_xml.ids.equilibrium
        # 1. Only reconstruct the time-slices where the pressure (TS) sensors are "good".
        equilibrium_settings.timeslices.method = "good_pressure_sensors"
        # 2. Turn on the pressure (Thomson scattering) sensors.
        equilibrium_settings.constraints.pressure.include = True
        # 3. Use the EFIT polynomial for p' and select the edge-pressure constraint.
        equilibrium_settings.source_function_p_prime.method = "efit_polynomial"
        equilibrium_settings.source_function_p_prime.pressure_edge.free = self.PRESSURE_EDGE_FREE


class Gsfit_Ts_1(Gsfit_Ts):
    """Pressure-constrained GSFit with the edge pressure fixed to zero."""

    PRESSURE_EDGE_FREE = False


class Gsfit_Ts_2(Gsfit_Ts):
    """Pressure-constrained GSFit with a free edge pressure."""

    PRESSURE_EDGE_FREE = True
