"""
`Gsfit_Ts_1` and `Gsfit_Ts_2` are pressure-constrained GSFit: they read the `default` settings, then change them to fit the pressure (Thomson scattering) sensors,
with the EFIT polynomial for p', and write to the `GSFIT_TS` tree.
`Gsfit_Ts_1` fixes the edge pressure to zero, and `Gsfit_Ts_2` makes it a free parameter of the fit.
"""

import pytest
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit import Gsfit_Ts
from gsfit import Gsfit_Ts_1
from gsfit import Gsfit_Ts_2
from gsfit.settings_schema import XSD_DIRECTORY_PATH


@pytest.mark.parametrize(("gsfit_ts_class", "pressure_edge_free"), [(Gsfit_Ts_1, False), (Gsfit_Ts_2, True)], ids=["Gsfit_Ts_1", "Gsfit_Ts_2"])
def test_gsfit_ts_classes_configure_efit_and_edge_pressure(gsfit_ts_class: type[Gsfit_Ts], pressure_edge_free: bool) -> None:
    # Constructing the controller only reads the settings: nothing is read from, or written to, a database
    gsfit_controller: Gsfit_Ts = gsfit_ts_class(
        pulseNo=12345,
        run_name="RUN01",
        write_to_mds=False,
    )

    # The `tokamak_energy_mdsplus_new` writer's script decides which MDSplus tree the results are written to
    settings_tokamak_energy_mdsplus_new = gsfit_controller.settings_xml.database_writer.tokamak_energy_mdsplus_new
    assert settings_tokamak_energy_mdsplus_new is not None
    assert settings_tokamak_energy_mdsplus_new.script_name == "GSFIT_TS"

    # The times are the good time-slices of the PPTS tree, which `run` reads; until then there are none
    assert gsfit_controller.settings_xml.timeslices.method == "user_defined"
    assert gsfit_controller.settings_xml.timeslices.user_defined == []

    # Check the settings are for pressure-constrained
    equilibrium_settings = gsfit_controller.settings_xml.ids.equilibrium
    assert equilibrium_settings.constraints.pressure.include is True
    assert equilibrium_settings.source_function_p_prime.method == "efit_polynomial"
    assert equilibrium_settings.source_function_p_prime.pressure_edge.free is pressure_edge_free

    # The changed settings must still be valid against the XML schema
    serialise_python_dataclass_to_imas_parameters_input(settings=gsfit_controller.settings_xml.timeslices, xsd_directory_path=XSD_DIRECTORY_PATH)
    serialise_python_dataclass_to_imas_parameters_input(settings=equilibrium_settings, xsd_directory_path=XSD_DIRECTORY_PATH)
    serialise_python_dataclass_to_imas_parameters_input(settings=gsfit_controller.settings_xml.database_writer, xsd_directory_path=XSD_DIRECTORY_PATH)
