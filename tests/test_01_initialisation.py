from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit.settings_schema import XSD_DIRECTORY_PATH
from gsfit.settings_schema.python.pf_active.pf_active import PfActiveSettings
from gsfit_rs.dd_support import ParametersInput
from gsfit_rs.imas import PfActive
from gsfit_rs.imas import pf_active_paths


def test_01_initialisation() -> None:
    settings_xml: ParametersInput = serialise_python_dataclass_to_imas_parameters_input(
        settings=PfActiveSettings(),
        xsd_directory_path=XSD_DIRECTORY_PATH,
    )
    pf_active_ids: PfActive = PfActive()
    pf_active_ids.set(pf_active_paths.code.parameters, settings_xml.parameters_value)
    print(pf_active_ids)
