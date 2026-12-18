"""
The edge pressure, `p(psi_norm = 1)`, p''s constant of integration, is set by `pressure_edge` in `equilibrium/source_function_p_prime.xml`:
`free`, whether it is a free parameter of the fit, and `regularisation_weight`, the weight of the prior which pulls it towards zero.
"""

from pathlib import Path
from xml.etree import ElementTree

import pytest
import xmlschema
from diagnostic_and_simulation_base.xml_reader_and_writer import read_xml_settings_to_dataclasses
from diagnostic_and_simulation_base.xml_reader_and_writer import serialise_python_dataclass_to_imas_parameters_input
from gsfit.database_readers.empty_equilibrium_ids import empty_equilibrium_ids
from gsfit.settings_schema import XSD_DIRECTORY_PATH
from gsfit.settings_schema.python.gsfit_code_settings import GsfitCodeSettings
from gsfit_rs import GradShafranov
from gsfit_rs.imas import equilibrium_paths

SETTINGS_ROOT_PATH: Path = Path(__file__).resolve().parents[1] / "python" / "gsfit" / "settings"


def read_gsfit_code_settings(settings_directory_path: Path) -> GsfitCodeSettings:
    """Read a settings directory's `GSFIT_code_settings.xml`, and the XML files it links to, checking each against its XML schema"""

    settings: GsfitCodeSettings
    settings, _ = read_xml_settings_to_dataclasses(
        xml_file_path=settings_directory_path / "GSFIT_code_settings.xml",
        xsd_directory_path=XSD_DIRECTORY_PATH,
        settings_class=GsfitCodeSettings,
    )
    return settings


@pytest.mark.parametrize(
    "settings_directory_path",
    sorted(path for path in SETTINGS_ROOT_PATH.iterdir() if (path / "GSFIT_code_settings.xml").exists()),
    ids=lambda path: path.name,
)
def test_pressure_edge_settings_in_p_prime_file(settings_directory_path: Path) -> None:
    settings: GsfitCodeSettings = read_gsfit_code_settings(settings_directory_path)
    pressure_edge = settings.ids.equilibrium.source_function_p_prime.pressure_edge

    assert pressure_edge.free is False
    assert pressure_edge.regularisation_weight == 1.0e-4


@pytest.mark.parametrize(("free", "regularisation_weight"), [(True, 2.0e-4), (False, 3.0e-4)])
def test_equilibrium_reads_pressure_edge_from_p_prime_settings(free: bool, regularisation_weight: float) -> None:
    settings: GsfitCodeSettings = read_gsfit_code_settings(SETTINGS_ROOT_PATH / "default")
    pressure_edge = settings.ids.equilibrium.source_function_p_prime.pressure_edge
    pressure_edge.free = free
    pressure_edge.regularisation_weight = regularisation_weight

    equilibrium: GradShafranov = GradShafranov(
        serialise_python_dataclass_to_imas_parameters_input(settings=settings.ids.equilibrium, xsd_directory_path=XSD_DIRECTORY_PATH),
        empty_equilibrium_ids(settings.timeslices),
    )

    # The equilibrium records the settings it was built with in `code/parameters`
    parameters: ElementTree.Element = ElementTree.fromstring(equilibrium.get(equilibrium_paths.code.parameters))
    free_element: ElementTree.Element | None = parameters.find(".//source_function_p_prime/pressure_edge/free")
    regularisation_weight_element: ElementTree.Element | None = parameters.find(".//source_function_p_prime/pressure_edge/regularisation_weight")
    assert free_element is not None and free_element.text == str(free).lower()
    assert regularisation_weight_element is not None and regularisation_weight_element.text is not None
    assert float(regularisation_weight_element.text) == regularisation_weight


@pytest.mark.parametrize("free", [True, False])
@pytest.mark.parametrize("regularisation_weight", [0.0, -1.0e-4, float("nan"), float("inf"), -float("inf")])
def test_pressure_edge_rejects_invalid_weight(free: bool, regularisation_weight: float) -> None:
    # The XML schema requires a positive and finite weight, even when `free` is false and the weight is not used
    settings: GsfitCodeSettings = read_gsfit_code_settings(SETTINGS_ROOT_PATH / "default")
    pressure_edge = settings.ids.equilibrium.source_function_p_prime.pressure_edge
    pressure_edge.free = free
    pressure_edge.regularisation_weight = regularisation_weight

    with pytest.raises(xmlschema.XMLSchemaValidationError):
        serialise_python_dataclass_to_imas_parameters_input(settings=settings.ids.equilibrium, xsd_directory_path=XSD_DIRECTORY_PATH)
