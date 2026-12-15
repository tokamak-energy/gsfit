import datetime
import logging
import typing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest
import xmlschema
from diagnostic_and_simulation_base.xml_reader_and_writer import read_xml_settings_to_dataclasses
from gsfit import Gsfit
from gsfit.database_writers.log_file import DatabaseWriterLogFile
from gsfit.settings_schema import XSD_DIRECTORY_PATH
from gsfit.settings_schema.python.database_writer import DatabaseWriter
from gsfit.settings_schema.python.database_writer import LogFile


def write_database_writer_xml(directory: Path, contents: str) -> Path:
    """Write a `database_writer.xml` holding `contents`, and return its path"""

    xml_file_path: Path = directory / "database_writer.xml"
    xml_file_path.write_text(f'<?xml version="1.0" encoding="UTF-8"?>\n<database_writer>\n{contents}\n</database_writer>\n')
    return xml_file_path


def make_gsfit_controller(log_string: str) -> Gsfit:
    """The parts of `Gsfit` which the `log_file` writer uses"""

    return typing.cast(
        Gsfit,
        SimpleNamespace(
            pulseNo=14928,
            logger=logging.getLogger("test_05_log_file_database_writer"),
            log_string=log_string,
        ),
    )


def test_log_file_settings_are_read(tmp_path: Path) -> None:
    xml_file_path: Path = write_database_writer_xml(
        tmp_path,
        "    <method>log_file</method>\n    <log_file>\n        <directory>~/gsfit_logs</directory>\n    </log_file>",
    )

    settings: DatabaseWriter
    settings, _ = read_xml_settings_to_dataclasses(xml_file_path=xml_file_path, xsd_directory_path=XSD_DIRECTORY_PATH, settings_class=DatabaseWriter)

    assert settings.method == ["log_file"]
    assert settings.log_file == LogFile(directory="~/gsfit_logs")


@pytest.mark.parametrize("directory", ["", " /tmp/gsfit_logs", "/tmp/gsfit_logs "])
def test_log_file_directory_must_be_a_path(tmp_path: Path, directory: str) -> None:
    xml_file_path: Path = write_database_writer_xml(
        tmp_path,
        f"    <method>log_file</method>\n    <log_file>\n        <directory>{directory}</directory>\n    </log_file>",
    )

    with pytest.raises(xmlschema.XMLSchemaValidationError):
        read_xml_settings_to_dataclasses(xml_file_path=xml_file_path, xsd_directory_path=XSD_DIRECTORY_PATH, settings_class=DatabaseWriter)


def test_log_file_writer_writes_then_appends(tmp_path: Path) -> None:
    log_directory_path: Path = tmp_path / "gsfit_logs"  # does not exist yet
    log_strings: list[str] = ["first run\nERROR in the first run", "second run"]

    # Both runs are in the same minute, so the second is added to the end of the first's file
    mock_datetime: MagicMock = MagicMock()
    mock_datetime.datetime.now.return_value = datetime.datetime(2026, 12, 7, 21, 9, 15)
    with patch("gsfit.database_writers.log_file.stage_2_map_results_to_database.datetime", mock_datetime):
        for log_string in log_strings:
            database_writer: DatabaseWriterLogFile = DatabaseWriterLogFile(settings=LogFile(directory=str(log_directory_path)))
            gsfit_controller: Gsfit = make_gsfit_controller(log_string)

            # Mapping takes the log, and chooses the file, without writing anything
            database_writer.stage_2_map_results_to_database(gsfit_controller)
            assert database_writer.results == log_string
            assert database_writer.file_path == log_directory_path / "gsfit_shot=14928_date=2026_12_07_time=21_09.log"

            database_writer.stage_3_write_to_database(gsfit_controller)

    log_file_paths: list[Path] = sorted(log_directory_path.iterdir())
    assert [log_file_path.name for log_file_path in log_file_paths] == ["gsfit_shot=14928_date=2026_12_07_time=21_09.log"]
    assert log_file_paths[0].read_text() == "first run\nERROR in the first run\nsecond run\n"


def test_log_file_writer_needs_its_settings() -> None:
    with pytest.raises(ValueError, match="database_writer/log_file"):
        DatabaseWriterLogFile(settings=None)
