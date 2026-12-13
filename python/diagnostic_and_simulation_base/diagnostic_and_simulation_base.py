import json
import logging
import sys
import typing
from pathlib import Path
from time import time as time_py

import f90nml

from . import version_storage
from .mdsplus_script import MdsplusScript
from .nested_dictionary import NestedDict
from .utility import logging as util_logging
from .utility.make_settings_from_xml_xsd import make_settings_from_xml_xsd
from .xml_reader_and_writer.read_to_python_dataclasses import read_xml_settings_to_dataclasses

# The dataclass which a code's *.xml settings are read into, e.g. GSFit's settings
SettingsXmlT = typing.TypeVar("SettingsXmlT")


class DiagnosticAndSimulationBase(typing.Generic[SettingsXmlT]):
    """Class for creating Diagnostic Analysis codes, such as: `Gas`, `Efit`, `Ppts`, `Zeff_pi`"""

    log_records: list[logging.LogRecord] = []

    # The dataclass to read `<code_name>_code_settings.xml`, and the XML files it links to, into, with one field per link.
    # Every code must set it, e.g. `class Gsfit(DiagnosticAndSimulationBase[GsfitCodeSettings])` with `settings_xml_class = GsfitCodeSettings`,
    # so that this package does not depend on any one code's settings
    settings_xml_class: type[SettingsXmlT] | None = None

    # The *.xml settings, read into `settings_xml_class` by `_load_settings_from_files`. They can be changed in Python until the analysis starts, e.g.
    # `gsfit_controller.settings_xml.ids.equilibrium.timeslices.method = "user_defined"`
    settings_xml: SettingsXmlT

    # The path of each *.xml file read into `settings_xml`, by where its settings are, e.g. `("ids", "wall")` for `settings_xml.ids.wall`;
    # see `read_xml_settings_to_dataclasses`. The dataclasses hold no file names, so this names the files when the settings are written to MDSplus
    settings_xml_file_paths: dict[tuple[str, ...], Path]

    # The XML schemas of the *.xml settings, as text, by their path relative to the code's `settings_schema/xsd/`, e.g. "wall/wall.xsd",
    # which are written to MDSplus with the settings
    settings_xsd: dict[str, str]

    @property
    def log_string(self) -> str:
        return util_logging.format_logs(self.log_records)

    def __init__(
        self,
        pulseNo: int,
        run_name: str,
        run_description: str = "Standard run with default settings",
        settings_path: str = "default",
        write_to_mds: bool = True,
        pulseNo_write: int | None = None,
        analysis_name: str | None = None,
        link_run_to_best: bool = False,
    ) -> None:
        """Class constructor

        :param pulseNo: pulse number
        :param run_name: run_name to save to MDSplus
        :param run_description: help string for MDSplus Tree
        :param settings_path: location where code inputs are stored
        :param write_to_mds: flag to turn on / off writing to MDSplus
        :param pulseNo_write: pulse number in which data is to be written, if different from the current pulse
        :param analysis_name: for example "EFITP" is analysis using the "EFIT code"
        :param link_run_to_best: BEST will be linked to the run
        """
        self.analysis_time_start = time_py()

        # The code's directory: the directory of the module which defines the code's class, e.g. `gsfit/` for `Gsfit`.
        # It holds the code's `settings/` and `settings_schema/xsd/`, and names the code
        module_file_path: str | None = sys.modules[type(self).__module__].__file__
        if module_file_path is None:
            raise FileNotFoundError(f"The module `{type(self).__module__}`, which defines `{type(self).__name__}`, has no file")
        self.code_directory_path: Path = Path(module_file_path).resolve().parent

        # code_name: the code's directory name in upper case, e.g. "GSFIT" or "BUXTON_PROKOPYSZYN".
        # Every settings directory's root *.xml file is `<code_name>_code_settings.xml`, e.g. `GSFIT_code_settings.xml`
        code_name = self.code_directory_path.name.upper()

        # analysis_name
        if analysis_name is None:
            analysis_name = code_name

        # Create a logger with the module name
        # Get the logging_level
        logging_level = util_logging.logger.getEffectiveLevel()

        # Create logger
        self.logger = logging.getLogger(analysis_name)
        # Don't propagate messages to the root logger; `mdsthin` uses the root logger and this avoids double logging
        self.logger.propagate = False
        # Set the logging level
        self.logger.setLevel(level=logging_level)

        # Check if the logger already has handlers to avoid adding duplicates
        if not self.logger.handlers:
            # Create and add handler to emit the logs to "stadnard out",
            # i.e. printing to the terminal (standard behaviour)
            handler_to_standard_out = logging.StreamHandler(sys.stdout)
            handler_to_standard_out.setFormatter(util_logging.CustomFormatter())
            self.logger.addHandler(handler_to_standard_out)

            # Create and add handler to emit the log "records" into `self.log_records`
            handler_to_list = util_logging.EmitLogToListHandler(self.log_records)
            self.logger.addHandler(handler_to_list)

        # `log_records` is a class-level list we "clear" it when a new instance is created
        self.log_records.clear()

        # Store inputs
        self.pulseNo = pulseNo
        self.code_name = code_name
        self.analysis_name = analysis_name
        self.run_name = run_name.upper()
        self.run_description = run_description
        self.write_to_mds = write_to_mds
        self.link_run_to_best = link_run_to_best

        # Determine which pulseNo to write to and store in class object
        if pulseNo_write is None:
            pulseNo_write = pulseNo
        self.pulseNo_write = pulseNo_write

        # Test if "settings_path" is a directory.
        # If directory doesn't exist, then treat it as the name of one of the code's settings directories, e.g. "default"
        if not (Path(settings_path).is_dir()):
            settings_path = str(self.code_directory_path / "settings" / settings_path)

        # Test if settings directory exists
        if not Path(settings_path).is_dir():
            raise FileNotFoundError("settings directory not found")

        # Store the resolved settings path
        self.settings_path = settings_path

        # Create empty settings dictionary
        self.settings = {}  # type: dict[str, typing.Any]

        self._load_settings_from_files()

    def __repr__(self) -> str:
        """Print to screen"""
        string_output = ""
        string_output += "╔═════════════════════════════════════════════════════════════════════════════╗\n"
        string_output += f"║ {f' <{self.__class__.__name__}>':<75} ║\n"
        string_output += f"║ {f' {version_storage.__version__}':<75} ║\n"
        string_output += f"║ {' ':<75} ║\n"
        string_output += f"║ {' pulseNo = ' + f'{self.pulseNo:_}':<75} ║\n"
        string_output += f"║ {' pulseNo_write = ' + f'{self.pulseNo_write:_}':<75} ║\n"
        string_output += f"║ {' run_name = ' + str(self.run_name):<75} ║\n"
        string_output += f"║ {' run_description = ' + str(self.run_description):<75} ║\n"
        string_output += f"║ {' settings_path = ...':<75} ║\n"
        return string_output

    def _load_settings_from_files(self) -> None:
        """Look in the "settings_path" directory and load all settings files.
        Will recursively load *.json and *.nml files.
        Will also read `<code_name>_code_settings.xml`, e.g. `GSFIT_code_settings.xml`, which every settings directory must have, and the *.xml files
        it links to, into `settings_xml_class`, stored as `self.settings_xml`, with the path of each *.xml file in
        `self.settings_xml_file_paths`, and the XML schemas, as text, in `self.settings_xsd`

        TODO: add *.csv reader #SUNDAR - is ths even needed?
        """

        settings_path = self.settings_path

        # Load *.json settings, including sub-directories
        for file in Path(settings_path).glob("**/*.json"):
            with open(file, "r") as file_id:
                step_name: str = f'Loading settings from: "{file.name}"'
                try:
                    relative_path = str(file.relative_to(settings_path))
                    self.settings[relative_path] = json.load(file_id)
                    self.logger.info(msg=step_name)
                except Exception as exception_obj:
                    self.logger.exception(msg=step_name)
                    raise exception_obj

        # Load *.nml (namelist) settings, including sub-directories
        for file in Path(settings_path).glob("**/*.nml"):
            with open(file, "r") as file_id:
                step_name = f"Loading settings from {file.name}"
                try:
                    relative_path = str(file.relative_to(settings_path))
                    self.settings[relative_path] = f90nml.read(file_id)
                    self.logger.info(msg=step_name)
                except Exception as exception_obj:
                    self.logger.exception(msg=step_name)
                    raise exception_obj

        # Load *.xml settings, which every settings directory must have.
        # `<code_name>_code_settings.xml` holds no settings itself: each element with an `href` links to the XML file which holds one group of them
        code_settings_path: Path = Path(settings_path) / f"{self.code_name}_code_settings.xml"
        if not code_settings_path.is_file():
            raise FileNotFoundError(f"Every settings directory of `{type(self).__name__}` must have {code_settings_path.name}: {code_settings_path}")
        if self.settings_xml_class is None:
            raise TypeError(f"`{type(self).__name__}` sets no `settings_xml_class`, so cannot read {code_settings_path}")

        # The XML schemas are part of the code, not of the settings, so the files are checked against what this version of the code reads
        xsd_directory_path: Path = self.code_directory_path / "settings_schema" / "xsd"

        step_name = f'Loading settings from: "{code_settings_path.name}", and the XML files it links to'

        self.settings_xml, self.settings_xml_file_paths = read_xml_settings_to_dataclasses(
            xml_file_path=code_settings_path,
            xsd_directory_path=xsd_directory_path,
            settings_class=self.settings_xml_class,
        )

        # Store the *.xsd files as text strings, by their path relative to `xsd_directory_path`, as `XSD_PATH` gives it; later these will get written into MDSplus
        self.settings_xsd = {}
        for xsd_file_path in sorted(xsd_directory_path.glob("**/*.xsd")):
            self.settings_xsd[xsd_file_path.relative_to(xsd_directory_path).as_posix()] = xsd_file_path.read_text(encoding="utf-8")

        self.logger.info(msg=step_name)

    def pulseNo_cal(self, script_name: str) -> int | None:
        """The calibration pulse number of an MDSplus script, taken from its MDSplus settings file, `<script_name>_mdsplus_settings.json`.

        :param script_name: the MDSplus script, e.g. "GSFIT"
        :return: `None` when the code has no MDSplus settings file for the script, or the file does not name a calibration pulse
        """

        mdsplus_settings_file: str = f"{script_name}_mdsplus_settings.json"
        pulseNo_cal: int | None
        if mdsplus_settings_file in self.settings:
            pulseNo_cal = self.settings[mdsplus_settings_file].get("calibration", {}).get("pulse", None)
        else:
            pulseNo_cal = None

        return pulseNo_cal

    def mdsplus_script(self, script_name: str, workflows: list[str]) -> MdsplusScript:
        """The run of an MDSplus script which this analysis writes, `run_name` of `pulseNo_write`, ready to create the nodes of and write.

        It takes the settings as they stand now; see `MdsplusScript`.

        :param script_name: the MDSplus script, e.g. "GSFIT", which sets the tree and the structure of the nodes in it
        :param workflows: names of the input codes to create the `INPUT.WORKFLOW` structure for, e.g. `["ELMAG", "MAG", "PSU2COIL"]`
        """

        return MdsplusScript(
            script_name=script_name,
            pulseNo_write=self.pulseNo_write,
            pulseNo_cal=self.pulseNo_cal(script_name),
            run_name=self.run_name,
            run_description=self.run_description,
            workflows=workflows,
            link_best=self.link_run_to_best,
            logger=self.logger,
        )

    def new_mdsplus_results(self) -> NestedDict:
        """A new results dictionary for an MDSplus script, a 1:1 mapping to its nodes, holding what every script stores:
        * `CODE_VERSION`: the version of the code, and where and by whom it was run
        * `INPUT.SETTINGS`: the *.xml settings, written from `self.settings_xml` so that any changes made in Python are included, and the
          *.xsd files they follow, as one string, `{"file_path.xml": "xml contents", "file_path.xsd": "xsd contents"}`
        """

        results: NestedDict = NestedDict()
        results["CODE_VERSION"]["COMPUTER"] = version_storage.__computer__
        results["CODE_VERSION"]["DATETIME"] = version_storage.__datetime__
        results["CODE_VERSION"]["GIT_ID"] = version_storage.__git_short_hash__
        results["CODE_VERSION"]["LIBRARY"] = version_storage.__python_library__
        results["CODE_VERSION"]["PYTHON"] = version_storage.__python__
        results["CODE_VERSION"]["USER"] = version_storage.__user__
        results["CODE_VERSION"]["VERSION"] = version_storage.__version__
        results["INPUT"]["SETTINGS"] = make_settings_from_xml_xsd(
            settings_xml=self.settings_xml,
            settings_xsd=self.settings_xsd,
            settings_xml_file_paths=self.settings_xml_file_paths,
        )

        return results

    def run_with_log(
        self,
        operator: typing.Callable[..., typing.Any],
        message: str | None,
        args: dict[typing.Any, typing.Any] | None = None,
    ) -> typing.Any:
        if message is None:
            step_name = ""
        else:
            step_name = message

        try:
            if args is None:
                ret_data = operator()
            else:
                ret_data = operator(**args)
            self.logger.info(msg=step_name)
            return ret_data
        except Exception as exception_obj:
            self.logger.exception(msg=step_name)
            raise exception_obj
