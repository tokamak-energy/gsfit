"""
The database writers selected in `database_writer/method`, made from the settings.

Each writer's module is imported only when the writer is selected, in `database_writers_from_settings`.
This allows GSFit to function without having every database writer's dependencies installed.
This is useful because not every institution will make their database interface public.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from dataclasses import field

from .interface import DatabaseWriterProtocol

if typing.TYPE_CHECKING:
    from ..settings_schema.python.database_writer import DatabaseWriter as DatabaseWriterSettings
    from .geqdsk import DatabaseWriterGeqdsk
    from .imas import DatabaseWriterIMAS
    from .log_file import DatabaseWriterLogFile
    from .rtgsfit_mdsplus import DatabaseWriterRTGSFitMDSplus
    from .tokamak_energy_mdsplus_new import DatabaseWriterTokamakEnergyMDSplusNew


@dataclass(kw_only=True)
class DatabaseWriters:
    """
    The database writers selected in `database_writer/method`, each with its own settings, holding what it writes, its `results`, e.g.
    `gsfit_controller.database_writers.imas.results` is the IMAS `equilibrium` IDS.
    A writer which is not selected is `None`.
    """

    tokamak_energy_mdsplus_new: DatabaseWriterTokamakEnergyMDSplusNew | None = None
    rtgsfit_mdsplus: DatabaseWriterRTGSFitMDSplus | None = None
    imas: DatabaseWriterIMAS | None = None
    geqdsk: DatabaseWriterGeqdsk | None = None
    log_file: DatabaseWriterLogFile | None = None

    # The writers above which are selected, in the order `database_writer/method` lists them, which is the order they write in
    selected: list[DatabaseWriterProtocol[typing.Any]] = field(default_factory=list, repr=False)


def database_writers_from_settings(settings: DatabaseWriterSettings) -> DatabaseWriters:
    """
    Make the database writers selected in `database_writer/method`, each with its own settings.

    :param settings: the settings of `database_writer.xml`
    """

    database_writers: DatabaseWriters = DatabaseWriters()
    for method in settings.method:
        match method:
            case "tokamak_energy_mdsplus_new":
                from .tokamak_energy_mdsplus_new import DatabaseWriterTokamakEnergyMDSplusNew

                database_writer_tokamak_energy_mdsplus_new = DatabaseWriterTokamakEnergyMDSplusNew(settings=settings.tokamak_energy_mdsplus_new)
                database_writers.tokamak_energy_mdsplus_new = database_writer_tokamak_energy_mdsplus_new
                database_writers.selected.append(database_writer_tokamak_energy_mdsplus_new)
            case "rtgsfit_mdsplus":
                from .rtgsfit_mdsplus import DatabaseWriterRTGSFitMDSplus

                database_writer_rtgsfit_mdsplus = DatabaseWriterRTGSFitMDSplus(settings=settings.rtgsfit_mdsplus)
                database_writers.rtgsfit_mdsplus = database_writer_rtgsfit_mdsplus
                database_writers.selected.append(database_writer_rtgsfit_mdsplus)
            case "imas":
                from .imas import DatabaseWriterIMAS

                database_writer_imas = DatabaseWriterIMAS()
                database_writers.imas = database_writer_imas
                database_writers.selected.append(database_writer_imas)
            case "geqdsk":
                from .geqdsk import DatabaseWriterGeqdsk

                database_writer_geqdsk = DatabaseWriterGeqdsk(settings=settings.geqdsk)
                database_writers.geqdsk = database_writer_geqdsk
                database_writers.selected.append(database_writer_geqdsk)
            case "log_file":
                from .log_file import DatabaseWriterLogFile

                database_writer_log_file = DatabaseWriterLogFile(settings=settings.log_file)
                database_writers.log_file = database_writer_log_file
                database_writers.selected.append(database_writer_log_file)
            case _:
                raise ValueError(f'`database_writer/method` = "{method}" is not recognized')

    return database_writers
