"""
The database writers, which write GSFit's results, e.g. to an MDSplus tree, as an IMAS IDS, or to files. See `interface.py`.

Each writer's module is imported only when the writer is selected, in `get_database_writers`.
This allows GSFit to function without having every database writer's dependencies installed.
This is useful because not every institution will make their database interface public.
"""

import typing

from ..settings_schema.python.database_writer import DatabaseWriter as DatabaseWriterSettings
from .interface import DatabaseWriterProtocol

__all__ = ["DatabaseWriterProtocol", "get_database_writers"]


def get_database_writers(settings: DatabaseWriterSettings) -> list[DatabaseWriterProtocol[typing.Any]]:
    """
    Make the database writers selected in `database_writer/method`, each with its own settings.

    :param settings: the settings of `database_writer.xml`
    :return: the writers, in the order `database_writer/method` lists them, which is the order they write in
    """

    database_writers: list[DatabaseWriterProtocol[typing.Any]] = []
    for method in settings.method:
        match method:
            case "tokamak_energy_mdsplus_new":
                from .tokamak_energy_mdsplus_new import DatabaseWriterTokamakEnergyMDSplusNew

                database_writers.append(DatabaseWriterTokamakEnergyMDSplusNew(settings=settings.tokamak_energy_mdsplus_new))
            case "rtgsfit_mdsplus":
                from .rtgsfit_mdsplus import DatabaseWriterRTGSFitMDSplus

                database_writers.append(DatabaseWriterRTGSFitMDSplus(settings=settings.rtgsfit_mdsplus))
            case "imas":
                from .imas import DatabaseWriterIMAS

                database_writers.append(DatabaseWriterIMAS())
            case "geqdsk":
                from .geqdsk import DatabaseWriterGeqdsk

                database_writers.append(DatabaseWriterGeqdsk(settings=settings.geqdsk))
            case "log_file":
                from .log_file import DatabaseWriterLogFile

                database_writers.append(DatabaseWriterLogFile(settings=settings.log_file))
            case _:
                raise ValueError(f'`database_writer/method` = "{method}" is not recognized')

    return database_writers
