from ..st40_mdsplus_with_digital_filter import DatabaseReader as St40MdsplusWithDigitalFilterDatabaseReader


class DatabaseReader(St40MdsplusWithDigitalFilterDatabaseReader):
    """
    ST40's experimental MDSplus database, reading MAG's magnetic signals **before** the digital filter:
    `BPPROBE.<probe>.B`, `FLOOP.<loop>.PSI` and `ROG.<coil>.I`, rather than the filtered `*_PROCESSED` signals, which only some MAG runs hold.
    For example MAG#BEST holds only the signals before the filter.

    Everything else is read as the `st40_mdsplus_with_digital_filter` reader reads it, which this reader inherits: see its `DatabaseReader`.
    The signals before and after the filter have the same units and timebase.

    See `python/gsfit/database_readers/interface.py` for the interface definitions.
    """

    # The MAG nodes holding each magnetic sensor's signal, below the sensor's own node, e.g. `BPPROBE.P101.B`
    bp_probe_field_node: str = "B"  # [tesla]
    flux_loop_flux_node: str = "PSI"  # [weber]
    rogowski_coil_current_node: str = "I"  # [ampere]
