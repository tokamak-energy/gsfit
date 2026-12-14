import os
import time as time_py
import typing

import gsfit_rs
import numpy as np
from diagnostic_and_simulation_base import DiagnosticAndSimulationBase

from .database_readers import get_database_reader
from .database_writers import DatabaseWriters
from .database_writers import database_writers_from_settings
from .settings_schema.python.gsfit_code_settings import GsfitCodeSettings

np.set_printoptions(linewidth=200)


class Gsfit(DiagnosticAndSimulationBase[GsfitCodeSettings]):
    """
    GSFit: Grad-Shafranov Fit

    Example usage:
    ```python
    # Note, this example will only run inside Tokamak Energy's network
    # This is a reproducton of `examples/example_01_st40_with_experimental_data.py`

    from gsfit import Gsfit

    pulseNo = 12050  # A real experimental shot
    pulseNo_write = pulseNo + 11_000_000  # Write to a "million" modelling pulse number

    gsfit_controller = Gsfit(
        pulseNo=pulseNo,
        run_name="TEST01",
        run_description="Test run",
        write_to_mds=True,
        pulseNo_write=pulseNo_write,
    )

    gsfit_controller.run()
    ```
    """

    # The dataclass which `GSFIT_code_settings.xml`, and the XML files it links to, are read into, as `self.settings_xml`
    settings_xml_class = GsfitCodeSettings

    equilibrium: gsfit_rs.Equilibrium
    pf_active: gsfit_rs.PfActive
    pf_passive: gsfit_rs.PfPassive
    tf: gsfit_rs.Tf
    wall: gsfit_rs.Wall

    # Optional: only built when the equilibrium fits pressure, from the `core_profiles.xml` which `GSFIT_code_settings.xml` links.
    # `None` otherwise
    core_profiles: gsfit_rs.CoreProfiles | None = None

    # Optional: only a `database_reader` which reads gap definitions builds one. `None` means
    # the equilibrium has no gaps
    pulse_schedule: gsfit_rs.PulseSchedule | None = None

    # The database writers selected in `database_writer/method`, made by `setup_database_writers`, which `run` calls first. Each holds what it
    # writes, its `results`, e.g. `database_writers.imas.results` is the IMAS `equilibrium` IDS, and
    # `database_writers.tokamak_energy_mdsplus_new.results["GLOBAL"]` the `GLOBAL` nodes of the GSFIT tree
    database_writers: DatabaseWriters

    def run(self, **kwargs: typing.Any) -> None:
        """
        Run all components of GSFit
        (reading databases & initialisation, solving GS equation, and writing to data store).

        :param kwargs: Additional arguments to be passed to the database_reader. This is for FreeGS and FreeGNSKE

        This will perform the following steps:
        1. Make the database writers, and let each prepare its database, `stage_1_prepare_database`, concurrently with the main algorithm, e.g. start
           creating its MDSplus nodes, in a separate process
        2. Set the environment variables
        3. Setup the timeslices to reconstruct
        4. Read in all the machine settings and initalise the following Rust implementations:
            `equilibrium`, `pf_active`, `pf_passive`, `tf`, `wall` and `magnetics`,
            and the optional `pulse_schedule`
        5. Initialise the Greens functions
        6. Solve the GS equation
        7. Each database writer maps the results into its own `results`, `stage_2_map_results_to_database`, and writes them, `stage_3_write_to_database`, e.g. into its
           MDSplus nodes
        """

        self.logger.info(f"Running Gsfit, for shot={self.pulseNo} run_name={self.run_name}")

        # The database writers need nothing but the settings, which have already been read, so they are made now, and the MDSplus nodes
        # are created while we read the databases and solve the GS equation.
        # The settings are the user's to change up to this point, so the values in force now are the ones the writers are given; from
        # here on they are fixed
        self.setup_database_writers()

        self.set_environment_variables()

        # Read in all the machine settings and initalise the following Rust implementations:
        # `equilibrium`, `pf_active`, `pf_passive`, `tf`, `wall` and `magnetics`,
        # and the optional `pulse_schedule`
        self.setup_objects(**kwargs)

        # Calculate the Greens functions for all permutations between current source objects and sensors.
        self.calculate_greens()

        # Solve the GS equation
        self.inverse_solver_rust()

        self.write_results_to_database()

    def setup_database_writers(self) -> None:
        """
        Make the database writers selected in `database_writer/method`, each with its own settings, as `self.database_writers`, and let each
        prepare its database, with `stage_1_prepare_database`, concurrently with the main algorithm, e.g. start creating its MDSplus nodes, in a
        separate process.

        `run` calls this first. Call it before `write_results_to_database` when not using `run`.
        """

        self.database_writers = database_writers_from_settings(self.settings_xml.database_writer)
        for database_writer in self.database_writers.selected:
            database_writer.stage_1_prepare_database(self)

    def write_results_to_database(self) -> None:
        """
        Each database writer, in the order `database_writer/method` lists them, maps the results from the Rust objects into its own `results`,
        with `stage_2_map_results_to_database`, then writes them to its own destination, with `stage_3_write_to_database`. E.g. the `tokamak_energy_mdsplus_new`
        writer writes its nodes into its MDSplus tree, the `geqdsk` writer writes G EQDSK files, and the `imas` writer keeps its IMAS
        `equilibrium` IDS as its `results`.

        The writers are those `setup_database_writers` made.
        """

        for database_writer in self.database_writers.selected:
            database_writer.stage_2_map_results_to_database(self)
            database_writer.stage_3_write_to_database(self)

    def set_environment_variables(self) -> None:
        """
        Set the system environment variables before running.
        Presently, this defines the numer of cores for the Rust code
        """

        # Set the number of cores (for Rayon, Rust's parallelisation library)
        n_rayon_threads: int = self.settings_xml.ids.equilibrium.numerics.RAYON_NUM_THREADS
        os.environ["RAYON_NUM_THREADS"] = str(n_rayon_threads)
        self.logger.info(msg=f"RAYON_NUM_THREADS = {n_rayon_threads}")

    def inverse_solver_rust(self) -> None:
        """
        Solve the "inverse" problem, i.e. reconstruction
        """

        # Extract objects from class
        equilibrium = self.equilibrium

        self.logger.info(msg="About to call: `gsfit_rs.solve_grad_shafranov`")
        # Note: the solution to the GS equation is stored inside `equilibrium`, which holds every constraint, including the isoflux,
        # isoflux boundary and stationary point constraints, which `copy_from_magnetics_ids` copied in from the Magnetics IDS
        tic = time_py.time()
        gsfit_rs.solve_grad_shafranov(equilibrium)
        toc = time_py.time()
        self.logger.info(msg=f"Finished: `gsfit_rs.solve_inverse_problem` time = {(toc - tic) * 1e3:,.2f}ms")

    def calculate_greens(self) -> None:
        """
        Calculates the Greens table for all permutations between current source objects and sensors.
        """

        # Get Rust classes out of self
        magnetics = self.magnetics
        pf_active = self.pf_active
        pf_passive = self.pf_passive
        equilibrium = self.equilibrium

        # Greens with the PF coils
        tic = time_py.time()
        equilibrium.greens_with_pf_active(pf_active)
        toc = time_py.time()
        self.logger.info(f"Finished Greens with the PF coils;  {(toc - tic) * 1e3:,.2f}ms")

        # Greens with the passive conductors the equilibrium fits, with the degrees of freedom `equilibrium.copy_from_pf_passive_ids` made
        tic = time_py.time()
        equilibrium.greens_with_pf_passive(pf_passive)
        toc = time_py.time()
        self.logger.info(f"Finished Greens with the passive conductors;  {(toc - tic) * 1e3:,.2f}ms")

        # Greens of the magnetic sensors, with the plasma, the PF coils and the passive conductors, and of the isoflux, isoflux boundary
        # and stationary point constraints, one for each time-slice, as their points can move. The PF coils and the passive conductors
        # are in the order of the Greens tables above, so these come after them
        tic = time_py.time()
        equilibrium.greens_with_magnetics(magnetics, pf_active, pf_passive)
        toc = time_py.time()
        self.logger.info(f"Finished Greens of the magnetic sensors;  {(toc - tic) * 1e3:,.2f}ms")

    def setup_objects(self, **kwargs: dict[str, typing.Any]) -> None:
        """
        Initialises the Rust objects needed to run the GSFit inverse solver:
        `equilibrium`, `pf_active`, `pf_passive`, `tf`, `wall` and `magnetics`,
        the optional `pulse_schedule`, which is `None` unless the `database_reader` implements `setup_pulse_schedule`, and the optional
        `core_profiles`, which is `None` unless the equilibrium fits pressure

        Different machines will use different data stores (e.g. MDSplus, or FreeGNSKE object).
        New readers for different devices / forward GS solvers can be added to:
        `python/gsfit/database_readers/__init__.py` and `python/gsfit/database_readers/<new_reader_name>`

        See: `gsfit/database_readers/interface.py` for a description of the interfaces.
        """

        # Get the database_reader
        database_reader_method = self.settings_xml.database_reader.method
        database_reader = get_database_reader(database_reader_method)
        settings_xml = self.settings_xml

        # `equilibrium` IDS
        tic = time_py.time()
        self.equilibrium = database_reader.setup_equilibrium(
            pulseNo=self.pulseNo,
            settings=settings_xml.ids.equilibrium,
            **kwargs,
        )
        toc = time_py.time()
        self.logger.info(msg=f"`equilibrium` initialised;  {(toc - tic) * 1e3:,.2f}ms")

        # `wall` IDS
        tic = time_py.time()
        self.wall = database_reader.setup_wall(
            pulseNo=self.pulseNo,
            settings=settings_xml.ids.wall,
            **kwargs,
        )
        self.equilibrium.copy_from_wall_ids(self.wall)
        toc = time_py.time()
        self.logger.info(msg=f"`wall` initialised;  {(toc - tic) * 1e3:,.2f}ms")

        # `tf` IDS
        tic = time_py.time()
        self.tf = database_reader.setup_tf(
            pulseNo=self.pulseNo,
            settings=settings_xml.ids.tf,
            **kwargs,
        )
        self.equilibrium.copy_from_tf_ids(self.tf)
        toc = time_py.time()
        self.logger.info(msg=f"`tf` initialised;  {(toc - tic) * 1e3:,.2f}ms")

        # `pulse_schedule` IDS, which is only read when `GSFIT_code_settings.xml` links a `pulse_schedule.xml`
        tic = time_py.time()
        self.pulse_schedule = None
        if settings_xml.ids.pulse_schedule is not None:
            self.pulse_schedule = database_reader.setup_pulse_schedule(
                pulseNo=self.pulseNo,
                settings=settings_xml.ids.pulse_schedule,
                **kwargs,
            )
        # A reader which reads no gap definitions returns `None`, and the equilibrium then has no gaps
        if self.pulse_schedule is not None:
            self.equilibrium.copy_from_pulse_schedule_ids(self.pulse_schedule)
        toc = time_py.time()
        self.logger.info(msg=f"`pulse_schedule` initialised;  {(toc - tic) * 1e3:,.2f}ms")

        # `pf_passive` IDS
        tic = time_py.time()
        self.pf_passive = database_reader.setup_pf_passive(
            pulseNo=self.pulseNo,
            settings=self.settings_xml.ids.pf_passive,
            **kwargs,
        )
        # The passive conductors the equilibrium's settings fit, with their degrees of freedom
        self.equilibrium.copy_from_pf_passive_ids(self.pf_passive)
        toc = time_py.time()
        self.logger.info(msg=f"`pf_passive` initialised;  {(toc - tic) * 1e3:,.2f}ms")

        # `pf_active` IDS
        tic = time_py.time()
        self.pf_active = database_reader.setup_pf_active(
            pulseNo=self.pulseNo,
            settings=self.settings_xml.ids.pf_active,
            **kwargs,
        )
        self.equilibrium.copy_from_pf_active_ids(self.pf_active)
        toc = time_py.time()
        self.logger.info(msg=f"`pf_active` initialised;  {(toc - tic) * 1e3:,.2f}ms")

        # `core_profiles` IDS, the kinetic profiles which the pressure constraints are made from. The pressure constraints are its only
        # use so far, so it is only read, e.g. the Thomson scattering, when the equilibrium fits pressure
        self.core_profiles = None
        if settings_xml.ids.equilibrium.constraints.pressure.include:
            tic = time_py.time()
            if settings_xml.ids.core_profiles is None:
                raise ValueError(
                    "`equilibrium/constraints_pressure.xml` includes pressure, which is made from the `core_profiles` IDS, so `GSFIT_code_settings.xml` "
                    "must link a `core_profiles.xml`"
                )
            self.core_profiles = database_reader.setup_core_profiles(
                pulseNo=self.pulseNo,
                settings=settings_xml.ids.core_profiles,
                **kwargs,
            )
            if self.core_profiles is None:
                raise ValueError(
                    f"`equilibrium/constraints_pressure.xml` includes pressure, which is made from the `core_profiles` IDS, but the "
                    f"`{database_reader_method}` database_reader does not read the kinetic profiles"
                )
            self.equilibrium.copy_from_core_profiles_ids(self.core_profiles)
            toc = time_py.time()
            self.logger.info(msg=f"`core_profiles` initialised;  {(toc - tic) * 1e3:,.2f}ms")

        # `magnetics` IDS: the magnetic sensors, and the constraints at points which can move, the isoflux, isoflux boundary and stationary
        # point constraints, custom keys. Each is copied onto the time-slices, interpolated onto their times, for those in the fit settings
        tic = time_py.time()
        self.magnetics = database_reader.setup_magnetics(
            pulseNo=self.pulseNo,
            settings=self.settings_xml.ids.magnetics,
            **kwargs,
        )
        self.equilibrium.copy_from_magnetics_ids(self.magnetics)
        toc = time_py.time()
        self.logger.info(msg=f"`magnetics` initialised;  {(toc - tic) * 1e3:,.2f}ms")
