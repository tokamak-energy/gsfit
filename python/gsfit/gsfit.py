import os
import time as time_py
import typing

import gsfit_rs
import gsfit_rs.imas
from diagnostic_and_simulation_base import DiagnosticAndSimulationBase

from .database_readers import get_database_reader
from .database_writers import DatabaseWriterProtocol
from .database_writers import get_database_writers
from .settings_schema.python.gsfit_code_settings import GsfitCodeSettings


class Gsfit(DiagnosticAndSimulationBase[GsfitCodeSettings]):
    """
    GSFit: Grad-Shafranov Fit

    Example usage:
    ```python
    # Note, this example will only run inside Tokamak Energy's network
    # This is a simplified version of `examples/example_01__st40__experimental_data__magnetics_only.py`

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

    equilibrium: gsfit_rs.GradShafranov
    # The pf_active IDS itself, as GSFit only reads its PF coils
    pf_active: gsfit_rs.imas.PfActive
    # The pf_passive IDS itself, as GSFit only reads its passive conductors
    pf_passive: gsfit_rs.imas.PfPassive
    # The tf IDS itself, as GSFit only reads its vacuum toroidal field
    tf: gsfit_rs.imas.Tf
    # The wall IDS itself, as GSFit only reads its limiter
    wall: gsfit_rs.imas.Wall
    # The magnetics IDS itself, as GSFit only reads the magnetic sensors, and the constraints at points which can move
    magnetics: gsfit_rs.imas.Magnetics

    # Optional: only built when the equilibrium fits pressure, from the `core_profiles.xml` which `GSFIT_code_settings.xml` links.
    # `None` otherwise
    core_profiles: gsfit_rs.imas.CoreProfiles | None = None

    # Optional: only a `database_reader` which reads gap definitions builds one. `None` means
    # the equilibrium has no gaps. The pulse_schedule IDS itself, as GSFit only reads its gaps
    pulse_schedule: gsfit_rs.imas.PulseSchedule | None = None

    # The database writers selected in `database_writer/method`, in the order they are listed, made at the start of `run`.
    # Each holds what it writes, its `results`, e.g. the `imas` writer's is the IMAS `equilibrium` IDS
    database_writers: list[DatabaseWriterProtocol[typing.Any]]

    def run(self, **kwargs: typing.Any) -> None:
        """
        Run all components of GSFit
        (reading databases & initialisation, solving GS equation, and writing to data store).

        :param kwargs: Additional arguments to be passed to the database_reader. This is for FreeGS and FreeGSNKE

        This will perform the following steps:
        1. Set the environment variables, e.g. the number of CPU cores the Rust code uses
        2. Make the database writers selected in `database_writer/method`, and let each prepare its database, `stage_1_prepare_database`.
           E.g. the MDSplus writers start creating their nodes, in a separate process, which runs concurrently with steps 3 to 5
        3. Read the data, with the `database_reader`, and initialise the following Rust implementations:
            `equilibrium`, with the time-slices to reconstruct, `pf_active`, `pf_passive`, `tf`, `wall` and `magnetics`,
            and the optional `pulse_schedule` and `core_profiles`
        4. Calculate the Greens tables
        5. Solve the GS equation
        6. Each database writer, in the order `database_writer/method` lists them, maps the results into its own `results`,
           `stage_2_map_results_to_database`, and writes them, `stage_3_write_to_database`, e.g. into its MDSplus nodes
        """

        # Start logging
        self.logger.info(f"Running Gsfit, for shot={self.pulseNo} run_name={self.run_name}")

        # Set the environment variables: e.g. number of CPU cores to use
        self.set_environment_variables()

        # Load the correct database_writers, note there can be multiple writers
        self.database_writers = get_database_writers(self.settings_xml.database_writer)

        # Start preparing the database for each writer.
        # MDSplus takes a long time to create new nodes, so this runs concurrently with the main Rust equilibrium reconstruction algorithm
        for database_writer in self.database_writers:
            database_writer.stage_1_prepare_database(self)

        # Read the data, with the `database_reader`, and initialise the following IDS's:
        # `equilibrium`, `pf_active`, `pf_passive`, `tf`, `wall` and `magnetics`.
        # Optionally: `pulse_schedule` and `core_profiles`
        self.setup_objects(**kwargs)

        # Calculate the Greens functions for all permutations between current source objects and sensors.
        self.calculate_greens()

        # Solve the GS equation
        self.logger.info(msg="About to call: `gsfit_rs.solve_grad_shafranov`")
        tic: float = time_py.time()
        gsfit_rs.solve_grad_shafranov(self.equilibrium)
        toc: float = time_py.time()
        self.logger.info(msg=f"Finished: `gsfit_rs.solve_grad_shafranov` time = {(toc - tic) * 1e3:,.2f}ms")

        # Loop over each database_writer and map the results into its own format, then write to database
        for database_writer in self.database_writers:
            database_writer.stage_2_map_results_to_database(self)
            database_writer.stage_3_write_to_database(self)

    def set_environment_variables(self) -> None:
        """
        Set the system environment variables before running anything.
        Presently, this defines the number of cores for the Rust code
        """

        # Set the number of cores (for Rayon, Rust's parallelisation library)
        n_rayon_threads: int = self.settings_xml.ids.equilibrium.numerics.RAYON_NUM_THREADS
        os.environ["RAYON_NUM_THREADS"] = str(n_rayon_threads)
        self.logger.info(msg=f"RAYON_NUM_THREADS = {n_rayon_threads}")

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
            timeslices=settings_xml.timeslices,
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
