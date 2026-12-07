import os
import time as time_py
import typing

import gsfit_rs
import numpy as np
from diagnostic_and_simulation_base import DiagnosticAndSimulationBase

from .database_readers import get_database_reader
from .database_writers import get_database_writer
from .settings_schema.python.gsfit_code_settings import GsfitCodeSettings

if typing.TYPE_CHECKING:
    from imas.ids_toplevel import IDSToplevel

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

    # Set by `write_results_to_database` when the `imas` database_writer is selected: the
    # populated IMAS `equilibrium` IDS. `None` for every other writer
    equilibrium_ids: "IDSToplevel | None" = None

    # TODO: move to DiagnosticAndSimulationBase
    def __getitem__(self, key: str) -> typing.Any:
        return self.results[key]

    # TODO: move to DiagnosticAndSimulationBase
    def print_keys(self) -> None:
        """
        Print the keys of the `self.results` nested dictionary, including subkeys.
        `self.results` is a 1:1 mapping to the MDSplus database structure.
        """

        self.results.print_keys()

    # TODO: move to DiagnosticAndSimulationBase
    def keys(self, search: str | None = None) -> typing.KeysView[str]:
        """
        Return the keys of the `self.results` nested dictionary, only the top level keys.
        `self.results` is a 1:1 mapping to the MDSplus database structure.
        """

        return self.results.keys()

    def run(self, **kwargs: typing.Any) -> None:
        """
        Run all components of GSFit
        (reading databases & initialisation, solving GS equation, and writing to data store).

        :param kwargs: Additional arguments to be passed to the database_reader. This is for FreeGS and FreeGNSKE

        This will perform the following steps:
        1. Start creating the MDSplus nodes, in a separate process
        2. Set the environment variables
        3. Setup the timeslices to reconstruct
        4. Read in all the machine settings and initalise the following Rust implementations:
            `equilibrium`, `pf_active`, `pf_passive`, `tf`, `wall` and `magnetics`,
            and the optional `pulse_schedule`
        5. Initialise the Greens functions
        6. Solve the GS equation
        7. Map the results to the MDSplus database structure and store in `self.results`
        8. Wait for the MDSplus nodes, then write the results into them

        Steps 1 and 8 are skipped unless a database_writer writes to MDSplus.
        """

        self.logger.info(f"Running Gsfit, for shot={self.pulseNo} run_name={self.run_name}")

        # Creating the MDSplus nodes needs nothing but the settings, which have already been read,
        # so start it now and let it run while we read the databases and solve the GS equation.
        # The settings are the user's to change up to this point, so the values in force now are
        # the ones the node creation is given; from here on they are fixed.
        # `write_results_to_database` waits for it, and checks that it worked, before writing
        if self.writes_to_mdsplus():
            self.logger.info("Creating the MDSplus nodes in a separate process")
            self.start_mds_node_creation(workflows=self.get_workflow_names())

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

    def writes_to_mdsplus(self) -> bool:
        """
        Whether this run will write to MDSplus at all.

        `write_to_mds` is the user's switch, but nothing is written to MDSplus unless at least one
        database_writer writes to MDSplus; e.g. `imas` builds an IMAS `equilibrium` IDS and `geqdsk`
        writes files instead. Asking this rather than `write_to_mds` keeps the MDSplus node creation,
        which starts before anything else in `run`, in step with the writing that happens at the end.
        """

        database_writer_methods = self.settings_xml.database_writer.method
        any_mdsplus_database_writer = False
        for database_writer_method in database_writer_methods:
            if get_database_writer(database_writer_method).writes_to_mdsplus:
                any_mdsplus_database_writer = True

        return self.write_to_mds and any_mdsplus_database_writer

    def write_results_to_database(self) -> None:
        """
        Write the results to the database:
        1. Results are collected from the Rust objects and stored in `self.results`, which is
           similar to a nested dictionary, and has a 1:1 mapping to the MDSplus database structure.
        2. We wait for the MDSplus nodes, which `run` started creating in a separate process, and
           check that the creation did not fail. If `run` was not used, the nodes are created here.
        3. The results are then written to MDSplus.

        Only the database_writers which write to MDSplus do 2 and 3. The `imas` database_writer
        returns an IMAS `equilibrium` IDS, which is kept on `self.equilibrium_ids` for the caller
        to use, the `geqdsk` database_writer writes G EQDSK files, and the `log_file` database_writer
        writes the log, of every message logged before it is called, to a text file.
        """

        # Map the results to the database structure.
        # For the MDSplus writers `self.results` is a 1:1 mapping to MDSplus
        database_writer_methods = self.settings_xml.database_writer.method
        for database_writer_method in database_writer_methods:
            database_writer = get_database_writer(database_writer_method)
            if database_writer_method != "imas":
                database_writer.map_results_to_database(self)
            else:
                self.equilibrium_ids = database_writer.map_results_to_database(self)
                self.logger.info("IMAS IDS populated; access it via `self.equilibrium_ids`")

            # Do the writing to MDSplus
            if database_writer.writes_to_mdsplus and self.write_to_mds:
                self.logger.info(f"pulseNo = {self.pulseNo} pulseNo_write = {self.pulseNo_write} run_name = {self.run_name}")
                # The nodes must exist, and must have been created without error, before we write into them
                self.wait_for_mds_node_creation(workflows=self.get_workflow_names())

                self.logger.info("Writing to database")
                self._write_data_to_mds()
                if database_writer_method == "tokamak_energy_mdsplus_new":
                    from .database_writers.tokamak_energy_mdsplus_new.create_mdsplus_links import create_mdsplus_links

                    create_mdsplus_links(pulseNo_write=self.pulseNo_write, run_name=self.run_name, tree_name=self.analysis_name)

    def get_workflow_names(self) -> list[str]:
        """
        The names of the input codes which will be stored under `INPUT.WORKFLOW`,
        for example `["elmag", "mag", "psu2coil"]`.

        Which codes these are depends on the `database_reader`, and whether they are stored at all
        depends on the `database_writer`s, so every selected `database_writer` is asked. The answer
        comes from the settings alone, which means the `INPUT.WORKFLOW` MDSplus nodes can be
        created before GSFit has read any data.
        """

        workflow_names: list[str] = []
        database_writer_methods = self.settings_xml.database_writer.method
        for database_writer_method in database_writer_methods:
            database_writer = get_database_writer(database_writer_method)
            for workflow_name in database_writer.get_workflow_names(self):
                if workflow_name not in workflow_names:
                    workflow_names.append(workflow_name)

        return workflow_names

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
