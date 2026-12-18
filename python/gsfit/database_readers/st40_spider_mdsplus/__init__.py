import typing

from gsfit_rs import GradShafranov
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import PfActive
from gsfit_rs.imas import PfPassive
from gsfit_rs.imas import Tf
from gsfit_rs.imas import Wall

from ..interface import DatabaseReaderProtocol
from .setup_equilibrium import setup_equilibrium
from .setup_magnetics import setup_magnetics
from .setup_pf_active import setup_pf_active
from .setup_pf_passive import setup_pf_passive
from .setup_tf import setup_tf
from .setup_wall import setup_wall


class DatabaseReader(DatabaseReaderProtocol):
    """
    This class inherits from the DatabaseReaderProtocol, which defines the inputs and outputs to the class methods.
    The methods in this class are used to initialise the Rust implementations.
    Here we are binding the methods to the class.

    **This reader is for ST40 with synthetic measurements from a SPIDER run**, stored in the MDSplus tree `SPIDER`.
    It reads three trees, each from the `workflow.xml` which each IDS's settings link to, with its `run_name`, e.g. "RUN4", and its `pulseNo`, nil
    for the pulse being reconstructed:
    * SPIDER: the synthetic measurements of the magnetic sensors, the PF coils' power supply currents, and the toroidal field. Read for magnetics,
      pf_active and tf. The PF coils' geometry is SPIDER's `EFIT/coil.dat`, kept in `spider_coils.py`;
    * MAG: the magnetic sensors' geometry. Read for magnetics;
    * ELMAG: the passive structures and the limiter. Read for pf_passive and wall. The in-vessel coil's filaments are read from the top of
      ELMAG's tree at a fixed pulse; see `setup_pf_passive.py`.
    SPIDER's runs are stored at modelling pulses, e.g. 13013321, which have no MAG or ELMAG trees, so the MAG and ELMAG `tree`s need a `pulseNo`.

    See `python/gsfit/database_readers/interface.py` for the interface definitions.
    """

    def setup_equilibrium(self, *args: typing.Any, **kwargs: typing.Any) -> GradShafranov:
        return setup_equilibrium(self, *args, **kwargs)

    def setup_magnetics(self, *args: typing.Any, **kwargs: typing.Any) -> Magnetics:
        return setup_magnetics(self, *args, **kwargs)

    def setup_pf_active(self, *args: typing.Any, **kwargs: typing.Any) -> PfActive:
        return setup_pf_active(self, *args, **kwargs)

    def setup_pf_passive(self, *args: typing.Any, **kwargs: typing.Any) -> PfPassive:
        return setup_pf_passive(self, *args, **kwargs)

    def setup_tf(self, *args: typing.Any, **kwargs: typing.Any) -> Tf:
        return setup_tf(self, *args, **kwargs)

    def setup_wall(self, *args: typing.Any, **kwargs: typing.Any) -> Wall:
        return setup_wall(self, *args, **kwargs)
