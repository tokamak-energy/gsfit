import typing

from gsfit_rs import GradShafranov
from gsfit_rs.imas import CoreProfiles
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import PfActive
from gsfit_rs.imas import PfPassive
from gsfit_rs.imas import Tf
from gsfit_rs.imas import Wall

from ..interface import DatabaseReaderProtocol
from .setup_core_profiles import setup_core_profiles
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

    The "database" is the FreeGS equilibria passed to `Gsfit.run`, as `freegs_eqs`, with their timebase, `time`.
    There are no gaps, so `setup_pulse_schedule` is the interface's default, which returns `None`.

    See `python/gsfit/database_readers/interface.py` for the interface definitions.
    """

    def setup_core_profiles(self, *args: typing.Any, **kwargs: typing.Any) -> CoreProfiles:
        return setup_core_profiles(self, *args, **kwargs)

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
