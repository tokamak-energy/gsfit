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

    **This reader is for ST40 with synthetic measurements from an ASTRA run with a free boundary (SOPHIA)**, stored in the MDSplus tree `ASTRA`.
    Which run to read is the ASTRA `tree` of the `workflow.xml` which each IDS's settings link to: its `run_name`, e.g. "RUN12", and its `pulseNo`,
    nil for the pulse being reconstructed, e.g. 13013349. An ASTRA run with a fixed boundary has no synthetic measurements to read.
    The pressure constraints are ASTRA's total pressure at the Thomson scattering channels of the pulse ASTRA's run models, whose positions are
    read from the TS `tree`: set its `pulseNo`, e.g. 13349.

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
