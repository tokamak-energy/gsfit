from typing import TypeVar

import numpy as np
import numpy.typing as npt

from .dd_support import ParametersInput
from .imas import CircuitEquationsResults
from .imas import CoreProfiles as CoreProfilesIds
from .imas import CoreSources as CoreSourcesIds
from .imas import Equilibrium as EquilibriumIds
from .imas import GreensTables
from .imas import Magnetics as MagneticsIds
from .imas import Path
from .imas import PfActive as PfActiveIds
from .imas import PfPassive as PfPassiveIds
from .imas import PulseSchedule as PulseScheduleIds
from .imas import Tf as TfIds
from .imas import Wall as WallIds

_T = TypeVar("_T")

def solve_grad_shafranov(
    equilibrium: GradShafranov,
) -> None:
    """
    :param equilibrium: GradShafranov object, note this is mutated and contains the solution. Its Equilibrium IDS supplies the limiter,
        the vacuum toroidal field, the PF coil currents, the passive loops' regularisations and any gaps, so
        `GradShafranov.copy_from_wall_ids`, `GradShafranov.copy_from_tf_ids`, `GradShafranov.copy_from_pf_active_ids` and
        `GradShafranov.copy_from_pf_passive_ids` have to have been called first. `GradShafranov.copy_from_pulse_schedule_ids` is optional:
        without it the equilibrium has no gaps.
        The passive loops have to be the ones the Greens tables, `greens_tables/grid/pf_passive`, were calculated with, by
        `GradShafranov.greens_with_pf_passive`.
        The fitted passive degrees of freedom are written to every time-slice's `passive_dof_values`, in the order of `greens_tables/grid/pf_passive`.
        The magnetic sensors fitted are those whose fit settings, the equilibrium settings' `constraints`, include them, with their measurements,
        which `GradShafranov.copy_from_magnetics_ids` copied in, their `time_slice(itime)/constraints/<sensor>(i1)/weight` and `.../expected_value`,
        a custom key, and their Greens tables, which `GradShafranov.greens_with_magnetics` calculated. Each is weighted by `weight / expected_value`.
        When the equilibrium settings' `constraints/pressure` include pressure, the pressure constraints fitted are those of
        `time_slice(itime)/constraints/pressure(i1)` whose `measured` is finite, which `GradShafranov.copy_from_core_profiles_ids` made, with
        their `weight` and `expected_value`; their `reconstructed`, `position/psi` and `chi_squared` are written by the post-processor.
        The constraints at points which can move, `time_slice(itime)/constraints/isoflux(i1)`, `.../isoflux_boundary(i1)` and
        `.../stationary_point(i1)`, custom keys, are fitted where their fit settings include them and their points are known, with their
        points, which `GradShafranov.copy_from_magnetics_ids` copied in from the Magnetics IDS, and their Greens tables, one for each
        time-slice, which `GradShafranov.greens_with_magnetics` calculated; their `reconstructed` and `chi_squared` are written by the
        post-processor
    :raises ValueError: Before anything is solved, when an input the solver needs is missing from the Equilibrium IDS or does not match the
        Greens tables: the vacuum toroidal field, the limiter, the PF coil currents, the passive loops, the pressure constraints when the fit
        settings include pressure, a magnetic sensor's measurement or Greens tables, the diamagnetic flux when its fit settings include it, the
        points or Greens tables of an isoflux, isoflux boundary or stationary point constraint, or the grid, `profiles_2d(0)/grid`

    The times to reconstruct are read from `equilibrium`, which was built with one equilibrium
    time-slice per time.
    """
    ...

class CircuitEquations:
    """The circuit equations of the PF coils and the passive conductors: the currents which flow in them over time.

    Each PF coil's current is prescribed, unless the coil has a voltage, `pf_active/coil(i1)/voltage`, in which case its current is
    simulated. Each element of each passive conductor, `pf_passive/loop(i1)/element(i2)`, is a circuit of its own, whose eddy current is
    simulated. The plasma is not included yet.

    The circuit model is made once, when this is constructed: the self and mutual inductances, from the Greens functions, and the
    resistances. `solve` then integrates the circuit equations over time, as often as wanted, and keeps the currents in its results,
    read with `get` and a path from `gsfit_rs.imas.circuit_equations_results_paths`. The pf_active and pf_passive IDSs it is made from
    are not changed, so the simulated currents are kept apart from the measured ones.
    """

    def __new__(
        cls,
        pf_active: PfActiveIds,
        pf_passive: PfPassiveIds,
        conductor_model: str,
        n_elliptic: int | None = None,
        n_thin_ring: int | None = None,
        n_multipole: int | None = None,
        relative_tolerance: float | None = None,
        n_subdivision_max: int | None = None,
    ) -> CircuitEquations:
        """
        Make the circuit model of the PF coils and the passive conductors: their self and mutual inductances, and their resistances.

        :param pf_active: The pf_active IDS, `gsfit_rs.imas.PfActive`: the PF coils, each with its current prescribed, or its voltage when
            it has one (`coil(i1)/voltage`)
        :param pf_passive: The pf_passive IDS, `gsfit_rs.imas.PfPassive`: the passive conductors, whose filaments, `loop(i1)/element(i2)`,
            carry eddy currents
        :param conductor_model: How each conductor is modelled when the mutual inductances are calculated, as
            `equilibrium_settings/numerics/greens/conductor_model` says for the equilibrium: `point` or `finite_size`
        :param n_elliptic: The finite size conductors' series, as `equilibrium_settings/numerics/greens/finite_size/n_elliptic` says for the
            equilibrium; needed for `finite_size` only
        :param n_thin_ring: As `equilibrium_settings/numerics/greens/finite_size/n_thin_ring`; needed for `finite_size` only
        :param n_multipole: As `equilibrium_settings/numerics/greens/finite_size/n_multipole`; needed for `finite_size` only
        :param relative_tolerance: As `equilibrium_settings/numerics/greens/finite_size/relative_tolerance`, greater than 0 and at most 1;
            needed for `finite_size` only [dimensionless]
        :param n_subdivision_max: As `equilibrium_settings/numerics/greens/finite_size/n_subdivision_max`; needed for `finite_size` only
        :raises ValueError: When `conductor_model` is not recognized, or is `finite_size` without its orders and accuracy, when
            `relative_tolerance` is not greater than 0 and at most 1, when the PF coils or the passive conductors cannot be read, as for
            `GradShafranov.copy_from_pf_active_ids` and `GradShafranov.copy_from_pf_passive_ids`, or a passive conductor's resistivity is not
            positive, when a current prescribed PF coil's current has fewer than 2 times, or when the self and mutual inductances cannot be
            calculated
        """
        ...
    def solve(
        self,
        times_to_solve: npt.NDArray[np.float64],
        adaptive_time_stepping: bool,
    ) -> None:
        """
        Integrate the circuit equations from the first of `times_to_solve` to the last, starting with no current in the passive elements
        or the voltage prescribed PF coils, and keep the currents in the results, replacing any already there.

        The circuit equations are always integrated with adaptive time steps, which can be many, so `adaptive_time_stepping = False` is
        usually wanted.

        :param times_to_solve: Times to solve the circuit equations at, increasing [second]
        :param adaptive_time_stepping: Whether the currents are kept at the times the integration stepped to, rather than interpolated
            onto `times_to_solve`
        :raises ValueError: When `times_to_solve` has fewer than 2 times, or is not finite and increasing, when a current prescribed PF
            coil's current is not known over all of `times_to_solve`, or when the circuit equations cannot be integrated
        """
        ...
    def get(self, path: Path[_T]) -> _T:
        """Read the data at `path`, from `gsfit_rs.imas.circuit_equations_results_paths`, straight out of the results.

        The PF coils' currents are `pf_active(i1)/current`, and the passive conductors' elements' currents are
        `pf_passive(i1)/element_current`, shape = [n_element, n_time], each on `time`, and each found by its name, e.g.
        `get(circuit_equations_results_paths.pf_passive["IVC"].element_current)`.
        """
        ...
    @property
    def results(self) -> CircuitEquationsResults:
        """A copy of the results, read with `gsfit_rs.imas.circuit_equations_results_paths`, or for pickling.

        Read the data with `get` instead: this copies the results on every access.
        """
        ...

def greens_py(
    r: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    r_prime: npt.NDArray[np.float64],
    z_prime: npt.NDArray[np.float64],
    d_r: npt.NDArray[np.float64] | None = None,
    d_z: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """
    :param r: (by convention) Sensor radial positions, must be `> 0.0` [metre]
    :param z: (by convention) Sensor vertical positions [metre]
    :param r_prime: (by convention) Current source radial positions, must be `> 0.0` [metre]
    :param z_prime: (by convention) Current source vertical positions [metre]
    :param d_r: (optional) Radial widths [metre]
    :param d_z: (optional) Vertical heights [metre]

    Note: the inputs are symmetrical
    """
    ...

def greens_d_psi_d_r(
    r: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    r_prime: npt.NDArray[np.float64],
    z_prime: npt.NDArray[np.float64],
    d_r: npt.NDArray[np.float64],
    d_z: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    First derivative of the Green's function with respect to `r`.

    :param r: (by convention) Sensor radial positions [metre]
    :param z: (by convention) Sensor vertical positions [metre]
    :param r_prime: (by convention) Current source radial positions [metre]
    :param z_prime: (by convention) Current source vertical positions [metre]
    :param d_r: Radial widths [metre]
    :param d_z: Vertical heights [metre]
    """
    ...

def greens_d_psi_d_z(
    r: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    r_prime: npt.NDArray[np.float64],
    z_prime: npt.NDArray[np.float64],
    d_r: npt.NDArray[np.float64],
    d_z: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    First derivative of the Green's function with respect to `z`.

    :param r: (by convention) Sensor radial positions [metre]
    :param z: (by convention) Sensor vertical positions [metre]
    :param r_prime: (by convention) Current source radial positions [metre]
    :param z_prime: (by convention) Current source vertical positions [metre]
    :param d_r: Radial widths [metre]
    :param d_z: Vertical heights [metre]
    """
    ...

def greens_d2_psi_d_r2(
    r: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    r_prime: npt.NDArray[np.float64],
    z_prime: npt.NDArray[np.float64],
    d_r: npt.NDArray[np.float64],
    d_z: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Second derivative of the Green's function with respect to `r`.

    When a sensor coincides with a current source, the source's `d_r` and `d_z`
    are used to evaluate the analytic self-term
    (see `documentation/jump_condition_dbr_dz.md`).

    :param r: (by convention) Sensor radial positions [metre]
    :param z: (by convention) Sensor vertical positions [metre]
    :param r_prime: (by convention) Current source radial positions [metre]
    :param z_prime: (by convention) Current source vertical positions [metre]
    :param d_r: Radial widths [metre]
    :param d_z: Vertical heights [metre]
    """
    ...

def greens_d2_psi_d_r_d_z(
    r: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    r_prime: npt.NDArray[np.float64],
    z_prime: npt.NDArray[np.float64],
    d_r: npt.NDArray[np.float64],
    d_z: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Mixed second derivative of the Green's function with respect to `r` and `z`.

    :param r: (by convention) Sensor radial positions [metre]
    :param z: (by convention) Sensor vertical positions [metre]
    :param r_prime: (by convention) Current source radial positions [metre]
    :param z_prime: (by convention) Current source vertical positions [metre]
    :param d_r: Radial widths [metre]
    :param d_z: Vertical heights [metre]
    """
    ...

def greens_d2_psi_d_z2(
    r: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    r_prime: npt.NDArray[np.float64],
    z_prime: npt.NDArray[np.float64],
    d_r: npt.NDArray[np.float64] | None = None,
    d_z: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """
    Second derivative of the Green's function with respect to `z`.

    When a sensor coincides with a current source, the source's `d_r` and `d_z`
    are used to evaluate the analytic self-term
    (see `documentation/jump_condition_dbr_dz.md`); if they are omitted the
    self-term is zero.

    :param r: (by convention) Sensor radial positions [metre]
    :param z: (by convention) Sensor vertical positions [metre]
    :param r_prime: (by convention) Current source radial positions [metre]
    :param z_prime: (by convention) Current source vertical positions [metre]
    :param d_r: (optional) Radial widths [metre]
    :param d_z: (optional) Vertical heights [metre]
    """
    ...

def greens_d3_psi_d_z3(
    r: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    r_prime: npt.NDArray[np.float64],
    z_prime: npt.NDArray[np.float64],
    d_r: npt.NDArray[np.float64] | None = None,
    d_z: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """
    Third derivative of the Green's function with respect to `z` three times.

    :param r: (by convention) Sensor radial positions [metre]
    :param z: (by convention) Sensor vertical positions [metre]
    :param r_prime: (by convention) Current source radial positions [metre]
    :param z_prime: (by convention) Current source vertical positions [metre]
    :param d_r: (optional) Radial widths [metre]
    :param d_z: (optional) Vertical heights [metre]
    """
    ...

def greens_d3_psi_d_r2_d_z(
    r: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    r_prime: npt.NDArray[np.float64],
    z_prime: npt.NDArray[np.float64],
    d_r: npt.NDArray[np.float64] | None = None,
    d_z: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """
    Third derivative of the Green's function with respect to `r` twice and `z`.

    Computed from the homogeneous Grad-Shafranov equation:
    `d3_psi_d_r2_d_z = d2_psi_d_r_d_z / r - d3_psi_d_z3`.

    :param r: (by convention) Sensor radial positions [metre]
    :param z: (by convention) Sensor vertical positions [metre]
    :param r_prime: (by convention) Current source radial positions [metre]
    :param z_prime: (by convention) Current source vertical positions [metre]
    :param d_r: (optional) Radial widths [metre]
    :param d_z: (optional) Vertical heights [metre]
    """
    ...

def greens_d3_psi_d_r_d_z2(
    r: npt.NDArray[np.float64],
    z: npt.NDArray[np.float64],
    r_prime: npt.NDArray[np.float64],
    z_prime: npt.NDArray[np.float64],
    d_r: npt.NDArray[np.float64] | None = None,
    d_z: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """
    Third derivative of the Green's function with respect to `r` and `z` twice.

    :param r: (by convention) Sensor radial positions [metre]
    :param z: (by convention) Sensor vertical positions [metre]
    :param r_prime: (by convention) Current source radial positions [metre]
    :param z_prime: (by convention) Current source vertical positions [metre]
    :param d_r: (optional) Radial widths [metre]
    :param d_z: (optional) Vertical heights [metre]
    """
    ...

class GradShafranov:
    """The free-boundary Grad-Shafranov equation, and its solution, the equilibrium, stored as an IMAS `equilibrium` IDS.

    It is built in the Equilibrium IDS the caller makes, `gsfit_rs.imas.Equilibrium`, with one `time_slice(itime)` for each time to
    reconstruct, holding its `time`, as which times to reconstruct is the caller's choice, e.g. from a database. Everything else is made from
    GSFit's settings: on each time-slice, the (R, Z) grid in `profiles_2d(0)`, `profiles_1d/psi_norm`, and the weight of each magnetic
    sensor in the settings, in `constraints/<sensor>(i1)/weight`. The Greens tables,
    which are GSFit's own, starting with those between the grid points, `greens_tables/grid/plasma`, and the p' and ff' source functions are
    held alongside the IDS.

    Read the IDS's data back through `get`, or `equilibrium_ids`, and a path from `gsfit_rs.imas.equilibrium_paths`. Read the Greens tables
    through `greens_tables`, a copy, and a path from `gsfit_rs.imas.greens_tables_paths`.

    The equilibrium is constructed with the settings it is built from. Rust validates them against the XML schema in
    `parameters_input`, and only their XML is kept: it is written to `equilibrium/code/parameters`. Rust also reads them into structs
    generated from the XML schema `equilibrium.xsd`, kept with the class rather than in the IDS, as the Equilibrium IDS can also be made by
    another code.
    """

    def __new__(cls, parameters_input: ParametersInput, equilibrium_ids: EquilibriumIds) -> GradShafranov:
        """
        Construct the equilibrium from GSFit's settings, in the Equilibrium IDS the caller made with the times to reconstruct.

        :param parameters_input: GSFit's settings, whose XML is `equilibrium.xml` with each file it links to written in its link's place, and
            whose schema is the XML schema it follows, as `serialise_python_dataclass_to_imas_parameters_input` writes them. Their XML is
            written to `equilibrium/code/parameters`
        :param equilibrium_ids: The Equilibrium IDS to fill: one time-slice for each time to reconstruct, holding its `time`, in increasing
            order, and none of what is made from the settings: `code/parameters`, and on each time-slice `profiles_2d`, `profiles_1d/psi_norm`,
            and the constraints which the fit settings make. It is copied: the `GradShafranov` fills and solves its own copy, which `get` and
            `equilibrium_ids` read, and `equilibrium_ids` itself is left as it was
        :raises ValueError: When there is no XML schema, when the XML does not follow it, when the XML cannot be read into the structs, as the
            XML schema is not the one they were generated from, when `equilibrium_ids` has no time-slices, a time which is not finite, times
            which do not increase, or already holds what is made from the settings, or when the settings cannot make an equilibrium, e.g. a
            radial grid which goes negative
        """
        ...
    def copy_from_wall_ids(self, wall: WallIds) -> None:
        """
        Copy the limiter from the wall IDS into the Equilibrium IDS.

        Copies `wall/description_2d(0)/limiter/unit(i)` into `equilibrium/limiter/unit(i)`, in the same order, so `unit(0)` is
        still the vacuum vessel contour. The solver and the post-processor read the limiter from the Equilibrium IDS, so this has
        to be called before `solve_grad_shafranov`.

        Any limiter already in the Equilibrium IDS is replaced, so calling this twice does not repeat the units.

        :param wall: The wall IDS, `gsfit_rs.imas.Wall`, holding the limiter, as a database reader's `setup_wall` makes it
        :raises ValueError: When the wall has no `description_2d`, or no limiter units, or a unit's outline is empty or does not
            have one `z` for each `r`
        """
        ...
    def copy_from_tf_ids(self, tf: TfIds) -> None:
        """
        Copy the vacuum toroidal field from the tf IDS into the Equilibrium IDS.

        Fills `equilibrium/vacuum_toroidal_field/r0` from `tf/r0`, and `equilibrium/vacuum_toroidal_field/b0` from
        `tf/b_field_phi_vacuum_r`. That is on the experimental timebase, so it is interpolated onto the reconstruction times, the
        times of the time-slices `GradShafranov` was built with, and divided by `r0`. The solver and the post-processor read the vacuum
        toroidal field from the Equilibrium IDS, so this has to be called before `solve_grad_shafranov`.

        `tf/b_field_phi_vacuum_r` is the vacuum poloidal-current function `f_vac = R0 * B_phi0 = mu_0 * i_rod / (2 * pi)`, so the rod
        current is not stored separately: `solve_grad_shafranov` recovers it as `i_rod = 2 * pi * f_vac / mu_0`. It is signed: positive
        means counter-clockwise viewed from above.

        Any vacuum toroidal field already in the Equilibrium IDS is replaced.

        :param tf: The tf IDS, `gsfit_rs.imas.Tf`, as a database reader's `setup_tf` makes it
        :raises ValueError: When `tf/r0` is not a positive major radius, when `tf/b_field_phi_vacuum_r` is unset, does not have one
            `data` for each `time`, or has fewer than 2 points, or when it cannot be interpolated onto the reconstruction times, e.g.
            because its timebase does not cover them
        """
        ...
    def copy_from_pf_active_ids(self, pf_active: PfActiveIds) -> None:
        """
        Copy the PF coil currents from the pf_active IDS onto every time-slice of the Equilibrium IDS.

        Fills, for every coil `pf_active/coil(i1)`, in the same order, on every time-slice:
        `equilibrium/time_slice(itime)/constraints/pf_current(i1)/name`, a custom key, from `pf_active/coil(i1)/name`;
        `.../measured`, `pf_active/coil(i1)/current` interpolated onto the time-slice's time [ampere];
        `.../source`, the path `pf_active/coil(i1)/current`; and `.../time_measurement`, the time-slice's own time [second].

        The solver reads the PF coil currents from the Equilibrium IDS, so this has to be called before `solve_grad_shafranov`.
        The solver multiplies them by the Greens tables, `greens_tables/grid/pf_active(i1)`, so the coils have to be in the same order as
        those, which the solver checks by name.

        Any PF coil currents already on a time-slice are replaced, so calling this twice does not repeat them.

        :param pf_active: The pf_active IDS, `gsfit_rs.imas.PfActive`, holding the PF coils and their currents, as a database reader's
            `setup_pf_active` makes it
        :raises ValueError: When the PF coils cannot be read: a coil without a name of its own, or without elements, or without a current
            with one value for each time, or with a voltage without one value for each time, or an element which is not a rectangle,
            `geometry_type` = 2, at a positive major radius, of a positive width and height, at a finite height. Or when `pf_active/coil` is
            empty, or when a coil's current cannot be interpolated onto the reconstruction times, e.g. because its timebase does not cover
            them
        """
        ...
    def copy_from_pf_passive_ids(self, pf_passive: PfPassiveIds) -> None:
        """
        Make the degrees of freedom the passive conductors' currents are fitted with, from the fit settings and the passive conductors'
        filaments, and copy them, with their regularisations, onto every time-slice of the Equilibrium IDS.

        The fit settings, `equilibrium/pf_passive_dof.xml`, say which passive conductors to fit, each found in `pf_passive/loop` by its
        `name`, and how. Fills, for each of them, in the order of the fit settings, on every time-slice, these custom keys:
        `equilibrium/time_slice(itime)/constraints/pf_passive_current(i1)/name`, the passive conductor's `name`; `.../dof(i2)`, one for each
        degree of freedom, as its `current_distribution_type` says: `constant_current_density`, one, whose `current_distribution` is each
        element's `area`, so that its amplitude is the current density, or `eig`, the conductor's `n_dof` slowest decaying eigenmodes,
        `eig_01`, `eig_02`, ..., each with its `current_distribution`, 100 times the eigenvector normalised to a length of 1, and its
        `time_constant` [second]; `.../regularisations`, from the fit settings, shape = (n_regularisations, n_dof); and
        `.../regularisations_weight`, from the fit settings [dimensionless].

        `pf_passive_current(i1)` is where the data dictionary puts the current in a passive loop. GSFit does not measure that current: it
        fits it, as an amplitude for each of the loop's degrees of freedom, and the regularisations are what constrain the fit. So `measured`,
        `source` and `time_measurement` are left unset.

        `greens_with_pf_passive` reads the degrees of freedom, and the solver the regularisations, from the Equilibrium IDS, so this has to be
        called before both. The solver fits the amplitudes with the Greens tables, `greens_tables/grid/pf_passive(i1)/dof(i2)`, so the loops and
        their degrees of freedom have to be in the same order as those, which the solver checks by name.

        Fit settings with no passive conductors are allowed: the equilibrium then has none. Any passive conductors already on a time-slice
        are replaced, so calling this twice does not repeat them.

        Each element's area is calculated from its geometry, `element(i2)/geometry/oblique`, as the Greens functions take it, so
        `element(i2)/area` is not read.

        :param pf_passive: The pf_passive IDS, `gsfit_rs.imas.PfPassive`, holding the passive conductors' filaments, as a database reader's
            `setup_pf_passive` makes it
        :raises ValueError: When the passive conductors cannot be read: a passive conductor without a name of its own, or without elements,
            or an element which is not an oblique parallelogram, `geometry_type` = 3, at a positive major radius, with sides of positive length,
            at a finite height and with finite angles. Or when a passive conductor in the fit settings is not in the pf_passive IDS, or is in
            the fit settings twice, or when its fit settings cannot make its degrees of freedom: an `n_dof` which is not 1 for
            `constant_current_density`, or is more than its elements for `eig`, a resistivity which is not positive for `eig`, or
            regularisations which are not of shape (n_regularisations, n_dof), with one weight each
        """
        ...
    def copy_from_pulse_schedule_ids(self, pulse_schedule: PulseScheduleIds) -> None:
        """
        Copy the gap definitions from the pulse_schedule IDS onto every time-slice of the Equilibrium IDS.

        Fills `equilibrium/time_slice(itime)/boundary/gap(i)/name`, `.../description`, `.../r`, `.../z` and `.../angle` from
        `pulse_schedule/position_control/gap(i)`, in the same order, on every time-slice. `.../value` is left unset, for the
        equilibrium post-processor to calculate. A time-slice which does not converge keeps the definitions, with its values unset.

        A gap is a reference point and a direction: its value is the distance from the reference point to the plasma boundary along
        that direction. The angle is in the Equilibrium IDS's convention, and is copied across unchanged: clockwise from `grad(R)` in
        the usual plot with `R` to the right and `Z` upwards, so the gap points along `(cos(angle), -sin(angle))`. A database reader
        holding a counter-clockwise angle must convert it.

        The pulse schedule is optional: without this call, or with a pulse schedule which has no gaps, the equilibrium has no gaps.
        Any gaps already on a time-slice are replaced, so calling this twice does not repeat them.

        :param pulse_schedule: The pulse_schedule IDS, `gsfit_rs.imas.PulseSchedule`, holding the gap definitions, as a database
            reader's `setup_pulse_schedule` makes it
        :raises ValueError: When a gap has no `name`, or the `name` of an earlier gap, or when its reference point is not at a
            positive major radius `r` and a finite `z`, or its `angle` is not finite
        """
        ...
    def copy_from_magnetics_ids(self, magnetics: MagneticsIds) -> None:
        """
        Copy the magnetic sensors' measurements from the Magnetics IDS onto every time-slice of the Equilibrium IDS.

        Only the sensors in the fit settings, the equilibrium settings' `constraints`, are copied, and each of them has to be in the
        Magnetics IDS. Each measurement is on the experimental timebase, so it is interpolated onto the time-slice's time. On every
        time-slice, for every sensor in the fit settings, in the order of the Magnetics IDS: `magnetics/b_field_pol_probe(i1)/field` fills
        `equilibrium/time_slice(itime)/constraints/b_field_pol_probe(i1)` [tesla]; `magnetics/flux_loop(i1)/flux` fills
        `.../constraints/flux_loop(i1)` [weber]; `magnetics/rogowski_coil(i1)/current` fills `.../constraints/rogowski_coil(i1)`, a custom
        key, as the data dictionary has no constraint for Rogowski coils [ampere]; `magnetics/diamagnetic_flux(0)/data` fills
        `.../constraints/diamagnetic_flux` [weber]; and `magnetics/ip(0)/data` fills `.../constraints/ip` [ampere].

        The constraints at points which can move, custom keys of both IDSs, are copied in the same way, each point interpolated onto the
        time-slice's time, and NaN, which is not fitted, where it is not known there, e.g. outside its timebase:
        `magnetics/isoflux(i1)/position_1` and `/position_2` fill `.../constraints/isoflux(i1)/position_1` and `/position_2`;
        `magnetics/isoflux_boundary(i1)/position` fills `.../constraints/isoflux_boundary(i1)/position`; and
        `magnetics/stationary_point(i1)/position` fills `.../constraints/stationary_point(i1)/position` [metre]. Their `measured` is zero:
        the flux difference between the two points, the flux at the point less that at the boundary, and both derivatives of the flux.

        Each constraint gets `name`, a custom key: the sensor's `name`, or the `method_name` for `ip`, while `diamagnetic_flux` has none, as
        in the data dictionary, because there is only one; `measured`, the measurement interpolated onto the time-slice's time; `source`,
        the path the measurement was read from; and `time_measurement`, the time-slice's own time [second]. GSFit accepts a single
        diamagnetic flux, so the signals of several diamagnetic loops are averaged into one before it is added to the Magnetics IDS; it is
        left unset without fit settings for it, and is NaN when its fit settings do not include it and the Magnetics IDS has none. `ip`,
        which has no fit settings, takes the Magnetics IDS's first, generally recommended, method, and is left unset when it has none. Each
        sensor keeps the `weight` and `expected_value`, a custom key, `GradShafranov` was made with, from its fit settings, found by its name,
        or for the diamagnetic flux, from its own.

        Any magnetic constraints already on a time-slice are replaced, so calling this twice does not repeat them.

        :param magnetics: The magnetics IDS, `gsfit_rs.imas.Magnetics`, holding the sensors' measurements, as a database reader's
            `setup_magnetics` makes it
        :raises ValueError: When the magnetics IDS cannot be read: a probe, flux loop or Rogowski coil without a `name`, or with the name of
            an earlier one, a measurement without at least one time, and one value per time, or a constraint at points which can move
            whose time trace cannot be interpolated. Or when a sensor in the fit settings is not in the Magnetics IDS, when the Magnetics IDS
            holds more than one diamagnetic flux, or when a measurement cannot be interpolated onto the reconstruction times, e.g. because
            its timebase does not cover them. The diamagnetic flux is the exception: a time-slice it cannot be interpolated onto gets a
            `weight` of 0 instead
        """
        ...
    def copy_from_core_profiles_ids(self, core_profiles: CoreProfilesIds) -> None:
        """
        Make the pressure constraints from the core_profiles IDS, on every time-slice of the Equilibrium IDS.

        When the fit settings, the equilibrium settings' `constraints/pressure`, include pressure, there is one constraint for each point
        of `core_profiles/profiles_2d(itime)`, which must be on the same irregular (R, Z) grid, `irregular_rz_na`, at every time.
        `core_profiles/profiles_2d(itime)/pressure_thermal` is on the experimental timebase, so it is interpolated onto the time-slice's
        time. `equilibrium/time_slice(itime)/constraints/pressure(i1)` gets, for point i1: `name`, a custom key, `sensor_name_prefix`
        followed by the point's two-digit number, from 1, e.g. `PRESSURE01`; `measured`, the interpolated thermal pressure, NaN when it
        cannot be interpolated, which the solver does not fit [pascal]; `position/r` and `position/z`, the point [metre]; `source`, the
        path it was read from; `time_measurement`, the time-slice's own time [second]; `weight`, the fit settings' `weight`; and
        `expected_value`, a custom key, the fit settings' `expected_value`, so that the least-squares weight is `weight / expected_value`
        [pascal].

        When the fit settings do not include pressure, there are no pressure constraints. Any pressure constraints already on a time-slice
        are replaced, so calling this twice does not repeat them.

        :param core_profiles: The core_profiles IDS, `gsfit_rs.imas.CoreProfiles`, holding `core_profiles/profiles_2d`, as a database
            reader's `setup_core_profiles` makes it
        :raises ValueError: When the fit settings include pressure but have no `sensor_name_prefix`, `weight` or `expected_value`, or when
            the kinetic profiles cannot be read: a `profiles_2d(itime)` at a time which is not finite, or not later than the one before it,
            not on the irregular (R, Z) grid `irregular_rz_na`, index 91, or at other points than `profiles_2d(0)`, a point which is not at a
            positive major radius and a finite height, or a `pressure_thermal` without one value for each point. Or when
            `core_profiles/profiles_2d` has fewer than two times
        """
        ...
    def greens_with_pf_active(self, pf_active: PfActiveIds) -> None:
        """
        Calculate the Greens tables between the grid and each PF coil, `greens_tables/grid/pf_active(i1)`, one for each coil in
        `pf_active/coil(i1)`, in the same order, with the settings' `numerics/greens/conductor_model`.

        :param pf_active: The pf_active IDS, `gsfit_rs.imas.PfActive`, holding the PF coils' filaments
        :raises ValueError: When the PF coils cannot be read, as for `copy_from_pf_active_ids`, when a coil's filaments cannot be described
            as conductors, or the Greens tables cannot be calculated
        """
        ...
    def greens_with_pf_passive(self, pf_passive: PfPassiveIds) -> None:
        """
        Calculate the Greens tables between the grid and each passive degree of freedom, `greens_tables/grid/pf_passive(i1)/dof(i2)`, in the
        order of `time_slice(itime)/constraints/pf_passive_current(i1)`, and then of its `dof(i2)`, which is the order of
        `time_slice(itime)/passive_dof_values`. The degrees of freedom are the equilibrium's, which `copy_from_pf_passive_ids` makes, so it
        has to be called first, with the same `pf_passive`.

        :param pf_passive: The pf_passive IDS, `gsfit_rs.imas.PfPassive`, holding the passive conductors' filaments
        :raises ValueError: When the passive conductors cannot be read, as for `copy_from_pf_passive_ids`, when the equilibrium's passive
            conductors are not the ones in the fit settings, as `copy_from_pf_passive_ids` has not been called, or when one of them is not
            in `pf_passive`
        """
        ...
    def greens_with_magnetics(self, magnetics: MagneticsIds, pf_active: PfActiveIds, pf_passive: PfPassiveIds) -> None:
        """
        Calculate the magnetic sensors' Greens tables: what each sensor measures, per ampere in each current source.

        Fills, for every sensor in the fit settings, the equilibrium settings' `constraints`, which are the sensors `copy_from_magnetics_ids`
        copies, with the same name and in the order of the Magnetics IDS, `greens_tables/b_field_pol_probe(i1)`, `greens_tables/flux_loop(i1)` and
        `greens_tables/rogowski_coil(i1)`, each with the sensor's tables with: `plasma`, the
        plasma current in each grid cell, shape = (n_z, n_r); `d_plasma_d_z`, the same differentiated with respect to the sensor's
        height, shape = (n_z, n_r); `pf_active`, each PF coil, in the order of `greens_tables/grid/pf_active`; and `pf_passive`, each passive
        degree of freedom, in the order of `greens_tables/grid/pf_passive(:)/dof(:)`. A Rogowski coil measures the current inside its contour,
        less `integral(b . d_l) / mu_0` along each of the gaps in its winding, `rogowski_coil(i1)/gap(i2)`, a custom key, from the gap's
        `position/first_point` to its `position/second_point`.

        `greens_tables/grid/pf_active` and `greens_tables/grid/pf_passive` name the PF coils and the passive degrees of freedom, so
        `GradShafranov.greens_with_pf_active` and `GradShafranov.greens_with_pf_passive` have to be called first, with the same `pf_active` and
        `pf_passive`. Any sensors' Greens tables already in `greens_tables` are replaced, so calling this twice does not repeat them.

        The constraints at points which can move in the fit settings get the same tables, but one for each time-slice, as their points
        can move: `greens_tables/isoflux(i1)`, `greens_tables/isoflux_boundary(i1)` and `greens_tables/stationary_point(i1)`, the last with
        the tables of both derivatives of the flux, `d_psi_d_r` and `d_psi_d_z`. Their points are interpolated as `copy_from_magnetics_ids`
        interpolates them, so the two can be called in either order.

        :param magnetics: The magnetics IDS, `gsfit_rs.imas.Magnetics`, holding where the sensors are
        :param pf_active: The pf_active IDS, `gsfit_rs.imas.PfActive`, holding the PF coils' filaments
        :param pf_passive: The pf_passive IDS, `gsfit_rs.imas.PfPassive`, holding the passive conductors' filaments
        :raises ValueError: When the PF coils or the passive conductors cannot be read, as for `copy_from_pf_active_ids` and
            `copy_from_pf_passive_ids`; when the sensors cannot be read: a probe, flux loop or Rogowski coil without a `name`, or with the
            name of an earlier one, a probe not at a positive major radius and a finite height, or without a finite `poloidal_angle`, a flux
            loop which is not one loop all the way around the machine, `type/index` 1, with one `position`, at a positive major radius and
            a finite height, a Rogowski coil whose contour is not at least 3 such points, or which has a gap without a name of its own, or
            whose ends are not such points, or are the same point, or a constraint at points which can move whose time trace cannot be
            interpolated; when a sensor in the fit settings is not in the Magnetics IDS, when the PF coils, or the equilibrium's passive
            degrees of freedom, are not the ones `greens_tables/grid/pf_active` and `greens_tables/grid/pf_passive` were calculated with, in the same order,
            when a passive conductor the equilibrium fits is not in `pf_passive`, or when the points of a constraint at points which can move
            cannot be interpolated onto the time-slices' times
        """
        ...
    def get(self, path: Path[_T]) -> _T:
        """Read the data at `path`, from `gsfit_rs.imas.equilibrium_paths`, straight out of the Equilibrium IDS.

        This is how the data is read, e.g. `equilibrium.get(equilibrium_paths.time_slice[0].global_quantities.ip)`: a path holds
        no data, so the IDS is only borrowed for the read, never copied. The shape of the result follows the shape of the
        index; see `gsfit_rs.imas.Equilibrium.get`.
        """
        ...
    @property
    def equilibrium_ids(self) -> EquilibriumIds:
        """A copy of the whole Equilibrium IDS, read with `gsfit_rs.imas.equilibrium_paths`.

        Read the data with `get` instead: this copies the IDS on every access. It is for when a
        detached snapshot is wanted: changes made on the Rust side afterwards are not seen by it.
        """
        ...
    @property
    def greens_tables(self) -> GreensTables:
        """A copy of the Greens tables, read with `gsfit_rs.imas.greens_tables_paths`, e.g.
        `equilibrium.greens_tables.get(greens_tables_paths.grid.pf_active[:].psi)`.

        This copies every table on every access, so take it once and read it with `get` as often as needed. It is a
        detached snapshot: changes made on the Rust side afterwards are not seen by it.
        """
        ...

def calculate_plasma_current_components(
    equilibrium: GradShafranov,
    core_profiles: CoreProfilesIds,
    core_sources: CoreSourcesIds,
) -> PlasmaCurrentComponents:
    """
    Calculate the components of the toroidal plasma current on every time-slice of the equilibrium, from the IDSs.

    In this order:
    * the diamagnetic and Pfirsch-Schlüter currents, from the equilibrium's `p'` and flux surfaces
    * the bootstrap current, Redl's, from the kinetic profiles, written to `core_sources` as the source "bootstrap_current"
    * the ohmic current, the neoclassical conductivity times the kinetic profiles' `e_field/parallel`, written to `core_sources` as the
      source "ohmic", with the conductivity
    * the beam-driven current, only when `core_sources` has the neutral beams' source ("NBI"): its fast ions' current, shielded by the
      electrons, `(1 - (Z_b / Z_eff) (1 - L31)) <J_fast . B>`, which is not written to `core_sources`

    and the electron collisionality, `nu_e*`, which the bootstrap current and the neoclassical conductivity take, is written to the kinetic
    profiles, as `core_profiles/profiles_1d(:)/electrons/collisionality_norm`, at the points of their own grid; it is infinite on the
    magnetic axis, and NaN where the equilibrium's `q` is NaN, as on a diverted boundary.

    A time-slice the solver could not use, or without the kinetic profiles, or the neutral beams' source, which a component needs at its
    time, has NaN in that component. The sources written are on the equilibrium's flux surfaces and times, and every source of
    `core_sources` shares its times and `vacuum_toroidal_field`, so any source already in `core_sources`, such as the neutral beams', must be
    at the equilibrium's times, with the equilibrium's `vacuum_toroidal_field`.

    :param equilibrium: the post-processed equilibrium; only its IDS is read
    :param core_profiles: the core_profiles IDS, `gsfit_rs.imas.CoreProfiles`, which the electron collisionality is written into: the kinetic
        profiles, one `profiles_1d(itime)` per time, each on its radial grid, `grid/rho_pol_norm = sqrt(psi_norm)`, of at least three
        increasing points: `electrons/density_thermal` [1 / metre ** 3] and `electrons/temperature` [electron_volt], `zeff`, at least 1
        [dimensionless], `ion(i1)/density_thermal` [1 / metre ** 3], `ion(i1)/temperature` [electron_volt] and `ion(i1)/z_ion`
        [dimensionless], with `ion(0)` the main ion, and, for the ohmic current, `e_field/parallel = <E . B> / B0` [volt / metre], with `B0`
        the `vacuum_toroidal_field/b0` of the same time [tesla]
    :param core_sources: the core_sources IDS, `gsfit_rs.imas.CoreSources`: the plasma's sources, which the bootstrap and ohmic currents
        are written into, and which may hold the neutral beams' source, `source(i1)` with `identifier/index` 2, e.g. from ASCOT5: the beam
        ions' charge, `Z_b`, `species/ion/z_ion` [dimensionless], and one `profiles_1d(itime)` per time, with its `time` [second], its
        radial grid, `grid/rho_pol_norm = sqrt(psi_norm)` [dimensionless], and the fast ions' parallel current, `j_parallel = <J_fast . B> /
        B0` [ampere / metre ** 2], with `B0` the `vacuum_toroidal_field/b0` of the same time [tesla]. This `j_parallel` is the current of the
        fast ions alone, before the electrons shield it, which is not the data dictionary's: its `j_parallel` is the current a source
        drives, which for the neutral beams is after the shielding. GSFit applies the shielding itself, with the same trapped fraction and
        `L31` as the bootstrap current, so it keeps the current the fast-ion code gives
    :return: the components
    :raises ValueError: When a component or the electron collisionality cannot be calculated, with the reason; `core_profiles` and
        `core_sources` are not changed then
    """
    ...

class PlasmaCurrentComponents:
    """The toroidal plasma current, split into its components, on the flux surfaces of each equilibrium time-slice, as
    `calculate_plasma_current_components` makes it.

    Every quantity is an array of shape [n_time, n_psi_norm], one row per equilibrium time-slice, on its flux surfaces, `psi_norm`. A
    component which was not calculated, e.g. the beam-driven current without the neutral beams' source, is NaN.
    """

    @property
    def time(self) -> npt.NDArray[np.float64]:
        """The equilibrium time-slices' times, shape = [n_time] [second]"""
        ...
    @property
    def psi(self) -> npt.NDArray[np.float64]:
        """The poloidal flux of each flux surface, the equilibrium's `profiles_1d/psi`, shape = [n_time, n_psi_norm] [weber]"""
        ...
    @property
    def psi_norm(self) -> npt.NDArray[np.float64]:
        """The normalised poloidal flux of each flux surface, the equilibrium's `profiles_1d/psi_norm`, shape = [n_time, n_psi_norm]
        [dimensionless]"""
        ...
    @property
    def rho_tor_norm(self) -> npt.NDArray[np.float64]:
        """The normalised toroidal flux coordinate of each flux surface, the equilibrium's `profiles_1d/rho_tor_norm`,
        shape = [n_time, n_psi_norm] [dimensionless]"""
        ...
    @property
    def area(self) -> npt.NDArray[np.float64]:
        """The poloidal cross-section inside each flux surface, the equilibrium's `profiles_1d/area`, shape = [n_time, n_psi_norm]
        [metre ** 2]"""
        ...
    @property
    def beam_driven(self) -> PlasmaCurrentComponent:
        """The beam-driven current: the neutral beams' fast ions' current, shielded by the electrons"""
        ...
    @property
    def bootstrap(self) -> PlasmaCurrentComponent:
        """The bootstrap current"""
        ...
    @property
    def diamagnetic(self) -> PlasmaCurrentComponent:
        """The diamagnetic current"""
        ...
    @property
    def ohmic(self) -> PlasmaCurrentComponent:
        """The ohmic current"""
        ...
    @property
    def pfirsch_schluter(self) -> PlasmaCurrentComponent:
        """The Pfirsch-Schlüter current"""
        ...

class PlasmaCurrentComponent:
    """One component of the toroidal plasma current, on the flux surfaces of each equilibrium time-slice."""

    @property
    def j_phi(self) -> npt.NDArray[np.float64]:
        """The toroidal current density on each flux surface, `<j_phi / R> / <1 / R>`, as the data dictionary defines
        `core_profiles/profiles_1d/j_phi`, so that its integral over the cross-section is the toroidal current,
        shape = [n_time, n_psi_norm] [ampere / metre ** 2]"""
        ...
    @property
    def current_phi_inside(self) -> npt.NDArray[np.float64]:
        """The toroidal current inside each flux surface, the integral of `j_phi` over the cross-section, by the trapezium rule in
        `area`, shape = [n_time, n_psi_norm] [ampere]"""
        ...
    @property
    def j_parallel(self) -> npt.NDArray[np.float64]:
        """The flux-surface averaged parallel current on each flux surface, `<J . B> / B0`, with `B0` the equilibrium's
        `vacuum_toroidal_field/b0`, as the data dictionary defines `core_profiles/profiles_1d/j_total`; zero for the diamagnetic and
        Pfirsch-Schlüter currents, shape = [n_time, n_psi_norm] [ampere / metre ** 2]"""
        ...

class GuazzottoFreidberg:
    """Guazzotto-Freidberg analytic Grad-Shafranov equilibrium.

    Solves the analytic equilibrium and produces a pf_active IDS, `gsfit_rs.imas.PfActive`, whose PF-coil
    currents reproduce the vacuum field consistent with the solution, i.e. a
    self-consistent free-boundary test case for GSFit to reconstruct.

    It is constructed with its settings, which the Python driver, `analytic_grad_shafranov.guazzotto_freidberg.GuazzottoFreidberg`,
    reads from XML. Their XML is kept in the Equilibrium IDS's `code/parameters`; every setting is described in the XML schemas in
    `python/analytic_grad_shafranov/guazzotto_freidberg/settings_schema/xsd/`.

    Flux follows the IMAS convention, the total poloidal flux `psi = 2 * pi * R * A_phi` [weber],
    so `psi_0` and the Equilibrium IDS are `2 * pi` times GF's per-radian values.

    Reference: L. Guazzotto and J. P. Freidberg, J. Plasma Phys. 87 (2021) 905870303.
    """
    def __new__(cls, parameters_input: ParametersInput) -> GuazzottoFreidberg:
        """Construct the equilibrium from its settings; it is not solved until `solve` is called.

        :param parameters_input: The settings, whose XML is `equilibrium.xml` with each file it links to written in its link's place, as
            `serialise_python_dataclass_to_imas_parameters_input` writes them; it is written to the Equilibrium IDS's `code/parameters`
        :raises ValueError: When the XML cannot be read into the settings' structs, or the settings cannot be solved: a model surface GF's
            construction rejects; `a_minor` not between 0 and `r_geo`; a non-positive `nu`, `p_0` or `r0`; a zero `b0`; a grid with fewer
            than 4 points either way, `r_min <= 0`, an empty extent, or which does not contain the model surface; `n_psi_norm < 3`; or
            `n_radial_expansion < 1`
        """
        ...
    def solve(
        self,
    ) -> None:
        """Solve the eigenvalue `alpha` and evaluate the analytic flux and plasma mask over the (R, Z) grid.

        :raises RuntimeError: When the matching constraints are singular at the eigenvalue found
        """
        ...
    def get_pf_active(
        self,
        coil_regularisation_weight: float,
        control_points: npt.NDArray[np.float64],
        wall: WallIds,
    ) -> PfActiveIds:
        """
        Fit the PF-coil currents on the (R, Z) grid boundary so that, with the plasma's own field, they reproduce
        the analytic flux at `control_points`. Then store the free-boundary equilibrium in `equilibrium_ids` and
        post-process it. Requires `solve` first.

        The IDS holds the total flux, plasma plus coils, which is valid in the vacuum as well as inside the plasma.
        For a diverted plasma the magnetic axis, the X-points, the boundary flux and the plasma mask are found in
        that flux, as the Grad-Shafranov solver finds them; for a limited one they are the analytic ones.

        :param coil_regularisation_weight: Tikhonov weight on the coil-current magnitude [dimensionless]
        :param control_points: (n_control_point, 2) array of (r, z) points where the flux is matched [metre]
        :param wall: The wall IDS, `gsfit_rs.imas.Wall`: its limiter is copied into `equilibrium_ids`, where its limiter and vacuum vessel bound a
            diverted plasma, and the post-processor traces the scrape-off layer legs up to it
        :return: The pf_active IDS, `gsfit_rs.imas.PfActive`: one single-filament PF coil per boundary node, `GF_BND_0000`,
            `GF_BND_0001`, ..., carrying the fitted current, at the settings' `time`
        :raises ValueError: When `control_points` is not (n_control_point, 2)
        :raises RuntimeError: When `solve` has not run, or the free-boundary equilibrium cannot be built: no vacuum vessel in the wall,
            or no magnetic axis or boundary found in the total flux
        """
        ...
    def get_sensor_values(
        self,
        magnetics: MagneticsIds,
        pf_active: PfActiveIds,
    ) -> None:
        """
        Fill the magnetic sensors' measurements with what the analytic plasma current plus `pf_active` produce at each sensor:
        `magnetics/flux_loop(i1)/flux` (weber) and `magnetics/b_field_pol_probe(i1)/field` (tesla). Requires `solve` first. The
        sensors must already be in `magnetics`, with where they are: each flux loop's `name`, `type/index` = 1, `poloidal_flux`, and one
        `position`, and each poloidal field probe's `name`, `position` and `poloidal_angle`.

        Each coil filament carries its coil's current at the first time of its experimental timebase, so each measurement is a
        signal with that one time, the first coil's, or the settings' `time` without any coils.

        :param magnetics: The magnetics IDS, `gsfit_rs.imas.Magnetics`, with the sensors' geometry already set; their measurements are
            overwritten
        :param pf_active: The pf_active IDS, `gsfit_rs.imas.PfActive`: the PF coils, typically the ones `get_pf_active` returned
        :raises ValueError: When the PF coils cannot be read, as for `GradShafranov.copy_from_pf_active_ids`, or the sensors' geometry
            cannot be read, as for `GradShafranov.greens_with_magnetics`
        :raises RuntimeError: When `solve` has not run, or the Greens functions between the sensors and the plasma or the coils cannot
            be calculated
        """
        ...
    def model_surface(
        self,
        n_point_per_half: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        GF's model surface, the shape the analytic boundary is matched to at the matching points (the red curve in
        GF's figures). Does not need `solve`.

        :param n_point_per_half: Number of points on each of the upper and lower halves; must be even
        :return: `(r, z)`, the closed outline, anticlockwise from the outer midplane; the last point repeats the first,
            so each is `2 * n_point_per_half + 1` long [metre]
        """
        ...
    @property
    def alpha(self) -> float:
        """The eigenvalue [dimensionless]; a `RuntimeError` until `solve` has run"""
        ...
    @property
    def beta_0(self) -> float:
        """Beta at psi_hat = 1, 2 * mu_0 * p_0 / B_0 ** 2 (GF Eq. 6.4), with GF's B_0 the vacuum toroidal field at r_geo
        [dimensionless]; a `RuntimeError` until `solve` has run"""
        ...
    @property
    def bt_diamagnetic_shift(self) -> float:
        """Diamagnetic change in the toroidal field (GF Eq. 6.4) [tesla]; a `RuntimeError` until `solve` has run"""
        ...
    @property
    def psi_0(self) -> float:
        """Flux normalisation, psi = psi_0 * psi_hat: GF's Psi_0 (Eq. 6.5) times 2 * pi [weber]; a `RuntimeError` until `solve` has run"""
        ...
    @property
    def psi_analytic(self) -> npt.NDArray[np.float64]:
        """The analytic flux, psi_0 * psi_hat, on every grid cell, shape (n_z, n_r) [weber]; a `RuntimeError` until `solve` has run.

        Outside the model box the truncated series is unphysical and can diverge; use `mask` to select the plasma.
        """
        ...
    @property
    def mask(self) -> npt.NDArray[np.float64]:
        """1 inside the analytic plasma and 0 elsewhere, shape (n_z, n_r) [dimensionless]; a `RuntimeError` until `solve` has run"""
        ...
    @property
    def equilibrium_ids(self) -> EquilibriumIds:
        """The free-boundary Equilibrium IDS, read with `gsfit_rs.imas.equilibrium_paths`. Only `code/parameters`, the settings, until
        `get_pf_active` has run.

        The IDS is copied into the returned object, so it is a snapshot: changes made on the Rust side afterwards
        are not seen by it.
        """
        ...

class BuxtonProkopyszyn:
    """Analytic Grad-Shafranov equilibrium with the paper's EFIT-polynomial p' and ff' of any order, each with a constant term:
    Guazzotto and Freidberg's solution generalised (P. F. Buxton and A. P. K. Prokopyszyn).

    Each profile is c_0 + sum_{i >= 1} c_i (1 - psi_N) psi_N**(i - 1): c_0 is the constant (Solov'ev) term, its value on the LCFS,
    c_1 the coefficient of (1 - psi_N), c_2 that of (1 - psi_N) psi_N, and so on. The coefficients, in physical units, are the inputs:
    [c_0_p_prime, c_1_p_prime, ...] and [c_0_ff_prime, c_1_ff_prime, ...]; [0, c_1] for both is Guazzotto and Freidberg's solution.

    The flux is a cosine series in Z at n_wave equally spaced wavenumbers k_j, whose coefficients are power series in R**2 - R_c**2
    (or ln(R**2 / R_c**2)); the profile nonlinearity is summed as a Taylor series in lambda about Guazzotto and Freidberg's solution;
    the shape is fitted to the LCFS by least squares. `solve` also fills `equilibrium_ids` on the (R, Z) grid and post-processes it.

    The solution is analytic only where the Taylor series converges. When it does not, `solve` keeps the partial sum with the
    smallest GS residual and warns (`gs_residual` above 1e-6): such an equilibrium is one for a numerical Grad-Shafranov solver.

    The equilibrium is a fixed-boundary one: outside the LCFS the flux is the analytic continuation of the series (not a vacuum
    field), and NaN where the radial series cannot be evaluated. The flux is the total poloidal flux, psi = 2 pi R A_phi [weber], with
    psi_b = 0, and psi_N = (psi_a - psi) / (psi_a - psi_b) is 0 on the magnetic axis and 1 on the LCFS (the paper's notation).

    It is constructed from its settings, as GSFit's `GradShafranov` is, which the Python driver, `analytic_grad_shafranov.buxton_prokopyszyn`,
    reads from XML: they are written to `equilibrium_ids`' `code/parameters`, and read into structs generated from their XML schema,
    `python/analytic_grad_shafranov/buxton_prokopyszyn/settings_schema/xsd/equilibrium/equilibrium.xsd`, which describes every setting.
    """
    def __new__(cls, parameters_input: ParametersInput) -> BuxtonProkopyszyn:
        """Construct the analytic equilibrium from its settings; it is not solved until `solve` is called.

        The coefficients fix the equilibrium: psi_a - psi_b, the plasma current and p_axis follow from them. With `global_quantities/ip`,
        both lists are multiplied by the one factor that gives that current instead (`coefficient_scale`, the paper's s), which leaves the
        flux surfaces unchanged. The linear part's value at R_c = (r_geo**2 + a_minor**2)**0.5, mu0 R_c**2 c_bar_p_prime +
        c_bar_ff_prime (the bracket of the paper's k_max**2), must not vanish and must have the sign of its p' part: an ff' diamagnetic
        enough to cancel or reverse the toroidal current density of p' at R_c is a ValueError.

        :param parameters_input: The settings, whose XML is `equilibrium.xml` with each file it links to written in its link's place, as
            `serialise_python_dataclass_to_imas_parameters_input` writes it; it is written to `equilibrium_ids`' `code/parameters`
        :raises ValueError: The XML cannot be read into the settings' structs, or the settings cannot be solved
        """
        ...
    def solve(self) -> None:
        """Solve the normalised problem, then the physical scalars and the diagnostics; then fill `equilibrium_ids` on the grid and
        post-process it. With n_boundary_lawson_iteration_max > 0 the solve is repeated with the LCFS points reweighted, and the
        solution with the smallest boundary misfit kept (options_used["weighting_misfits"] and ["weighting_stop"] say how it went)."""
        ...
    def __repr__(self) -> str:
        """The wavenumbers of the series in units of k_max, to two decimals, in order of k**2: the cosh terms' imaginary ones,
        k_j = i m k_spacing_cosh k_max (k_j**2 < 0, cosh(|k_j| Z) = cos(k_j Z)), m = n_wave_cosh..1, then the paper's
        k_j = (j - 1) k_spacing k_max, j = 1..n_wave, e.g. `k = [1.0i, 0.5i, 0.0, 0.33, 0.67, 1.0, 1.33] * k_max`"""
        ...
    @staticmethod
    def valid_r_range(parameters_input: ParametersInput) -> tuple[float, float]:
        """The radial extent where the radial power series can be evaluated for the settings' shape, which the IDS grid must lie in
        (`psi(r, z)` and the other methods are NaN outside it): |R**2 - R_c**2| <= 0.98 R_c**2 with "r_squared"; with "log_r_squared",
        ln(R**2 / R_c**2) within 1.1 half-widths of the middle of the plasma's range of it. Only the settings' `configuration` and
        `numerics/radial_series/radial_variable` are used, so the grid can be chosen from it.

        :param parameters_input: The settings, as the constructor takes them
        :return: `(r_min, r_max)` [metre]
        :raises ValueError: The XML cannot be read into the settings' structs, or the configuration rejects the shape
        """
        ...
    def psi(self, r: npt.NDArray[np.float64], z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The total poloidal flux, psi_a on the magnetic axis and psi_b = 0 on the LCFS [weber]"""
        ...
    def psi_n(self, r: npt.NDArray[np.float64], z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The paper's psi_N, 0 on the magnetic axis and 1 on the LCFS [dimensionless]"""
        ...
    def psi_derivatives(self, r: npt.NDArray[np.float64], z: npt.NDArray[np.float64]) -> dict[str, npt.NDArray[np.float64]]:
        """`psi` [weber]; `d_psi_d_r`, `d_psi_d_z` [weber / metre]; `d2_psi_d_r2`, `d2_psi_d_r_d_z`, `d2_psi_d_z2` [weber / metre ** 2]"""
        ...
    def b_field(self, r: npt.NDArray[np.float64], z: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """`(b_r, b_z)` of the plasma's analytic flux, B_R = -(d psi / d Z) / (2 pi R), B_Z = (d psi / d R) / (2 pi R) [tesla]"""
        ...
    def b_field_phi(self, r: npt.NDArray[np.float64], z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The toroidal field B_phi = f(psi_N) / R inside the LCFS and r0 b0 / R outside [tesla]"""
        ...
    def j_phi(self, r: npt.NDArray[np.float64], z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The toroidal current density J_phi = 2 pi (R p' + ff' / (mu0 R)) inside the LCFS, 0 outside [ampere / metre ** 2]"""
        ...
    def is_inside(self, r: npt.NDArray[np.float64], z: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        """Inside the analytic LCFS"""
        ...
    def pressure(self, psi_n: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """p(psi_N) = (psi_a - psi_b) int_{psi_N}^1 p' dpsi_N, zero on the LCFS [pascal]"""
        ...
    def f(self, psi_n: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """f = R B_phi at psi_N, f**2 = (r0 b0)**2 + 2 (psi_a - psi_b) int_{psi_N}^1 ff' dpsi_N, with the sign of b0 [tesla * metre]"""
        ...
    def p_prime(self, psi_n: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """p' = dp / dpsi = c_0 + sum_{i >= 1} c_i (1 - psi_N) psi_N**(i - 1) at psi_N, with `p_prime_coefficients` [pascal / weber]"""
        ...
    def ff_prime(self, psi_n: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """ff' = f df / dpsi = c_0 + sum_{i >= 1} c_i (1 - psi_N) psi_N**(i - 1) at psi_N, with `ff_prime_coefficients`
        [tesla ** 2 * metre ** 2 / weber]"""
        ...
    def boundary(self, n_point: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The analytic LCFS, closed, `(boundary_r, boundary_z)`, about `n_point` points [metre]"""
        ...
    def model_surface(self, n_point: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The shape the LCFS was fitted to (the model surface, or the user's points), closed, `(r, z)`, about `n_point` points
        [metre]"""
        ...
    def x_points(self) -> list[tuple[float, float]]:
        """`(x_point_r, x_point_z)` of every X-point [metre]"""
        ...
    def x_point(self) -> tuple[float, float] | None:
        """`(x_point_r, x_point_z)` of the first X-point, or None [metre]"""
        ...
    def plasma_current(self, n_node: int) -> float:
        """The plasma current, I_p = int J_phi dR dZ over the LCFS, by Gauss-Legendre quadrature with `n_node` nodes in each
        direction of each half (128 gives about 1e-14) [ampere]"""
        ...
    @property
    def nu(self) -> float:
        """Guazzotto and Freidberg's nu of the profiles, an output only (the solution does not use it): the share of the toroidal current density at R_c = (r_geo**2 +
        a_minor**2)**0.5 carried by p', with both profiles at their values on the magnetic axis (c_0 + c_1),
        mu0 R_c**2 p'(axis) / (mu0 R_c**2 p'(axis) + ff'(axis)); 0 without p', 1 without ff', above 1 for a diamagnetic ff', infinite
        where the two cancel, NaN where both vanish on the axis [dimensionless]"""
        ...
    @property
    def r_geo(self) -> float:
        """The paper's R_geo: the model surface's, or the middle of the radial extent of the LCFS points and the X-point [metre]"""
        ...
    @property
    def z_geo(self) -> float:
        """The height about which the series is built: the model surface's z_geo, or the middle of the vertical extent of the LCFS points
        and the X-point [metre]"""
        ...
    @property
    def a_minor(self) -> float:
        """The paper's a_minor: the model surface's, or half the radial extent of the LCFS points and the X-point [metre]"""
        ...
    @property
    def k_max(self) -> float:
        """The paper's k_max, k_max**2 = (2 pi)**2 (mu0 R_c**2 c_bar_p_prime + c_bar_ff_prime) / (psi_a - psi_b) for the linear part's
        c_bar (options_used["c_bar_method"]): the sum of the orders' k_max,l**2 kept [1 / metre]"""
        ...
    @property
    def psi_a_minus_psi_b(self) -> float:
        """The paper's psi_a - psi_b, with psi_b = 0 [weber]"""
        ...
    @property
    def p_axis(self) -> float:
        """The pressure on the magnetic axis [pascal]"""
        ...
    @property
    def coefficient_scale(self) -> float:
        """The factor the given coefficients were multiplied by: 1, or the one that gives `global_quantities/ip` [dimensionless]"""
        ...
    @property
    def mag_r(self) -> float:
        """Magnetic axis [metre]"""
        ...
    @property
    def mag_z(self) -> float:
        """Magnetic axis [metre]"""
        ...
    @property
    def gs_residual(self) -> float:
        """The paper's GS residual: the largest difference between the two sides of the Grad-Shafranov equation inside the LCFS,
        over the largest value of its right-hand side [dimensionless]"""
        ...
    @property
    def boundary_misfit(self) -> float:
        """Largest distance from the given shape to the analytic LCFS [metre]"""
        ...
    @property
    def boundary_weights_used(self) -> npt.NDArray[np.float64]:
        """The relative weight of each given LCFS point's row in the kept solution's fits: all 1 with
        n_boundary_lawson_iteration_max = 0, else Lawson's, normalised to mean(w**2) = 1; empty for a model surface [dimensionless]"""
        ...
    @property
    def boundary_deviations(self) -> npt.NDArray[np.float64]:
        """The distance of each given LCFS point from the analytic LCFS, |psi| / |grad psi|, in the given order; NaN next to an
        X-point; empty for a model surface [metre]"""
        ...
    @property
    def x_point_flux(self) -> float:
        """1 - psi_N at the X-point, 0 when the separatrix is the LCFS [dimensionless]"""
        ...
    @property
    def is_closed(self) -> bool:
        """The LCFS is a closed set of nested surfaces"""
        ...
    @property
    def is_unstable(self) -> bool:
        """The series' coefficient sums grow"""
        ...
    @property
    def n_taylor(self) -> int:
        """The number of Taylor terms kept, orders 0..n_taylor - 1: the partial sum with the smallest GS residual [dimensionless]"""
        ...
    @property
    def fit_used(self) -> str:
        """The fit of orders >= 1 kept: `none`, `tikhonov` or `tsvd`"""
        ...
    @property
    def order_gs_residuals(self) -> npt.NDArray[np.float64]:
        """The GS residual of every partial sum [dimensionless]"""
        ...
    @property
    def coefficient_sizes(self) -> npt.NDArray[np.float64]:
        """sum |d_{j,m}| of every order of the series, the paper's (1 - psi_N)_l [dimensionless]"""
        ...
    @property
    def k_max_squared_orders(self) -> npt.NDArray[np.float64]:
        """The paper's k_max,l**2 of every order [1 / metre ** 2]"""
        ...
    @property
    def axis_radial_orders(self) -> npt.NDArray[np.float64]:
        """The series' coefficients in lambda of the magnetic axis' shift from order 0's, in the scaled radial variable,
        (R**2 - R_c**2) / (2 R_geo a_minor) (r_squared) or ln(R**2 / R_c**2) scaled to -1 and 1 at the plasma's innermost and
        outermost R (log_r_squared) [dimensionless]"""
        ...
    @property
    def axis_z_orders(self) -> npt.NDArray[np.float64]:
        """... and in Z [metre]"""
        ...
    @property
    def n_wavenumbers(self) -> list[int]:
        """The number of distinct non-zero wavenumbers in every order of the series [dimensionless]"""
        ...
    @property
    def order_half_widths(self) -> list[list[int]]:
        """The largest multiple of the wavenumber spacing (and of the cosh terms' spacing) in every order of the series
        [dimensionless]"""
        ...
    @property
    def dropped_source(self) -> float:
        """The largest source the growth cut-offs dropped (wavenumbers far above k_max), relative to k_max,0**2 times the size of
        order 0, the size of the terms of its equation [dimensionless]"""
        ...
    def order_terms(self, i_taylor: int, r: float, z: float) -> dict[str, npt.NDArray[np.complex128] | npt.NDArray[np.float64] | float]:
        """The terms of one order of the Taylor series at one point, for looking at its sums; with verbose=True only.

        Order i_taylor's (1 - psi_N)_l at (R, Z) is sum_j sum_m terms[j, m]: terms[j, m] is the radial power m of the wavenumber
        k_j = k_over_k_max[j] k_max, with k_j and -k_j together, cos(k_j (Z - z_geo)) and sin(k_j (Z - z_geo)) (cosh and sinh for an
        imaginary k_j). The sum of the orders 0..n - 1 (lambda = 1), divided by its value on its own magnetic axis, is the partial sum
        whose GS residual is order_gs_residuals[n - 1].

        The terms are also split as the paper's sum over the wavenumbers,
        cos(k_j Z') [A_j C_j + B_j S_j + P_j] + sin(k_j Z') [A~_j C_j + B~_j S_j + P~_j], Z' = Z - z_geo: C_j is 1 with zero slope at
        R_c and S_j 0 with unit slope there, as order 0's terms are built; A_j and B_j are the value and slope at R_c of the radial
        function of cos(k_j Z'), and P_j, zero with zero slope at R_c, is the rest: the particular part of orders >= 1, rounding at
        order 0. Likewise for sin(k_j Z'); `terms` is the sum of the six parts.

        :param i_taylor: The order, below len(k_max_squared_orders); 0 is Guazzotto and Freidberg's solution of the profiles' linear part
            [dimensionless]
        :param r: Major radius [metre]
        :param z: Height [metre]
        :return: `k_over_k_max`, the wavenumbers in units of order 0's k_max, complex, imaginary for the cosh terms [dimensionless];
            `terms`, (n_k, n_radial) [dimensionless]; its parts `terms_a` (cos(k_j Z') A_j C_j), `terms_b` (cos(k_j Z') B_j S_j),
            `terms_a_tilde` (sin(k_j Z') A~_j C_j), `terms_b_tilde` (sin(k_j Z') B~_j S_j), `terms_particular` (cos(k_j Z') P_j) and
            `terms_particular_tilde` (sin(k_j Z') P~_j), each (n_k, n_radial) [dimensionless]; `radial`, the radial variable at R, -1
            and +1 at the plasma's innermost and outermost R [dimensionless]; and `k_max`, order 0's [1 / metre]
        """
        ...
    @property
    def p_prime_coefficients(self) -> npt.NDArray[np.float64]:
        """[c_0_p_prime, c_1_p_prime, ...] of the solution: the given ones (padded to two) times `coefficient_scale`; GSFit's
        EfitPolynomial DOFs are [c_1_p_prime, ...] [pascal / weber]"""
        ...
    @property
    def ff_prime_coefficients(self) -> npt.NDArray[np.float64]:
        """[c_0_ff_prime, c_1_ff_prime, ...] of the solution, likewise [tesla ** 2 * metre ** 2 / weber]"""
        ...
    @property
    def options_used(self) -> dict[str, object]:
        """Every option as `solve` resolved it, the fit used, and the gsfit_rs version"""
        ...
    @property
    def warnings(self) -> list[str]:
        """The warnings `solve` raised"""
        ...
    @property
    def equilibrium_ids(self) -> EquilibriumIds:
        """The post-processed Equilibrium IDS, read with `gsfit_rs.imas.equilibrium_paths`; empty until `solve` has run. A snapshot."""
        ...

class EfitPolynomial:
    def __new__(
        cls,
        n_dof: int,
        regularisations: npt.NDArray[np.float64],
        exact: bool = False,
        coefficients: npt.NDArray[np.float64] | None = None,
    ) -> EfitPolynomial:
        """
        :param n_dof: Number of degrees of freedom
        :param regularisations: A 2D array of size [n_regularisations, n_dof] with the regularisation values [dimensionless]; not used when `exact=True`
        :param exact: When `True` the coefficients are fixed to `coefficients` rather than fitted. With both `p_prime` and `ff_prime` exact, this is a forward solve:
            their shapes are fixed, and if there is a constraint besides the magnetic axis (normally the plasma current from a Rogowski coil) they share one fitted amplitude,
            which holds the plasma radially. The coefficients written to the equilibrium are the given ones times this amplitude
        :param coefficients: A 1D array of size [n_dof] with the fixed coefficients; required when `exact=True`
        """
        ...

class TensionedCubicBSpline:
    def __new__(
        cls,
        regularisations: npt.NDArray[np.float64],
        interior_knots: npt.NDArray[np.float64],
        interval_tensions: npt.NDArray[np.float64],
    ) -> TensionedCubicBSpline:
        """
        :param regularisations: A 2D array of size [n_regularisations, n_dof] with the regularisation values [dimensionless]
        :param interior_knots: A 1D array of size [n_interior_knots] with the interior knots [dimensionless]
        :param interval_tensions: A 1D array of size [n_intervals] with the interval tensions [dimensionless]
        """
        ...
    def source_function_value_single_dof_python(self, psi_norm: float, i_dof: int) -> float:
        """
        One B-spline, the degree of freedom `i_dof`, at one normalised poloidal flux

        :param psi_norm: The normalised poloidal flux [dimensionless]
        :param i_dof: The degree of freedom, from 0 at the magnetic axis
        :return: The B-spline's value [dimensionless]
        """
        ...
