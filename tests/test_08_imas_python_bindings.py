"""
Writing an IDS from Python through paths: the IDS classes of `gsfit_rs.imas` are constructed empty, grown with `allocate`, filled with
`set`, read back with `get`, and shrunk with `pop` and `clear`; see `documentation/imas_python_bindings_api.md`.

Nothing here reads from a database or runs GSFit.
"""

import pickle
import typing

import numpy as np
import numpy.typing as npt
import pytest
from gsfit_rs.imas import EMPTY_INT
from gsfit_rs.imas import Equilibrium
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import PfActive
from gsfit_rs.imas import equilibrium_paths
from gsfit_rs.imas import magnetics_paths
from gsfit_rs.imas import pf_active_paths


def magnetics_with_probes(probe_names: list[str]) -> Magnetics:
    """A Magnetics IDS with one poloidal field probe for each name, at `r` = 0.1 * (its index + 1), with nothing else set."""
    magnetics_ids: Magnetics = Magnetics()
    n_probe: int = len(probe_names)
    magnetics_ids.allocate(magnetics_paths.b_field_pol_probe, n_probe)
    # The IDS was empty, so `[:]` selects the probes just allocated
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].name, probe_names)
    probe_r: npt.NDArray[np.float64] = np.array([0.1 * (i_probe + 1) for i_probe in range(n_probe)])  # [metre]
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.r, probe_r)
    return magnetics_ids


def test_an_ids_is_constructed_empty() -> None:
    """A new IDS has every array of structures empty."""
    magnetics_ids: Magnetics = Magnetics()
    probe_names: npt.NDArray[np.str_] = magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].name)
    assert probe_names.shape == (0,)

    equilibrium_ids: Equilibrium = Equilibrium()
    assert len(equilibrium_ids) == 0


def test_allocate_makes_an_array_hold_a_number_of_elements() -> None:
    """`allocate` makes an array of structures hold the number of elements asked for: it keeps the elements already there and adds
    empty ones after them, changes nothing when there are as many already, and never removes any."""
    magnetics_ids: Magnetics = magnetics_with_probes(["P101", "P102", "P103"])
    n_probe_existing: int = 3

    n_probe: int = 5
    magnetics_ids.allocate(magnetics_paths.b_field_pol_probe, n_probe)

    probe_names: npt.NDArray[np.str_] = magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].name)
    assert probe_names.tolist() == ["P101", "P102", "P103", "", ""]
    probe_r: npt.NDArray[np.float64] = magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].position.r)
    np.testing.assert_allclose(probe_r[:3], [0.1, 0.2, 0.3])
    assert np.all(np.isnan(probe_r[3:])), "a new probe is empty"

    # The new probes come after the ones which were there
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[n_probe_existing:].name, ["P104", "P105"])
    probe_names = magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].name)
    assert probe_names.tolist() == ["P101", "P102", "P103", "P104", "P105"]

    # Allocating as many as are there changes nothing, so allocating twice does not add twice
    magnetics_ids.allocate(magnetics_paths.b_field_pol_probe, n_probe)
    assert magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].name).tolist() == ["P101", "P102", "P103", "P104", "P105"]

    # Allocating fewer would remove probes, which `allocate` never does
    with pytest.raises(ValueError, match=r"holds 5 element\(s\), more than the 2 asked for"):
        magnetics_ids.allocate(magnetics_paths.b_field_pol_probe, 2)
    assert magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].name).shape == (n_probe,)


def test_set_writes_what_get_reads() -> None:
    """`set` takes the shape which `get` gives: one value per element over a slice, one value for one element, by index or name."""
    magnetics_ids: Magnetics = magnetics_with_probes(["P101", "P102", "P103"])

    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.z, np.array([-0.5, 0.0, 0.5]))
    magnetics_ids.set(magnetics_paths.b_field_pol_probe["P102"].position.z, 0.25)
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[-1].poloidal_angle, 1.5)

    probe_z: npt.NDArray[np.float64] = magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].position.z)
    np.testing.assert_allclose(probe_z, [-0.5, 0.25, 0.5])
    assert magnetics_ids.get(magnetics_paths.b_field_pol_probe["P103"].poloidal_angle) == 1.5


def test_arrays_of_different_lengths_are_written_one_element_at_a_time() -> None:
    """An array can be written with any length, and reads back padded with NaN when gathered with others."""
    magnetics_ids: Magnetics = magnetics_with_probes(["P101", "P102"])

    magnetics_ids.set(magnetics_paths.b_field_pol_probe["P101"].field.data, np.array([1.0, 2.0, 3.0]))
    magnetics_ids.set(magnetics_paths.b_field_pol_probe["P102"].field.data, np.array([4.0]))

    field: npt.NDArray[np.float64] = magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].field.data)  # shape = (n_probe, n_time)
    assert field.shape == (2, 3)
    np.testing.assert_allclose(field[1, 0], 4.0)
    assert np.all(np.isnan(field[1, 1:]))

    # Under a slice, every element gets the same length
    magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].field.data, np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_allclose(magnetics_ids.get(magnetics_paths.b_field_pol_probe["P102"].field.data), [3.0, 4.0])


def test_a_value_of_the_wrong_shape_is_a_value_error() -> None:
    """A value which does not have one value per element selected, or the data's number of dimensions, is refused, naming the shape
    needed, and nothing is written."""
    magnetics_ids: Magnetics = magnetics_with_probes(["P101", "P102", "P103"])

    with pytest.raises(ValueError, match=r"has shape \(2,\), but it needs shape \(3,\)"):
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.z, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match=r"needs shape \(3, n\)"):
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].field.data, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match=r"needs shape \(\)"):
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[0].position.z, np.array([1.0]))

    assert np.all(np.isnan(magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].position.z)))


def test_a_value_of_the_wrong_kind_is_a_type_error() -> None:
    """A float takes numbers, an integer takes integers and a string takes strings; a path must end at data, and be the IDS's own."""
    magnetics_ids: Magnetics = magnetics_with_probes(["P101"])

    with pytest.raises(TypeError, match="a float is written from numbers, not strings"):
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[0].position.r, "0.1")
    with pytest.raises(TypeError, match="a string is written from strings, not floats"):
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[0].name, 1.0)
    with pytest.raises(TypeError, match="`None` cannot be written"):
        magnetics_ids.set(magnetics_paths.b_field_pol_probe[0].position.r, None)
    # A structure, not data, which the type checkers refuse too, so it is typed as `Any`
    structure_path: typing.Any = magnetics_paths.b_field_pol_probe[0].position
    with pytest.raises(TypeError, match="is not a data node"):
        magnetics_ids.set(structure_path, 0.1)
    with pytest.raises(TypeError, match="use `magnetics_paths`"):
        magnetics_ids.set(equilibrium_paths.time_slice[0].time, 0.1)


def test_integers_and_their_empty_value() -> None:
    """An integer takes integers only, within the data dictionary's 32 bits; writing `EMPTY_INT` unsets one."""
    assert EMPTY_INT == -999999999

    magnetics_ids: Magnetics = Magnetics()
    magnetics_ids.allocate(magnetics_paths.flux_loop, 1)
    assert magnetics_ids.get(magnetics_paths.flux_loop[0].type.index) == EMPTY_INT

    magnetics_ids.set(magnetics_paths.flux_loop[0].type.index, 1)
    assert magnetics_ids.get(magnetics_paths.flux_loop[0].type.index) == 1

    with pytest.raises(TypeError, match="an integer is written from integers, not floats"):
        magnetics_ids.set(magnetics_paths.flux_loop[0].type.index, 1.0)
    with pytest.raises(ValueError, match="does not fit in the data dictionary's 32-bit integers"):
        magnetics_ids.set(magnetics_paths.flux_loop[0].type.index, 2**40)

    magnetics_ids.set(magnetics_paths.flux_loop[0].type.index, EMPTY_INT)
    assert magnetics_ids.get(magnetics_paths.flux_loop[0].type.index) == EMPTY_INT


def test_a_name_only_selects_an_element_which_exists() -> None:
    """A name selects an element; it never creates one."""
    magnetics_ids: Magnetics = magnetics_with_probes(["P101"])

    with pytest.raises(IndexError, match="no element is named `P999`"):
        magnetics_ids.set(magnetics_paths.b_field_pol_probe["P999"].position.r, 0.1)


def test_an_array_inside_another_is_allocated_through_one_element() -> None:
    """A path given to `allocate` or `clear` names exactly one array: the array itself, with one element selected above it."""
    pf_active_ids: PfActive = PfActive()
    pf_active_ids.allocate(pf_active_paths.coil, 1)
    pf_active_ids.set(pf_active_paths.coil[-1].name, "BVLT")

    filament_r: npt.NDArray[np.float64] = np.array([0.80, 0.81, 0.82])  # [metre]
    n_filament: int = len(filament_r)
    pf_active_ids.allocate(pf_active_paths.coil["BVLT"].element, n_filament)
    pf_active_ids.set(pf_active_paths.coil["BVLT"].element[:].geometry.rectangle.r, filament_r)
    np.testing.assert_allclose(pf_active_ids.get(pf_active_paths.coil[0].element[:].geometry.rectangle.r), filament_r)

    # Paths which do not name one array, which the type checkers refuse too, so they are typed as `Any`
    every_coils_elements_path: typing.Any = pf_active_paths.coil[:].element
    coil_path: typing.Any = pf_active_paths.coil[0]
    coil_name_path: typing.Any = pf_active_paths.coil[0].name
    with pytest.raises(IndexError, match="selects more than one array of structures"):
        pf_active_ids.allocate(every_coils_elements_path, 1)
    with pytest.raises(IndexError, match="give the array itself, not indexed"):
        pf_active_ids.allocate(coil_path, 1)
    with pytest.raises(TypeError, match="is not an array of structures"):
        pf_active_ids.allocate(coil_name_path, 1)
    with pytest.raises(IndexError, match="out of range"):
        pf_active_ids.allocate(pf_active_paths.coil[5].element, 1)


def test_pop_removes_one_element_and_clear_removes_every_one() -> None:
    """`pop` removes the one element selected, by name or by index, and the elements after it move down; `clear` empties one array."""
    magnetics_ids: Magnetics = magnetics_with_probes(["P101", "P102", "P103", "P104"])

    magnetics_ids.pop(magnetics_paths.b_field_pol_probe["P102"])
    magnetics_ids.pop(magnetics_paths.b_field_pol_probe[-1])
    assert magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].name).tolist() == ["P101", "P103"]
    np.testing.assert_allclose(magnetics_ids.get(magnetics_paths.b_field_pol_probe[1].position.r), 0.3)

    # Paths which do not name one element, which the type checkers refuse too, so they are typed as `Any`
    every_probe_array_path: typing.Any = magnetics_paths.b_field_pol_probe
    every_probe_path: typing.Any = magnetics_paths.b_field_pol_probe[:]
    with pytest.raises(IndexError, match="give the element to pop"):
        magnetics_ids.pop(every_probe_array_path)
    with pytest.raises(IndexError, match="selects more than one element"):
        magnetics_ids.pop(every_probe_path)

    magnetics_ids.clear(magnetics_paths.b_field_pol_probe)
    assert magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].name).shape == (0,)


def test_time_slices_are_allocated_then_given_their_times() -> None:
    """A list over time is allocated as any other, and then given its times."""
    equilibrium_ids: Equilibrium = Equilibrium()
    times: npt.NDArray[np.float64] = np.array([0.08, 0.10, 0.12])  # [second]
    n_time: int = len(times)

    equilibrium_ids.allocate(equilibrium_paths.time_slice, n_time)
    equilibrium_ids.set(equilibrium_paths.time_slice[:].time, times)
    equilibrium_ids.set(equilibrium_paths.time_slice[:].global_quantities.ip, np.array([1.0e5, 2.0e5, 3.0e5]))

    assert len(equilibrium_ids) == n_time
    np.testing.assert_allclose(equilibrium_ids.get(equilibrium_paths.time_slice[:].time), times)
    assert equilibrium_ids.get(equilibrium_paths.time_slice[1].global_quantities.ip) == 2.0e5

    # A 2D array in every time slice: one profile each, then psi, shape = (n_time, n_z, n_r)
    for i_time in range(n_time):
        equilibrium_ids.allocate(equilibrium_paths.time_slice[i_time].profiles_2d, 1)
    psi: npt.NDArray[np.float64] = np.arange(n_time * 2 * 3, dtype=np.float64).reshape((n_time, 2, 3))  # [weber]
    equilibrium_ids.set(equilibrium_paths.time_slice[:].profiles_2d[0].psi, psi)
    np.testing.assert_allclose(equilibrium_ids.get(equilibrium_paths.time_slice[:].profiles_2d[0].psi), psi)


def test_an_ids_written_from_python_pickles() -> None:
    """An IDS built with `allocate` and `set` pickles and unpickles as any other."""
    magnetics_ids: Magnetics = magnetics_with_probes(["P101", "P102"])
    magnetics_ids.set(magnetics_paths.b_field_pol_probe["P101"].field.data, np.array([1.0, 2.0]))

    unpickled: Magnetics = pickle.loads(pickle.dumps(magnetics_ids))

    assert unpickled.get(magnetics_paths.b_field_pol_probe[:].name).tolist() == ["P101", "P102"]
    np.testing.assert_allclose(unpickled.get(magnetics_paths.b_field_pol_probe["P101"].field.data), [1.0, 2.0])


def test_a_pickle_state_is_read_back_through_the_paths() -> None:
    """A pickle state is the `dict` of the nodes which are set; an array of structures is the `list` of every element, so an element
    with nothing set is an empty `dict`. It is read back through the paths, and pickles again to the same state."""
    magnetics_state: dict[str, typing.Any] = {"flux_loop": [{"name": "L001", "position": [{"r": 0.5, "z": -0.25}]}, {}]}
    state: dict[str, typing.Any] = {"version": "0.1.0", "pickled_datetime": 0.0, "magnetics": magnetics_state}
    # `_from_pickle_state` is what `pickle` calls, so it is not in the type stub
    magnetics_class: typing.Any = Magnetics

    magnetics_ids: Magnetics = magnetics_class._from_pickle_state(state)

    assert magnetics_ids.get(magnetics_paths.flux_loop[:].name).tolist() == ["L001", ""]
    assert magnetics_ids.get(magnetics_paths.flux_loop["L001"].position[0].z) == -0.25
    # `__reduce__` gives what `pickle` stores: the function which reads the state back, and the state
    reduced: typing.Any = magnetics_ids.__reduce__()
    assert reduced[1][0]["magnetics"] == magnetics_state


def test_a_pickle_state_which_is_not_the_data_dictionarys_is_refused() -> None:
    """A node which is not in the data dictionary, or a value of the wrong kind, is refused, naming its path."""
    magnetics_class: typing.Any = Magnetics

    state: dict[str, typing.Any] = {"version": "0.1.0", "pickled_datetime": 0.0, "magnetics": {"flux_loop": [{"nam": "L001"}]}}
    with pytest.raises(ValueError, match=r"`flux_loop\(0\)/nam` is not a node"):
        magnetics_class._from_pickle_state(state)

    state = {"version": "0.1.0", "pickled_datetime": 0.0, "magnetics": {"flux_loop": [{"name": 1.0}]}}
    with pytest.raises(ValueError, match=r"`flux_loop\(0\)/name` cannot be written: a string is written from strings, not floats"):
        magnetics_class._from_pickle_state(state)
