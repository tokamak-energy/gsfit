# Reading and writing IMAS data from Python

GSFit holds its data in IDSs (Interface Data Structures), from the [IMAS Data Dictionary](https://github.com/iterorganization/IMAS-Data-Dictionary).
From Python, every node of an IDS is read and written through a *path*.
Five methods do everything:

| Method | What it does | Returns |
|---|---|---|
| `get(path)` | reads data | the data |
| `set(path, value)` | writes data | nothing |
| `allocate(path, n_elements)` | makes a list of structures hold `n_elements` elements, adding empty ones to the end | nothing |
| `pop(path)` | removes one element from a list of structures | nothing |
| `clear(path)` | removes every element from a list of structures | nothing |

The examples below show how to use the methods.
They do not show everything GSFit needs in each IDS: each class's docstring lists that.
`examples/example_17__using_imas.ipynb` runs the first steps: an empty Equilibrium IDS, three time slices, and their plasma current.

## 1. Paths

A path names a node of one IDS.
It holds no data, so it can be stored, printed and reused with several IDSs.
Each IDS has its own paths:

```python
from gsfit_rs.imas import core_profiles_paths
from gsfit_rs.imas import equilibrium_paths
from gsfit_rs.imas import magnetics_paths
from gsfit_rs.imas import pf_active_paths
```

A path is built by attribute access, following the data dictionary.
A list of structures, which the data dictionary calls an "array of structures", must be indexed before going further into it:

| Index | Selects | Example |
|---|---|---|
| `[3]` | one element | `equilibrium_paths.time_slice[3].global_quantities.ip` |
| `[-1]` | one element, counted from the end | `equilibrium_paths.time_slice[-1].global_quantities.ip` |
| `["P101"]` | the one element whose `name` is `"P101"` | `magnetics_paths.b_field_pol_probe["P101"].position.r` |
| `[:]`, `[2:5]`, `[::2]` | a slice, following Python's rules | `equilibrium_paths.time_slice[:].global_quantities.ip` |
| `[[0, 2, 5]]` | the elements listed | `equilibrium_paths.time_slice[[0, 2, 5]].global_quantities.ip` |

Only a list whose elements have a `name` can be indexed by name, e.g. `b_field_pol_probe` or `coil`, but not `time_slice`.

A path describes itself, and tab completion offers the children at each step:

```python
print(equilibrium_paths.time_slice[:].global_quantities.ip)  # Path(time_slice(:)/global_quantities/ip)
print(equilibrium_paths.time_slice[:].global_quantities.ip.units)  # A
print(equilibrium_paths.time_slice[:].global_quantities.ip.data_type)  # FLT_0D
print(equilibrium_paths.time_slice[:].global_quantities.ip.documentation)  # Plasma current (toroidal component). ...
```

## 2. The objects which hold an IDS

The IDSs in `gsfit_rs.imas`, such as `gsfit_rs.imas.Equilibrium` and `gsfit_rs.imas.Magnetics`, have all five methods.
Each is constructed empty, with no arguments: every value is unset, and every list of structures has no elements.

```python
from gsfit_rs.imas import Equilibrium
from gsfit_rs.imas import Magnetics
from gsfit_rs.imas import PfActive

equilibrium_ids: Equilibrium = Equilibrium()
magnetics_ids: Magnetics = Magnetics()
pf_active_ids: PfActive = PfActive()
```

The examples below use these three.

GSFit's own object, `gsfit_rs.GradShafranov`, holds the `equilibrium` IDS as it solves it, and has `get` only.
For example `gsfit_controller.equilibrium.get(equilibrium_paths.time_slice[:].global_quantities.ip)` reads the plasma current which GSFit reconstructed.
Its IDS property, `equilibrium_ids`, returns a copy of the IDS as a `gsfit_rs.imas.Equilibrium`: writing to the copy does not change `equilibrium`.
GSFit holds every other IDS it uses as the IDS itself, without an object of its own.
For example `gsfit_controller.magnetics` is a `gsfit_rs.imas.Magnetics`, which the database reader made with `allocate` and `set`.

A path only works with the IDS it was built for: `magnetics_ids.get(equilibrium_paths.time_slice[0].time)` raises `TypeError`.

## 3. Reading data: `get`

```python
import numpy as np
import numpy.typing as npt

ip: float = equilibrium_ids.get(equilibrium_paths.time_slice[0].global_quantities.ip)  # [ampere]
ip_all: npt.NDArray[np.float64] = equilibrium_ids.get(equilibrium_paths.time_slice[:].global_quantities.ip)  # shape = (n_time,) [ampere]
psi: npt.NDArray[np.float64] = equilibrium_ids.get(equilibrium_paths.time_slice[:].profiles_2d[0].psi)  # shape = (n_time, n_z, n_r) [weber]
probe_names: npt.NDArray[np.str_] = magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].name)  # shape = (n_probe,)
```

The shape of the result follows the indices:
* An integer or a name selects one element, and adds no dimension.
* Each slice or list of integers adds one dimension.
  The dimensions are added from left to right, in the order of the path, and then come the dimensions of the data itself.
  So `pf_active_paths.coil[:].element[:].geometry.rectangle.r` has the shape `(n_coil, n_element)`.
* A sliced list which has a different length under different elements raises `IndexError`.
  For example, if the coils have different numbers of elements, read one coil at a time: `pf_active_paths.coil["BVLT"].element[:].geometry.rectangle.r`.
* Arrays of data with different lengths under a slice, such as `equilibrium_paths.time_slice[:].boundary.outline.r`, are padded at the end: a float array with NaN, a string array with empty strings.
  Integer arrays have no padding value, so their lengths must agree.

Data which has not been set reads back as the IMAS empty value: NaN for a float, `EMPTY_INT` for an integer, an empty string, or an empty array.
`EMPTY_INT` is -999999999, and is imported with `from gsfit_rs.imas import EMPTY_INT`.

## 4. Writing data: `set`

`set` is the reverse of `get`: the value has the shape which `get` returns for the same path, except that the data's own dimensions can have any length.

```python
equilibrium_ids.set(equilibrium_paths.time_slice[0].global_quantities.ip, 400.0e3)  # [ampere]
magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.r, probe_r)  # shape = (n_probe,) [metre]
magnetics_ids.set(magnetics_paths.b_field_pol_probe["P101"].field.data, probe_field)  # shape = (n_time,) [tesla]
equilibrium_ids.set(equilibrium_paths.time_slice[:].profiles_2d[0].psi, psi)  # shape = (n_time, n_z, n_r) [weber]
```

* The path must end at data, not at a structure.
* The value's shape has two parts:
  * one dimension for each slice or list of integers on the path, with the number of elements it selects, in the order of the path;
  * then the data's own dimensions, of any length.

  So `b_field_pol_probe[:].position.r` over 40 probes takes the shape `(40,)`, and `b_field_pol_probe[:].field.data` takes `(40, n)` for any `n`.
  A value of any other shape raises `ValueError`, giving the path, the value's shape, and the shape needed.
* Under a slice, every element gets an array of the same length.
  Arrays of different lengths, such as each probe's own `field.data`, are set one element at a time.
  Unlike `get`, `set` cannot pad, as it could not tell padding from data.
* The value can be anything numpy makes an array of, such as a number, a string, a list, or a numpy array:
  * a float is written from numbers, floats or integers;
  * an integer is written from integers only, which must fit in the data dictionary's 32-bit integers;
  * a string is written from strings.

  A value of another kind, such as a string for a float, or `None`, raises `TypeError`.
* A value is unset by writing its empty value: NaN, `EMPTY_INT`, an empty string, or an empty array.
* A name selects an element which already exists; it does not create one.
  A new element gets its name from `set`, see section 5.
* `set` only checks what the data dictionary defines: the type and the shape.
  Whether the data makes sense, e.g. that names are unique, is not checked.

## 5. Allocating elements: `allocate`

`allocate(path, n_elements)` makes a list of structures hold `n_elements` elements.
It returns nothing.

```python
n_probe: int = len(probe_names)
magnetics_ids.allocate(magnetics_paths.b_field_pol_probe, n_probe)
magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].name, probe_names)
magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.r, probe_r)  # [metre]
magnetics_ids.set(magnetics_paths.b_field_pol_probe[:].position.z, probe_z)  # [metre]
```

* If the list holds fewer than `n_elements` elements, empty elements are added to the end, and the elements already there are kept.
* If it holds `n_elements` already, nothing changes, so calling `allocate` twice with the same number is harmless.
* If it holds more, `allocate` raises `ValueError`: it never removes elements, `pop` and `clear` do.
* To add elements to a list which has some already, allocate the total, and write to the new elements, which come after the others:

  ```python
  n_probe_existing: int = len(magnetics_ids.get(magnetics_paths.b_field_pol_probe[:].name))
  n_probe: int = len(probe_names)
  magnetics_ids.allocate(magnetics_paths.b_field_pol_probe, n_probe_existing + n_probe)
  magnetics_ids.set(magnetics_paths.b_field_pol_probe[n_probe_existing:].name, probe_names)
  ```
* The path must name exactly one list: the list itself, not indexed, with every list above it indexed by one integer or one name.
  So `pf_active_paths.coil[2].element` is allowed, but `pf_active_paths.coil[:].element` and `pf_active_paths.coil[2]` raise `IndexError`.
* A new element is empty: its data is unset, and its own lists have no elements.

### Lists inside lists

The lists inside each element are allocated one element at a time, as a path names exactly one list.
For example, each flux loop has one point in the poloidal plane, `position(0)`:

```python
n_flux_loop: int = len(flux_loop_names)
magnetics_ids.allocate(magnetics_paths.flux_loop, n_flux_loop)
magnetics_ids.set(magnetics_paths.flux_loop[:].name, flux_loop_names)
for flux_loop_name in flux_loop_names:
    magnetics_ids.allocate(magnetics_paths.flux_loop[flux_loop_name].position, 1)
magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].r, flux_loop_r)  # [metre]
magnetics_ids.set(magnetics_paths.flux_loop[:].position[0].z, flux_loop_z)  # [metre]
```

A PF coil with one element per filament:

```python
pf_active_ids.allocate(pf_active_paths.coil, 1)
pf_active_ids.set(pf_active_paths.coil[0].name, "BVLT")
n_filament: int = len(filament_r)
pf_active_ids.allocate(pf_active_paths.coil["BVLT"].element, n_filament)
pf_active_ids.set(pf_active_paths.coil["BVLT"].element[:].geometry.rectangle.r, filament_r)  # [metre]
pf_active_ids.set(pf_active_paths.coil["BVLT"].element[:].geometry.rectangle.z, filament_z)  # [metre]
```

### Lists over time

Some lists have one element per time, such as `equilibrium/time_slice` and `core_profiles/profiles_1d`.
They are allocated like any other list, and then given their times:

```python
times: npt.NDArray[np.float64] = np.array([0.08, 0.10, 0.12])  # [second]
n_time: int = len(times)
equilibrium_ids.allocate(equilibrium_paths.time_slice, n_time)
equilibrium_ids.set(equilibrium_paths.time_slice[:].time, times)  # [second]
```

## 6. Removing elements: `pop` and `clear`

```python
magnetics_ids.pop(magnetics_paths.b_field_pol_probe["P101"])  # the probe named "P101"
magnetics_ids.pop(magnetics_paths.b_field_pol_probe[-1])  # the last probe
magnetics_ids.clear(magnetics_paths.flux_loop)  # every flux loop
```

* `pop` removes exactly one element, so its path ends at one element, selected by an integer, a negative integer or a name.
  Every list above it is indexed by one integer or one name.
* The elements after a popped element move down by one, so their indices change, but their names do not.
  Popping by name is safer than popping by index.
* Some nodes refer to elements by their index, such as `pf_active_paths.circuit[0].connections`, which refers to the coils and the supplies by their positions.
  `pop` does not change them, so after a coil is popped they can point at the wrong coils.
* `clear` removes every element of exactly one list, which its path names as for `allocate`.

## 7. Summary of what each path must select

| Method | The path ends at | Each list above the end |
|---|---|---|
| `get(path)` | data | any index |
| `set(path, value)` | data | any index |
| `allocate(path, n_elements)` | a list, not indexed | one element: an integer or a name |
| `pop(path)` | one element of a list: an integer or a name | one element: an integer or a name |
| `clear(path)` | a list, not indexed | one element: an integer or a name |

## 8. Errors

| Error | Raised when |
|---|---|
| `TypeError` | the path was built for another IDS; it ends at the wrong kind of node, e.g. a structure given to `set`, or data given to `allocate`; or the value is of the wrong kind, e.g. a string for a float, or `None` |
| `IndexError` | an index is out of range or a name is not found; a sliced list is jagged; or the path given to `allocate`, `pop` or `clear` does not name exactly one list, or one element |
| `ValueError` | the value given to `set` does not have the shape needed; an integer does not fit in 32 bits; numpy cannot make an array of the value, e.g. nested lists of different lengths; or `allocate` is given fewer elements than the list holds |

Each message names the path, e.g. `b_field_pol_probe(:)/position/r`.
