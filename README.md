# GSFit: Grad-Shafranov Fit
[![BSD-3-Clause License](https://img.shields.io/badge/License-BSD--3--Clause-green)](LICENSE)

[![Rust](https://img.shields.io/badge/Rust-2024_edition-red?logo=rust&logoColor=white)](https://www.rust-lang.org/) 
[![Rust coverage: Rust tests](https://img.shields.io/endpoint?url=https://tokamak-energy.github.io/gsfit/rust_coverage_from_rust_tests/coverage-badge.json&label=Rust%20coverage:%20Rust%20tests&logo=rust&logoColor=white)](https://tokamak-energy.github.io/gsfit/rust_coverage_from_rust_tests/html/)
[![Rust coverage: Python tests](https://img.shields.io/endpoint?url=https://tokamak-energy.github.io/gsfit/rust_coverage_from_python_tests/coverage-badge.json&label=Rust%20coverage:%20Python%20tests&logo=rust&logoColor=white)](https://tokamak-energy.github.io/gsfit/rust_coverage_from_python_tests/html/)
[![Rust coverage: Rust + Python tests](https://img.shields.io/endpoint?url=https://tokamak-energy.github.io/gsfit/rust_coverage_from_rust_and_python_tests/coverage-badge.json&label=Rust%20coverage:%20Rust%20%2B%20Python%20tests&logo=rust&logoColor=white)](https://tokamak-energy.github.io/gsfit/rust_coverage_from_rust_and_python_tests/html/)
[![dependency status](https://deps.rs/repo/github/tokamak-energy/gsfit/status.svg?path=rust%2F)](https://deps.rs/repo/github/tokamak-energy/gsfit?path=rust%2F)

[![Python 3.11|3.12|3.13|3.14|3.15](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Python coverage: Python tests](https://img.shields.io/endpoint?url=https://tokamak-energy.github.io/gsfit/python_coverage_from_python_tests/coverage-badge.json&label=Python%20coverage&logo=python&logoColor=white)](https://tokamak-energy.github.io/gsfit/python_coverage_from_python_tests/html/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) 
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](http://mypy-lang.org/)

[![gsfit_rs.imas generated from IMAS DD](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2Ftokamak-energy%2Fgsfit%2Fmain%2Frust%2Fimas%2Fsrc%2Fimas_dd_version.txt&search=%5E%28%5B0-9%5D%5B%5E-%5Cs%5D%2A%28%3F%3A-%5B0-9%5D%2B%29%3F%29%28%3F%3A-g%5B0-9a-f%5D%2B%29%3F%28-dirty%29%3F&replace=%241%242&label=gsfit_rs.imas%20generated%20from%20IMAS%20DD&color=lightgrey)](rust/imas/src/imas_dd_version.txt)
[![IMAS DD latest](https://img.shields.io/github/v/release/iterorganization/IMAS-Data-Dictionary?label=IMAS%20DD%20latest&color=lightgrey)](https://github.com/iterorganization/IMAS-Data-Dictionary/releases)
[![IMAS DD develop commits ahead](https://img.shields.io/github/commits-since/iterorganization/IMAS-Data-Dictionary/latest/develop?label=IMAS%20DD%20develop%20commits%20ahead&color=lightgrey)](https://github.com/iterorganization/IMAS-Data-Dictionary/commits/develop)

> **GSFit project update**: Recently, there has been a lot of reorganization, several merges contained more than 100k line changes. We are nearing the end of this and soon will stabilize the codebase and documentation. `v1.0.0` will mark the first stable release.

GSFit is a modern tokamak equilibrium code.
Developed by Tokamak Energy Ltd. for use on ST40, the world's highest field spherical tokamak.
GSFit's main purpose is to reconstruct the equilibrium from experimental measurements.
Beyond the main purpose, if the user doesn't supply any constraints and imposes `p_prime` and `ff_prime`, then GSFit will solve the forward (predictive) Grad-Shafranov equation.
We also include two analytic solutions to the Grad-Shafranov equation.
For a complete list of features, see [Sect. 2: What GSFit can do](#2-what-gsfit-can-do).

The Grad-Shafranov equation is the equilibrium solution to the ideal, single-fluid, MHD equations, assuming axisymmetry.
The Grad-Shafranov equation has two free degrees of freedom, often referred to as the source functions: the pressure gradient `p_prime` and `ff_prime`, where `f` gives rise to the poloidal plasma current. 
To reconstruct an equilibrium, GSFit uses diagnostics, most importantly the magnetics, to simultaneously solve the non-linear Grad-Shafranov equation while optimising the `p_prime` and `ff_prime` degrees of freedom to minimise the difference between the experimental "measured" values and the "calculated" values.
A forward solve instead takes `p_prime` and `ff_prime` as given, and needs no diagnostics.
More details about the algorithms used can be found in the excellent paper [J.-M. Moret, *et. al.*, "Tokamak equilibrium reconstruction code LIUQE and its real time implementation", Fusion Eng. Design, 91, 2015](https://doi.org/10.1016/j.fusengdes.2014.09.019).

GSFit's numerical solver is written in Rust for speed and robustness, and the user interface / set-up is written in Python for its convenience.

The goal of GSFit is high accuracy, not performance; when something can be calculated accurately, it **should** be calculated accurately regardless of computational cost.

GSFit follows the IMAS Data Dictionary's coordinate convention, COCOS 17, as described in [O. Sauter and S. Y. Medvedev, "Tokamak Coordinate Conventions: COCOS", Comput. Phys. Commun. 184, 2013](https://doi.org/10.1016/j.cpc.2012.09.010).
Where, in summary, the poloidal flux is the total flux, measured in weber, and the poloidal angle increases clockwise, in the usual plot with R to the right and Z upwards, starting from the outboard mid-plane.
**For now, the one exception remains: the poloidal angle of Mirnov coils: `magnetics/b_field_pol_probe(:)/poloidal_angle`, which keeps GSFit's earlier COCOS 13 convention.**

**Why Rust and Python?**

Rust is a compiled, high-performance language, nearly as fast as C and Fortran.
It includes modern tooling such as a package manager and centralised registry (cargo and [crates.io](https://crates.io/)), autoformatting ([`rustfmt`](https://github.com/rust-lang/rustfmt)), and has [testing built into the language](https://doc.rust-lang.org/rust-by-example/testing/unit_testing.html).
Rust enforces strict ownership rules, making programs extremely memory efficient without requiring any extra effort.
These rules also eliminate entire classes of memory issues.
Additionally, Rust has zero-cost abstractions, allowing object-oriented programming (implementations) to be used without a performance penalty.
For more information, the official [Rust book](https://doc.rust-lang.org/stable/book/) gives a complete introduction to the language with examples.

Python is ubiquitous within the fusion industry.
Using Python allows easy integration into existing workflows. For example, in
[examples/example_02__mastu__freegsnke_data.ipynb](examples/example_02__mastu__freegsnke_data.ipynb), we reconstruct an equilibrium using synthetic "measured" data produced by the open source forward Grad-Shafranov solver [FreeGSNKE](https://github.com/FusionComputingLab/freegsnke).

# 1. Installation and environment

## 1.1 Python environment
GSFit can be run on Python 3.11, 3.12, 3.13, 3.14, and 3.15.

`uv` is both an environment and package manager and is recommended.
There are several other Python virtual environment providers which *should* work, but we have not tested against them.

```shell
# Install the `uv` environment and package manager
python -m pip install uv

# Creating and activating a virtual environment
uv venv --python=3.15
source .venv/bin/activate
```

## 1.2 Installing from PyPI
GSFit is available on the [PyPI package registry](https://pypi.org/project/gsfit/) as a pre-compiled binary.
The binary is compiled for Linux, macOS (Apple silicon), and Windows.
For Linux the **"manylinux2014"** build system is used, which typically can be run on any Linux machine newer than 2014.

All of the packages GSFit depends on are listed in the [pyproject.toml](pyproject.toml).
These are divided into essential packages which are always required for any run and optional packages which can be installed for different purposes.
An example of optional packages are machine-specific database readers.

```shell
# Install GSFit from the PyPI package registry, with only the essential packages
uv pip install gsfit
# or install GSFit from the PyPI package registry, with the "developer" packages
uv pip install "gsfit[dev]"
# or install GSFit with reading/writing to/from ST40's experimental database
uv pip install "gsfit[with_st40_mdsplus]"  # (this will only work within Tokamak Energy's network)
# or install GSFit with FreeGS and FreeGSNKE, which the examples using their synthetic data need
uv pip install "gsfit[with_freegs_and_freegsnke]"
# or install GSFit with IMAS, which the `imas` database writer needs
uv pip install "gsfit[with_imas]"
# or any combination
uv pip install "gsfit[dev,with_st40_mdsplus]"
```

## 1.3 Compiling and installing from source code

<details name="install-os" open>
<summary><b>Linux</b></summary>

```shell
# Install the Rust compiler (only needs to be done once)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Clone a copy of GSFit from GitHub
git clone git@github.com:tokamak-energy/gsfit.git
cd gsfit

# Install GSFit
uv pip install --reinstall --editable .
# or install with the "developer" packages, such as `pytest` and `mypy`
uv pip install --reinstall --editable ".[dev]"
```

</details>

<details name="install-os">
<summary><b>macOS</b></summary>

```shell
# Install the Rust compiler (only needs to be done once)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Clone a copy of GSFit from GitHub
git clone git@github.com:tokamak-energy/gsfit.git
cd gsfit

# Install GSFit
uv pip install --reinstall --editable .
# or install with the "developer" packages, such as `pytest` and `mypy`
uv pip install --reinstall --editable ".[dev]"
```

</details>

<details name="install-os">
<summary><b>Windows</b></summary>

```powershell
# Download and install Rust compiler
# run rustup-init.exe from https://www.rust-lang.org/tools/install

# Clone a copy of GSFit from GitHub
git clone git@github.com:tokamak-energy/gsfit.git
cd gsfit

# Install GSFit
uv pip install --reinstall --editable .
# or install with the "developer" packages, such as `pytest` and `mypy`
uv pip install --reinstall --editable ".[dev]"
```

</details>

# 2. What GSFit can do

## 2.1 Equilibrium reconstruction

## 2.2 Forward (predictive) Grad-Shafranov solving

## 2.3 Analytic solutions to the Grad-Shafranov equation

## 2.4 Benchmarks against FreeGS and FreeGSNKE

## 2.5 Diagnostics and constraints

## 2.6 Source functions and degrees of freedom

## 2.7 Vacuum fields and circuit equations

# 3. How GSFit works
GSFit's inputs and results are held in IDSs (Interface Data Structures), from the [IMAS Data Dictionary](https://github.com/iterorganization/IMAS-Data-Dictionary).
Each IDS describes one part of the machine or of the plasma, for example `pf_active` holds the poloidal field coils, `magnetics` the magnetic sensors, and `equilibrium` the reconstructed equilibrium.
GSFit's IDSs are Rust structs, generated from the Data Dictionary in [`rust/imas/`](rust/imas/), and they are read and written from Python through `gsfit_rs.imas`, whose bindings are in [`rust/imas_python_bindings/`](rust/imas_python_bindings/).

<details name="code-flow-theme" open>
<summary><b>Light</b></summary>
<img src="https://tokamak-energy.github.io/gsfit/code_flow/code_flow_light.svg" alt="How GSFit's settings, Python database reader and Rust IDSs flow into a reconstructed equilibrium">
</details>

<details name="code-flow-theme">
<summary><b>Dark</b></summary>
<img src="https://tokamak-energy.github.io/gsfit/code_flow/code_flow_dark.svg" alt="How GSFit's settings, Python database reader and Rust IDSs flow into a reconstructed equilibrium">
</details>

The figure shows how the settings, the database reader and the IDSs flow into a reconstructed equilibrium, from left to right:
* **XML settings**: each IDS has its own settings file, which `GSFIT_code_settings.xml` links to, e.g. [`pf_active/pf_active.xml`](python/gsfit/settings/default/pf_active/pf_active.xml) says where the PF coils' data is read from.
* **Empty IDS**: each IDS is made from its settings, which it records in its `code/parameters`.
* **Database reader**: the `database_reader` fills each IDS from a database, e.g. ST40's MDSplus trees, or from a FreeGS or FreeGSNKE simulation.
  The database reader is written in Python (the `.py` badge), so that a reader for any database can be written, and the IDSs are Rust (the `.rs` badge).
* **Filled IDS**: `pf_active`, `tf` and `wall`, which give the coil currents, the vacuum toroidal field and the limiter, are the minimum GSFit needs.
  Optional IDSs, such as `magnetics`, which GSFit can use but does not need, are read in the same way.
* **`equilibrium` IDS**: it is made empty, with one time-slice for each time to reconstruct, which [`timeslices.xml`](python/gsfit/settings/default/timeslices.xml) gives, as which times to reconstruct is the run's choice.
  `GradShafranov` fills it from GSFit's own settings, [`equilibrium/equilibrium.xml`](python/gsfit/settings/default/equilibrium/equilibrium.xml), which say which magnetic sensors to use and the numerical grid.
  The filled IDSs are copied into it, interpolated onto the time-slices, and it is then solved.
* **`GradShafranov`**: the Rust class, `gsfit_rs.GradShafranov`, which fills the empty `equilibrium` IDS from its settings, copies the filled IDSs into it, and solves it.

## 3.1 Initialisation
GSFit's solver and numerics are programmed in Rust, with the initialisation done within Python.

The communication between Python and Rust is handled by the [`PyO3`](https://crates.io/crates/pyo3) crate.
The solver is the crate [`rust/gsfit/`](rust/gsfit/), which has no Python in it, so that other languages can be bound to it too, and its Python bindings, the extension module `gsfit_rs`, are the crate [`rust/gsfit_python_bindings/`](rust/gsfit_python_bindings/).
From the Python side the integration is seamless, and a general user would not know if a function / class is written in Python or Rust.
In a similar way, a user interacting with `numpy` does not know if they are calling Python, C or Fortran.

Each IDS is held by its own Rust class, e.g. `gsfit_rs.imas.Magnetics` for the `magnetics` IDS, except the `equilibrium` IDS, which `gsfit_rs.GradShafranov` holds as it solves it:
* **`equilibrium`** holds a time-slice for each time to reconstruct, and the reconstruction's settings: the $(R, Z)$ grid, the `p_prime` and `ff_prime` source functions, and the constraints, which include which sensors to fit and their weights. The other IDSs are copied into it, and it holds the Green's tables and the reconstructed equilibrium
* **`pf_active`** the PF coils: the geometry of their filaments, and their measured currents or voltages
* **`pf_passive`** the toroidally conducting structures, such as the vacuum vessel and passive plates: their geometry and resistivity. Which of them to fit, and their degrees of freedom, are set by the `equilibrium` settings, in `equilibrium/pf_passive_dof.xml`
* **`tf`** the vacuum toroidal field, times the major radius
* **`wall`** the limiter: the vacuum vessel's contour, and the components which protrude inside it
* **`magnetics`** (optional) the magnetic sensors: the poloidal field probes, flux loops, Rogowski coils, diamagnetic flux and plasma current. It also holds the constraints at points which can move: the isoflux, isoflux boundary and stationary point constraints. Note the flux loops are in weber
* **`pulse_schedule`** (optional) the gap definitions, whose values are calculated from the reconstructed equilibrium
* **`core_profiles`** (optional) the kinetic profiles, e.g. from Thomson scattering, which the pressure constraints are made from. It is only read when the equilibrium fits pressure

Below is a minimal example from [`examples/example_01__st40__experimental_data__magnetics_only.py`](examples/example_01__st40__experimental_data__magnetics_only.py):
```python
# Note, this example will only run inside Tokamak Energy's network

from gsfit import Gsfit
from gsfit_rs.imas import equilibrium_paths

pulseNo = 12050  # A real experimental shot

# Construct the GSFit object, which reads the settings
gsfit_controller = Gsfit(
    pulseNo=pulseNo,
    run_name="TEST01",
    run_description="Test run",
    write_to_mds=True,
    settings_path="default",
)

# Run: read the IDSs, solve the inverse Grad-Shafranov equation, and write the results
gsfit_controller.run()

# Each quantity is read by its IMAS Data Dictionary path, e.g. the plasma current
equilibrium = gsfit_controller.equilibrium

# Get the plasma current as a function of time
time = equilibrium.get(equilibrium_paths.time_slice[:].time)  # a numpy float64 array [second]
ip = equilibrium.get(equilibrium_paths.time_slice[:].global_quantities.ip)  # a numpy float64 array [ampere]

# Get the plasma current at the first time slice
ip_first = equilibrium.get(equilibrium_paths.time_slice[0].global_quantities.ip)  # a python float [ampere]
```

To improve reliability and traceability, the number of arguments needed to initialise the `gsfit_controller` object is <ins>deliberately kept to a minimum</ins>.
The `settings_path="default"` argument tells GSFit to use the settings (XML files) from this directory [`python/gsfit/settings/default/`](python/gsfit/settings/default/).
Storing all the settings needed to run GSFit in XML files allows changes to be tracked through Git.
Each settings file names its XSD schema, from [`python/gsfit/settings_schema/xsd/`](python/gsfit/settings_schema/xsd/), which documents the settings with their types and units.

The settings are easiest to edit with the open-source [XML Form Editor](https://github.com/pfbuxton/xml-form-editor) VS Code extension ([extension marketplace](https://marketplace.visualstudio.com/items?itemName=pfbuxton.xml-form-editor)).
It uses the schemas to show each settings file as a form: settings are shown with their documentation and units, values are checked as you type, and the files linked from `GSFIT_code_settings.xml` can be searched and edited from one form.
To use it, open a settings file and click **Open Form Editor to the Side** in the editor title bar, or right-click the file in the Explorer and choose **Open in Form Editor**.

<details name="xml-form-editor-theme" open>
<summary><b>Light</b></summary>
<p align="center">
  <a href="https://marketplace.visualstudio.com/items?itemName=pfbuxton.xml-form-editor">
    <img src="https://raw.githubusercontent.com/tokamak-energy/gsfit/main/documentation/xml_form_editor/xml_form_editor_light.svg" width="800" alt="GSFit's settings, GSFIT_code_settings.xml, open in the XML Form Editor VS Code extension">
  </a>
</p>
</details>

<details name="xml-form-editor-theme">
<summary><b>Dark</b></summary>
<p align="center">
  <a href="https://marketplace.visualstudio.com/items?itemName=pfbuxton.xml-form-editor">
    <img src="https://raw.githubusercontent.com/tokamak-energy/gsfit/main/documentation/xml_form_editor/xml_form_editor_dark.svg" width="800" alt="GSFit's settings, GSFIT_code_settings.xml, open in the XML Form Editor VS Code extension">
  </a>
</p>
</details>

### Initial plasma-current guess

The initial toroidal current density is a smooth quadratic distribution centred at `cur_r`, `cur_z`:

```text
j_phi(R, Z) = C * max(1 - ((R - cur_r) / minor_radius)^2
                          - ((Z - cur_z) / (minor_radius * elongation))^2, 0)
```

`C` is calculated on the discrete plasma grid so that the integrated current equals the configured initial `ip`. The edge of this current-density support is an initial numerical guess, not an LCFS or an inverse-problem constraint. The configured ellipse must lie inside the plasma grid and vessel and must not contain a limiter point.

Custom settings directories must give `minor_radius`, in metres, and the dimensionless `elongation` in `equilibrium/initial_guess.xml`: its XSD schema requires them, and `gsfit_rs.GradShafranov`, which is built from the settings, refuses settings which leave them out.

## 3.2 Adding a new experimental device or coupling to a new forward Grad-Shafranov code
The information needed to run GSFit comes from two sources:

1. **[`python/gsfit/settings/`](python/gsfit/settings/)**: Contains parameters in XML files, such as:
    * the maximum number of iterations,
    * which magnetic sensors to use in the reconstruction,
    * the degrees of freedom given to `p_prime` and `ff_prime`,
    * <ins>**and**</ins> which `database_reader` to use.
2. **[`python/gsfit/database_readers/`](python/gsfit/database_readers/)**: Connects to machine-specific databases to read experimental results in, such as:
    * geometry and current in poloidal field coils
    * measured signals from magnetic sensors
    * isoflux constraints

These two sources of information are combined to initialise the Rust objects needed to run GSFit (as described in [section 3.1](#31-initialisation)).

Writing to the database is done through [`python/gsfit/database_writers/`](python/gsfit/database_writers/).
Multiple database writers can be added or none at all.
We include:
* `imas`: Writes results to an official IMAS-Python `equilibrium` IDS object.
* `tokamak_energy_mdsplus_new`: Writes results to Tokamak Energy's MDSplus tree.
* `log`: Writes to log files.
* `none`: Does not write results to any database.

We welcome and are happy to include configurations for other devices.

## 3.3 Decision on coils vs PSUs
On many tokamaks, including ST40, several PF coils are connected to a single PSU.
For ST40 we have the `BVLT` and `BVLB` PF coils, both connected to the `BVL` PSU.

Several equilibrium reconstruction codes treat the PSU current as a measurement with an associated degree of freedom.
To allow for this degree of freedom we would need to tell GSFit which PF coil is connected to which PSU.
This is quite burdensome and **to keep GSFit simple to initialise, we have decided to only consider "coils"**.
The work-around, if you want to have the PSU currents as a degree of freedom, is to combine all of the PF coils connected to a single power supply into a single coil.
On ST40 we could create a PF coil called `BVL_combined` which contains both `BVLT` and `BVLB`.

# 4. Citing GSFit
We intend on publishing a paper on GSFit.
While GSFit is unpublished, please cite it as "P. F. Buxton, GSFit, https://github.com/tokamak-energy/gsfit, 2025"

Please use the **GSFit** nomenclature, <ins>**not**</ins> GS-Fit, GSFIT, or g/s fit.

<!--
# 5. Testing
```shell
cd rust
cargo install cargo-llvm-cov
rustup component add llvm-tools-preview
cargo llvm-cov --html  # generates target/llvm-cov/html/index.html
```
-->


<!-- # 4 Useful Rust code for debugging
```rust
use std::time::Instant;
let start = Instant::now();
// code you want to time
let duration = start.elapsed();
println!("Time elapsed = {:?}", duration);
```

Write to file:
```rust
// Imports
use std::fs::File;
use std::io::{BufWriter, Write};
// write to file
let file = File::create("psi_2d_coils.csv").expect("can't make file");
let mut writer = BufWriter::new(file);
for row in psi_2d_coils.rows() {
    let line: String = row.iter()
        .map(|&value| value.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(writer, "{}", line).expect("can't write line");
}
writer.flush().expect("can't flush writer");
``` -->


<!-- ruff check --select I --fix . -->


<!--
# To install gnuplot

curl -LO https://sourceforge.net/projects/gnuplot/files/gnuplot/6.0.2/gnuplot-6.0.2.tar.gz
tar xzf gnuplot-6.0.2.tar.gz && cd gnuplot-6.0.2
./configure --prefix=$HOME/local --without-x --without-qt
make -j && make install
export PATH=$HOME/local/bin:$PATH

-->


<!--

```terminal
rustup update
```

To update `uv`
```terminal
pip install --upgrade pip
pip install --upgrade uv
uv python upgrade
```

-->


<!--

Mutation testing:
```
cargo mutants -d rust -f greens.rs --re d2_psi_d_z2_self_fraction --copy-target=true
```
The `--copy-target=true`

-->
