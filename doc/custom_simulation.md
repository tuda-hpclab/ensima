# Using ENSIMA with a Custom Simulation

ENSIMA is not limited to OpenForm. Any simulation can be plugged in by subclassing two abstract base classes and passing them to `main()`.

## Examples

Three runnable examples show the whole integration: simulation and file-modifier classes, custom arguments and a run script.

| | [`examples/custom_simulation/`](../examples/custom_simulation/) | [`examples/calculix_simulation/`](../examples/calculix_simulation/) | [`examples/openfoam_simulation/`](../examples/openfoam_simulation/) |
|---|---|---|---|
| Solver | A toy Python script with a closed-form result | [CalculiX](http://www.calculix.de/), an open-source finite element solver | [OpenFOAM](https://www.openfoam.com/), an open-source CFD code |
| Model | Two formulas | A steel strip bent by a punch force and released: elastic-plastic, large deformation, springback | Laminar flow (Re = 500) through a 2D planar diffuser; the mesh is rebuilt for every design |
| Parameters → outputs | `param1`, `param2` → `output1`, `output2` | `yield_stress`, `punch_force` → `shape_error`, `max_peeq` | `area_ratio`, `diffuser_length` → `neg_pressure_recovery`, `outlet_nonuniformity` |
| Time per run | Instant (`--solver_delay` to slow it down) | 1–10 s | 2–20 s |
| Needs | Nothing | CalculiX, see [below](#installing-calculix) | Docker (image `opencfd/openfoam-run:2406`, pulled on the first run) or a sourced OpenFOAM |
| Mixture of experts | [`test/test_read_geometry.py`](../test/test_read_geometry.py) | `run_moe.py`, see [section 8](#8-mixture-of-experts-with-a-custom-simulation) | `run_moe.py`, see [section 8](#8-mixture-of-experts-with-a-custom-simulation) |
| Tests | [`test/test_custom_simulation.py`](../test/test_custom_simulation.py) | [`test/test_calculix_simulation.py`](../test/test_calculix_simulation.py) (solver tests skipped without CalculiX) | [`test/test_openfoam_simulation.py`](../test/test_openfoam_simulation.py) (solver tests skipped without OpenFOAM) |

Start with the toy example to see the interface; read the CalculiX example to see what wrapping a real solver takes ([walkthrough](#6-wrapping-a-real-solver-the-calculix-example)).

```sh
python examples/custom_simulation/run.py                         # serial
python examples/custom_simulation/run.py --parallel_samples 2    # parallel
python examples/calculix_simulation/run.py --parallel_samples 2  # needs CalculiX
python examples/openfoam_simulation/run.py --parallel_samples 2  # needs Docker or OpenFOAM
python examples/calculix_simulation/run_moe.py                   # mixture of experts, CalculiX
python examples/openfoam_simulation/run_moe.py                   # mixture of experts, OpenFOAM
```

Each run script copies its templates into a working directory (`--workdir`, default `./<example>_run`) and continues from the results collected there.

---

## Overview

Three steps are required to integrate a custom simulation:

1. **[Prepare the results CSV](#1-the-results-csv)** — a structured file that stores past simulation results and is read at startup to provide initial training data.
2. **[Implement `simulation.py`](#2-simulationpy--subclass-basesimulation)** — subclass `BaseSimulation`, implement `run()`, and pass your class to `main()`.
3. **[Implement `file_modifier.py`](#3-file_modifierpy--subclass-basefilemodifier-optional)** — subclass `BaseFileModifier` and implement `set_design_parameters()`. Only needed if your simulator reads parameters from an input file.

Two further steps are optional:

4. **[Custom args](#4-argspy--custom-command-line-arguments-optional)** — extend `parse_arguments` with simulation-specific flags.
5. **[Run script](#5-the-run-script)** — a small Python script that hard-codes all settings, avoiding a long command line.

### Checklist

Easy to miss, and each one makes a run fail or hang:

- [ ] **The CSV is in ENSIMA's format** (`$ Row Format:` header, `START`/`END` markers), not a plain CSV, and its column names match `--x_fields` / `--y_fields`. See [section 1](#1-the-results-csv).
- [ ] **Bounds are given for every continuous x field** via `--user_constraints` when the CSV has fewer than two rows. ENSIMA stops with an error naming the missing fields otherwise.
- [ ] **The run script has an `if __name__ == "__main__":` guard.** Parallel runs start worker processes that import the script again; without the guard each worker starts a new optimization.
- [ ] **Your classes are defined at module level** (not inside a function), so they can be sent to the worker processes.
- [ ] **Parallel runs don't share files they write.** Give each run its own input copy and output names (e.g. with `self.iteration`), and touch shared files (input template, results CSV) only while holding the lock. See [parallel runs](#parallel-runs---parallel_samples--1).
- [ ] **A failed run returns NaN** instead of raising, so one bad sample doesn't stop the optimization.
- [ ] **Module names are unique** if several simulations live on the same `sys.path` (e.g. `ccx_simulation.py` rather than a second `simulation.py`).

---

## 1. The results CSV

ENSIMA reads initial training data from a CSV at startup. A ready-to-use template is provided at [`doc/example_results.csv`](example_results.csv). The file must follow this structure:

```
$---------------------------------------------------------------
$ Row Format:
$ param1 , param2 , output1 , output2 ,
$---------------------------------------------------------------
START
0.5 , 1.2 , 3.41 , 0.82
1.0 , 0.9 , 2.10 , 1.54
END
```

Rules:
- A `$ Row Format:` line must be present, followed immediately by a `$`-prefixed line listing column names separated by commas.
- Data rows sit between `START` and `END` markers.
- **Column names must match `--x_fields` and `--y_fields` exactly** — the parser maps columns by name, so their order does not matter.
- Extra columns are allowed and ignored. Rows with a missing or non-numeric value in an x or y column are skipped.
- An optional `type` column labels each row with a job name. If it is present, only the rows of the current `--jobname` are used for training; otherwise all rows are used.

**Cold start.** If you have no prior results, the CSV can have an empty data section — headers and `START`/`END` with no data rows. The first samples are then drawn at random from the search space. Because the search space cannot be derived from data in that case, every continuous x field needs bounds via `--user_constraints` (ENSIMA stops with an error naming the missing fields otherwise). The same applies when the CSV holds a single row.

**Appending results.** Each simulation run should append its result to the CSV so the surrogate model stays current across restarts. Call `self.append_result(y, lock)` from `run()` (see below): it matches values to columns by name, fills a `type` column with the job name if there is one, and holds the lock while writing so parallel runs cannot overwrite each other.

---

## 2. `simulation.py` — subclass `BaseSimulation`

Create a file in your project and subclass `BaseSimulation` from `ensima.classes.base_simulation`:

```python
# my_project/simulation.py
import subprocess
import numpy as np
from ensima.classes.base_simulation import BaseSimulation


class MySimulation(BaseSimulation):

    def run(self, file_modifier, lock, type_filter: bool = False) -> np.ndarray:
        # 1. Write the proposed parameters into the input file(s), holding the lock
        params = self.write_parameters(file_modifier, lock)   # {x_field: value}

        # 2. Run the simulation
        y = self._run(params)

        # 3. Append the result to the CSV (holding the lock)
        self.append_result(y, lock)
        return y

    def _run(self, params: dict) -> np.ndarray:
        """
        Invoke the simulator and return shape (1, n_outputs).

        Typical patterns:
          subprocess:   subprocess.run(["my_solver", "--config", "input.cfg"], check=True)
          Python API:   result = my_solver_lib.run(params)
          remote call:  result = client.evaluate(params)

        On failure, return np.full((1, n_outputs), np.nan): the optimizer
        logs a warning and does not train on that sample.
        """
        raise NotImplementedError
```

What the base class provides:

| Member | Purpose |
|---|---|
| `self.args`, `self.next_sample`, `self.iteration` | Arguments, the proposed sample (shape `(1, n_x)`) and the run number (unique across parallel runs). |
| `self.parameters()` | The proposed sample as `{x_field: value}`. |
| `self.write_parameters(file_modifier, lock)` | Calls `file_modifier.set_design_parameters(...)` while holding the lock; returns the parameters. Does nothing if `file_modifier` is `None`. |
| `self.append_result(y, lock)` | Appends the sample and its outputs to `--output`, holding the lock. |
| `progress()` | Optional. Percent of the run that completed (default `100`). Shown in the results table. |
| `cleanup()` | Optional. Remove temporary files of the run. Called after each run. |
| `before_optimization(args)` / `after_optimization(args)` | Optional class methods, called **once** before the first and after the last iteration (also after an error), e.g. to start and stop a license server. |
| `default_constraints` | Optional class attribute: search-space bounds for x fields that have no `--user_constraints` entry. |
| `manages_lock` | Advanced, see below. Default `False`. |

### Parallel runs (`--parallel_samples > 1`)

Simulations run in separate processes. Your classes must be defined at module level (so they can be pickled), and all runs share one `lock`:

- Use the lock (or the helpers above) whenever you touch files shared by all runs — the input file and the results CSV.
- If your simulator reads the shared input file *later* (after `write_parameters` returned), another run may overwrite it in between. Either hold the lock until the simulator has read it, or copy the input file to a per-run file while holding the lock and run the simulator on the copy — that is what the [example](../examples/custom_simulation/simulation.py) does.
- `manages_lock = True` is only for simulations that need the lock to stay held after the file modifier is constructed and release it themselves (the built-in OpenForm workflow does this). With the default `False`, the optimizer releases it right away.

When running serially, `lock` is `None`; the helpers handle that.

**Job name.** Passing `simulation_class` to `main()` always runs your simulation. If `--jobname` is not set, it defaults to `custom`; it is used for the default input-file name, the `type` label in the CSV and the names of result files.

---

## 3. `file_modifier.py` — subclass `BaseFileModifier` (optional)

Create a file in your project and subclass `BaseFileModifier` from `ensima.classes.base_file_modifier`:

```python
# my_project/file_modifier.py
import os
from ensima.classes.base_file_modifier import BaseFileModifier


class MyFileModifier(BaseFileModifier):

    @classmethod
    def input_path(cls, args) -> str:
        """Which file to modify. Default: <path>/<jobname>.dat"""
        return os.path.join(args.path, "input.cfg")

    def set_design_parameters(self, parameters: dict) -> None:
        """Write the proposed parameter values into the simulator's input file."""
        with open(self.input_file) as f:
            content = f.read()
        for key, value in parameters.items():
            # adapt to your file format — regex, keyword substitution, etc.
            content = content.replace(f"${{{key}}}", str(value))
        with open(self.input_file, "w") as f:
            f.write(content)

    def get_design_parameters(self) -> dict:
        """Optional: read the current values back from the file."""
        ...
```

`BayesianOptimization` constructs the file modifier once per simulation as:

```python
MyFileModifier(
    MyFileModifier.input_path(args),
    log_level=args.log_level,
    prefix="Iteration i/n",
)
```

If your `__init__` takes other arguments, keep accepting `log_level` and `prefix` as keyword arguments. If you pass no `file_modifier_class` to `main()`, `run()` receives `None`.

---

## 4. `args.py` — custom command-line arguments (optional)

If your simulation needs flags beyond ENSIMA's built-in list, parse them first and hand the rest to ENSIMA's `parse_arguments` (which rejects unknown flags):

```python
# my_project/args.py
import argparse
import sys
from ensima.helpers.parse_args import parse_arguments as ensima_parse_arguments


def parse_arguments(arg_list=None):
    if arg_list is None:
        arg_list = sys.argv[1:]
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--solver_binary", type=str, default="my_solver")
    extra, remaining = parser.parse_known_args(arg_list)

    args = ensima_parse_arguments(remaining)
    args.__dict__.update(vars(extra))
    return args
```

---

## 5. The run script

Rather than a long command line, prepare a small Python script that hard-codes all settings for your use case — the same pattern used by the scripts in [`examples/`](../examples/):

```python
# my_run.py
from my_project.args import parse_arguments   # or ensima.helpers.parse_args
from ensima.optimize import main

from my_project.simulation import MySimulation
from my_project.file_modifier import MyFileModifier  # omit if not needed

if __name__ == "__main__":
    args = parse_arguments([
        "-j",           "my_job",
        "--x_fields",   "param1", "param2",
        "--y_fields",   "output1", "output2",
        "--user_constraints", '{"param1": [0, 2], "param2": [0, 2]}',
        "--path",       "/path/to/job/directory",
        "--output",     "/path/to/results.csv",
        "--iterations", "20",
        "--log_level",  "INFO",
    ])

    main(
        args=args,
        simulation_class=MySimulation,
        file_modifier_class=MyFileModifier,  # omit if not needed
    )
```

Run it with:

```sh
python my_run.py
```

---

## 6. Wrapping a real solver: the CalculiX example

[`examples/calculix_simulation/`](../examples/calculix_simulation/) connects ENSIMA to the CalculiX finite element solver (`ccx`). It is about 220 lines of code (plus about 70 in `make_mesh.py`, which only generates the model), and most of them deal with CalculiX itself, its input and output formats, not with ENSIMA.

### The model

`strip.inp` holds a steel strip, 50 × 5 × 1 mm, clamped at one end. In step 1 a punch force presses the free end down; in step 2 the force is removed and the strip springs back to a permanently bent shape, like a part after a stamping step. The material is elastic-plastic with linear hardening, and the analysis includes large deformations.

| Design parameter | Range in `run.py` | Meaning |
|---|---|---|
| `yield_stress` | 200–350 MPa | Initial yield stress of the strip material |
| `punch_force` | 4–8 N | Force pressing the free end down |

| Output | Meaning |
|---|---|
| `shape_error` | Distance between the permanent deflection of the free end after springback and `--target_deflection` (default 3 mm) |
| `max_peeq` | Largest equivalent plastic strain, a measure of how much the material was strained |
| `permanent_deflection`, `springback` | Also available for `--y_fields` |

`make_mesh.py` generated `strip.inp`; run it again only to change the mesh.

### The files

| File | Role |
|---|---|
| `ccx_file_modifier.py` | `CalculixFileModifier`. Each parameter sits on the data line(s) after a `** ENSIMA: <name>` comment in `strip.inp` (CalculiX ignores `**` lines), so setting a parameter rewrites those lines and reading it parses them back. `input_path()` points to `<path>/<jobname>.inp`. |
| `ccx_simulation.py` | `CalculixSimulation`, described below, and `read_dat()`, which reads the free-end deflection and the plastic strain from CalculiX's `.dat` output. |
| `ccx_args.py` | Adds `--ccx` (solver command, default `$ENSIMA_CCX` or `ccx`), `--ccx_timeout` and `--target_deflection`. |
| `results.csv` | Four results from real CalculiX runs to start from. |
| `run.py` | Copies `strip.inp` and `results.csv` into the working directory and calls `main()`. |

### What `run()` does

1. **Under the lock:** write the proposed parameters into the shared `strip.inp`, then copy it to `strip_<iteration>.inp`. The copy is private to this run, so parallel runs can't overwrite each other's parameters.
2. **Outside the lock:** run `ccx -i strip_<iteration>` in `--path`, so parallel runs overlap. `OMP_NUM_THREADS` defaults to 1 so parallel runs don't compete for the same cores.
3. **Read the results** from `strip_<iteration>.dat`. If CalculiX exits with an error, times out, or the file lacks either step (e.g. the analysis didn't converge), the outputs are NaN and the optimizer skips the sample.
4. **Append the result** to the results CSV with `self.append_result(y, lock)`.

`progress()` reads how far the analysis got from CalculiX's `.sta` file, and `cleanup()` deletes the run's `.inp`, `.dat`, `.frd`, `.sta`, `.cvg` and `.12d` files. There is no license server, so the `before_optimization` / `after_optimization` hooks are not needed.

### Installing CalculiX

| System | Command |
|---|---|
| Debian / Ubuntu | `sudo apt install calculix-ccx` |
| conda | `conda install -c conda-forge calculix` |
| Windows | Download a build from [calculix.de](http://www.calculix.de/) or use conda |

If `ccx` is not on the `PATH`, point to it with `--ccx /path/to/ccx` or `export ENSIMA_CCX=/path/to/ccx`. Then:

```sh
python examples/calculix_simulation/run.py --iterations 10 --parallel_samples 2
pytest test/test_calculix_simulation.py
```

Without CalculiX, the test file still runs its unit tests and skips the two that need the solver.

---

## 7. A second real solver: the OpenFOAM example

[`examples/openfoam_simulation/`](../examples/openfoam_simulation/) optimizes a laminar 2D diffuser with OpenFOAM's `blockMesh` and `simpleFoam`. It follows the CalculiX example, with three differences worth knowing when wrapping a solver of your own:

- **The input is a folder, not a file.** The case template `diffuser/` is copied to `<jobname>_<iteration>/` for every run. The design parameters are entries of the OpenFOAM dictionary `system/designDict`; `system/blockMeshDict` includes it and computes the geometry with `#eval`, so every design gets a new mesh.
- **The solver runs in a container.** By default `run()` streams the case into `docker run -i opencfd/openfoam-run:2406` and gets the logs and `postProcessing/` back as a tar archive on stdout, so no folder is mounted. `--foam_image native` runs a sourced OpenFOAM installation instead; `--docker` sets the Docker command (e.g. `podman`). `before_optimization()` pulls the image once if it is missing.
- **Convergence is part of the result.** A run that does not reach the residual controls of `system/fvSolution` within 6000 iterations counts as failed and returns NaN, like a crashed run. Very short, very wide diffusers separate strongly and do not converge, which is why `diffuser_length` starts at 1.5.

Both outputs are minimized: `neg_pressure_recovery` is −Cp with Cp = (p_outlet − p_inlet) / (½U²), and `outlet_nonuniformity` is one minus the uniformity index of the outlet velocity. They conflict, since wider diffusers recover more pressure but separate and leave a skewed outlet profile.

---

## 8. Mixture of experts with a custom simulation

The mixture of experts (MoE) trains one expert per known part and weights them by how similar each part's geometry is to the new part. It needs, in addition to the steps above:

1. **A labeled results CSV**: a `type` column holding the part (job) name of every row. `append_result()` fills it with `--jobname`, so new rows are labeled automatically.
2. **The geometry of every part**: `main(args, parts=[(name, geometry), ...])` for the known parts and `--geometry_path` for the new one (`--jobname`). Parts without rows in the CSV are skipped.

A geometry is a file or an `(N, 3)` array of points. The simulation class reads it with its `read_geometry()` class method; the default, `ensima.helpers.read_geometry.read_geometry()`, picks the format from the file extension:

| Extension | Format |
|---|---|
| `.t52` | OpenForm geometry |
| `.csv`, `.xyz`, `.txt`, `.dat` | One point per line: x, y and optionally z, separated by commas, semicolons or white space; header and comment lines (`#`, `$`, `//`) are skipped |
| `.npy` | NumPy array of shape `(N, 2)` or `(N, 3)` |
| `.stl` | ASCII or binary STL (the triangle vertices) |
| `.obj` | Wavefront OBJ (the `v` vertices) |

Two-dimensional points get z = 0. For any other format, override the hook:

```python
class MySimulation(BaseSimulation):
    @classmethod
    def read_geometry(cls, source, log_level="INFO"):
        return my_mesh_reader(source)  # (N, 3) array
```

Both solver examples include a complete MoE run. In each, a training CSV `results_moe.csv` (created by `make_moe_data.py`) holds runs of three parts, and a fourth part is new and has no data. After `--new_expert_start` runs of the new part, the MoE trains an expert of its own for it.

- [`examples/calculix_simulation/run_moe.py`](../examples/calculix_simulation/run_moe.py): the parts are steel strips of four sizes (45 or 50 mm long, 1.0 or 1.1 mm thick; see `ccx_moe_parts.py`), and the new part is `short_thick`. The punch force ranges over 5–12 N here, so that every size bends permanently somewhere in the search space. Each part has its own input file `<part>.inp`, and `CalculixSimulation.read_geometry()` reads the nodes of its `*NODE` block.
- [`examples/openfoam_simulation/run_moe.py`](../examples/openfoam_simulation/run_moe.py): the parts are four diffuser families with a fixed shape each (symmetric or one-sided widening, short or long outlet channel; see `moe_parts.py`). `results_moe.csv` holds runs of three of them, created by `make_moe_data.py`; the new part is `one_sided_long`. Every part's case is meshed once, and `OpenfoamSimulation.read_geometry()` reads its point cloud from OpenFOAM's native mesh file `constant/polyMesh/points`.

---

The OpenForm-specific machinery (license server, progress log parsing, cleanup of solver files, `Rp`/`Fr` default constraints) lives in the built-in `Simulation` class and is not used by custom simulations.
