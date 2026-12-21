# Using ENSIMA with a Custom Simulation

ENSIMA is not limited to OpenForm. Any simulation can be plugged in by subclassing two abstract base classes and passing them to `main()`.

A complete, runnable example lives in [`examples/custom_simulation/`](../examples/custom_simulation/): a toy "solver" called as an external program, its simulation and file-modifier classes, custom arguments and a run script. It is exercised by [`test/test_custom_simulation.py`](../test/test_custom_simulation.py).

```sh
python examples/custom_simulation/run.py                       # serial
python examples/custom_simulation/run.py --parallel_samples 2  # parallel
```

---

## Overview

Three steps are required to integrate a custom simulation:

1. **[Prepare the results CSV](#1-the-results-csv)** — a structured file that stores past simulation results and is read at startup to provide initial training data.
2. **[Implement `simulation.py`](#2-simulationpy--subclass-basesimulation)** — subclass `BaseSimulation`, implement `run()`, and pass your class to `main()`.
3. **[Implement `file_modifier.py`](#3-file_modifierpy--subclass-basefilemodifier-optional)** — subclass `BaseFileModifier` and implement `set_design_parameters()`. Only needed if your simulator reads parameters from an input file.

Two further steps are optional:

4. **[Custom args](#4-argspy--custom-command-line-arguments-optional)** — extend `parse_arguments` with simulation-specific flags.
5. **[Run script](#5-the-run-script)** — a small Python script that hard-codes all settings, avoiding a long command line.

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

The OpenForm-specific machinery (license server, progress log parsing, cleanup of solver files, `Rp`/`Fr` default constraints) lives in the built-in `Simulation` class and is not used by custom simulations.
