# Changelog

All notable changes to `ensima` are listed here. Versions follow [semantic versioning](https://semver.org/).

## [Unreleased]

### Added
- The mixture of experts works with any simulation: part geometries are read with the new `BaseSimulation.read_geometry()` hook. Its default, `read_geometry()`, reads OpenForm `.t52`, point tables (`.csv`, `.xyz`, `.txt`, `.dat`), `.npy`, `.stl` and `.obj` files, and `(N, 3)` arrays. See [doc/custom_simulation.md](doc/custom_simulation.md#8-mixture-of-experts-with-a-custom-simulation).
- Example with the open-source CFD code OpenFOAM in `examples/openfoam_simulation/`: a laminar 2D diffuser whose mesh is rebuilt for every design, run in Docker or a native installation. Includes a mixture-of-experts run on a new diffuser family (`run_moe.py`) and tests in `test/test_openfoam_simulation.py`.
- Mixture-of-experts run with CalculiX on a new strip size (`examples/calculix_simulation/run_moe.py`); the geometry is read from the nodes of each part's `.inp` file.
- Tests for the geometry formats and the geometry hook in `test/test_read_geometry.py`.

### Fixed
- `main()` could keep a part without rows in the results CSV when it directly followed another such part (the list was changed while looping over it).
- A mixture of experts without `--geometry_path` now stops with a clear error.
- The mixture of experts took a new part for a known one when its name was part of a known part's name (`plate` and `plate_a`), and then crashed with a `KeyError`. Part names are now compared exactly.
- `test_read_dat` changed a file in `artifacts/` and then ran `git restore` and `git clean` on the whole folder, which discarded any local changes there. It now edits a temporary copy.

## [0.1.0] - 2026-12-23

First tagged release.

### Added
- Custom simulations: any simulator can be optimized by subclassing `BaseSimulation` (and optionally `BaseFileModifier`) and passing the classes to `main()`. See [doc/custom_simulation.md](doc/custom_simulation.md).
- Optional simulation hooks: `before_optimization`/`after_optimization` (called once per optimization), `progress()`, `cleanup()`, `manages_lock` and `default_constraints`.
- Helpers `write_parameters()` and `append_result()` that access shared files under the multiprocessing lock; `append_row()` writes CSV rows by column name.
- `BaseFileModifier.input_path()` to choose the input file and an optional `get_design_parameters()`; implemented by the OpenForm `FileModifier`.
- Runnable example in `examples/custom_simulation/` and tests in `test/test_custom_simulation.py`.
- Example with a real solver in `examples/calculix_simulation/`: the open-source CalculiX finite element solver on a bending and springback model, with tests in `test/test_calculix_simulation.py`.
- Release guide in [doc/release.md](doc/release.md).

### Changed
- The OpenForm license server, progress reading, file cleanup and `Rp`/`Fr` default constraints moved into the OpenForm `Simulation` class. The license server still starts once before and stops once after the optimization.
- `--license_rlm` defaults to the `ENSIMA_LICENSE_RLM` environment variable instead of a fixed path; `adjust_args_for_cluster()` sets the local path on the host `electric`.
- `main()` filters the results CSV by part only if it has a `type` column or `type_number` is given; otherwise all rows are used.
- Passing `simulation_class` to `main()` always runs the simulation; `--jobname` defaults to `custom`.

### Fixed
- Parallel runs with a custom simulation no longer deadlock on the lock.
- Simulations returning NaN are skipped instead of being added to the training data.
- An empty results CSV (cold start) no longer crashes; missing search-space bounds are reported with a clear error.
- The optimizer no longer deletes `<jobname>_<n>.*` files for custom simulations.
- Stopping the license server also stops its ISV server (`gns-mbh`), which used to keep running and hold the license port until the next start.
- OpenForm commands work with paths that contain spaces.
