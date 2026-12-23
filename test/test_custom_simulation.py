"""
Tests for running ENSIMA with a custom (non-OpenForm) simulation.

Uses the toy simulation from examples/custom_simulation.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/ENSIMA/blob/main/LICENSE
"""

import glob
import logging
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_DIR = os.path.join(REPO_ROOT, "examples", "custom_simulation")
sys.path.insert(0, EXAMPLE_DIR)

from args import parse_arguments  # noqa: E402
from file_modifier import ToyFileModifier  # noqa: E402
from simulation import ToySimulation  # noqa: E402

from ensima.classes.base_simulation import BaseSimulation  # noqa: E402
from ensima.classes.search_space import SearchSpace  # noqa: E402
from ensima.classes.simulation import Simulation  # noqa: E402
from ensima.helpers.read_data import append_row, read_data_type  # noqa: E402
from ensima.optimize import _select_part, main  # noqa: E402

LOGGER = logging.getLogger(__name__)

CONSTRAINTS = '{"param1": [0.0, 2.0], "param2": [0.0, 2.0]}'
HEADER = (
    "$---------------------------------------------------------------\n"
    "$ Row Format:\n"
    "$ {columns} ,\n"
    "$---------------------------------------------------------------\n"
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def write_csv(path, columns, rows):
    with open(path, "w") as f:
        f.write(HEADER.format(columns=" , ".join(columns)))
        f.write("START\n")
        for row in rows:
            f.write(" , ".join(str(v) for v in row) + "\n")
        f.write("END\n")


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """A working directory holding copies of the example's input and results files."""
    for name in ("toy.cfg", "results.csv"):
        shutil.copyfile(os.path.join(EXAMPLE_DIR, name), tmp_path / name)
    # the optimizer writes intermediate results into the current directory
    monkeypatch.chdir(tmp_path)
    return tmp_path


def toy_args(workdir, *extra, iterations=3, output="results.csv"):
    return parse_arguments(
        [
            "--x_fields", "param1", "param2",
            "--y_fields", "output1", "output2",
            "--user_constraints", CONSTRAINTS,
            "--path", str(workdir),
            "--output", str(workdir / output),
            "--result_folder", str(workdir / "results"),
            "--log_file", str(workdir / "ensima.log"),
            "--iterations", str(iterations),
            "--x_space_n_samples", "200",
            "--epochs", "20",
            "--log_level", "WARNING",
            *extra,
        ]  # fmt: skip
    )


def read_results(path):
    x, y, _ = read_data_type(
        str(path), ["param1", "param2"], ["output1", "output2"], log_level="WARNING"
    )
    return x, y


def assert_rows_match_solver(x, y):
    """Every stored row must hold the outputs the toy solver gives for its inputs."""
    expected = np.column_stack(
        [
            (x[:, 0] - 0.7) ** 2 + (x[:, 1] - 1.1) ** 2,
            np.abs(x[:, 0] * x[:, 1] - 0.8),
        ]
    )
    np.testing.assert_allclose(y, expected, atol=1e-5)


# --------------------------------------------------------------------------- #
# unit tests
# --------------------------------------------------------------------------- #
def test_append_row_matches_columns_by_name(tmp_path):
    csv = tmp_path / "labeled.csv"
    write_csv(csv, ["output1", "param2", "type", "param1", "output2"], [])
    append_row(str(csv), {"param1": 1, "param2": 2, "output1": 3, "output2": 4})
    append_row(
        str(csv),
        {"param1": 5, "param2": 6, "output1": 7, "output2": 8, "type": "toy"},
    )

    x, y, types = read_data_type(
        str(csv), ["param1", "param2"], ["output1", "output2"], log_level="WARNING"
    )
    np.testing.assert_array_equal(x, [[1, 2], [5, 6]])
    np.testing.assert_array_equal(y, [[3, 4], [7, 8]])
    assert types[-1] == "toy"


def test_append_row_requires_end_marker(tmp_path):
    csv = tmp_path / "broken.csv"
    csv.write_text(HEADER.format(columns="a , b") + "START\n")
    with pytest.raises(ValueError, match="END"):
        append_row(str(csv), {"a": 1, "b": 2})


def test_read_empty_csv_keeps_2d_shape(tmp_path):
    csv = tmp_path / "empty.csv"
    write_csv(csv, ["param1", "param2", "output1", "output2"], [])
    x, y = read_results(csv)
    assert x.shape == (0, 2)
    assert y.shape == (0, 2)


def test_select_part():
    logger = logging.getLogger("select_part")
    unlabeled = np.array([0, 0, 0])
    labeled = np.array(["a", "b", "a"])
    mixed = np.array([1, 2, 1])

    assert _select_part(unlabeled, True, None, "job", logger) is None
    assert _select_part(np.array([]), True, None, "job", logger) is None
    assert _select_part(labeled, True, None, "a", logger) == "a"
    assert _select_part(labeled, False, None, "a", logger) is None
    assert _select_part(mixed, True, 2, "job", logger) == 2
    with pytest.raises(ValueError, match="several part types"):
        _select_part(mixed, True, None, "job", logger)


def test_check_bounds():
    space = SearchSpace(["a", "b"])
    assert space.unbounded_fields() == ["a", "b"]
    with pytest.raises(ValueError, match=r"\['a', 'b'\]"):
        space.check_bounds(np.empty((0, 2)))
    with pytest.raises(ValueError):
        space.check_bounds(np.array([[1.0, 2.0]]))
    # derived from data with two or more points
    space.check_bounds(np.array([[1.0, 2.0], [2.0, 3.0]]))
    # explicit bounds and discrete values are enough
    SearchSpace(["a", "b"], {"a": (0, 1), "b": [1, 2, 3]}).check_bounds(None)


def test_default_constraints_come_from_simulation_class():
    assert SearchSpace(["Rp", "Fr"]).unbounded_fields() == ["Rp", "Fr"]
    space = SearchSpace(
        ["Rp", "Fr"], default_constraints=Simulation.default_constraints
    )
    assert space.unbounded_fields() == []
    assert "Rp" in space.constraints["discrete"]
    assert BaseSimulation.default_constraints == {}
    assert Simulation.manages_lock and not BaseSimulation.manages_lock


def test_file_modifier_set_and_get(workdir):
    args = toy_args(workdir)
    args.jobname = "toy"
    path = ToyFileModifier.input_path(args)
    assert path == os.path.join(str(workdir), "toy.cfg")

    modifier = ToyFileModifier(path)
    assert modifier.get_design_parameters() == {"param1": 0.5, "param2": 1.2}
    modifier.set_design_parameters({"param1": 1.25, "param2": 0.75})
    assert modifier.get_design_parameters() == {"param1": 1.25, "param2": 0.75}
    with pytest.raises(KeyError):
        modifier.set_design_parameters({"unknown": 1})


def test_base_file_modifier_getter_is_optional():
    from ensima.classes.base_file_modifier import BaseFileModifier

    class Minimal(BaseFileModifier):
        def set_design_parameters(self, parameters):
            pass

    with pytest.raises(NotImplementedError):
        Minimal("some.dat").get_design_parameters()


# --------------------------------------------------------------------------- #
# end-to-end tests
# --------------------------------------------------------------------------- #
def test_custom_simulation_end_to_end(workdir):
    """Serial run: no type column, no license server, results appended to the CSV."""
    args = toy_args(workdir, "-j", "toy", iterations=3)
    main(args, simulation_class=ToySimulation, file_modifier_class=ToyFileModifier)

    x, y = read_results(workdir / "results.csv")
    assert x.shape == (4 + 3, 2)
    assert_rows_match_solver(x, y)
    # the input file holds the last proposed sample
    last = ToyFileModifier(str(workdir / "toy.cfg")).get_design_parameters()
    np.testing.assert_allclose([last["param1"], last["param2"]], x[-1], atol=1e-6)
    # cleanup() removed the per-run copies
    assert glob.glob(str(workdir / "*.run.cfg")) == []
    # values stay within the user constraints
    assert np.all((x >= 0.0) & (x <= 2.0))


def test_custom_simulation_without_jobname_or_file_modifier(workdir):
    """A simulation class alone triggers a real run; the file modifier is optional."""
    args = toy_args(workdir, iterations=2)
    assert args.jobname is None
    main(args, simulation_class=ToySimulation)

    assert args.jobname == "custom"
    x, y = read_results(workdir / "results.csv")
    assert x.shape == (4 + 2, 2)
    assert_rows_match_solver(x, y)
    # toy.cfg was not touched
    assert ToyFileModifier(str(workdir / "toy.cfg")).get_design_parameters() == {
        "param1": 0.5,
        "param2": 1.2,
    }


def test_cold_start_with_constraints(workdir):
    write_csv(workdir / "empty.csv", ["param1", "param2", "output1", "output2"], [])
    args = toy_args(workdir, "-j", "toy", iterations=3, output="empty.csv")
    main(args, simulation_class=ToySimulation, file_modifier_class=ToyFileModifier)

    x, y = read_results(workdir / "empty.csv")
    assert x.shape == (3, 2)
    assert_rows_match_solver(x, y)


def test_cold_start_without_constraints_fails_early(workdir):
    write_csv(workdir / "empty.csv", ["param1", "param2", "output1", "output2"], [])
    args = toy_args(workdir, "-j", "toy", iterations=3, output="empty.csv")
    args.user_constraints = None
    with pytest.raises(ValueError, match="--user_constraints"):
        main(args, simulation_class=ToySimulation, file_modifier_class=ToyFileModifier)


class FailingSimulation(ToySimulation):
    """Fails every other run (returns NaN, as recommended for failures)."""

    def run(self, file_modifier, lock, type_filter=False):
        if self.iteration % 2 == 0:
            return np.full((1, len(self.args.y_fields)), np.nan)
        return super().run(file_modifier, lock, type_filter)


def test_failed_runs_are_skipped(workdir):
    args = toy_args(workdir, "-j", "toy", iterations=4)
    main(args, simulation_class=FailingSimulation, file_modifier_class=ToyFileModifier)

    x, y = read_results(workdir / "results.csv")
    assert x.shape == (4 + 2, 2)  # only the successful runs were stored
    assert_rows_match_solver(x, y)


class HookedSimulation(ToySimulation):
    """Records the one-time hooks (they run in the main process)."""

    calls = []

    @classmethod
    def before_optimization(cls, args):
        cls.calls.append("before")

    @classmethod
    def after_optimization(cls, args):
        cls.calls.append("after")


def test_hooks_called_once(workdir):
    HookedSimulation.calls.clear()
    args = toy_args(workdir, "-j", "toy", iterations=2)
    main(args, simulation_class=HookedSimulation, file_modifier_class=ToyFileModifier)
    assert HookedSimulation.calls == ["before", "after"]


def test_parallel_run_example_script(workdir):
    """
    Parallel run through examples/custom_simulation/run.py.

    Runs in a subprocess with a timeout so a lock deadlock fails the test
    instead of hanging it. Every sample must be stored exactly once with its
    own outputs (no lost or mixed-up rows).
    """
    command = [
        sys.executable,
        os.path.join(EXAMPLE_DIR, "run.py"),
        "--workdir", str(workdir),
        "--iterations", "4",
        "--parallel_samples", "2",
        "--solver_delay", "0.5",
        "--x_space_n_samples", "200",
        "--epochs", "20",
        "--log_level", "WARNING",
    ]  # fmt: skip
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    try:
        result = subprocess.run(
            command, cwd=workdir, env=env, capture_output=True, text=True, timeout=600
        )
    except subprocess.TimeoutExpired:
        pytest.fail("Parallel run did not finish (deadlock?)")
    LOGGER.info(result.stdout[-3000:])
    assert result.returncode == 0, result.stderr[-3000:]

    x, y = read_results(workdir / "results.csv")
    assert x.shape == (4 + 4, 2)
    assert_rows_match_solver(x, y)
    assert len(np.unique(x, axis=0)) == len(x)
    assert glob.glob(str(workdir / "*.run.cfg")) == []


# --------------------------------------------------------------------------- #
# OpenForm side of the refactoring (no OpenForm installation needed)
# --------------------------------------------------------------------------- #
def openform_args(tmp_path, *extra):
    from ensima.helpers.parse_args import parse_arguments as ensima_parse_arguments

    return ensima_parse_arguments(
        [
            "-j", "part",
            "--path", str(tmp_path),
            "--result_folder", str(tmp_path / "results"),
            "--log_file", str(tmp_path / "ensima.log"),
            "--log_level", "WARNING",
            *extra,
        ]  # fmt: skip
    )


def test_openform_license_hooks(tmp_path, monkeypatch):
    monkeypatch.delenv("ENSIMA_LICENSE_RLM", raising=False)
    (tmp_path / "part_3.sig").write_text("STOP")

    # license server running as a service: nothing is started, signal files removed
    args = openform_args(tmp_path, "--license_server_service")
    assert args.license_rlm is None
    Simulation.before_optimization(args)
    assert not (tmp_path / "part_3.sig").exists()
    Simulation.after_optimization(args)
    assert Simulation._license_server is None

    # neither a service nor an executable: clear error
    args = openform_args(tmp_path)
    with pytest.raises(ValueError, match="--license_rlm"):
        Simulation.before_optimization(args)


def test_openform_progress_and_cleanup(tmp_path):
    args = openform_args(tmp_path)
    sim = Simulation(args, np.zeros((1, 3)), iteration=2, total_iterations=5)
    (tmp_path / "part_2.log").write_text(
        "STEP : 10 ... ( 40.0% DONE)\nSTEP : 25 ... ( 99.5% DONE)\n"
    )
    (tmp_path / "part_2.erg").mkdir()
    (tmp_path / "part_2.erg" / "part_2.csv").write_text("1,2,3\n")
    (tmp_path / "part_20.log").write_text("other run")
    (tmp_path / "part.dat").write_text("input")

    assert sim.progress() == 99.5
    sim.cleanup()
    # only the files of run 2 are removed
    assert not (tmp_path / "part_2.log").exists()
    assert not (tmp_path / "part_2.erg" / "part_2.csv").exists()
    assert (tmp_path / "part_20.log").exists()
    assert (tmp_path / "part.dat").exists()


def test_openform_file_modifier_getter(tmp_path):
    src = os.path.join(
        REPO_ROOT, "artifacts", "paper", "TCO-Benchmark", "PartType_02_Beam"
    )
    if not os.path.exists(os.path.join(src, "BSaeule_DX56D.dat")):
        pytest.skip("BSaeule_DX56D.dat (not tracked by git) is not available")
    for ext in (".dat", ".t51"):
        shutil.copyfile(
            os.path.join(src, "BSaeule_DX56D" + ext), tmp_path / ("BSaeule_DX56D" + ext)
        )
    from ensima.classes.file_modifier import FileModifier

    modifier = FileModifier(str(tmp_path / "BSaeule_DX56D.dat"), log_level="WARNING")
    current = modifier.get_design_parameters()
    assert "D" in current and current["D"] > 0
    assert all(isinstance(v, float) for v in current.values())


def test_local_host_license_path(monkeypatch):
    from argparse import Namespace

    from ensima.helpers import adjust_args_cluster

    args = adjust_args_cluster.adjust_args_for_local_host(Namespace(license_rlm=None))
    assert args.license_rlm == adjust_args_cluster.local_license_rlm
    args = adjust_args_cluster.adjust_args_for_local_host(Namespace(license_rlm="/x"))
    assert args.license_rlm == "/x"


def test_shell_commands_keep_paths_with_spaces(tmp_path):
    from ensima.classes.execute import execute_block_and_log
    from ensima.helpers.misc import quote_path

    assert quote_path("/a b/c") == "'/a b/c'"
    assert quote_path("~/a b") == "~/'a b'"  # the shell still expands ~
    assert quote_path("/plain") == "/plain"

    if sys.platform == "win32":
        pytest.skip("needs /bin/bash")
    spaced = tmp_path / "dir with space"
    spaced.mkdir()
    log = tmp_path / "log.txt"
    execute_block_and_log("pwd", str(log), path=str(spaced))
    assert str(spaced) in log.read_text()
