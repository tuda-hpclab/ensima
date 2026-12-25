"""
Tests for the CalculiX example (examples/calculix_simulation).

The unit tests need no solver. The end-to-end tests run the real CalculiX
solver and are skipped when it is not installed: put ``ccx`` on the PATH or
set ``ENSIMA_CCX`` to its command.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

import glob
import logging
import os
import shlex
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_DIR = os.path.join(REPO_ROOT, "examples", "calculix_simulation")
sys.path.insert(0, EXAMPLE_DIR)

from ccx_args import parse_arguments  # noqa: E402
from ccx_file_modifier import CalculixFileModifier  # noqa: E402
from ccx_moe_parts import NEW_PART, PARTS, prepare_part  # noqa: E402
from ccx_simulation import CalculixSimulation, read_dat, read_nodes  # noqa: E402

from ensima.helpers.read_data import read_data_type  # noqa: E402

LOGGER = logging.getLogger(__name__)

X_FIELDS = ["yield_stress", "punch_force"]
Y_FIELDS = ["shape_error", "max_peeq"]
N_SEED_ROWS = 4

CCX = os.environ.get("ENSIMA_CCX", "ccx")
needs_ccx = pytest.mark.skipif(
    shutil.which(shlex.split(CCX)[0]) is None,
    reason="CalculiX not found (install ccx or set ENSIMA_CCX)",
)

# Excerpt of a real CalculiX .dat file: step 1 ends at time 1.0, step 2 at 2.0
SAMPLE_DAT = """
                        S T E P       1


                                INCREMENT     1


 displacements (vx,vy,vz) for set NREF and time  0.1000000E+00

       205 -9.636790E-04 -5.695985E-09 -2.830286E-01

 equivalent plastic strain (elem, integ.pnt.,pe)for set EALL and time  0.1000000E+00

         1   1  0.000000E+00
         1   2  0.000000E+00

                                INCREMENT     2


 displacements (vx,vy,vz) for set NREF and time  0.1000000E+01

       205 -7.117711E-02 -3.873175E-10 -2.898993E+00

 equivalent plastic strain (elem, integ.pnt.,pe)for set EALL and time  0.1000000E+01

         1   1  3.748458E-04
         1   2  2.242618E-04

                        S T E P       2


                                INCREMENT     1


 displacements (vx,vy,vz) for set NREF and time  0.2000000E+01

       205 -6.396375E-05 -1.158758E-12 -7.841948E-02

 equivalent plastic strain (elem, integ.pnt.,pe)for set EALL and time  0.2000000E+01

         1   1  3.748458E-04
         1   2  2.242618E-04
"""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """A working directory holding copies of the example's input and results files."""
    for name in ("strip.inp", "results.csv"):
        shutil.copyfile(os.path.join(EXAMPLE_DIR, name), tmp_path / name)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def ccx_args(workdir, *extra):
    return parse_arguments(
        [
            "-j", "strip",
            "--x_fields", *X_FIELDS,
            "--y_fields", *Y_FIELDS,
            "--path", str(workdir),
            "--output", str(workdir / "results.csv"),
            "--result_folder", str(workdir / "results"),
            "--log_file", str(workdir / "ensima.log"),
            "--log_level", "WARNING",
            *extra,
        ]  # fmt: skip
    )


def read_results(path):
    x, y, _ = read_data_type(str(path), X_FIELDS, Y_FIELDS, log_level="WARNING")
    return x, y


def run_example(workdir, *extra):
    """Run examples/calculix_simulation/run.py in a subprocess."""
    command = [
        sys.executable,
        os.path.join(EXAMPLE_DIR, "run.py"),
        "--workdir", str(workdir),
        "--x_space_n_samples", "200",
        "--epochs", "20",
        "--log_level", "WARNING",
        *extra,
    ]  # fmt: skip
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    try:
        result = subprocess.run(
            command, cwd=workdir, env=env, capture_output=True, text=True, timeout=900
        )
    except subprocess.TimeoutExpired:
        pytest.fail("CalculiX example did not finish (deadlock?)")
    LOGGER.info(result.stdout[-3000:])
    assert result.returncode == 0, result.stderr[-3000:]


# --------------------------------------------------------------------------- #
# unit tests (no solver needed)
# --------------------------------------------------------------------------- #
def test_file_modifier_set_and_get(workdir):
    modifier = CalculixFileModifier(str(workdir / "strip.inp"))
    assert modifier.get_design_parameters() == pytest.approx(
        {"yield_stress": 250.0, "punch_force": 6.0}
    )
    n_lines = len((workdir / "strip.inp").read_text().splitlines())

    modifier.set_design_parameters({"yield_stress": 312.5, "punch_force": 7.25})
    assert modifier.get_design_parameters() == pytest.approx(
        {"yield_stress": 312.5, "punch_force": 7.25}
    )
    text = (workdir / "strip.inp").read_text()
    assert "312.5, 0.0\n612.5, 0.2\n" in text  # linear hardening kept
    assert len(text.splitlines()) == n_lines

    with pytest.raises(KeyError):
        modifier.set_design_parameters({"thickness": 1.0})


def test_file_modifier_input_path(workdir):
    args = ccx_args(workdir)
    assert CalculixFileModifier.input_path(args) == os.path.join(
        str(workdir), "strip.inp"
    )


def test_read_dat(tmp_path):
    path = tmp_path / "run.dat"
    path.write_text(SAMPLE_DAT)
    result = read_dat(str(path))
    assert result["loaded"] == pytest.approx(-2.898993)
    assert result["final"] == pytest.approx(-0.07841948)
    assert result["max_peeq"] == pytest.approx(3.748458e-4)


def test_read_dat_without_second_step_fails(tmp_path):
    path = tmp_path / "run.dat"
    path.write_text(SAMPLE_DAT.split("S T E P       2")[0])
    with pytest.raises(ValueError):
        read_dat(str(path))


def test_outputs(workdir):
    args = ccx_args(
        workdir,
        "--y_fields", "shape_error", "permanent_deflection", "springback", "max_peeq",
        "--target_deflection", "1.0",
    )  # fmt: skip
    sim = CalculixSimulation(args, np.array([[250.0, 6.0]]))
    y = sim.outputs({"loaded": -3.0, "final": -0.5, "max_peeq": 0.01})
    np.testing.assert_allclose(y, [[0.5, 0.5, 2.5, 0.01]])


def test_unknown_output_is_rejected(workdir):
    args = ccx_args(workdir, "--y_fields", "shape_error", "thinning")
    with pytest.raises(ValueError, match="thinning"):
        CalculixSimulation(args, np.array([[250.0, 6.0]]))


def test_progress_from_sta(workdir):
    sim = CalculixSimulation(ccx_args(workdir), np.array([[250.0, 6.0]]), iteration=7)
    assert sim.progress() == 0.0  # no .sta file yet
    (workdir / "strip_7.sta").write_text(
        "SUMMARY OF JOB INFORMATION\n"
        "  STEP      INC     ATT  ITRS     TOT TIME     STEP TIME      INC TIME\n"
        "     1          1     1     2  0.100000E+00  0.100000E+00  0.100000E+00\n"
        "     2          5     1     2  0.150000E+01  0.500000E+00  0.250000E+00\n"
    )
    assert sim.progress() == pytest.approx(75.0)


def test_failed_solver_gives_nan_row(workdir):
    """A solver that exits with an error must store NaN, not crash the optimizer."""
    failing = f'"{sys.executable}" -c "raise SystemExit(3)"'
    args = ccx_args(workdir, "--ccx", failing)
    modifier = CalculixFileModifier(str(workdir / "strip.inp"))
    sim = CalculixSimulation(args, np.array([[260.0, 5.5]]), iteration=1)

    y = sim.run(modifier, lock=None)
    assert np.isnan(y).all()
    with open(workdir / "results.csv") as f:
        assert "260.0 , 5.5 , nan , nan" in f.read()
    # NaN rows are skipped when the results are read back
    x, _ = read_results(workdir / "results.csv")
    assert len(x) == N_SEED_ROWS

    sim.cleanup()
    assert glob.glob(str(workdir / "strip_1.*")) == []


def test_read_nodes(tmp_path):
    path = tmp_path / "part.inp"
    path.write_text(
        "** comment\n*NODE, NSET=NALL\n1, 0.0, 0.0, 0.0\n2, 1.0, 2.0\n"
        "*ELEMENT, TYPE=C3D8\n1, 1, 2, 1, 2, 1, 2, 1, 2\n"
        "*node\n** another comment\n3, 4.0, 5.0, 6.0\n"
    )
    np.testing.assert_array_equal(
        read_nodes(str(path)), [[0, 0, 0], [1, 2, 0], [4, 5, 6]]
    )
    (tmp_path / "empty.inp").write_text("*STEP\n*END STEP\n")
    with pytest.raises(ValueError):
        read_nodes(str(tmp_path / "empty.inp"))


def test_read_geometry_of_the_parts(tmp_path):
    """Every part's geometry is its mesh: same node count, its own size."""
    for part, size in PARTS.items():
        points = CalculixSimulation.read_geometry(prepare_part(str(tmp_path), part))
        assert points.shape == (410, 3)
        np.testing.assert_allclose(
            points.max(axis=0), [size["length"], 5.0, size["thickness"]]
        )
    # other formats go to ENSIMA's generic reader
    (tmp_path / "part.csv").write_text("0,0,0\n1,1,1\n")
    assert CalculixSimulation.read_geometry(str(tmp_path / "part.csv")).shape == (2, 3)


def test_moe_data_covers_the_known_parts():
    _, y, types = read_data_type(
        os.path.join(EXAMPLE_DIR, "results_moe.csv"), X_FIELDS, Y_FIELDS, "WARNING"
    )
    assert set(types) == set(PARTS) - {NEW_PART}
    assert np.isfinite(y).all()


# --------------------------------------------------------------------------- #
# end-to-end tests with the real solver
# --------------------------------------------------------------------------- #
@needs_ccx
def test_serial_run(workdir):
    run_example(workdir, "--iterations", "2")
    x, y = read_results(workdir / "results.csv")
    assert x.shape == (N_SEED_ROWS + 2, 2)
    assert np.isfinite(y).all() and (y >= 0).all()
    # run files were cleaned up, the template is still there
    assert glob.glob(str(workdir / "strip_*")) == []
    assert (workdir / "strip.inp").exists()


@needs_ccx
def test_parallel_run_rows_match_their_parameters(workdir):
    """
    Two CalculiX runs at a time. Every new row must hold the outputs that
    CalculiX gives for that row's own parameters, i.e. parallel runs did not
    mix up their input files or results.
    """
    run_example(workdir, "--iterations", "4", "--parallel_samples", "2")
    x, y = read_results(workdir / "results.csv")
    assert x.shape == (N_SEED_ROWS + 4, 2)
    assert len(np.unique(x, axis=0)) == len(x)

    # re-run each new sample on its own and compare
    check = workdir / "check"
    check.mkdir()
    shutil.copyfile(workdir / "strip.inp", check / "strip.inp")
    args = ccx_args(check)
    modifier = CalculixFileModifier(str(check / "strip.inp"))
    for xi, yi in zip(x[N_SEED_ROWS:], y[N_SEED_ROWS:]):
        modifier.set_design_parameters(dict(zip(X_FIELDS, xi)))
        subprocess.run(
            shlex.split(CCX) + ["-i", "strip"],
            cwd=check,
            capture_output=True,
            check=True,
        )
        sim = CalculixSimulation(args, xi[None, :])
        expected = sim.outputs(read_dat(str(check / "strip.dat")))
        np.testing.assert_allclose(yi, expected[0], rtol=1e-5, atol=1e-9)


@needs_ccx
def test_moe_run_on_new_part(tmp_path):
    """
    Mixture of experts: the new part has no data; its geometry (the nodes of
    its input file) and those of the known parts are read through
    CalculixSimulation.read_geometry().
    """
    command = [
        sys.executable,
        os.path.join(EXAMPLE_DIR, "run_moe.py"),
        "--workdir", str(tmp_path),
        "--iterations", "3",
        "--new_expert_start", "2",
        "--x_space_n_samples", "200",
        "--epochs", "20",
        "--log_level", "WARNING",
    ]  # fmt: skip
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stderr[-3000:]

    for part in PARTS:
        assert (tmp_path / f"{part}.inp").exists()
    x, y, types = read_data_type(
        str(tmp_path / "results_moe.csv"), X_FIELDS, Y_FIELDS, "WARNING"
    )
    assert (types == NEW_PART).sum() == 3
    assert np.isfinite(y).all()
    # run files were cleaned up
    assert glob.glob(str(tmp_path / f"{NEW_PART}_*")) == []
