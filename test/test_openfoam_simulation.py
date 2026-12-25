"""
Tests for the OpenFOAM example (examples/openfoam_simulation).

The unit tests need no solver. The end-to-end tests run the real OpenFOAM
solver and are skipped when it is not available: they need either the
Docker image ``opencfd/openfoam-run:2406`` (or ``ENSIMA_FOAM_IMAGE``) already
pulled, or ``ENSIMA_FOAM_IMAGE=native`` with OpenFOAM sourced in the shell.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

import logging
import os
import shlex
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_DIR = os.path.join(REPO_ROOT, "examples", "openfoam_simulation")
sys.path.insert(0, EXAMPLE_DIR)

from moe_parts import NEW_PART, PARTS  # noqa: E402
from of_args import DEFAULT_IMAGE, parse_arguments  # noqa: E402
from of_file_modifier import OpenfoamFileModifier  # noqa: E402
from of_simulation import OpenfoamSimulation, read_points, read_results  # noqa: E402

from ensima.helpers.read_data import read_data_type  # noqa: E402

LOGGER = logging.getLogger(__name__)

X_FIELDS = ["area_ratio", "diffuser_length"]
Y_FIELDS = ["neg_pressure_recovery", "outlet_nonuniformity"]
N_SEED_ROWS = 4

FOAM_IMAGE = os.environ.get("ENSIMA_FOAM_IMAGE", DEFAULT_IMAGE)
DOCKER = os.environ.get("ENSIMA_DOCKER", "docker")


def _openfoam_available() -> bool:
    if FOAM_IMAGE == "native":
        return shutil.which("simpleFoam") is not None
    if shutil.which(shlex.split(DOCKER)[0]) is None:
        return False
    found = subprocess.run(
        shlex.split(DOCKER) + ["image", "inspect", FOAM_IMAGE], capture_output=True
    )
    return found.returncode == 0


needs_foam = pytest.mark.skipif(
    not _openfoam_available(),
    reason=f"OpenFOAM not available (pull {FOAM_IMAGE} or set ENSIMA_FOAM_IMAGE=native)",
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """A working directory holding copies of the example's case and results files."""
    shutil.copytree(os.path.join(EXAMPLE_DIR, "diffuser"), tmp_path / "diffuser")
    shutil.copyfile(os.path.join(EXAMPLE_DIR, "results.csv"), tmp_path / "results.csv")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def of_args(workdir, *extra):
    return parse_arguments(
        [
            "-j", "diffuser",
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


def read_csv(path):
    x, y, _ = read_data_type(str(path), X_FIELDS, Y_FIELDS, log_level="WARNING")
    return x, y


def write_fake_results(case_dir, p_inlet, p_outlet, uniformity, converged=True):
    """Write the files a finished simpleFoam run leaves behind."""
    for folder, value in (
        ("inletPressure", p_inlet),
        ("outletPressure", p_outlet),
        ("outletUniformity", uniformity),
    ):
        path = case_dir / "postProcessing" / folder / "0"
        path.mkdir(parents=True, exist_ok=True)
        (path / "surfaceFieldValue.dat").write_text(
            "# Region type : patch\n# Time  value\n1  9.9\n"
            f"812             \t{value:.8e}\n"
        )
    log = "Time = 812\n" + (
        "SIMPLE solution converged in 812 iterations\n" if converged else ""
    )
    (case_dir / "log.simpleFoam").write_text(log + "End\n")


def run_example(workdir, *extra):
    """Run examples/openfoam_simulation/run.py in a subprocess."""
    command = [
        sys.executable,
        os.path.join(EXAMPLE_DIR, "run.py"),
        "--workdir", str(workdir),
        "--x_space_n_samples", "200",
        "--epochs", "20",
        "--log_level", "WARNING",
        "--foam_image", FOAM_IMAGE,
        "--docker", DOCKER,
        *extra,
    ]  # fmt: skip
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    try:
        result = subprocess.run(
            command, cwd=workdir, env=env, capture_output=True, text=True, timeout=900
        )
    except subprocess.TimeoutExpired:
        pytest.fail("OpenFOAM example did not finish (deadlock?)")
    LOGGER.info(result.stdout[-3000:])
    assert result.returncode == 0, result.stderr[-3000:]


# --------------------------------------------------------------------------- #
# unit tests (no solver needed)
# --------------------------------------------------------------------------- #
def test_file_modifier_set_and_get(workdir):
    path = workdir / "diffuser" / "system" / "designDict"
    modifier = OpenfoamFileModifier(str(path))
    assert modifier.get_design_parameters() == pytest.approx(
        {"area_ratio": 2.0, "diffuser_length": 4.0}
    )
    n_lines = len(path.read_text().splitlines())

    modifier.set_design_parameters({"area_ratio": 2.735, "diffuser_length": 6.5})
    assert modifier.get_design_parameters() == pytest.approx(
        {"area_ratio": 2.735, "diffuser_length": 6.5}
    )
    text = path.read_text()
    assert "area_ratio       2.735;   // outlet height / inlet height" in text
    assert len(text.splitlines()) == n_lines

    with pytest.raises(KeyError):
        modifier.set_design_parameters({"inlet_velocity": 2.0})


def test_file_modifier_input_path(workdir):
    args = of_args(workdir)
    assert OpenfoamFileModifier.input_path(args) == os.path.join(
        str(workdir), "diffuser", "system", "designDict"
    )


def test_read_results(tmp_path):
    write_fake_results(tmp_path, p_inlet=0.25, p_outlet=0.0, uniformity=0.7)
    result = read_results(str(tmp_path))
    assert result == pytest.approx(
        {"p_inlet": 0.25, "p_outlet": 0.0, "uniformity": 0.7, "converged": True}
    )


def test_read_results_without_output_fails(tmp_path):
    with pytest.raises(ValueError):
        read_results(str(tmp_path))


def test_outputs(workdir):
    sim = OpenfoamSimulation(of_args(workdir), np.array([[2.0, 4.0]]))
    y = sim.outputs({"p_inlet": 0.25, "p_outlet": 0.05, "uniformity": 0.7})
    np.testing.assert_allclose(y, [[0.4, 0.3]])


def test_unknown_output_is_rejected(workdir):
    args = of_args(workdir, "--y_fields", "neg_pressure_recovery", "drag")
    with pytest.raises(ValueError, match="drag"):
        OpenfoamSimulation(args, np.array([[2.0, 4.0]]))


def test_failed_solver_gives_nan_row(workdir):
    """A solver that exits with an error must store NaN, not crash the optimizer."""
    failing = f'"{sys.executable}" -c "raise SystemExit(3)"'
    args = of_args(workdir, "--docker", failing)
    modifier = OpenfoamFileModifier(OpenfoamFileModifier.input_path(args))
    sim = OpenfoamSimulation(args, np.array([[2.25, 5.5]]), iteration=1)

    y = sim.run(modifier, lock=None)
    assert np.isnan(y).all()
    with open(workdir / "results.csv") as f:
        assert "2.25 , 5.5 , nan , nan" in f.read()
    # NaN rows are skipped when the results are read back
    x, _ = read_csv(workdir / "results.csv")
    assert len(x) == N_SEED_ROWS


def test_unconverged_run_gives_nan(workdir, monkeypatch):
    """Results of a run that did not reach its residual controls are not used."""
    args = of_args(workdir)
    modifier = OpenfoamFileModifier(OpenfoamFileModifier.input_path(args))
    sim = OpenfoamSimulation(args, np.array([[2.5, 3.0]]), iteration=2)
    monkeypatch.setattr(
        sim,
        "solve",
        lambda: write_fake_results(
            workdir / "diffuser_2", 0.1, 0.0, 0.5, converged=False
        ),
    )
    assert np.isnan(sim.run(modifier, lock=None)).all()


def test_run_copies_case_and_cleanup_removes_it(workdir, monkeypatch):
    args = of_args(workdir)
    modifier = OpenfoamFileModifier(OpenfoamFileModifier.input_path(args))
    sim = OpenfoamSimulation(args, np.array([[1.75, 7.0]]), iteration=3)
    run_dir = workdir / "diffuser_3"
    monkeypatch.setattr(
        sim, "solve", lambda: write_fake_results(run_dir, 0.2, 0.0, 0.8)
    )

    y = sim.run(modifier, lock=None)
    np.testing.assert_allclose(y, [[0.4, 0.2]])
    # the private copy holds the parameters of this sample
    copy = OpenfoamFileModifier(str(run_dir / "system" / "designDict"))
    assert copy.get_design_parameters() == pytest.approx(
        {"area_ratio": 1.75, "diffuser_length": 7.0}
    )
    sim.cleanup()
    assert not run_dir.exists()
    assert (workdir / "diffuser" / "system" / "blockMeshDict").exists()


SAMPLE_POINTS = """FoamFile
{
    version     2.0;
    format      ascii;
    class       vectorField;
    location    "constant/polyMesh";
    object      points;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

4
(
(-2 -0.5 0)
(0 -0.5 0)
(-2 -0.5 0.1)
(0 -0.5 0.1)
)
"""


def test_read_points_keeps_one_plane_of_a_2d_mesh(tmp_path):
    path = tmp_path / "points"
    path.write_text(SAMPLE_POINTS)
    np.testing.assert_allclose(read_points(str(path)), [[-2, -0.5, 0], [0, -0.5, 0]])


def test_read_geometry_of_a_case(tmp_path):
    case = tmp_path / "part"
    (case / "constant" / "polyMesh").mkdir(parents=True)
    with pytest.raises(ValueError, match="mesh the case"):
        OpenfoamSimulation.read_geometry(str(case))  # not meshed yet
    (case / "constant" / "polyMesh" / "points").write_text(SAMPLE_POINTS)
    assert OpenfoamSimulation.read_geometry(str(case)).shape == (2, 3)
    # other formats go to ENSIMA's generic reader
    (tmp_path / "part.csv").write_text("0,0,0\n1,1,1\n")
    assert OpenfoamSimulation.read_geometry(str(tmp_path / "part.csv")).shape == (2, 3)


def test_moe_data_covers_the_known_parts():
    x, y, types = read_data_type(
        os.path.join(EXAMPLE_DIR, "results_moe.csv"), X_FIELDS, Y_FIELDS, "WARNING"
    )
    assert set(types) == set(PARTS) - {NEW_PART}
    assert np.isfinite(y).all()


# --------------------------------------------------------------------------- #
# end-to-end tests with the real solver
# --------------------------------------------------------------------------- #
@needs_foam
def test_serial_run(workdir):
    run_example(workdir, "--iterations", "2")
    x, y = read_csv(workdir / "results.csv")
    assert x.shape == (N_SEED_ROWS + 2, 2)
    assert np.isfinite(y).all()
    assert ((y[:, 1] >= 0) & (y[:, 1] <= 1)).all()  # 1 - uniformity index
    # run folders were cleaned up, the template is still there
    assert list(workdir.glob("diffuser_*")) == []
    assert (workdir / "diffuser" / "system" / "designDict").exists()


@needs_foam
def test_parallel_run_rows_match_their_parameters(workdir):
    """
    Two OpenFOAM runs at a time. Every new row must hold the outputs that
    OpenFOAM gives for that row's own parameters, i.e. parallel runs did not
    mix up their cases or results.
    """
    run_example(workdir, "--iterations", "4", "--parallel_samples", "2")
    x, y = read_csv(workdir / "results.csv")
    assert x.shape == (N_SEED_ROWS + 4, 2)
    assert len(np.unique(x, axis=0)) == len(x)

    # re-run each new sample on its own and compare
    check = workdir / "check"
    check.mkdir()
    shutil.copytree(os.path.join(EXAMPLE_DIR, "diffuser"), check / "diffuser")
    shutil.copyfile(os.path.join(EXAMPLE_DIR, "results.csv"), check / "results.csv")
    args = of_args(check, "--foam_image", FOAM_IMAGE, "--docker", DOCKER)
    modifier = OpenfoamFileModifier(OpenfoamFileModifier.input_path(args))
    for i, (xi, yi) in enumerate(zip(x[N_SEED_ROWS:], y[N_SEED_ROWS:])):
        sim = OpenfoamSimulation(args, xi[None, :], iteration=i)
        expected = sim.run(modifier, lock=None)
        sim.cleanup()
        np.testing.assert_allclose(yi, expected[0], rtol=1e-5, atol=1e-9)


@needs_foam
def test_moe_run_on_new_part(tmp_path):
    """
    Mixture of experts: the new part has no data; its geometry (mesh points)
    and those of the known parts are read through OpenfoamSimulation.read_geometry().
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
        "--foam_image", FOAM_IMAGE,
        "--docker", DOCKER,
    ]  # fmt: skip
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1200
    )
    assert result.returncode == 0, result.stderr[-3000:]

    # every part was created and meshed
    for part in PARTS:
        assert (tmp_path / part / "constant" / "polyMesh" / "points").exists()
    # the new runs are labeled with the new part; NaN rows (no convergence) are skipped
    with open(tmp_path / "results_moe.csv") as f:
        rows = [line for line in f if line.startswith(NEW_PART + " ,")]
    assert len(rows) == 3
    x, y, types = read_data_type(
        str(tmp_path / "results_moe.csv"), X_FIELDS, Y_FIELDS, "WARNING"
    )
    assert (types == NEW_PART).sum() >= 1
    assert np.isfinite(y).all()
