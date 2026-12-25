"""
Simulation class for the OpenFOAM example.

Runs the open-source CFD code OpenFOAM (``blockMesh`` + ``simpleFoam``) on the
laminar 2D diffuser case in ``<path>/<jobname>`` and reads the results from
the ``postProcessing`` output of its function objects. For the mixture of
experts, ``read_geometry()`` reads a part's point cloud from its OpenFOAM mesh.

By default OpenFOAM runs in a Docker container. The case goes into the
container and the logs and results come back as a tar stream on
stdin/stdout, so no folder has to be mounted into the container.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

import io
import os
import re
import shlex
import shutil
import subprocess
import tarfile

import numpy as np

from ensima.classes.base_simulation import BaseSimulation
from ensima.classes.logger import Logger

# Outputs the simulation can report; choose any of them with --y_fields.
# ENSIMA minimizes every output.
OUTPUTS = (
    "neg_pressure_recovery",  # -Cp, Cp = (p_outlet - p_inlet) / (0.5 U^2)
    "outlet_nonuniformity",  # 1 - uniformity index of the outlet velocity
)

# Inlet velocity set in the case's 0/U
U_INLET = 1.0

# Solver commands, run inside the case folder
SOLVE = "blockMesh > log.blockMesh 2>&1 && simpleFoam > log.simpleFoam 2>&1"

# Files that are copied back from the container
RESULTS = "log.blockMesh log.simpleFoam postProcessing"


def _last_value(path: str) -> float:
    """Value in the last row of an OpenFOAM ``surfaceFieldValue.dat`` file."""
    with open(path) as f:
        rows = [line.split() for line in f if line.strip() and not line.startswith("#")]
    if not rows:
        raise ValueError(f"{path} holds no values")
    return float(rows[-1][1])


def read_results(case_dir: str) -> dict:
    """
    Read the results of a finished run from its case folder.

    Returns a dict with:
        p_inlet, p_outlet: area-averaged kinematic pressure on both patches
        uniformity:        uniformity index of the outlet velocity (1 = uniform)
        converged:         whether simpleFoam met its residual controls

    Raises:
        ValueError: if a result file is missing or empty.
    """
    pp = os.path.join(case_dir, "postProcessing")
    try:
        result = {
            name: _last_value(os.path.join(pp, folder, "0", "surfaceFieldValue.dat"))
            for name, folder in (
                ("p_inlet", "inletPressure"),
                ("p_outlet", "outletPressure"),
                ("uniformity", "outletUniformity"),
            )
        }
        with open(os.path.join(case_dir, "log.simpleFoam")) as f:
            result["converged"] = "SIMPLE solution converged" in f.read()
    except OSError as e:
        raise ValueError(f"missing OpenFOAM result in {case_dir}: {e}") from e
    return result


_POINT = re.compile(r"^\(\s*(\S+)\s+(\S+)\s+(\S+)\s*\)$")


def read_points(path: str) -> np.ndarray:
    """
    Read an ASCII OpenFOAM ``points`` file (``constant/polyMesh/points``).

    For a 2D case (one cell thick) only the points of the lower plane are
    returned, so every point appears once.
    """
    with open(path) as f:
        coords = [
            [float(v) for v in match.groups()]
            for match in (_POINT.match(line.strip()) for line in f)
            if match
        ]
    coords = np.array(coords) if coords else np.empty((0, 3))
    if len(coords) and len(np.unique(coords[:, 2])) == 2:
        coords = coords[coords[:, 2] == coords[:, 2].min()]
    return coords


def run_openfoam(case_dir: str, args, commands: str, results: str) -> None:
    """
    Run OpenFOAM ``commands`` (a shell command line) in ``case_dir``.

    With ``--foam_image native`` they run directly; otherwise in a container
    of ``--foam_image``: the case goes in and the files or folders named in
    ``results`` come back as a tar stream, so nothing has to be mounted.

    Raises:
        subprocess.CalledProcessError: if a command fails (the result files
            that exist are still copied back).
        subprocess.TimeoutExpired: after ``--foam_timeout`` seconds.
    """
    if args.foam_image == "native":
        subprocess.run(
            ["bash", "-c", commands],
            cwd=case_dir,
            capture_output=True,
            check=True,
            timeout=args.foam_timeout,
        )
        return

    script = (
        "mkdir -p /tmp/case && cd /tmp/case && tar -xf - "
        f"&& {commands}; rc=$?; tar -cf - {results} 2>/dev/null; exit $rc"
    )
    command = shlex.split(args.docker) + [
        "run", "--rm", "-i", args.foam_image, "-c", script,
    ]  # fmt: skip
    done = subprocess.run(
        command,
        input=_case_tar(case_dir),
        capture_output=True,
        timeout=args.foam_timeout,
    )
    # unpack the logs first, so they are there even if the run failed
    if done.stdout:
        with tarfile.open(fileobj=io.BytesIO(done.stdout), mode="r:") as tar:
            tar.extractall(case_dir, filter="data")
    if done.returncode != 0:
        raise subprocess.CalledProcessError(
            done.returncode, command, stderr=done.stderr
        )


def mesh_case(case_dir: str, args) -> None:
    """Run ``blockMesh`` on a case, so its ``constant/polyMesh`` exists."""
    run_openfoam(
        case_dir,
        args,
        "blockMesh > log.blockMesh 2>&1",
        "log.blockMesh constant/polyMesh",
    )


def _case_tar(case_dir: str) -> bytes:
    """The case folder as an uncompressed tar archive."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name in sorted(os.listdir(case_dir)):
            tar.add(os.path.join(case_dir, name), arcname=name)
    return buffer.getvalue()


class OpenfoamSimulation(BaseSimulation):
    """
    One optimization step:

    1. under the lock: write the proposed parameters into the shared case
       template ``<path>/<jobname>`` and copy it to a private
       ``<path>/<jobname>_<iteration>``,
    2. mesh and solve the private copy with OpenFOAM (outside the lock, so
       parallel runs overlap),
    3. read the results and append them to the results CSV.

    A run that fails or does not converge returns NaN; the optimizer skips it.
    """

    def __init__(self, args, next_sample, iteration=0, total_iterations=0, prefix=None):
        super().__init__(args, next_sample, iteration, total_iterations, prefix)
        self.logger = Logger(__name__, level=args.log_level).get()
        unknown = set(args.y_fields) - set(OUTPUTS)
        if unknown:
            raise ValueError(
                f"Unknown output(s) {sorted(unknown)}; choose from {list(OUTPUTS)}"
            )
        self.run_name = f"{args.jobname}_{iteration}"
        self.run_dir = os.path.join(str(args.path), self.run_name)

    # ------------------------------------------------------------------ #
    # hooks
    # ------------------------------------------------------------------ #
    @classmethod
    def before_optimization(cls, args) -> None:
        """Make sure the OpenFOAM image is available before the first run."""
        if args.foam_image == "native":
            if shutil.which("simpleFoam") is None:
                raise RuntimeError(
                    "--foam_image native needs a sourced OpenFOAM installation "
                    "(simpleFoam not found on the PATH)"
                )
            return
        docker = shlex.split(args.docker)
        found = subprocess.run(
            docker + ["image", "inspect", args.foam_image], capture_output=True
        )
        if found.returncode != 0:
            subprocess.run(docker + ["pull", args.foam_image], check=True)

    def run(self, file_modifier, lock, type_filter: bool = False) -> np.ndarray:
        # 1. write parameters and snapshot the case
        if lock is not None:
            lock.acquire()
        try:
            file_modifier.set_design_parameters(self.parameters())
            if os.path.exists(self.run_dir):
                shutil.rmtree(self.run_dir)
            shutil.copytree(
                os.path.join(str(self.args.path), self.args.jobname),
                self.run_dir,
                ignore=shutil.ignore_patterns(
                    "postProcessing", "log.*", "[1-9]*", "polyMesh"
                ),
            )
        finally:
            if lock is not None:
                lock.release()

        # 2. run OpenFOAM
        try:
            self.solve()
            result = read_results(self.run_dir)
            if not result["converged"]:
                raise ValueError("simpleFoam did not converge")
            y = self.outputs(result)
        except (OSError, subprocess.SubprocessError, tarfile.TarError, ValueError) as e:
            self.logger.warning(f"OpenFOAM run {self.run_name} failed: {e}")
            y = np.full((1, len(self.args.y_fields)), np.nan)

        # 3. store the result so it survives restarts
        self.append_result(y, lock)
        return y

    def solve(self) -> None:
        """Mesh and solve the private case, natively or in a container."""
        self.logger.info(
            f"Running OpenFOAM ({self.args.foam_image}) for {self.run_name}"
        )
        run_openfoam(self.run_dir, self.args, SOLVE, RESULTS)

    def outputs(self, result: dict) -> np.ndarray:
        """Turn the raw results into the requested ``--y_fields``."""
        dp = result["p_inlet"] - result["p_outlet"]
        values = {
            "neg_pressure_recovery": dp / (0.5 * U_INLET**2),
            "outlet_nonuniformity": 1.0 - result["uniformity"],
        }
        return np.array([[values[name] for name in self.args.y_fields]])

    def cleanup(self) -> None:
        if os.path.isdir(self.run_dir):
            shutil.rmtree(self.run_dir)

    @classmethod
    def read_geometry(cls, source, log_level: str = "INFO") -> np.ndarray:
        """
        Point cloud of a part for the mixture of experts, from its OpenFOAM mesh.

        ``source`` is a case folder (its ``constant/polyMesh/points`` is read;
        create it with ``mesh_case()``) or an OpenFOAM ``points`` file. Any
        other file or array is read with ENSIMA's generic reader.
        """
        path = str(source) if isinstance(source, (str, os.PathLike)) else None
        if path is not None and os.path.isdir(path):
            path = os.path.join(path, "constant", "polyMesh", "points")
            if not os.path.exists(path):
                raise ValueError(
                    f"{path} not found: mesh the case first (of_simulation.mesh_case)"
                )
        if path is not None and os.path.basename(path) == "points":
            return read_points(path)
        return super().read_geometry(source, log_level=log_level)
