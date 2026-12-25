"""
Simulation class for the CalculiX example.

Runs the open-source finite element solver CalculiX (``ccx``) on the bending
and springback model of ``strip.inp`` and reads the results from its ``.dat``
output file.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

import os
import re
import shlex
import shutil
import subprocess

import numpy as np

from ensima.classes.base_simulation import BaseSimulation
from ensima.classes.logger import Logger

# Outputs the simulation can report; choose any of them with --y_fields.
OUTPUTS = ("shape_error", "permanent_deflection", "springback", "max_peeq")

# Total time of the two analysis steps in strip.inp (each step lasts 1.0)
TOTAL_TIME = 2.0

_BLOCK = re.compile(r"^\s*(displacements|equivalent plastic strain).*time\s+(\S+)")


def read_dat(path: str) -> dict:
    """
    Read the free-end deflection and the plastic strain from a CalculiX ``.dat`` file.

    Returns a dict with:
        loaded: vertical displacement of the reference node at the end of step 1
        final:  vertical displacement of the reference node at the end of step 2
        max_peeq: largest equivalent plastic strain over all increments

    Raises:
        ValueError: if the file lacks the displacement of either step.
    """
    displacements = {}  # time -> uz
    max_peeq = 0.0
    block, time = None, None
    with open(path) as f:
        for line in f:
            match = _BLOCK.match(line)
            if match:
                block, time = match.group(1), float(match.group(2))
                continue
            values = line.split()
            if not values:
                continue
            if not re.fullmatch(r"\d+", values[0]):
                block = None  # a step or increment header
                continue
            if block == "displacements" and len(values) == 4:
                displacements[time] = float(values[3])
            elif block == "equivalent plastic strain" and len(values) == 3:
                max_peeq = max(max_peeq, float(values[2]))

    loaded = next((u for t, u in displacements.items() if abs(t - 1.0) < 1e-6), None)
    final = displacements.get(max(displacements)) if displacements else None
    if loaded is None or final is None or abs(max(displacements) - TOTAL_TIME) > 1e-6:
        raise ValueError(f"{path} does not hold the results of both steps")
    return {"loaded": loaded, "final": final, "max_peeq": max_peeq}


def read_nodes(path: str) -> np.ndarray:
    """
    Node coordinates (N, 3) from the ``*NODE`` blocks of a CalculiX input file.

    Lines starting with ``**`` are comments; a line starting with ``*`` ends
    the block. 2D nodes get z = 0.

    Raises:
        ValueError: if the file has no nodes.
    """
    points = []
    in_block = False
    with open(path) as f:
        for line in f:
            text = line.strip()
            if not text or text.startswith("**"):
                continue
            if text.startswith("*"):
                in_block = text.split(",")[0].strip().upper() == "*NODE"
                continue
            if in_block:
                values = [float(v) for v in text.split(",")[1:4] if v.strip()]
                points.append(values + [0.0] * (3 - len(values)))
    if not points:
        raise ValueError(f"No *NODE block found in {path}")
    return np.array(points)


class CalculixSimulation(BaseSimulation):
    """
    One optimization step:

    1. under the lock: write the proposed parameters into the shared input
       file and copy it to a private ``<jobname>_<iteration>.inp``,
    2. run ``ccx`` on the private copy (outside the lock, so parallel runs
       overlap),
    3. read the ``.dat`` file and append the result to the results CSV.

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
        self.run_base = os.path.join(str(args.path), self.run_name)

    def run(self, file_modifier, lock, type_filter: bool = False) -> np.ndarray:
        # 1. write parameters and snapshot the input file
        if lock is not None:
            lock.acquire()
        try:
            file_modifier.set_design_parameters(self.parameters())
            shutil.copyfile(file_modifier.input_file, self.run_base + ".inp")
        finally:
            if lock is not None:
                lock.release()

        # 2. run CalculiX
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", "1")  # parallel runs share the cores
        command = shlex.split(self.args.ccx) + ["-i", self.run_name]
        self.logger.info(f"Running {' '.join(command)} in {self.args.path}")
        try:
            subprocess.run(
                command,
                cwd=str(self.args.path),
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=self.args.ccx_timeout,
            )
            y = self.outputs(read_dat(self.run_base + ".dat"))
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            self.logger.warning(f"CalculiX run {self.run_name} failed: {e}")
            y = np.full((1, len(self.args.y_fields)), np.nan)

        # 3. store the result so it survives restarts
        self.append_result(y, lock)
        return y

    def outputs(self, result: dict) -> np.ndarray:
        """Turn the raw ``.dat`` results into the requested ``--y_fields``."""
        permanent = abs(result["final"])
        values = {
            "permanent_deflection": permanent,
            "springback": abs(result["loaded"]) - permanent,
            "shape_error": abs(permanent - self.args.target_deflection),
            "max_peeq": result["max_peeq"],
        }
        return np.array([[values[name] for name in self.args.y_fields]])

    def progress(self) -> float:
        """Percentage of the analysis time reached, from CalculiX's ``.sta`` file."""
        try:
            with open(self.run_base + ".sta") as f:
                rows = [line.split() for line in f]
            total = float(next(r for r in reversed(rows) if len(r) == 7)[4])
            return min(100.0, 100.0 * total / TOTAL_TIME)
        except (OSError, StopIteration, ValueError):
            return 0.0

    @classmethod
    def read_geometry(cls, source, log_level: str = "INFO") -> np.ndarray:
        """
        Point cloud of a part for the mixture of experts: the mesh nodes of its
        CalculiX input file (``.inp``). Any other file or array is read with
        ENSIMA's generic reader.
        """
        if isinstance(source, (str, os.PathLike)) and str(source).lower().endswith(
            ".inp"
        ):
            return read_nodes(str(source))
        return super().read_geometry(source, log_level=log_level)

    def cleanup(self) -> None:
        for ext in (".inp", ".dat", ".frd", ".sta", ".cvg", ".12d"):
            if os.path.exists(self.run_base + ext):
                os.remove(self.run_base + ext)
