"""
Simulation class for the custom simulation example.

Runs ``toy_solver.py`` as an external program, the way a real simulator would
be called.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/ENSIMA/blob/main/LICENSE
"""

import os
import shutil
import subprocess
import sys

import numpy as np

from ensima.classes.base_simulation import BaseSimulation

SOLVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "toy_solver.py")


class ToySimulation(BaseSimulation):
    """
    One optimization step:

    1. write the proposed parameters into the shared input file and take a
       private copy of it for this run (both while holding the lock, so
       parallel runs cannot mix up their parameters),
    2. run the solver on the private copy,
    3. append the result to the results CSV (again under the lock).
    """

    def __init__(self, args, next_sample, iteration=0, total_iterations=0, prefix=None):
        super().__init__(args, next_sample, iteration, total_iterations, prefix)
        self.run_file = os.path.join(
            str(args.path), f"{args.jobname}_{iteration}.run.cfg"
        )

    def run(self, file_modifier, lock, type_filter: bool = False) -> np.ndarray:
        n_outputs = len(self.args.y_fields)

        # 1. write parameters and snapshot the input file
        if lock is not None:
            lock.acquire()
        try:
            if file_modifier is not None:
                file_modifier.set_design_parameters(self.parameters())
                shutil.copyfile(file_modifier.input_file, self.run_file)
            else:
                with open(self.run_file, "w") as f:
                    f.writelines(f"{k} = {v}\n" for k, v in self.parameters().items())
        finally:
            if lock is not None:
                lock.release()

        # 2. run the solver
        command = [sys.executable, SOLVER, self.run_file]
        delay = getattr(self.args, "solver_delay", 0.0)
        if delay:
            command += ["--delay", str(delay)]
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            y = np.array([[float(v) for v in result.stdout.split()]])
        except (subprocess.CalledProcessError, ValueError):
            # let the optimizer continue; NaN rows are skipped when re-reading the CSV
            y = np.full((1, n_outputs), np.nan)

        # 3. store the result so it survives restarts
        self.append_result(y, lock)
        return y

    def cleanup(self) -> None:
        if os.path.exists(self.run_file):
            os.remove(self.run_file)
