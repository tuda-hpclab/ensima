"""
Run ENSIMA on the toy simulation of this folder.

The input file and results CSV are copied into a working directory
(``./custom_simulation_run`` by default) so the templates stay untouched;
re-running continues from the results collected so far.

Usage:
    python examples/custom_simulation/run.py [--workdir DIR] [ENSIMA flags...]

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/ENSIMA/blob/main/LICENSE
"""

import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from args import parse_arguments  # noqa: E402
from file_modifier import ToyFileModifier  # noqa: E402
from simulation import ToySimulation  # noqa: E402

from ensima.optimize import main  # noqa: E402


def prepare_workdir(workdir: str) -> None:
    """Copy the templates into ``workdir`` unless they are already there."""
    os.makedirs(workdir, exist_ok=True)
    for name in ("toy.cfg", "results.csv"):
        target = os.path.join(workdir, name)
        if not os.path.exists(target):
            shutil.copyfile(os.path.join(HERE, name), target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--workdir", default=os.path.abspath("custom_simulation_run"))
    known, rest = cli.parse_known_args()
    workdir = os.path.abspath(known.workdir)
    prepare_workdir(workdir)

    args = parse_arguments(
        [
            "-j", "toy",  # job name: input file is <path>/toy.cfg
            "--x_fields", "param1", "param2",
            "--y_fields", "output1", "output2",
            "--user_constraints", '{"param1": [0.0, 2.0], "param2": [0.0, 2.0]}',
            "--path", workdir,
            "--output", os.path.join(workdir, "results.csv"),
            "--result_folder", os.path.join(workdir, "results"),
            "--log_file", os.path.join(workdir, "ensima.log"),
            "--iterations", "10",
            "--x_space_n_samples", "500",
            "--epochs", "50",
            "--log_level", "INFO",
        ]  # fmt: skip
        + rest  # extra flags from the command line override the ones above
    )

    main(
        args=args,
        simulation_class=ToySimulation,
        file_modifier_class=ToyFileModifier,  # omit if your simulator needs no input file
    )
