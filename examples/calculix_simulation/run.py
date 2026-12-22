"""
Run ENSIMA on the CalculiX bending and springback model of this folder.

The input file and results CSV are copied into a working directory
(``./calculix_simulation_run`` by default) so the templates stay untouched;
re-running continues from the results collected so far.

Needs the CalculiX solver: ``ccx`` on the PATH, or its command in the
``ENSIMA_CCX`` environment variable or the ``--ccx`` flag.

Usage:
    python examples/calculix_simulation/run.py [--workdir DIR] [ENSIMA flags...]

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

from ccx_args import parse_arguments  # noqa: E402
from ccx_file_modifier import CalculixFileModifier  # noqa: E402
from ccx_simulation import CalculixSimulation  # noqa: E402

from ensima.optimize import main  # noqa: E402


def prepare_workdir(workdir: str) -> None:
    """Copy the templates into ``workdir`` unless they are already there."""
    os.makedirs(workdir, exist_ok=True)
    for name in ("strip.inp", "results.csv"):
        target = os.path.join(workdir, name)
        if not os.path.exists(target):
            shutil.copyfile(os.path.join(HERE, name), target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--workdir", default=os.path.abspath("calculix_simulation_run"))
    known, rest = cli.parse_known_args()
    workdir = os.path.abspath(known.workdir)
    prepare_workdir(workdir)

    args = parse_arguments(
        [
            "-j", "strip",  # job name: input file is <path>/strip.inp
            "--x_fields", "yield_stress", "punch_force",
            "--y_fields", "shape_error", "max_peeq",
            "--user_constraints",
            '{"yield_stress": [200.0, 350.0], "punch_force": [4.0, 8.0]}',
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
        simulation_class=CalculixSimulation,
        file_modifier_class=CalculixFileModifier,
    )
