"""
Run ENSIMA on the OpenFOAM diffuser case of this folder.

The case template and results CSV are copied into a working directory
(``./openfoam_simulation_run`` by default) so the templates stay untouched;
re-running continues from the results collected so far.

Needs OpenFOAM: by default the Docker image ``opencfd/openfoam-run:2406``
(pulled on the first run), or a sourced installation with ``--foam_image native``.

Usage:
    python examples/openfoam_simulation/run.py [--workdir DIR] [ENSIMA flags...]

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from of_args import parse_arguments  # noqa: E402
from of_file_modifier import OpenfoamFileModifier  # noqa: E402
from of_simulation import OpenfoamSimulation  # noqa: E402

from ensima.optimize import main  # noqa: E402


def prepare_workdir(workdir: str) -> None:
    """Copy the templates into ``workdir`` unless they are already there."""
    os.makedirs(workdir, exist_ok=True)
    if not os.path.exists(os.path.join(workdir, "diffuser")):
        shutil.copytree(
            os.path.join(HERE, "diffuser"), os.path.join(workdir, "diffuser")
        )
    target = os.path.join(workdir, "results.csv")
    if not os.path.exists(target):
        shutil.copyfile(os.path.join(HERE, "results.csv"), target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--workdir", default=os.path.abspath("openfoam_simulation_run"))
    known, rest = cli.parse_known_args()
    workdir = os.path.abspath(known.workdir)
    prepare_workdir(workdir)

    args = parse_arguments(
        [
            "-j", "diffuser",  # job name: the case template is <path>/diffuser
            "--x_fields", "area_ratio", "diffuser_length",
            "--y_fields", "neg_pressure_recovery", "outlet_nonuniformity",
            "--user_constraints",
            '{"area_ratio": [1.2, 3.0], "diffuser_length": [1.5, 10.0]}',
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
        simulation_class=OpenfoamSimulation,
        file_modifier_class=OpenfoamFileModifier,
    )
