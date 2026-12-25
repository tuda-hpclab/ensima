"""
Optimize a new OpenFOAM part with ENSIMA's mixture of experts.

The training data (``results_moe.csv``) holds runs of three diffuser
families (see ``moe_parts.py``); the new part, ``one_sided_long`` by default,
has none. The mixture of experts compares the parts' geometries (their
OpenFOAM mesh points, read by ``OpenfoamSimulation.read_geometry()``) to
weight the experts of the known parts, and trains an expert of its own for
the new part after ``--new_expert_start`` runs.

The case of every part is created and meshed in a working directory
(``./openfoam_moe_run`` by default); re-running continues from the results
collected so far.

Usage:
    python examples/openfoam_simulation/run_moe.py [--workdir DIR] [--part NAME] [ENSIMA flags...]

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

from moe_parts import NEW_PART, PARTS, prepare_part  # noqa: E402
from of_args import parse_arguments  # noqa: E402
from of_file_modifier import OpenfoamFileModifier  # noqa: E402
from of_simulation import OpenfoamSimulation  # noqa: E402

from ensima.optimize import main  # noqa: E402

if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--workdir", default=os.path.abspath("openfoam_moe_run"))
    cli.add_argument("--part", default=NEW_PART, choices=sorted(PARTS))
    known, rest = cli.parse_known_args()
    workdir = os.path.abspath(known.workdir)
    os.makedirs(workdir, exist_ok=True)
    output = os.path.join(workdir, "results_moe.csv")
    if not os.path.exists(output):
        shutil.copyfile(os.path.join(HERE, "results_moe.csv"), output)

    args = parse_arguments(
        [
            "-j", known.part,  # job name: the case of the new part is <path>/<part>
            "--x_fields", "area_ratio", "diffuser_length",
            "--y_fields", "neg_pressure_recovery", "outlet_nonuniformity",
            "--user_constraints",
            '{"area_ratio": [1.2, 3.0], "diffuser_length": [1.5, 10.0]}',
            "--path", workdir,
            "--geometry_path", os.path.join(workdir, known.part),
            "--new_expert_start", "3",
            "--output", output,
            "--result_folder", os.path.join(workdir, "results"),
            "--log_file", os.path.join(workdir, "ensima.log"),
            "--iterations", "8",
            "--x_space_n_samples", "500",
            "--epochs", "50",
            "--log_level", "INFO",
        ]  # fmt: skip
        + rest  # extra flags from the command line override the ones above
    )

    # create and mesh the case of every part: the meshes are the geometries
    OpenfoamSimulation.before_optimization(args)
    for part in PARTS:
        prepare_part(workdir, part, args)

    # the known parts and their geometry (case folders, read from the mesh)
    parts = [
        (part, os.path.join(workdir, part)) for part in PARTS if part != known.part
    ]

    main(
        args=args,
        parts=parts,
        simulation_class=OpenfoamSimulation,
        file_modifier_class=OpenfoamFileModifier,
    )
