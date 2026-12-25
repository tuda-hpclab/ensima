"""
Optimize a new CalculiX part with ENSIMA's mixture of experts.

The training data (``results_moe.csv``) holds runs of three strips of
different sizes (see ``ccx_moe_parts.py``); the new part, ``short_thick`` by
default, has none. The mixture of experts compares the parts' geometries
(the mesh nodes of their input files, read by
``CalculixSimulation.read_geometry()``) to weight the experts of the known
parts, and trains an expert of its own for the new part after
``--new_expert_start`` runs.

The input file of every part is written to a working directory
(``./calculix_moe_run`` by default); re-running continues from the results
collected so far.

Usage:
    python examples/calculix_simulation/run_moe.py [--workdir DIR] [--part NAME] [ENSIMA flags...]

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

from ccx_args import parse_arguments  # noqa: E402
from ccx_file_modifier import CalculixFileModifier  # noqa: E402
from ccx_moe_parts import NEW_PART, PARTS, prepare_part  # noqa: E402
from ccx_simulation import CalculixSimulation  # noqa: E402

from ensima.optimize import main  # noqa: E402

if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--workdir", default=os.path.abspath("calculix_moe_run"))
    cli.add_argument("--part", default=NEW_PART, choices=sorted(PARTS))
    known, rest = cli.parse_known_args()
    workdir = os.path.abspath(known.workdir)
    os.makedirs(workdir, exist_ok=True)
    output = os.path.join(workdir, "results_moe.csv")
    if not os.path.exists(output):
        shutil.copyfile(os.path.join(HERE, "results_moe.csv"), output)

    # the input file of every part: its mesh nodes are the geometry
    geometry = {part: prepare_part(workdir, part) for part in PARTS}

    args = parse_arguments(
        [
            "-j", known.part,  # job name: input file is <path>/<part>.inp
            "--x_fields", "yield_stress", "punch_force",
            "--y_fields", "shape_error", "max_peeq",
            "--user_constraints",
            '{"yield_stress": [200.0, 350.0], "punch_force": [5.0, 12.0]}',
            "--path", workdir,
            "--geometry_path", geometry[known.part],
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

    # the known parts and their geometry
    parts = [(part, path) for part, path in geometry.items() if part != known.part]

    main(
        args=args,
        parts=parts,
        simulation_class=CalculixSimulation,
        file_modifier_class=CalculixFileModifier,
    )
