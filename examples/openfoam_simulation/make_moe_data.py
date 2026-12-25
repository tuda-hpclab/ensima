"""
Create ``results_moe.csv``, the training data of the OpenFOAM mixture-of-experts example.

Runs OpenFOAM for the same design points on every part except ``NEW_PART``
and writes one labeled row (``type`` = part name) per run.

Usage:
    python examples/openfoam_simulation/make_moe_data.py [--workdir DIR]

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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from moe_parts import NEW_PART, PARTS, prepare_part  # noqa: E402
from of_args import parse_arguments  # noqa: E402
from of_file_modifier import OpenfoamFileModifier  # noqa: E402
from of_simulation import OpenfoamSimulation  # noqa: E402

# area_ratio, diffuser_length: spread over the search space of run_moe.py
DESIGNS = [
    (1.4, 2.0),
    (2.6, 2.5),
    (1.8, 4.0),
    (2.9, 5.5),
    (1.3, 7.0),
    (2.2, 9.0),
]

HEADER = """$---------------------------------------------------------------
$ Training data of the OpenFOAM mixture-of-experts example
$ Laminar 2D diffusers at Re = 500, solved with simpleFoam
$ Created by make_moe_data.py; one block of rows per part (type)
$
$ Input parameters:
$ area_ratio            : outlet height / inlet height
$ diffuser_length       : length of the diverging section in inlet heights
$
$ Output targets (both minimized):
$ neg_pressure_recovery : -Cp, Cp = (p_outlet - p_inlet) / (0.5 U^2)
$ outlet_nonuniformity  : 1 - uniformity index of the outlet velocity
$
$ Row Format:
$ type , area_ratio , diffuser_length , neg_pressure_recovery , outlet_nonuniformity ,
$---------------------------------------------------------------
START
END
"""

if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--workdir", default=os.path.abspath("openfoam_moe_data"))
    known, rest = cli.parse_known_args()
    workdir = os.path.abspath(known.workdir)
    os.makedirs(workdir, exist_ok=True)
    output = os.path.join(workdir, "results_moe.csv")
    with open(output, "w") as f:
        f.write(HEADER)

    for part in PARTS:
        if part == NEW_PART:
            continue
        args = parse_arguments(
            [
                "-j", part,
                "--x_fields", "area_ratio", "diffuser_length",
                "--y_fields", "neg_pressure_recovery", "outlet_nonuniformity",
                "--path", workdir,
                "--output", output,
                "--log_level", "WARNING",
            ]  # fmt: skip
            + rest
        )
        OpenfoamSimulation.before_optimization(args)
        prepare_part(workdir, part, args)
        modifier = OpenfoamFileModifier(OpenfoamFileModifier.input_path(args))
        for i, design in enumerate(DESIGNS):
            sim = OpenfoamSimulation(args, np.array([design]), iteration=i)
            y = sim.run(modifier, lock=None)
            sim.cleanup()
            print(f"{part:16s} {design} -> {np.round(y[0], 6)}")

    shutil.copyfile(output, os.path.join(HERE, "results_moe.csv"))
    print(f"Wrote {os.path.join(HERE, 'results_moe.csv')}")
