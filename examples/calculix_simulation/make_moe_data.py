"""
Create ``results_moe.csv``, the training data of the CalculiX mixture-of-experts example.

Runs CalculiX for the same design points on every part except ``NEW_PART``
and writes one labeled row (``type`` = part name) per run.

Usage:
    python examples/calculix_simulation/make_moe_data.py [--workdir DIR]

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

from ccx_args import parse_arguments  # noqa: E402
from ccx_file_modifier import CalculixFileModifier  # noqa: E402
from ccx_moe_parts import NEW_PART, PARTS, prepare_part  # noqa: E402
from ccx_simulation import CalculixSimulation  # noqa: E402

# yield_stress, punch_force: spread over the search space of run_moe.py
DESIGNS = [
    (210.0, 6.0),
    (330.0, 11.5),
    (260.0, 8.0),
    (300.0, 5.5),
    (230.0, 10.0),
    (280.0, 9.5),
]

HEADER = """$---------------------------------------------------------------
$ Training data of the CalculiX mixture-of-experts example
$ Bending and springback of steel strips of different sizes (ccx_moe_parts.py)
$ Created by make_moe_data.py; one block of rows per part (type)
$
$ Input parameters:
$ yield_stress : initial yield stress of the strip material in MPa
$ punch_force  : force pressing the free end down in N
$
$ Output targets (both minimized):
$ shape_error  : |permanent deflection - 3 mm| after springback, in mm
$ max_peeq     : largest equivalent plastic strain
$
$ Row Format:
$ type , yield_stress , punch_force , shape_error , max_peeq ,
$---------------------------------------------------------------
START
END
"""

if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--workdir", default=os.path.abspath("calculix_moe_data"))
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
                "-j", part,  # input file: <workdir>/<part>.inp
                "--x_fields", "yield_stress", "punch_force",
                "--y_fields", "shape_error", "max_peeq",
                "--path", workdir,
                "--output", output,
                "--log_level", "WARNING",
            ]  # fmt: skip
            + rest
        )
        prepare_part(workdir, part)
        modifier = CalculixFileModifier(CalculixFileModifier.input_path(args))
        for i, design in enumerate(DESIGNS):
            sim = CalculixSimulation(args, np.array([design]), iteration=i)
            y = sim.run(modifier, lock=None)
            sim.cleanup()
            print(f"{part:12s} {design} -> {np.round(y[0], 6)}")

    shutil.copyfile(output, os.path.join(HERE, "results_moe.csv"))
    print(f"Wrote {os.path.join(HERE, 'results_moe.csv')}")
