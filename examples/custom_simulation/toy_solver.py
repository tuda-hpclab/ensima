"""
A stand-in for an external simulator, used by the custom simulation example.

Reads ``name = value`` lines from an input file and prints two outputs:

    output1 = (param1 - 0.7)^2 + (param2 - 1.1)^2
    output2 = |param1 * param2 - 0.8|

Usage:
    python toy_solver.py <input_file> [--delay SECONDS]

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/ENSIMA/blob/main/LICENSE
"""

import argparse
import time


def read_parameters(path: str) -> dict:
    params = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                name, value = line.split("=", 1)
                params[name.strip()] = float(value)
    return params


def solve(params: dict) -> tuple[float, float]:
    p1, p2 = params["param1"], params["param2"]
    output1 = (p1 - 0.7) ** 2 + (p2 - 1.1) ** 2
    output2 = abs(p1 * p2 - 0.8)
    return output1, output2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file")
    parser.add_argument("--delay", type=float, default=0.0)
    cli = parser.parse_args()
    time.sleep(cli.delay)  # pretend to compute
    print(" ".join(f"{v:.6f}" for v in solve(read_parameters(cli.input_file))))
