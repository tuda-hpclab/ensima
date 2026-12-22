"""
Command-line arguments for the CalculiX example.

Extends ENSIMA's ``parse_arguments`` with the flags of the CalculiX example.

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
import sys

from ensima.helpers.parse_args import parse_arguments as ensima_parse_arguments


def parse_arguments(arg_list: list[str] | None = None) -> argparse.Namespace:
    """Parse ENSIMA's arguments plus ``--ccx``, ``--ccx_timeout`` and ``--target_deflection``."""
    if arg_list is None:
        arg_list = sys.argv[1:]

    # 1. simulation-specific flags
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--ccx",
        default=os.environ.get("ENSIMA_CCX", "ccx"),
        help="CalculiX command (default: $ENSIMA_CCX, else 'ccx' on the PATH).",
    )
    parser.add_argument(
        "--ccx_timeout",
        type=float,
        default=600.0,
        help="Seconds after which a CalculiX run counts as failed.",
    )
    parser.add_argument(
        "--target_deflection",
        type=float,
        default=3.0,
        help="Wanted permanent deflection of the free end in mm (for shape_error).",
    )
    extra, remaining = parser.parse_known_args(arg_list)

    # 2. ENSIMA's own flags (would reject unknown ones, so pass the rest only)
    args = ensima_parse_arguments(remaining)
    args.__dict__.update(vars(extra))
    return args
