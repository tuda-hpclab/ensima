"""
Command-line arguments for the OpenFOAM example.

Extends ENSIMA's ``parse_arguments`` with the flags of the OpenFOAM example.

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
import sys

from ensima.helpers.parse_args import parse_arguments as ensima_parse_arguments

DEFAULT_IMAGE = "opencfd/openfoam-run:2406"


def parse_arguments(arg_list: list[str] | None = None) -> argparse.Namespace:
    """Parse ENSIMA's arguments plus ``--foam_image``, ``--docker`` and ``--foam_timeout``."""
    if arg_list is None:
        arg_list = sys.argv[1:]

    # 1. simulation-specific flags
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--foam_image",
        default=os.environ.get("ENSIMA_FOAM_IMAGE", DEFAULT_IMAGE),
        help=(
            "Docker image that provides OpenFOAM (default: $ENSIMA_FOAM_IMAGE, "
            f"else {DEFAULT_IMAGE}). Use 'native' to run blockMesh and simpleFoam "
            "from an OpenFOAM installation that is already sourced in this shell."
        ),
    )
    parser.add_argument(
        "--docker",
        default=os.environ.get("ENSIMA_DOCKER", "docker"),
        help="Docker command (default: $ENSIMA_DOCKER, else 'docker').",
    )
    parser.add_argument(
        "--foam_timeout",
        type=float,
        default=600.0,
        help="Seconds after which an OpenFOAM run counts as failed.",
    )
    extra, remaining = parser.parse_known_args(arg_list)

    # 2. ENSIMA's own flags (would reject unknown ones, so pass the rest only)
    args = ensima_parse_arguments(remaining)
    args.__dict__.update(vars(extra))
    return args
