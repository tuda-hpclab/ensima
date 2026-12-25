"""
Parts of the CalculiX mixture-of-experts example.

Every part is a strip of its own size (length and thickness, see ``PARTS``);
all share the design parameters ``yield_stress`` and ``punch_force``. Each
part gets its own input file ``<workdir>/<part>.inp``, written by
``make_mesh.write_mesh``; its mesh nodes are the part's geometry for the
mixture of experts.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

import os

from make_mesh import write_mesh

# part name -> strip size in mm
PARTS = {
    "long_thin": {"length": 50.0, "thickness": 1.0},
    "short_thin": {"length": 45.0, "thickness": 1.0},
    "long_thick": {"length": 50.0, "thickness": 1.1},
    "short_thick": {"length": 45.0, "thickness": 1.1},
}

# the part that is optimized by default; results_moe.csv holds no data for it
NEW_PART = "short_thick"


def prepare_part(workdir: str, part: str) -> str:
    """Write ``<workdir>/<part>.inp`` unless it exists. Returns its path."""
    path = os.path.join(workdir, f"{part}.inp")
    if not os.path.exists(path):
        os.makedirs(workdir, exist_ok=True)
        write_mesh(path, **PARTS[part])
    return path
