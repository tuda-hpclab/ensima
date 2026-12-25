"""
Parts of the OpenFOAM mixture-of-experts example.

Every part is a diffuser family with its own fixed shape (``top_fraction``,
``outlet_length`` in ``system/designDict``); all share the design parameters
``area_ratio`` and ``diffuser_length``. Each part gets its own copy of the
case template, named after the part, and a mesh whose points are the part's
geometry for the mixture of experts.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

import os
import shutil

from of_file_modifier import OpenfoamFileModifier
from of_simulation import mesh_case

HERE = os.path.dirname(os.path.abspath(__file__))

# part name -> fixed shape entries of system/designDict
PARTS = {
    "symmetric": {"top_fraction": 0.5, "outlet_length": 4.0},
    "symmetric_long": {"top_fraction": 0.5, "outlet_length": 8.0},
    "one_sided": {"top_fraction": 0.0, "outlet_length": 4.0},
    "one_sided_long": {"top_fraction": 0.0, "outlet_length": 8.0},
}

# the part that is optimized by default; results_moe.csv holds no data for it
NEW_PART = "one_sided_long"


def prepare_part(workdir: str, part: str, args) -> str:
    """
    Create ``<workdir>/<part>``: a copy of the case template with the part's
    shape, meshed with blockMesh. Returns the case folder.
    """
    case = os.path.join(workdir, part)
    if not os.path.exists(case):
        shutil.copytree(os.path.join(HERE, "diffuser"), case)
        modifier = OpenfoamFileModifier(os.path.join(case, "system", "designDict"))
        modifier.set_design_parameters(PARTS[part])
    if not os.path.exists(os.path.join(case, "constant", "polyMesh", "points")):
        mesh_case(case, args)
    return case
