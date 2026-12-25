"""
File modifier for the OpenFOAM example.

The design parameters are plain entries (``name value;``) of the OpenFOAM
dictionary ``<path>/<jobname>/system/designDict``. ``system/blockMeshDict``
includes this file and computes the geometry from it with ``#eval``.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

import os
import re

from ensima.classes.base_file_modifier import BaseFileModifier

# design parameters (optimized); designDict also holds fixed shape entries
PARAMETERS = ("area_ratio", "diffuser_length")

# "<name>   <value>;   // optional comment"
_ENTRY = re.compile(r"^(\s*)(\w+)(\s+)([^;\s]+)(\s*;.*)$")


class OpenfoamFileModifier(BaseFileModifier):
    """Sets and reads the design parameters in ``<path>/<jobname>/system/designDict``."""

    @classmethod
    def input_path(cls, args) -> str:
        return os.path.join(str(args.path), args.jobname, "system", "designDict")

    def _read(self) -> list[str]:
        with open(self.input_file) as f:
            return f.readlines()

    def set_design_parameters(self, parameters: dict) -> None:
        """
        Set entries of ``designDict``: the design parameters, or the fixed
        shape entries (``top_fraction``, ``outlet_length``) of a part.

        Raises:
            KeyError: if an entry is not in the file.
        """
        lines = self._read()
        missing = set(parameters)
        for i, line in enumerate(lines):
            match = _ENTRY.match(line.rstrip("\n"))
            if match and match.group(2) in parameters:
                name = match.group(2)
                value = f"{float(parameters[name]):.10g}"
                lines[i] = (
                    f"{match.group(1)}{name}{match.group(3)}{value}{match.group(5)}\n"
                )
                missing.discard(name)
        if missing:
            raise KeyError(f"Entry {sorted(missing)} not found in {self.input_file}")
        with open(self.input_file, "w", newline="\n") as f:
            f.writelines(lines)

    def get_design_parameters(self) -> dict:
        params = {}
        for line in self._read():
            match = _ENTRY.match(line.rstrip("\n"))
            if match and match.group(2) in PARAMETERS:
                params[match.group(2)] = float(match.group(4))
        missing = set(PARAMETERS) - set(params)
        if missing:
            raise KeyError(f"Entry {sorted(missing)} not found in {self.input_file}")
        return params
