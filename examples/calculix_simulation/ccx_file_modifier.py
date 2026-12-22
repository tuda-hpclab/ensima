"""
File modifier for the CalculiX example.

Every design parameter sits on the data line(s) after a ``** ENSIMA: <name>``
marker comment in the CalculiX input file (``<path>/<jobname>.inp``).
CalculiX ignores lines that start with ``**``.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/ENSIMA/blob/main/LICENSE
"""

import os

from make_mesh import cload_line, n_tip_nodes, plastic_lines

from ensima.classes.base_file_modifier import BaseFileModifier

MARKER = "** ENSIMA: "

# name -> (number of data lines after the marker, writer, reader)
PARAMETERS = {
    "yield_stress": (
        2,
        plastic_lines,
        lambda lines: float(lines[0].split(",")[0]),
    ),
    "punch_force": (
        1,
        cload_line,
        lambda lines: -float(lines[0].split(",")[2]) * n_tip_nodes(),
    ),
}


class CalculixFileModifier(BaseFileModifier):
    """Sets and reads the design parameters in ``<path>/<jobname>.inp``."""

    @classmethod
    def input_path(cls, args) -> str:
        return os.path.join(str(args.path), f"{args.jobname}.inp")

    def _read(self) -> list[str]:
        with open(self.input_file) as f:
            return f.readlines()

    def _marker_index(self, lines: list[str], name: str) -> int:
        for i, line in enumerate(lines):
            if line.strip() == MARKER + name:
                return i
        raise KeyError(f"Marker '{MARKER}{name}' not found in {self.input_file}")

    def set_design_parameters(self, parameters: dict) -> None:
        lines = self._read()
        for name, value in parameters.items():
            if name not in PARAMETERS:
                raise KeyError(f"Unknown design parameter '{name}'")
            n_lines, writer, _ = PARAMETERS[name]
            i = self._marker_index(lines, name)
            lines[i + 1 : i + 1 + n_lines] = writer(float(value)).splitlines(True)
        with open(self.input_file, "w", newline="\n") as f:
            f.writelines(lines)

    def get_design_parameters(self) -> dict:
        lines = self._read()
        params = {}
        for name, (n_lines, _, reader) in PARAMETERS.items():
            i = self._marker_index(lines, name)
            params[name] = reader(lines[i + 1 : i + 1 + n_lines])
        return params
