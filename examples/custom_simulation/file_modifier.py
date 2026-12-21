"""
File modifier for the custom simulation example.

The toy input file holds one ``name = value`` line per parameter.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-parallel/ENSIMA/blob/main/LICENSE
"""

import os
import re

from ensima.classes.base_file_modifier import BaseFileModifier


class ToyFileModifier(BaseFileModifier):
    """Sets and reads ``name = value`` lines in ``<path>/<jobname>.cfg``."""

    @classmethod
    def input_path(cls, args) -> str:
        # The default would be <path>/<jobname>.dat
        return os.path.join(str(args.path), f"{args.jobname}.cfg")

    def set_design_parameters(self, parameters: dict) -> None:
        with open(self.input_file) as f:
            content = f.read()
        for name, value in parameters.items():
            pattern = rf"^(\s*{re.escape(name)}\s*=\s*).*$"
            content, n = re.subn(
                pattern, lambda m, v=value: f"{m.group(1)}{v}", content, flags=re.M
            )
            if n == 0:
                raise KeyError(f"Parameter '{name}' not found in {self.input_file}")
        with open(self.input_file, "w") as f:
            f.write(content)

    def get_design_parameters(self) -> dict:
        params = {}
        with open(self.input_file) as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if "=" in line:
                    name, value = line.split("=", 1)
                    params[name.strip()] = float(value)
        return params
