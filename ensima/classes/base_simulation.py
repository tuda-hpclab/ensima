"""
Abstract base class for simulation implementations.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: May 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

from abc import ABC, abstractmethod
from argparse import Namespace

import numpy as np

from ensima.helpers.read_data import append_row
from ensima.helpers.read_geometry import read_geometry


class BaseSimulation(ABC):
    """
    Interface that every simulation backend must implement.

    Subclass this, implement ``run()``, and pass the subclass to
    ``main(simulation_class=MySimulation)`` or directly to
    ``BayesianOptimization(simulation_class=MySimulation)``.

    Optional hooks (all have safe defaults):

    * ``before_optimization(args)`` / ``after_optimization(args)``: class
      methods called exactly once, before the first and after the last
      iteration of ``main()`` (e.g. to start/stop a license server).
    * ``progress()``: how far the last ``run()`` got, in percent.
    * ``cleanup()``: remove temporary files of the last ``run()``.
    * ``read_geometry(source)``: class method that turns a part geometry
      (from ``parts`` or ``--geometry_path``) into an ``(N, 3)`` point cloud
      for the mixture of experts. Override it for a tool-specific format.

    Class attributes:

    * ``manages_lock``: if ``True``, the optimizer acquires the
      multiprocessing lock before constructing the file modifier and leaves
      it to ``run()`` to release it. If ``False`` (default), the optimizer
      releases the lock itself right after constructing the file modifier.
    * ``default_constraints``: search-space constraints applied to x fields
      that have no entry in ``--user_constraints``. Same format as
      ``--user_constraints``.
    """

    manages_lock: bool = False
    default_constraints: dict = {}

    def __init__(
        self,
        args: Namespace,
        next_sample: np.ndarray,
        iteration: int = 0,
        total_iterations: int = 0,
        prefix=None,
    ):
        self.args = args
        self.next_sample = next_sample
        self.iteration = iteration
        self.total_iterations = total_iterations
        self.prefix = prefix

    # ------------------------------------------------------------------ #
    # Required
    # ------------------------------------------------------------------ #
    @abstractmethod
    def run(self, file_modifier, lock, type_filter: bool = False) -> np.ndarray:
        """
        Run one simulation and return the outputs.

        Args:
            file_modifier: ``BaseFileModifier`` instance (``None`` if no file
                           modifier class was given).
            lock:          multiprocessing lock shared by all parallel
                           simulations (``None`` when running serially).
                           Use it around access to shared files, e.g. via
                           ``write_parameters()`` and ``append_result()``.
            type_filter:   whether the results CSV is labeled by job name.

        Returns:
            np.ndarray of shape ``(1, n_outputs)``, columns matching
            ``--y_fields`` in order.
        """

    # ------------------------------------------------------------------ #
    # Optional hooks
    # ------------------------------------------------------------------ #
    @classmethod  # noqa: B027
    def before_optimization(cls, args: Namespace) -> None:
        """Called once before the optimization loop starts."""

    @classmethod  # noqa: B027
    def after_optimization(cls, args: Namespace) -> None:
        """Called once after the optimization loop ends (also on errors)."""

    @classmethod
    def read_geometry(cls, source, log_level: str = "INFO") -> np.ndarray:
        """
        Point cloud of a part geometry, used by the mixture of experts.

        Args:
            source:    an entry of ``parts`` or ``--geometry_path``: a file path
                       or an ``(N, 3)`` array.
            log_level: logging level.

        Returns:
            np.ndarray of shape ``(N, 3)``.

        The default reads every format of
        ``ensima.helpers.read_geometry.read_geometry()`` (OpenForm ``.t52``,
        point tables, ``.npy``, ``.stl``, ``.obj``).
        """
        return read_geometry(source, log_level=log_level)

    def progress(self) -> float:
        """Progress of the last ``run()`` in percent. Defaults to 100."""
        return 100.0

    def cleanup(self) -> None:  # noqa: B027
        """Remove temporary files created by the last ``run()``."""

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def parameters(self) -> dict:
        """The proposed sample as ``{x_field: value}``."""
        return {
            field: float(value)
            for field, value in zip(self.args.x_fields, self.next_sample[-1])
        }

    def write_parameters(self, file_modifier, lock=None) -> dict:
        """
        Write the proposed sample into the input file(s) while holding ``lock``.

        Returns the parameters that were written. Does nothing (but still
        returns the parameters) if ``file_modifier`` is ``None``.
        """
        params = self.parameters()
        if file_modifier is None:
            return params
        if lock is not None:
            lock.acquire()
        try:
            file_modifier.set_design_parameters(params)
        finally:
            if lock is not None:
                lock.release()
        return params

    def append_result(self, y: np.ndarray, lock=None) -> None:
        """
        Append this sample and its outputs to the results CSV (``--output``).

        Values are matched to the CSV columns by name, so the column order in
        the CSV does not matter. A ``type`` column, if present, is filled with
        the job name. The write happens while holding ``lock``.

        Args:
            y:    outputs of shape ``(1, n_outputs)`` or ``(n_outputs,)``.
            lock: the lock passed to ``run()``.
        """
        values = self.parameters()
        values.update(
            {
                field: float(value)
                for field, value in zip(self.args.y_fields, np.ravel(y))
            }
        )
        values["type"] = self.args.jobname
        append_row(self.args.output, values, lock=lock)
