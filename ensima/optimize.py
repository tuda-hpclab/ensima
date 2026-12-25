"""
Main entry point and orchestration logic for the ENSIMA Bayesian optimization loop.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: May 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

# import numpy as np
import numbers
import socket

import numpy as np

from ensima.classes.bayesian_optimization import BayesianOptimization
from ensima.classes.logger import Logger
from ensima.classes.simulation import Simulation
from ensima.helpers.objective_function import dummy_init
from ensima.helpers.parse_args import parse_arguments
from ensima.helpers.plot import plot
from ensima.helpers.read_data import read_data_type


def main(
    args=None,
    type_filter: bool = True,
    parts: list[tuple[str, str]] = None,
    type_number: int = None,
    simulation_class=None,
    file_modifier_class=None,
) -> None:
    """
    Main function for optimization. Sets up initial data and executes Bayesian optimization.

    Args:
        args: parsed arguments (see ``parse_arguments``). Parsed from the command line if None.
        type_filter: if the results CSV holds several parts, use only the rows of the
            current one. Applied automatically only when the CSV has a ``type`` column
            (filtered by ``--jobname``) or ``type_number`` is given.
        parts: list of (jobname, geometry) tuples. If given, a mixture of experts is used.
            The geometry is read with ``simulation_class.read_geometry()``.
        type_number: part type number to filter by when the CSV is unlabeled.
        simulation_class: ``BaseSimulation`` subclass to run. Defaults to the built-in
            OpenForm ``Simulation``. Passing one always triggers a real run.
        file_modifier_class: ``BaseFileModifier`` subclass. Defaults to the OpenForm
            ``FileModifier`` for the built-in simulation, and to none for a custom one.
    """
    # Set default arguments when no args are passed
    if args is None:
        args = parse_arguments()

    # A custom simulation always means a real run; give it a job name for labels and files
    if simulation_class is not None and not args.jobname:
        args.jobname = "custom"

    # Dummy or real run
    if not args.jobname:
        print("dummy run with predefined optimization function")
        # create initial data set
        x, y, objective_function = dummy_init()

        # attention_coefficients = np.random.uniform(-1, 1, size=y.shape[1])
        # attention_coefficients = 0.5 * np.ones(y.shape[1])

        # Create BayesianOptimization instance
        bayes_opt = BayesianOptimization(
            args,
            x,
            y,
            objective_function=objective_function,
            # attention_coefficients=attention_coefficients,
        )
        bayes_opt.optimize(args.iterations, args.parallel_samples)
    else:
        # Init
        logger = Logger(__name__, level=args.log_level).get()
        logger.info(f"Logging to {args.log_file}")
        logger.info(f"Saving results to {args.result_folder}")
        # adjust cores for parallel samples
        args.cores = args.cores // args.parallel_samples

        # Print passed args
        logger.debug("Args are:")
        for key, value in args.__dict__.items():
            logger.debug(f"{key}: {value}")

        # Create initial data set
        logger.info("reading data")
        x, y, types = read_data_type(
            args.output, args.x_fields, args.y_fields, log_level=args.log_level
        )

        if parts is not None:
            # remove parts that are not in the dataset for moe
            kept = []
            for jobname, part in parts:
                if jobname in types:
                    kept.append((jobname, part))
                else:
                    logger.warning(
                        f"Skipping part {jobname} because it is not in the dataset"
                    )
            parts = kept

        # take only one type or part and drop other (no moe)
        else:
            part = _select_part(types, type_filter, type_number, args.jobname, logger)
            if part is not None:
                logger.warning(
                    f"Using only type {part} for optimization from {args.output}"
                )
                mask = types == part
                x = x[mask]
                y = y[mask]
                types = types[mask]
                logger.debug(f"x.shape: {x.shape}, y.shape: {y.shape}")

        # Train the model
        logger.info("Training Model")
        bayes_opt = BayesianOptimization(
            args,
            x,
            y,
            type_filter=type_filter,  # to indicate the name on the **labeled** CSV file
            types=types,
            parts=parts,  # if parts is not None MOE is used
            simulation_class=simulation_class,
            file_modifier_class=file_modifier_class,
        )
        # logger.debug(repr(bayes_opt))
        if args.iterations > 0:
            # One-time setup/teardown of the simulation backend
            # (e.g., the OpenForm license server)
            sim_class = simulation_class or Simulation
            sim_class.before_optimization(args)
            try:
                # Execute the optimization
                logger.info(
                    f"Optimization with {args.iterations} with {args.parallel_samples} parallel samples"
                )
                bayes_opt.optimize(
                    args.iterations, args.parallel_samples, args.user_constraints
                )
            finally:
                sim_class.after_optimization(args)

    # plot if needed
    if args.plot and args.input is None:
        if "dummy" in socket.gethostname().lower():
            bayes_opt.plot(fix_other_dims=False)
            bayes_opt.plot(fix_other_dims=True)
            plot(args.x_fields, args.y_fields, x, y, args.attention_coefficients)
        else:
            bayes_opt.plot(fix_other_dims=False, save_path=args.result_folder)
            bayes_opt.plot(fix_other_dims=True, save_path=args.result_folder)
            plot(
                args.x_fields,
                args.y_fields,
                x,
                y,
                args.attention_coefficients,
                save_path=args.result_folder,
            )


def _select_part(types, type_filter, type_number, jobname, logger):
    """
    Decide which part (type) of the results CSV to keep.

    Returns the value of ``types`` to keep, or ``None`` to keep all rows:

    * labeled CSV (``type`` column with names): keep ``jobname``
    * unlabeled CSV with ``Type: N`` headers: keep ``type_number`` if given;
      if not given and several types are present, raise
    * otherwise (no type information or a single type): keep all rows
    """
    if not type_filter or len(types) == 0:
        return None
    if not isinstance(types[-1], numbers.Number):
        # filter by part, requires labeled csv data
        logger.info("Filtering by part name")
        return jobname
    if type_number is not None:
        # uses complexity to find the part number, does not require labeled csv data
        logger.info("Filtering by part complexity (type number)")
        return type_number
    if len(np.unique(types)) > 1:
        raise ValueError(
            "The results CSV contains several part types. Pass type_number to main() "
            "to choose one, or type_filter=False to use all of them."
        )
    logger.info("Results CSV has no type labels; using all rows")
    return None


if __name__ == "__main__":
    main()
