"""
Basic example for running Bayesian optimization on a single part type.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: May 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

from pathlib import Path

from ensima.helpers.adjust_args_cluster import adjust_args_for_cluster
from ensima.helpers.parse_args import parse_arguments
from ensima.optimize import main

REPO_ROOT = Path(__file__).parent.parent
PAPER_TCO = f"{REPO_ROOT}/artifacts/paper/TCO-Benchmark"
TEST_CSV = f"{REPO_ROOT}/test/csv"

# use filtered or MOE
if __name__ == "__main__":
    args = parse_arguments(
        [
            "-ofs",
            "/d/gitlab/ensima-code/OpenForm-Solver/OFSolv_V2.16.0-E/bin/OFSolv_1.0.4e_eng_linux64.exe",
            "-ofm",
            "/d/gitlab/ensima-code/test_data/gns/OpenForm_daily_linux64/OpenForm_64_batch",
            "-p",
            # f"{PAPER_TCO}/PartType_04",
            # f"{PAPER_TCO}/PartType_01_Flat",
            f"{PAPER_TCO}/new_parts/PartType_01",
            # f"{PAPER_TCO}/new_parts/PartType_02",
            # f"{PAPER_TCO}/new_parts/PartType_03",
            "-j",
            # "Einleger",
            # "ASaeule",
            "DACH-VWS",
            # "Laengstraeger_02",
            # "SeatShell",
            "-s",
            # "ASaeule-Session_01.ofs",
            # "Einleger-Session.ofs",
            "DACH-VWS-Session.ofs",
            # "Laengstraeger_02-Session.ofs",
            # "SeatShell-Session.ofs",
            "-c",
            "48",
            "-e",
            "-o",
            # f"{TEST_CSV}/DataSets-AIandML.csv",
            f"{TEST_CSV}/DataSets-AIandML.csv",
            "-l",
            "DEBUG",
            "-pl",
            # "INFO",
            # "--save_and_load",
            # "-m",
            # "hgal",
            "--iterations",
            "5",
            "--parallel_samples",
            "1",
            "--time_limit",
            "02:00:00",
            # The x and y fields to use for the optimization
            "--x_fields",
            "Fr",
            "p",
            "D",
            "--y_fields",
            "L1",
            "L2",
            "L3",
            "L4",
            "L5",
            "L6",
            "L7",
            # "--attention_coefficients" ,
            # 1, 1, -1, -1, 1, 1, 1,
            "--attention_coefficients",
            # Shift L2,L3, and L5 to maximize L4
            # L1 (Inadequate Stretch) should be small, must aber not be 0 necessary,
            # L4 (Safe) as large as possible,
            # L6 (Severe Thinning) and L7 (Cracks) must be 0.
            # 1, 1, -1, -1, 1, 1, 1,
            # "1",  "0.2", "0.1", "-0.4", "0.1", "1", "1",
            "1",
            "0.01",
            "0.05",
            "-0.18",
            "0.05",
            "1",
            "1",
            # Acquisition function
            "--selection_strategy",
            # "crowding_distance",  # "crowding_distance", "peak_based", "highest_sum"
            "highest_sum",
            "--approximate_computing_check",
            "90",
            # "90",  # test at 80%
            "--approximate_computing_limit",
            "15",  # L1 <= 5%
            "100",  # skips L2
            "100",  # skips L3
            "100",  # L4 >= 90%
            "100",  # skips L5
            "1",  # L6 <= 1%
            "0.5",  # L7 <= 1%
            "--x_space_structure",
            "grid",
            "--x_space_point_creation",
            # "linear",
            "combination",
            "--latent_input_dim",
            "6",
            "--epochs",
            "300",
            "--target",
            "0",
            "10",
            "50",
            "100",
            "50",
            "0",
            "0",
            "--watcher_backend",
            "logger",
            "--end_value",
            "100",
            "--x_space_precision",
            "2",
        ]
    )

    # Set the constraints
    args.user_constraints = {
        "D": (0.8, 1.8),
        "p": (1.0, 12),
        "Fr": (0.00, 0.15),  # good is max at 0.2
        "Rp": [270, 420, 890],  # discrete values
        "db": (000, 800),
    }
    if "DACH-VWS" in args.jobname:
        args.user_constraints["Rp"] = [270, 420, 890]
        args.user_constraints["D"] = (0.5, 0.8)
        args.user_constraints["p"] = (1.0, 10)
    elif "Laengstraeger_02" in args.jobname:
        args.user_constraints["Rp"] = [390, 597, 712]
        args.user_constraints["D"] = (0.5, 1.35)

    # 1) no filter, use all data points
    # args = adjust_args_for_cluster(args)
    # main(args, False)

    # 2)filter by type
    # since the CSV is unlabeled, we filter by type.
    # Use ensima/helpers/complexity.py to find the type number.
    # args.output = f"{TEST_CSV}/DataSets-AIandML.csv"
    # args = adjust_args_for_cluster(args)
    # main(args, True, type_number=1)

    # 3) filter by part
    args.output = f"{TEST_CSV}/DataSets-AIandML_labeled.csv"
    args = adjust_args_for_cluster(args)
    main(args, True)
