import argparse
from pathlib import Path
from tcga.config import SEED
from tcga.baselines.logistic_regression import (
    main as logistic_regression_main,
)

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run raw-expression logistic regression baseline."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
    )
    args = parser.parse_args(argv)
    command = [
        "--model",
        "raw",
        "--seed",
        str(args.seed),
        "--n-jobs",
        str(args.n_jobs),
    ]
    if args.split_file is not None:
        command.extend([
            "--split-file",
            str(args.split_file),
        ])
    logistic_regression_main(command)

if __name__ == "__main__":
    main()