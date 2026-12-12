"""Run the complete dental checkup CNN workflow."""

import argparse
import os
import subprocess
import sys

try:
    from config import SEED
except ModuleNotFoundError:
    from src.config import SEED


SRC_DIR = os.path.dirname(os.path.abspath(__file__))


def run_script(script_name, arguments=None):
    """Run one pipeline script with the active Python interpreter."""
    command = [
        sys.executable,
        os.path.join(SRC_DIR, script_name),
    ]

    if arguments:
        command.extend(arguments)

    print("\n" + "=" * 60)
    print("RUNNING:", script_name)
    print("=" * 60)

    subprocess.run(command, cwd=SRC_DIR, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess, split, train, evaluate, and test "
                    "the dental image classifier."
    )
    parser.add_argument(
        "--preprocess",
        action="store_true",
        help="Run image preprocessing before splitting",
    )
    parser.add_argument(
        "--force-split",
        action="store_true",
        help="Allow overwriting existing train/validation/test files",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Maximum number of training epochs, default 15",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size, default 32",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Adam learning rate, default 0.001",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed, default {SEED}",
    )
    parser.add_argument(
        "--image",
        help="Optional new case image or folder to identify after training",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=3,
        help="Number of top predictions to display, default 3",
    )
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Skip training and only run prediction; requires --image",
    )

    args = parser.parse_args()

    if args.predict_only:
        if not args.image:
            parser.error("--predict-only requires --image")

        prediction_arguments = [
            "--image", args.image,
            "--top", str(args.top),
        ]

        run_script("predict_image.py", prediction_arguments)
        return

    if args.preprocess:
        run_script("preprocess_image.py")

    split_arguments = ["--seed", str(args.seed)]

    if args.force_split:
        split_arguments.append("--force")

        run_script("split_dataset.py", split_arguments)

    training_arguments = [
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--seed", str(args.seed),
    ]

    run_script("train_cnn.py", training_arguments)

    if args.image:
        run_script(
            "predict_image.py",
            [
                "--image", args.image,
                "--top", str(args.top),
            ],
        )


if __name__ == "__main__":
    main()
