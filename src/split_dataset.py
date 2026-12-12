"""Create stratified train/validation/test splits from processed images."""

import argparse
import csv
import os
import random
import shutil

try:
    from config import (
        CLASSES,
        PROCESSED_DIR,
        RESULTS_DIR,
        SEED,
        SPLIT_DIR,
        TRAIN_RATIO,
        VAL_RATIO,
        VALID_EXTENSIONS,
    )
except ModuleNotFoundError:
    from src.config import (
        CLASSES,
        PROCESSED_DIR,
        RESULTS_DIR,
        SEED,
        SPLIT_DIR,
        TRAIN_RATIO,
        VAL_RATIO,
        VALID_EXTENSIONS,
    )


SPLITS = ("train", "validation", "test")


def clear_directory(folder):
    """Remove files from a managed split folder."""
    for entry in os.listdir(folder):
        path = os.path.join(folder, entry)

        if os.path.isfile(path):
            os.remove(path)
        elif os.path.isdir(path):
            raise RuntimeError(
                f"Unexpected directory in split folder: {path}"
            )


def make_splits(files, train_ratio, val_ratio, seed):
    """Split file paths deterministically while keeping every split non-empty."""
    if len(files) < 3:
        raise ValueError(
            f"At least 3 images are required per class, found {len(files)}"
        )

    shuffled = list(files)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_count = max(1, int(total * train_ratio))
    val_count = max(1, int(total * val_ratio))

    if train_count + val_count >= total:
        train_count = total - 2
        val_count = 1

    test_count = total - train_count - val_count

    return {
        "train": shuffled[:train_count],
        "validation": shuffled[train_count:train_count + val_count],
        "test": shuffled[train_count + val_count:],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Split processed dental images into train/validation/test sets."
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=TRAIN_RATIO,
        help=f"Training ratio, default {TRAIN_RATIO}",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=VAL_RATIO,
        help=f"Validation ratio, default {VAL_RATIO}",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed, default {SEED}",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files in the split directories",
    )

    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio <= 0:
        raise ValueError("Ratios must be greater than zero")

    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train-ratio + val-ratio must be less than 1")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    summary_rows = []

    print("=" * 60)
    print("DATASET SPLITTING")
    print("=" * 60)

    for class_name in CLASSES:
        source_folder = os.path.join(PROCESSED_DIR, class_name)

        if not os.path.isdir(source_folder):
            raise FileNotFoundError(f"Missing processed folder: {source_folder}")

        files = [
            os.path.join(source_folder, filename)
            for filename in sorted(os.listdir(source_folder))
            if filename.lower().endswith(VALID_EXTENSIONS)
            and os.path.isfile(os.path.join(source_folder, filename))
        ]

        splits = make_splits(
            files,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )

        for split_name in SPLITS:
            destination_folder = os.path.join(
                SPLIT_DIR, split_name, class_name
            )
            os.makedirs(destination_folder, exist_ok=True)

            existing_files = [
                name for name in os.listdir(destination_folder)
                if os.path.isfile(
                    os.path.join(destination_folder, name)
                )
            ]

            if existing_files and not args.force:
                raise RuntimeError(
                    f"{destination_folder} is not empty. "
                    "Use --force to overwrite it."
                )

            if existing_files:
                clear_directory(destination_folder)

            for source_file in splits[split_name]:
                destination_file = os.path.join(
                    destination_folder,
                    os.path.basename(source_file),
                )
                shutil.copy2(source_file, destination_file)

        row = {
            "class": class_name,
            "train": len(splits["train"]),
            "validation": len(splits["validation"]),
            "test": len(splits["test"]),
            "total": len(files),
        }
        summary_rows.append(row)

        print(
            f"{class_name}: "
            f"train={row['train']}, "
            f"validation={row['validation']}, "
            f"test={row['test']}, "
            f"total={row['total']}"
        )

    summary_file = os.path.join(RESULTS_DIR, "dataset_split_summary.csv")

    with open(summary_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class",
                "train",
                "validation",
                "test",
                "total",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSplit summary saved in:")
    print(summary_file)
    print("=" * 60)


if __name__ == "__main__":
    main()
