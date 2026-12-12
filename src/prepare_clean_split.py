"""Audit a class-folder dataset, remove duplicates / label conflicts, and
build a leakage-free stratified train/validation/test split.

Why this exists
---------------
The original pipeline split files without checking content. The shipped
dataset contains 1,860 files but only 230 unique images, and 166 of those
unique images were stored under more than one class label. Training on that
data can never reach high accuracy because the labels contradict each other.

This script:
  1. Hashes every file (SHA-256) to find exact duplicates.
  2. Drops any exact-duplicate group whose files carry different labels.
  3. Keeps one copy of every remaining duplicate group.
  4. Groups near-duplicate images (perceptual dHash) so they always land in
     the same split (a second layer of leakage protection).
  5. Writes a stratified train/validation/test split and a full audit report.

Usage
-----
    python src/prepare_clean_split.py --source dataset/organized_original
    python src/prepare_clean_split.py --source path/to/real_dataset --force
    python src/prepare_clean_split.py --source path/to/real_dataset --dry-run

The source directory must contain one sub-folder per class named exactly as
in src/config.py (Caries, Healthy_Teeth, Fractured_Teeth, Impacted_Teeth,
Infection).
"""

import argparse
import csv
import hashlib
import os
import random
import shutil
from collections import defaultdict

import numpy as np
from PIL import Image, ImageFile

try:
    from config import (
        CLASSES,
        CLEAN_SPLIT_DIR,
        RESULTS_DIR,
        SEED,
        VALID_EXTENSIONS,
    )
except ModuleNotFoundError:
    from src.config import (
        CLASSES,
        CLEAN_SPLIT_DIR,
        RESULTS_DIR,
        SEED,
        VALID_EXTENSIONS,
    )


ImageFile.LOAD_TRUNCATED_IMAGES = False

SPLITS = ("train", "validation", "test")


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------
def sha256_file(path):
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def dhash(path, hash_size=8):
    """Return a 64-bit difference hash, or None if the image is unreadable."""
    try:
        with Image.open(path) as image:
            image.load()
            gray = image.convert("L").resize(
                (hash_size + 1, hash_size),
                Image.Resampling.LANCZOS,
            )
            pixels = np.asarray(gray, dtype=np.int16)
    except Exception:
        return None

    differences = pixels[:, 1:] > pixels[:, :-1]

    value = 0

    for bit in differences.ravel():
        value = (value << 1) | (1 if bit else 0)

    return value


class UnionFind:
    """Small disjoint-set structure used for near-duplicate clustering."""

    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, node):
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]

        return node

    def union(self, first, second):
        root_first = self.find(first)
        root_second = self.find(second)

        if root_first != root_second:
            self.parent[root_second] = root_first


def near_duplicate_groups(hashes, threshold):
    """Cluster hashes whose Hamming distance is <= threshold."""
    count = len(hashes)

    if count == 0:
        return []

    union_find = UnionFind(count)

    if threshold > 0 and count > 1:
        array = np.asarray(hashes, dtype=np.uint64)

        for index in range(count - 1):
            distances = np.bitwise_count(
                np.bitwise_xor(array[index + 1:], array[index])
            )

            for offset in np.flatnonzero(distances <= threshold):
                union_find.union(index, index + 1 + int(offset))

    groups = defaultdict(list)

    for index in range(count):
        groups[union_find.find(index)].append(index)

    return list(groups.values())


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------
def collect_files(source_dir):
    """Return {class_name: [absolute file paths]}."""
    per_class = {}

    for class_name in CLASSES:
        folder = os.path.join(source_dir, class_name)

        if not os.path.isdir(folder):
            per_class[class_name] = []
            continue

        per_class[class_name] = [
            os.path.join(folder, name)
            for name in sorted(os.listdir(folder))
            if name.lower().endswith(VALID_EXTENSIONS)
            and os.path.isfile(os.path.join(folder, name))
        ]

    return per_class


def audit_files(per_class):
    """Hash files, resolve exact duplicates and label conflicts.

    Returns (records, representatives, conflict_groups).
    """
    records = []

    for class_name, paths in per_class.items():
        for path in paths:
            records.append(
                {
                    "class": class_name,
                    "path": path,
                    "filename": os.path.basename(path),
                    "sha256": sha256_file(path),
                    "dhash": None,
                    "status": "kept",
                    "duplicate_of": "",
                    "group": "",
                    "note": "",
                }
            )

    by_hash = defaultdict(list)

    for record in records:
        by_hash[record["sha256"]].append(record)

    representatives = []
    conflict_groups = 0

    for group in by_hash.values():
        classes_in_group = {record["class"] for record in group}

        if len(classes_in_group) > 1:
            conflict_groups += 1

            label_list = ", ".join(sorted(classes_in_group))

            for record in group:
                record["status"] = "dropped_label_conflict"
                record["note"] = f"same bytes labelled as: {label_list}"

            continue

        group.sort(key=lambda record: record["filename"])
        keeper = group[0]
        keeper["dhash"] = dhash(keeper["path"])

        if keeper["dhash"] is None:
            keeper["status"] = "dropped_unreadable"
            keeper["note"] = "image could not be decoded"
            continue

        representatives.append(keeper)

        for record in group[1:]:
            record["status"] = "dropped_exact_duplicate"
            record["duplicate_of"] = keeper["filename"]

    return records, representatives, conflict_groups


# ---------------------------------------------------------------------------
# Split allocation
# ---------------------------------------------------------------------------
def allocate_splits(groups, train_ratio, val_ratio, seed):
    """Assign whole near-duplicate groups to splits by largest deficit."""
    test_ratio = 1.0 - train_ratio - val_ratio

    class_totals = defaultdict(int)

    for group in groups:
        for record in group:
            class_totals[record["class"]] += 1

    targets = {
        class_name: {
            "train": total * train_ratio,
            "validation": total * val_ratio,
            "test": total * test_ratio,
        }
        for class_name, total in class_totals.items()
    }

    counts = {
        class_name: {"train": 0, "validation": 0, "test": 0}
        for class_name in class_totals
    }

    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)

    assignment = []

    for index in order:
        group = groups[index]

        best_split = None
        best_score = None

        for split in SPLITS:
            score = sum(
                targets[record["class"]][split]
                - counts[record["class"]][split]
                for record in group
            )

            if best_score is None or score > best_score:
                best_score = score
                best_split = split

        assignment.append([best_split, group])

        for record in group:
            counts[record["class"]][best_split] += 1

    return assignment, counts, class_totals


def ensure_class_coverage(assignment):
    """Make sure every non-trivial class appears in validation and test."""
    warnings = []

    classes = {record["class"] for _, group in assignment for record in group}

    for class_name in sorted(classes):
        total = sum(
            1
            for _, group in assignment
            for record in group
            if record["class"] == class_name
        )

        if total < 3:
            continue

        for needed in ("validation", "test"):
            present = any(
                split == needed
                and any(record["class"] == class_name for record in group)
                for split, group in assignment
            )

            if present:
                continue

            moved = False

            for entry in assignment:
                split, group = entry

                if split == needed:
                    continue

                if not any(record["class"] == class_name for record in group):
                    continue

                groups_in_split = sum(
                    1 for other_split, _ in assignment if other_split == split
                )

                if groups_in_split <= 1:
                    continue

                entry[0] = needed
                moved = True
                break

            if not moved:
                warnings.append(
                    f"{class_name}: could not place any image in {needed} "
                    "(the class is one near-duplicate cluster)"
                )

    return warnings


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def write_reports(
    records,
    assignment,
    class_totals,
    conflict_groups,
    near_duplicate_merges,
    warnings,
):
    """Write CSV and Markdown audit reports."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    audit_file = os.path.join(RESULTS_DIR, "dataset_audit.csv")

    with open(audit_file, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "class",
                "filename",
                "status",
                "duplicate_of",
                "group",
                "sha256",
                "note",
            ],
        )
        writer.writeheader()

        for record in records:
            writer.writerow(
                {
                    "class": record["class"],
                    "filename": record["filename"],
                    "status": record["status"],
                    "duplicate_of": record["duplicate_of"],
                    "group": record["group"],
                    "sha256": record["sha256"],
                    "note": record["note"],
                }
            )

    split_counts = defaultdict(lambda: defaultdict(int))

    for split, group in assignment:
        for record in group:
            split_counts[record["class"]][split] += 1

    split_file = os.path.join(RESULTS_DIR, "clean_split_summary.csv")

    with open(split_file, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["class", "train", "validation", "test", "total_kept"]
        )

        for class_name in CLASSES:
            row = split_counts[class_name]
            writer.writerow(
                [
                    class_name,
                    row["train"],
                    row["validation"],
                    row["test"],
                    class_totals.get(class_name, 0),
                ]
            )

    total_kept = sum(class_totals.values())
    total_files = len(records)
    dropped_conflict = sum(
        1 for record in records if record["status"] == "dropped_label_conflict"
    )
    dropped_duplicate = sum(
        1
        for record in records
        if record["status"] == "dropped_exact_duplicate"
    )
    dropped_unreadable = sum(
        1 for record in records if record["status"] == "dropped_unreadable"
    )

    lines = []
    lines.append("# Dataset Audit Report")
    lines.append("")
    lines.append("## Totals")
    lines.append("")
    lines.append(f"- Files scanned: {total_files}")
    lines.append(f"- Exact-duplicate groups with conflicting labels: {conflict_groups}")
    lines.append(f"- Files dropped for label conflict: {dropped_conflict}")
    lines.append(f"- Files dropped as exact duplicates: {dropped_duplicate}")
    lines.append(f"- Files dropped as unreadable: {dropped_unreadable}")
    lines.append(f"- Near-duplicate groups merged: {near_duplicate_merges}")
    lines.append(f"- Usable unique images: {total_kept}")
    lines.append("")
    lines.append("## Usable images per class")
    lines.append("")
    lines.append("| Class | Train | Validation | Test | Total |")
    lines.append("|---|---:|---:|---:|---:|")

    for class_name in CLASSES:
        row = split_counts[class_name]
        lines.append(
            f"| {class_name} | {row['train']} | {row['validation']} | "
            f"{row['test']} | {class_totals.get(class_name, 0)} |"
        )

    lines.append("")

    if warnings:
        lines.append("## Warnings")
        lines.append("")

        for warning in warnings:
            lines.append(f"- {warning}")

        lines.append("")

    lines.append("## Verdict")
    lines.append("")

    minimum = min((class_totals.get(name, 0) for name in CLASSES), default=0)

    if total_kept < 500 or minimum < 50:
        lines.append(
            "**Not enough clean data to target high accuracy.** Aim for at "
            "least 300-500 unique images per class before retraining."
        )
    else:
        lines.append(
            "Clean dataset looks usable. You can retrain with "
            "`python src/train_transfer.py`."
        )

    lines.append("")

    summary_file = os.path.join(RESULTS_DIR, "dataset_audit_summary.md")

    with open(summary_file, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    return summary_file, split_file


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------
def clear_split_directory(target_dir):
    """Remove a previously generated split directory."""
    for split in SPLITS:
        split_dir = os.path.join(target_dir, split)

        if not os.path.isdir(split_dir):
            continue

        for root, directories, files in os.walk(split_dir, topdown=False):
            for name in files:
                os.remove(os.path.join(root, name))

            for name in directories:
                os.rmdir(os.path.join(root, name))

    if os.path.isdir(target_dir):
        shutil.rmtree(target_dir, ignore_errors=True)


def write_split(assignment, target_dir):
    """Copy assigned images into the split directory structure."""
    for split in SPLITS:
        for class_name in CLASSES:
            os.makedirs(
                os.path.join(target_dir, split, class_name),
                exist_ok=True,
            )

    for split, group in assignment:
        for record in group:
            destination = os.path.join(
                target_dir,
                split,
                record["class"],
                record["filename"],
            )
            shutil.copy2(record["path"], destination)


def verify_split(target_dir):
    """Confirm no exact duplicate crosses split boundaries."""
    hashes_per_split = {}

    for split in SPLITS:
        split_hashes = {}

        for class_name in CLASSES:
            folder = os.path.join(target_dir, split, class_name)

            if not os.path.isdir(folder):
                continue

            for name in os.listdir(folder):
                path = os.path.join(folder, name)

                if os.path.isfile(path):
                    split_hashes[sha256_file(path)] = path

        hashes_per_split[split] = split_hashes

    overlaps = {}

    for first in SPLITS:
        for second in SPLITS:
            if first >= second:
                continue

            shared = set(hashes_per_split[first]) & set(
                hashes_per_split[second]
            )

            if shared:
                overlaps[f"{first}/{second}"] = len(shared)

    return overlaps


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Audit a class-folder dataset and build a leakage-free split."
        )
    )
    parser.add_argument(
        "--source",
        default=os.path.join("dataset", "organized_original"),
        help=(
            "Folder containing one sub-folder per class. Default: "
            "dataset/organized_original"
        ),
    )
    parser.add_argument(
        "--output",
        default=CLEAN_SPLIT_DIR,
        help=f"Split output folder. Default: {CLEAN_SPLIT_DIR}",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Training ratio, default 0.70",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Validation ratio, default 0.15",
    )
    parser.add_argument(
        "--near-dup-distance",
        type=int,
        default=4,
        help=(
            "dHash Hamming distance treated as the same source image. "
            "Use 0 to disable near-duplicate clustering. Default 4."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed, default {SEED}",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit and report only; do not write the split.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing split folder.",
    )

    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio <= 0:
        raise ValueError("Ratios must be greater than zero")

    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train-ratio + val-ratio must be less than 1")

    if not os.path.isdir(args.source):
        raise FileNotFoundError(f"Source folder not found: {args.source}")

    print("=" * 64)
    print("DATASET AUDIT AND CLEAN SPLIT")
    print("=" * 64)

    per_class = collect_files(args.source)

    for class_name in CLASSES:
        print(f"{class_name}: {len(per_class[class_name])} files")

    total = sum(len(paths) for paths in per_class.values())

    if total == 0:
        raise RuntimeError(f"No supported images found in {args.source}")

    print("\nHashing files and resolving duplicates...")

    records, representatives, conflict_groups = audit_files(per_class)

    print(f"Unique images after exact de-duplication: {len(representatives)}")
    print(f"Conflict groups dropped: {conflict_groups}")

    hashes = [record["dhash"] for record in representatives]
    group_indices = near_duplicate_groups(
        hashes,
        threshold=max(0, args.near_dup_distance),
    )
    near_duplicate_merges = sum(
        1 for group in group_indices if len(group) > 1
    )

    print(f"Near-duplicate groups merged: {near_duplicate_merges}")

    groups = []

    for group_index, indices in enumerate(group_indices):
        group = [representatives[index] for index in indices]

        label = f"nd_{group_index:05d}"

        for record in group:
            record["group"] = label

        groups.append(group)

    assignment, _, class_totals = allocate_splits(
        groups,
        args.train_ratio,
        args.val_ratio,
        args.seed,
    )

    coverage_warnings = ensure_class_coverage(assignment)

    summary_file, split_file = write_reports(
        records,
        assignment,
        class_totals,
        conflict_groups,
        near_duplicate_merges,
        coverage_warnings,
    )

    print("\nUsable images per class:")

    for class_name in CLASSES:
        print(f"  {class_name}: {class_totals.get(class_name, 0)}")

    for warning in coverage_warnings:
        print(f"WARNING: {warning}")

    if args.dry_run:
        print("\nDry run: split folders were not written.")
        print(f"Audit report:  {summary_file}")
        print(f"Split summary: {split_file}")
        print("=" * 64)
        return

    if os.path.isdir(args.output) and os.listdir(args.output):
        if not args.force:
            raise RuntimeError(
                f"{args.output} already exists. Use --force to overwrite it."
            )

        clear_split_directory(args.output)

    print("\nWriting clean split...")

    write_split(assignment, args.output)

    overlaps = verify_split(args.output)

    if overlaps:
        raise RuntimeError(f"Leakage detected across splits: {overlaps}")

    print("Leakage check passed: no exact duplicate crosses a split.")

    print(f"\nClean split written to: {args.output}")
    print(f"Audit report:           {summary_file}")
    print(f"Split summary:          {split_file}")
    print("=" * 64)


if __name__ == "__main__":
    main()
