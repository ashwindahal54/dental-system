"""Build leakage-free group splits for both tasks (Phase 2).

Run with ``python -m src.data.split``.  Groups are the distinct decoded images
found in Phase 1; exact and accepted near-duplicate copies of one source image
are forced into the same group.  The split is computed once and shared by the
detection and classification tasks.
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.audit import STEM_RE, UnionFind
from src.utils.common import ensure_dir, load_config, repo_root, set_seed

CLASS_ORDER = ["Healthy Teeth", "Caries", "Impacted Teeth", "Infection", "Fractured Teeth"]
SOURCE_TO_NAME = {
    0: "Caries",
    1: "Infection",
    2: "Impacted Teeth",
    3: "Fractured Teeth",
    4: "BDC-BDR",
    5: "Healthy Teeth",
}


def load_audit(audit_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cls = pd.read_csv(audit_dir / "classification_images.csv")
    exact = pd.read_csv(audit_dir / "exact_duplicate_groups.csv")
    near = pd.read_csv(audit_dir / "near_duplicate_pairs.csv")
    det = pd.read_csv(audit_dir / "detection_labels.csv")
    return cls, exact, near, det


def build_groups(
    cls: pd.DataFrame, exact: pd.DataFrame, near: pd.DataFrame, det: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return one row per source group with its multi-hot labels."""
    file_to_sha = dict(zip(cls["path"], cls["sha256"]))
    sha_to_files: dict[str, list[str]] = collections.defaultdict(list)
    for path, sha in file_to_sha.items():
        sha_to_files[sha].append(path)

    uf = UnionFind()
    for sha in sha_to_files:
        uf.add(sha)
    for _, row in near.iterrows():
        a, b = file_to_sha.get(str(row["a"])), file_to_sha.get(str(row["b"]))
        if a and b:
            uf.union(a, b)

    sha_groups = uf.groups()
    ordered = sorted(sha_groups, key=lambda k: min(sha_groups[k]))
    sha_to_group = {sha: f"g{idx:03d}" for idx, root in enumerate(ordered) for sha in sha_groups[root]}

    group_labels: dict[str, set[str]] = collections.defaultdict(set)
    group_shas: dict[str, list[str]] = collections.defaultdict(list)
    for sha, gid in sha_to_group.items():
        group_shas[gid].append(sha)
    for _, row in cls.iterrows():
        gid = sha_to_group[row["sha256"]]
        group_labels[gid].add(str(row["folder"]).replace("_", " "))

    stem_to_group: dict[str, str] = {}
    for _, row in cls.iterrows():
        stem_to_group[str(row["stem"])] = sha_to_group[row["sha256"]]

    return (
        pd.DataFrame(
            [
                {
                    "group_id": gid,
                    "shas": "|".join(sorted(group_shas[gid])),
                    "labels": "|".join(sorted(group_labels[gid])),
                }
                for gid in sorted(group_shas)
            ]
        ),
        stem_to_group,
    )


def iterative_multilabel_split(
    y: np.ndarray, ratios: list[float], seed: int
) -> list[list[int]]:
    """Greedy iterative stratification for multi-label data (Sechidis-style).

    Groups are added to the split whose per-label quota is furthest from being
    filled; rare labels therefore appear in every split whenever possible.
    """
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    sizes = [round(r * n) for r in ratios]
    sizes[-1] = n - sum(sizes[:-1])
    total = y.sum(axis=0).astype(float)
    remaining = list(range(n))
    result: list[list[int]] = []

    for split_idx, size in enumerate(sizes):
        chosen: list[int] = []
        counts = np.zeros(y.shape[1], dtype=float)
        desired = np.maximum(total * ratios[split_idx], 1e-9)
        for _ in range(size):
            scores = np.zeros(len(remaining))
            for k, j in enumerate(remaining):
                active = y[j] > 0
                if active.any():
                    scores[k] = float(np.sum((desired[active] - counts[active]) / desired[active]))
                scores[k] += rng.random() * 1e-9
            best = int(np.argmax(scores))
            j = remaining.pop(best)
            chosen.append(j)
            counts += y[j]
        result.append(chosen)

    for split in result:
        assert len({i for i in split}) == len(split)
    assert sorted(i for split in result for i in split) == list(range(n))
    return result


def labels_to_matrix(groups: pd.DataFrame) -> np.ndarray:
    cols = [f.replace(" ", "_") for f in CLASS_ORDER]
    matrix = np.zeros((len(groups), len(cols)), dtype=int)
    for idx, labels in enumerate(groups["labels"]):
        for label in str(labels).split("|"):
            if label and label.replace(" ", "_") in cols:
                matrix[idx, cols.index(label.replace(" ", "_"))] = 1
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    root = repo_root()
    audit_dir = root / cfg["reports_dir"] / "audit"
    splits_dir = ensure_dir(root / cfg["splits_dir"])

    cls, exact, near, det = load_audit(audit_dir)
    groups, stem_to_group = build_groups(cls, exact, near, det)

    det_by_stem: dict[str, list[str]] = collections.defaultdict(list)
    for image in (root / cfg["detection_root"]).glob("*/images/*.jpg"):
        match = STEM_RE.match(image.stem)
        if match:
            det_by_stem[match.group(1)].append(str(image.relative_to(root)).replace("\\", "/"))

    detection_stems = sorted(det_by_stem)
    canonical: dict[str, str] = {}
    for _, row in cls.iterrows():
        canonical.setdefault(str(row["stem"]), str(row["path"]))
    for stem in detection_stems:
        if stem not in stem_to_group:
            images = det_by_stem[stem]
            largest = max(images, key=lambda p: (root / p).stat().st_size)
            canonical[stem] = largest

    group_stems: dict[str, list[str]] = collections.defaultdict(list)
    for stem in detection_stems:
        gid = stem_to_group.get(stem)
        if gid is None:
            gid = f"extra_{stem}"
            groups.loc[len(groups)] = {"group_id": gid, "shas": "", "labels": ""}
        group_stems[gid].append(stem)

    groups = groups.sort_values("group_id").reset_index(drop=True)
    y = labels_to_matrix(groups)
    ratios = [float(cfg["split"]["train"]), float(cfg["split"]["val"]), float(cfg["split"]["test"])]
    split_indices = iterative_multilabel_split(y, ratios, int(cfg["seed"]))
    names = ["train", "val", "test"]

    gid_to_split = {groups.iloc[i]["group_id"]: names[s] for s, idxs in enumerate(split_indices) for i in idxs}

    cls_rows = []
    for _, row in cls.iterrows():
        gid = stem_to_group[str(row["stem"])]
        cls_rows.append(
            {
                "group_id": gid,
                "split": gid_to_split[gid],
                "sha256": row["sha256"],
                "stem": row["stem"],
                "image_path": row["path"],
                "labels": row["folder"],
            }
        )
    cls_manifest = pd.DataFrame(cls_rows).sort_values(["split", "group_id", "image_path"])
    cls_manifest.to_csv(splits_dir / "classification_split.csv", index=False)

    det_rows = []
    for gid, stems in sorted(group_stems.items()):
        for stem in stems:
            for image in det_by_stem[stem]:
                label = image.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                det_rows.append(
                    {
                        "group_id": gid,
                        "split": gid_to_split[gid],
                        "source_stem": stem,
                        "image_path": image,
                        "label_path": label,
                        "canonical_image": canonical[stem],
                    }
                )
    det_manifest = pd.DataFrame(det_rows).sort_values(["split", "group_id", "source_stem"])
    det_manifest.to_csv(splits_dir / "detection_split.csv", index=False)

    group_manifest = groups.copy()
    group_manifest["split"] = group_manifest["group_id"].map(gid_to_split)
    for idx, name in enumerate(CLASS_ORDER):
        group_manifest[f"label_{name.replace(' ', '_')}"] = y[:, idx]
    group_manifest.to_csv(splits_dir / "groups.csv", index=False)

    train_val = group_manifest[group_manifest["split"] != "test"].reset_index(drop=True)
    folds = iterative_multilabel_split(
        train_val[[f"label_{c.replace(' ', '_')}" for c in CLASS_ORDER]].to_numpy(),
        [0.2] * 5,
        int(cfg["seed"]) + 1,
    )
    fold_rows = [
        {"group_id": train_val.iloc[i]["group_id"], "fold": fold}
        for fold, idxs in enumerate(folds)
        for i in idxs
    ]
    pd.DataFrame(fold_rows).to_csv(splits_dir / "cv_folds.csv", index=False)

    summary = []
    for name in names:
        sub = cls_manifest[cls_manifest["split"] == name]
        dsub = det_manifest[det_manifest["split"] == name]
        row: dict[str, object] = {
            "split": name,
            "classification_files": len(sub),
            "classification_groups": sub["group_id"].nunique(),
            "detection_images": len(dsub),
            "detection_groups": dsub["group_id"].nunique(),
        }
        for class_name in CLASS_ORDER:
            folder = class_name.replace(" ", "_")
            row[f"cls_{folder}"] = int((sub["labels"] == folder).sum())
            row[f"src_{folder}"] = int(
                dsub["label_path"].map(
                    lambda p, c=class_name: _has_class(root / p, SOURCE_TO_NAME, c)
                ).sum()
            )
        summary.append(row)
    pd.DataFrame(summary).to_csv(splits_dir / "split_summary.csv", index=False)

    print(pd.DataFrame(summary).to_string(index=False))
    print(f"Groups: {len(group_manifest)}; manifests written to {splits_dir}")


def _has_class(path: Path, mapping: dict[int, str], class_name: str) -> bool:
    if not path.exists():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and mapping.get(int(parts[0])) == class_name:
            return True
    return False


if __name__ == "__main__":
    main()
