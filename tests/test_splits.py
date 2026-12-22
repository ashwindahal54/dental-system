"""Leakage and conversion tests for Phase 2."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
YOLO = ROOT / "data" / "processed" / "yolo"
COCO = ROOT / "data" / "processed" / "coco"


@pytest.fixture(scope="module")
def groups() -> pd.DataFrame:
    return pd.read_csv(SPLITS / "groups.csv")


def test_no_group_in_more_than_one_split(groups: pd.DataFrame) -> None:
    assert (groups.groupby("group_id")["split"].nunique() == 1).all()


@pytest.mark.parametrize("manifest", ["classification_split.csv", "detection_split.csv"])
def test_manifest_respects_group_split(groups: pd.DataFrame, manifest: str) -> None:
    expected = groups.set_index("group_id")["split"].to_dict()
    rows = pd.read_csv(SPLITS / manifest)
    assert not rows.empty
    assert all(expected[str(g)] == str(s) for g, s in zip(rows["group_id"], rows["split"]))
    assert (rows.groupby("group_id")["split"].nunique() == 1).all()


def test_same_source_stem_never_split() -> None:
    rows = pd.read_csv(SPLITS / "detection_split.csv")
    assert (rows.groupby("source_stem")["split"].nunique() == 1).all()


def test_exact_duplicate_copies_share_split() -> None:
    rows = pd.read_csv(SPLITS / "classification_split.csv")
    assert (rows.groupby("sha256")["split"].nunique() == 1).all()


def test_every_class_in_every_split() -> None:
    rows = pd.read_csv(SPLITS / "classification_split.csv")
    for split in ("train", "val", "test"):
        labels = set(rows.loc[rows["split"] == split, "labels"])
        assert labels == {"Healthy_Teeth", "Caries", "Impacted_Teeth", "Infection", "Fractured_Teeth"}


def test_cv_only_uses_train_val() -> None:
    groups = pd.read_csv(SPLITS / "groups.csv").set_index("group_id")
    folds = pd.read_csv(SPLITS / "cv_folds.csv")
    assert set(folds["fold"]) == {0, 1, 2, 3, 4}
    assert all(groups.loc[str(g), "split"] != "test" for g in folds["group_id"])
    assert (folds.groupby("group_id")["fold"].nunique() == 1).all()


def test_yolo_labels_remapped_and_valid() -> None:
    data = yaml.safe_load((YOLO / "data.yaml").read_text(encoding="utf-8"))
    assert data["nc"] == 5
    assert set(data["names"]) == {"Healthy Teeth", "Caries", "Impacted Teeth", "Infection", "Fractured Teeth"}
    count = 0
    for split in ("train", "val", "test"):
        for label in (YOLO / split / "labels").glob("*.txt"):
            for line in label.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                assert len(parts) == 5
                cid, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
                assert 0 <= cid <= 4
                assert 0 < w <= 1 and 0 < h <= 1
                assert -1e-6 <= cx - w / 2 and cx + w / 2 <= 1 + 1e-6
                assert -1e-6 <= cy - h / 2 and cy + h / 2 <= 1 + 1e-6
                count += 1
    assert count > 1000


def test_coco_matches_yolo() -> None:
    for split in ("train", "val", "test"):
        coco = json.loads((COCO / f"instances_{split}.json").read_text(encoding="utf-8"))
        yolo_boxes = sum(
            len(f.read_text(encoding="utf-8").splitlines())
            for f in (YOLO / split / "labels").glob("*.txt")
        )
        assert len(coco["annotations"]) == yolo_boxes
        assert len(coco["images"]) == len(list((YOLO / split / "images").glob("*.jpg")))
        assert [c["name"] for c in coco["categories"]] == [
            "Healthy Teeth", "Caries", "Impacted Teeth", "Infection", "Fractured Teeth"
        ]
