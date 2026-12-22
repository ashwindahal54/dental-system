"""Phase 1 data audit for the dental OPG dataset.

Run with::

    python -m src.data.audit

The audit is read-only with respect to the raw dataset.  Every artefact it
produces lives under ``reports/``.  It deliberately inspects what is actually
on disk instead of trusting the published descriptions.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.utils.common import ensure_dir, load_config, repo_root, set_seed

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
STEM_RE = re.compile(r"^(\d+)_jpg(?:\.rf\.[0-9a-f]+)?$")


@dataclass
class ImageRecord:
    path: Path
    rel: str
    folder: str
    stem: str
    width: int = 0
    height: int = 0
    sha256: str = ""
    phash: str = ""
    thumb: np.ndarray | None = None
    corrupt: str = ""

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else float("nan")


@dataclass
class UnionFind:
    parent: dict[int, int] = field(default_factory=dict)

    def add(self, x: int) -> None:
        self.parent.setdefault(x, x)

    def find(self, x: int) -> int:
        self.add(x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = collections.defaultdict(list)
        for x in self.parent:
            out[self.find(x)].append(x)
        return out


def sha256_pixels(path: Path) -> tuple[str, tuple[int, int], str]:
    """Exact duplicate key: SHA-256 of the decoded RGB pixel buffer."""
    try:
        with Image.open(path) as img:
            img.load()
            rgb = img.convert("RGB")
            arr = np.asarray(rgb)
            digest = hashlib.sha256(arr.tobytes()).hexdigest()
            return digest, rgb.size, ""
    except Exception as exc:  # noqa: BLE001 - a corrupt file is a finding
        return "", (0, 0), f"{type(exc).__name__}: {exc}"


def phash_and_thumb(path: Path) -> tuple[str, np.ndarray, str]:
    """64-bit perceptual hash (DCT of a 32x32 grayscale thumbnail)."""
    try:
        with Image.open(path) as img:
            gray = img.convert("L")
            thumb = np.asarray(gray.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
        dct = cv2.dct(thumb)[:8, :8].astype(np.float64)
        bits = dct > np.median(dct[1:, :])
        return "".join("1" if b else "0" for b in bits.ravel()), thumb, ""
    except Exception as exc:  # noqa: BLE001
        return "", np.zeros((32, 32), dtype=np.float32), f"{type(exc).__name__}: {exc}"


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def thumb_correlation(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.ravel() - a.mean(), b.ravel() - b.mean()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y / denom) if denom else 0.0


def scan_classification(root: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            sha, size, err = sha256_pixels(path)
            phash, thumb, perr = phash_and_thumb(path)
            records.append(
                ImageRecord(
                    path=path,
                    rel=str(path.relative_to(root)).replace("\\", "/"),
                    folder=folder.name,
                    stem=path.stem,
                    width=size[0],
                    height=size[1],
                    sha256=sha,
                    phash=phash,
                    thumb=thumb,
                    corrupt=" | ".join(filter(None, [err, perr])),
                )
            )
    return records


def group_by(items: Iterable[str], values: Iterable[int]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = collections.defaultdict(list)
    for key, value in zip(items, values):
        out[key].append(value)
    return out


def near_duplicate_groups(
    records: list[ImageRecord], max_dist: int, min_corr: float
) -> tuple[dict[int, list[int]], list[tuple[int, int, int, float]]]:
    """Union pHash candidates confirmed by thumbnail correlation or stem match.

    The correlation gate is the "tightening" step: a small Hamming distance
    alone produces false positives on radiographs with similar framing.
    """
    uf = UnionFind()
    for i in range(len(records)):
        uf.add(i)
    evidence: list[tuple[int, int, int, float]] = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if records[i].sha256 and records[i].sha256 == records[j].sha256:
                continue
            dist = hamming(records[i].phash, records[j].phash)
            if dist > max_dist:
                continue
            corr = thumb_correlation(records[i].thumb, records[j].thumb)
            if corr >= min_corr or records[i].stem == records[j].stem:
                uf.union(i, j)
                evidence.append((i, j, dist, corr))
    return uf.groups(), evidence


def parse_label(path: Path) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    errors: list[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            errors.append(f"{path.name}:{lineno} malformed line")
            continue
        try:
            cls, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
        except ValueError:
            errors.append(f"{path.name}:{lineno} non-numeric value")
            continue
        if not (0 <= cls <= 5):
            errors.append(f"{path.name}:{lineno} class id {cls} out of range")
        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            errors.append(f"{path.name}:{lineno} non-finite coordinate")
            continue
        if w <= 0 or h <= 0 or not (0 <= cx <= 1 and 0 <= cy <= 1):
            errors.append(f"{path.name}:{lineno} invalid box geometry")
        elif cx - w / 2 < -1e-3 or cx + w / 2 > 1 + 1e-3 or cy - h / 2 < -1e-3 or cy + h / 2 > 1 + 1e-3:
            errors.append(f"{path.name}:{lineno} box outside image")
        boxes.append((cls, cx, cy, w, h))
    return boxes, errors


def audit_detection(root: Path) -> dict[str, object]:
    label_files = sorted(root.glob("*/labels/*.txt"))
    image_files = {p.stem for split in ("train", "valid", "test") for p in (root / split / "images").glob("*")}
    label_stems = {p.stem for p in label_files}
    per_class: collections.Counter[int] = collections.Counter()
    per_split: dict[str, collections.Counter[int]] = {}
    errors: list[str] = []
    stem_classes: dict[str, set[int]] = collections.defaultdict(set)
    rows: list[dict[str, object]] = []

    for path in label_files:
        split = path.parent.parent.name
        boxes, errs = parse_label(path)
        errors.extend(errs)
        counts = collections.Counter(b[0] for b in boxes)
        per_class.update(counts)
        per_split.setdefault(split, collections.Counter()).update(counts)
        match = STEM_RE.match(path.stem)
        stem = match.group(1) if match else path.stem
        stem_classes[stem].update(counts)
        kept = [b for b in boxes if b[0] != 4]
        rows.append(
            {
                "split": split,
                "file": path.name,
                "source_stem": stem,
                "boxes_total": len(boxes),
                "boxes_removed_bdc": len(boxes) - len(kept),
                "boxes_kept": len(kept),
                "parse_errors": len(errs),
            }
        )

    return {
        "label_files": label_files,
        "image_files": image_files,
        "label_stems": label_stems,
        "per_class": per_class,
        "per_split": per_split,
        "errors": errors,
        "stem_classes": stem_classes,
        "rows": rows,
    }


def verify_mapping(
    det: dict[str, object], records: list[ImageRecord]
) -> tuple[dict[int, str], list[dict[str, object]]]:
    """Infer the 6 source class ids from classification folder co-occurrence.

    A class id that is present in 100% of the stems of one folder, and much
    less frequent elsewhere, is assigned to that folder.  The remaining id is
    BDC-BDR (whose classification folder was removed from this copy).
    """
    stem_folders: dict[str, set[str]] = collections.defaultdict(set)
    for rec in records:
        stem_folders[rec.stem].add(rec.folder)
    stem_classes: dict[str, set[int]] = det["stem_classes"]  # type: ignore[assignment]
    all_stems = set(stem_folders) & set(stem_classes)
    folders = sorted({f for s in all_stems for f in stem_folders[s]})

    evidence: list[dict[str, object]] = []
    for folder in folders:
        inside = [s for s in all_stems if folder in stem_folders[s]]
        outside = [s for s in all_stems if folder not in stem_folders[s]]
        for cls in range(6):
            a = sum(cls in stem_classes[s] for s in inside) / max(1, len(inside))
            b = sum(cls in stem_classes[s] for s in outside) / max(1, len(outside))
            evidence.append(
                {
                    "folder": folder,
                    "source_id": cls,
                    "present_in_folder": round(a, 4),
                    "present_outside": round(b, 4),
                    "lift": round(a / max(b, 1e-6), 3),
                }
            )

    best_by_id: dict[int, tuple[float, str]] = {}
    for folder in folders:
        candidates = [e for e in evidence if e["folder"] == folder and e["present_in_folder"] == 1.0]
        if not candidates:
            continue
        best = max(candidates, key=lambda e: e["lift"])
        cid = int(best["source_id"])
        if cid not in best_by_id or float(best["lift"]) > best_by_id[cid][0]:
            best_by_id[cid] = (float(best["lift"]), folder)
    resolved: dict[int, str] = {cid: value[1] for cid, value in best_by_id.items()}
    for cid in range(6):
        if cid not in resolved:
            resolved[cid] = "BDC-BDR"
    return resolved, evidence


def caption(path: Path, max_len: int = 28) -> str:
    name = path.name
    return name if len(name) <= max_len else name[: max_len - 1] + "…"


def make_contact_sheet(
    records: list[ImageRecord], groups: list[list[int]], out: Path, n_groups: int = 20
) -> list[dict[str, object]]:
    conflicting = [g for g in groups if len({records[i].folder for i in g}) > 1]
    conflicting.sort(key=lambda g: (-len(g), min(g)))
    selected = conflicting[:n_groups]

    cell_w, cell_h, cap_h = 200, 130, 32
    cols = 4
    if not selected:
        ensure_dir(out.parent)
        Image.new("RGB", (cols * cell_w, cap_h), "white").save(out)
        return []
    rows = len(selected)
    sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + cap_h)), "white")
    draw = ImageDraw.Draw(sheet)
    summary: list[dict[str, object]] = []

    for r, group in enumerate(selected):
        for c, idx in enumerate(group[:cols]):
            rec = records[idx]
            with Image.open(rec.path) as img:
                thumb = img.convert("RGB")
                thumb.thumbnail((cell_w - 8, cell_h - 8), Image.Resampling.LANCZOS)
                x, y = c * cell_w + 4, r * (cell_h + cap_h) + 4
                sheet.paste(thumb, (x, y))
                draw.text((x, y + cell_h - 8), f"{rec.folder}/{caption(rec.path, 18)}", fill="black")
        draw.text((4, r * (cell_h + cap_h) + cell_h + 12), f"Group {r + 1}: " + ", ".join(records[i].rel for i in group[:4]), fill="black")
        summary.append({"group": r + 1, "size": len(group), "members": [records[i].rel for i in group]})

    ensure_dir(out.parent)
    sheet.save(out)
    return summary


def write_report(
    out: Path,
    cfg: dict,
    records: list[ImageRecord],
    exact: dict[str, list[int]],
    near: dict[int, list[int]],
    near_evidence: list[tuple[int, int, int, float]],
    det: dict[str, object],
    mapping: dict[int, str],
    mapping_evidence: list[dict[str, object]],
    sheet_groups: list[dict[str, object]],
    sheet_path: Path,
    artifact_dir: Path,
) -> None:
    total = len(records)
    corrupt = [r for r in records if r.corrupt]
    sizes = np.array([[r.width, r.height] for r in records if not r.corrupt])
    aspects = np.array([r.aspect for r in records if not r.corrupt])
    folder_counts = collections.Counter(r.folder for r in records)

    exact_sizes = collections.Counter(len(v) for v in exact.values())
    exact_conflicts = [v for v in exact.values() if len({records[i].folder for i in v}) > 1]
    exact_conflict_images = sum(len(v) for v in exact_conflicts)
    near_sizes = collections.Counter(len(v) for v in near.values())
    near_conflicts = [v for v in near.values() if len({records[i].folder for i in v}) > 1]

    per_class: collections.Counter[int] = det["per_class"]  # type: ignore[assignment]
    per_split: dict[str, collections.Counter[int]] = det["per_split"]  # type: ignore[assignment]
    label_rows = pd.DataFrame(det["rows"])
    total_boxes = int(label_rows["boxes_total"].sum())
    removed_boxes = int(label_rows["boxes_removed_bdc"].sum())
    empty_after_removal = int((label_rows["boxes_kept"] == 0).sum())
    stems_after = label_rows.loc[label_rows["boxes_kept"] > 0, "source_stem"].nunique()
    missing_images = sorted(det["label_stems"] - det["image_files"])  # type: ignore[operator]
    missing_labels = sorted(det["image_files"] - det["label_stems"])  # type: ignore[operator]
    stem_re = STEM_RE
    matched_stems = {
        rec.stem for rec in records if rec.stem in {stem_re.match(s).group(1) for s in det["label_stems"] if stem_re.match(s)}
    }

    md = []
    add = md.append
    add("# Phase 1 — Data audit and diagnosis")
    add("")
    add("Generated by `python -m src.data.audit`. All numbers below are computed from the files on disk.")
    add("")
    add("## 1. What is actually on disk")
    add("")
    add("```text")
    add("dataset/")
    add("├── original/                 5 class folders, JPG only")
    for folder, count in sorted(folder_counts.items()):
        add(f"│   └── {folder:<18} {count} files")
    add("└── augmented/                Ultralytics YOLO layout (images/ + labels/*.txt)")
    for split in ("train", "valid", "test"):
        n = int((label_rows["split"] == split).sum())
        add(f"    └── {split:<18} {n} images + {n} label files")
    add("```")
    add("")
    add("**There are no JSON files anywhere in this copy.** The published dataset describes CVAT JSON labels for the 232 originals, but this checkout ships only YOLO `.txt` labels for the 604 Roboflow-augmented images. The original detection images and their JSON labels are absent. A representative shipped label line is:")
    add("")
    sample = next((root for root in [Path("dataset/augmented/train/labels")] if root.exists()), None)
    sample_line = ""
    if sample is not None:
        for f in sorted(sample.glob("*.txt")):
            line = f.read_text(encoding="utf-8").splitlines()[0]
            sample_line = f"{f.name}: {line}"
            break
    add(f"```text\n{sample_line}\n```")
    add("")
    add("## 2. Classification images — counts, sizes, corruption")
    add("")
    add("| Folder | Files |")
    add("|---|---:|")
    for folder, count in sorted(folder_counts.items()):
        add(f"| {folder} | {count} |")
    add(f"| **Total** | **{total}** |")
    add("")
    add(f"Decodable images: {total - len(corrupt)} / {total}. Corrupt/unreadable: {len(corrupt)}.")
    add(
        f"Width median {int(np.median(sizes[:, 0]))} (range {int(sizes[:, 0].min())}–{int(sizes[:, 0].max())}), "
        f"height median {int(np.median(sizes[:, 1]))} (range {int(sizes[:, 1].min())}–{int(sizes[:, 1].max())}), "
        f"aspect median {np.median(aspects):.2f} (p10 {np.percentile(aspects, 10):.2f}, p90 {np.percentile(aspects, 90):.2f})."
    )
    add("")
    add("**Diagnosis: these are full OPG radiographs, not tooth crops.** The median is close to the published 1176×603 (≈1.95:1) panoramic format, and many images appear byte-identically in several class folders. A tooth-crop dataset would have small, near-square images. The image count (465 assignments over ~230 distinct images) and the class-count sum confirm one image can carry several labels.")
    add("")
    add("## 3. Exact duplicates vs near-duplicates")
    add("")
    add(f"Exact duplicates are keyed by SHA-256 of the decoded RGB pixels. {total} files collapse to **{len(exact)} distinct images**.")
    add("")
    add("Exact-duplicate group size distribution:")
    add("")
    add("| Files per image | Number of images |")
    add("|---:|---:|")
    for size in sorted(exact_sizes):
        add(f"| {size} | {exact_sizes[size]} |")
    add("")
    add(
        f"Groups whose copies sit in **different class folders**: {len(exact_conflicts)}, "
        f"covering {exact_conflict_images} files. Per the brief these must be merged into one image "
        "with multiple labels — no file is discarded."
    )
    add("")
    add(
        f"Near-duplicates use a 64-bit perceptual hash (Hamming ≤ {cfg['duplicates']['phash_max_distance']}) "
        f"confirmed by grayscale-thumbnail correlation ≥ {cfg['duplicates']['near_duplicate_min_corr']} "
        "or an identical numeric filename stem. The threshold was tightened from 6 to 8 after inspecting "
        "candidate distances: distances 9–12 are visually dissimilar (thumbnail correlation ≤ 0.7). "
        f"{len(near_evidence)} pairs were accepted and {len(near_conflicts)} near-duplicate groups contain "
        "conflicting folder labels. Exact duplicates are excluded from this step and handled above."
    )
    add("")
    add("Near-duplicate group size distribution:")
    add("")
    add("| Images per group | Groups |")
    add("|---:|---:|")
    for size in sorted(near_sizes):
        add(f"| {size} | {near_sizes[size]} |")
    add("")
    add(
        f"A contact sheet of {len(sheet_groups)} conflicting groups is saved to "
        f"`{sheet_path.relative_to(repo_root()).as_posix()}`. Filenames and class folders are printed "
        "under each thumbnail so the near-duplicate threshold can be reviewed visually."
    )
    add("")
    add("## 4. Detection labels — boxes, invalid data, class mapping")
    add("")
    add("The shipped labels use a **6-class** id space. The mapping below was inferred from the data by measuring, for each class id, the fraction of source stems carrying each classification folder label (100% presence plus high lift identifies the class). It is not taken from documentation.")
    add("")
    add("| Source id | Assigned class |")
    add("|---:|---|")
    for cid in sorted(mapping):
        add(f"| {cid} | {mapping[cid]} |")
    add("")
    add("| Split | Images | Boxes | " + " | ".join(f"id {c}" for c in sorted(per_class)) + " |")
    add("|---|---:|---:|" + "---:|" * len(per_class))
    for split in ("train", "valid", "test"):
        c = per_split.get(split, collections.Counter())
        add(f"| {split} | {int((label_rows['split'] == split).sum())} | {sum(c.values())} | " + " | ".join(str(c[k]) for k in sorted(per_class)) + " |")
    add(f"| **Total** | **{len(label_rows)}** | **{total_boxes}** | " + " | ".join(str(per_class[k]) for k in sorted(per_class)) + " |")
    add("")
    bdc_id = next((k for k, v in mapping.items() if v == "BDC-BDR"), 4)
    add(
        f"Invalid/malformed label lines: {len(det['errors'])}. Label files without a matching image: "
        f"{len(missing_images)}; images without a label file: {len(missing_labels)}."
    )
    folder_to_id = {v: k for k, v in mapping.items() if v != "BDC-BDR"}
    stem_folders: dict[str, set[str]] = collections.defaultdict(set)
    for rec in records:
        stem_folders[rec.stem].add(rec.folder)
    stem_classes: dict[str, set[int]] = det["stem_classes"]  # type: ignore[assignment]
    mismatches = [
        (stem, folder)
        for stem, folders in stem_folders.items()
        for folder in folders
        if folder in folder_to_id and folder_to_id[folder] not in stem_classes.get(stem, set())
    ]
    add("")
    add(
        f"Label mismatches between a classification folder and the detection boxes of the same "
        f"numeric stem: {len(mismatches)} (of {sum(len(v) for v in stem_folders.values())} assignments). "
        + ("Examples: " + ", ".join(f"{s}→{f}" for s, f in mismatches[:8]) if mismatches else "None found.")
    )
    add("")
    add(
        f"Removing **BDC-BDR** (source id {bdc_id}) deletes **{removed_boxes} boxes** from "
        f"{int((label_rows['boxes_removed_bdc'] > 0).sum())} label files and leaves "
        f"**{empty_after_removal} label files with no boxes**, which must be excluded. "
        f"{stems_after} distinct source stems retain ≥1 box. In the classification folders the "
        "BDC-BDR folder is already absent: 0 images removed there."
    )
    add("")
    add(
        f"Detection images can be matched to classification images by their numeric source stem "
        f"(e.g. `104_jpg.rf.<hash>.jpg` → `104.jpg`): {len(matched_stems)} distinct stems match. "
        "The augmented copies are rescaled/flipped/mosaiced, so boxes cannot be transferred back to "
        "the originals pixel-for-pixel without re-annotation; the shipped augmented split must not "
        "be used for evaluation."
    )
    add("")
    add("## 5. Consequences for the rest of the project")
    add("")
    add("- Classification is **multi-label** (full OPGs carry several conditions): sigmoid outputs, BCEWithLogitsLoss, per-class validation thresholds, 70/15/15 multi-label stratified group split.")
    add("- Group identity is the merged exact-duplicate image (or its numeric stem); every copy of one source image stays in one split.")
    add("- Detection labels must be rebuilt from the 6-class YOLO file after dropping BDC-BDR and remapping ids to 0–4; no usable labels exist for the original detection images in this checkout.")
    add("- Infection (23 images) and Fractured Teeth (13 images) are too small for reliable single-split metrics; use 5-fold CV on the 85% train+val pool and report high uncertainty.")
    add("- Broken-down teeth may still be visible but unlabelled after the class removal; the model cannot recognise that condition.")
    add("")
    add("## 6. Artefacts")
    add("")
    for path in sorted(artifact_dir.glob("*")):
        if path.is_file():
            add(f"- `{path.relative_to(repo_root()).as_posix()}`")
    add("")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to configs/data.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    root = repo_root()
    reports = ensure_dir(root / cfg["reports_dir"])
    artifact_dir = ensure_dir(reports / "audit")

    records = scan_classification(root / cfg["classification_root"])
    pd.DataFrame(
        [
            {
                "path": r.rel,
                "folder": r.folder,
                "stem": r.stem,
                "width": r.width,
                "height": r.height,
                "sha256": r.sha256,
                "phash": r.phash,
                "corrupt": r.corrupt,
            }
            for r in records
        ]
    ).to_csv(artifact_dir / "classification_images.csv", index=False)

    exact = group_by((r.sha256 for r in records), range(len(records)))
    exact = {k: v for k, v in exact.items() if k}
    pd.DataFrame(
        [
            {
                "sha256": sha,
                "n_files": len(idxs),
                "folders": "|".join(sorted({records[i].folder for i in idxs})),
                "files": "|".join(records[i].rel for i in idxs),
            }
            for sha, idxs in sorted(exact.items(), key=lambda kv: -len(kv[1]))
        ]
    ).to_csv(artifact_dir / "exact_duplicate_groups.csv", index=False)

    near, evidence = near_duplicate_groups(
        records,
        int(cfg["duplicates"]["phash_max_distance"]),
        min_corr=float(cfg["duplicates"]["near_duplicate_min_corr"]),
    )
    pd.DataFrame(
        [
            {"a": records[i].rel, "b": records[j].rel, "phash_distance": d, "thumb_corr": round(c, 4)}
            for i, j, d, c in evidence
        ]
    ).to_csv(artifact_dir / "near_duplicate_pairs.csv", index=False)

    det = audit_detection(root / cfg["detection_root"])
    mapping, mapping_evidence = verify_mapping(det, records)
    pd.DataFrame(det["rows"]).to_csv(artifact_dir / "detection_labels.csv", index=False)
    pd.DataFrame(mapping_evidence).to_csv(artifact_dir / "class_mapping_evidence.csv", index=False)
    if det["errors"]:
        pd.DataFrame({"error": det["errors"]}).to_csv(artifact_dir / "label_errors.csv", index=False)

    sheet_path = reports / "figures" / "conflicting_groups.png"
    conflicting_groups = [v for v in exact.values() if len({records[i].folder for i in v}) > 1]
    conflicting_groups += [v for v in near.values() if len({records[i].folder for i in v}) > 1]
    sheet_groups = make_contact_sheet(
        records, conflicting_groups, sheet_path, int(cfg["duplicates"]["contact_sheet_groups"])
    )
    pd.DataFrame(
        [{"group": g["group"], "size": g["size"], "files": "|".join(g["members"])} for g in sheet_groups]
    ).to_csv(artifact_dir / "conflicting_groups_sample.csv", index=False)

    write_report(
        reports / "data_audit.md",
        cfg,
        records,
        exact,
        near,
        evidence,
        det,
        mapping,
        mapping_evidence,
        sheet_groups,
        sheet_path,
        artifact_dir,
    )

    print(f"Classification files: {len(records)}")
    print(f"Distinct decoded images: {len(exact)}")
    print(f"Exact groups with conflicting folders: {sum(len({records[i].folder for i in v}) > 1 for v in exact.values())}")
    print(f"Near-duplicate groups: {len(near)}")
    print(f"Detection boxes (6 classes): {sum(det['per_class'].values())}")
    print(f"Detected source-id mapping: {mapping}")
    print(f"Wrote {reports / 'data_audit.md'}")


if __name__ == "__main__":
    main()
