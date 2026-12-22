"""Convert boxes to YOLO/COCO and materialise the split datasets (Phase 2).

Run with ``python -m src.data.convert`` after ``python -m src.data.split``.

The original detection JSON labels are absent from this checkout, so one
least-transformed augmented copy per source stem is matched to the canonical
OPG by perceptual hash.  Its boxes (already normalised to the source aspect
ratio) are transferred to the original image after dropping BDC-BDR and
remapping the ids to the canonical 0–4 space.
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from src.data.audit import hamming, parse_label, phash_and_thumb
from src.data.split import CLASS_ORDER, SOURCE_TO_NAME
from src.utils.common import ensure_dir, load_config, repo_root, set_seed

CANONICAL_ID = {
    "Healthy Teeth": 0,
    "Caries": 1,
    "Impacted Teeth": 2,
    "Infection": 3,
    "Fractured Teeth": 4,
}
PALETTE = ["#ffd92f", "#e41a1c", "#4daf4a", "#984ea3", "#377eb8"]


def resolve_canonical(root: Path, raw_root: str, rel: str) -> Path:
    path = Path(rel)
    return root / path if path.parts and path.parts[0] == "dataset" else root / raw_root / path


def choose_label_source(root: Path, canonical: Path, candidates: list[Path]) -> tuple[Path, int]:
    """Pick the augmented label whose image is closest to the canonical OPG."""
    target_hash, _, _ = phash_and_thumb(canonical)
    best: tuple[int, Path] | None = None
    for label in candidates:
        image = label.parent.parent / "images" / (label.stem + ".jpg")
        if not image.exists():
            continue
        distance = hamming(phash_and_thumb(image)[0], target_hash)
        if best is None or distance < best[0]:
            best = (distance, label)
    if best is None:
        raise FileNotFoundError(f"no augmented image for {canonical}")
    return best[1], best[0]


def convert_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    source_boxes, errors = parse_label(label_path)
    if errors:
        raise ValueError("; ".join(errors))
    converted = []
    for cid, cx, cy, w, h in source_boxes:
        name = SOURCE_TO_NAME.get(cid)
        if name is None or name == "BDC-BDR":
            continue
        converted.append((CANONICAL_ID[name], cx, cy, w, h))
    return converted


def write_verification_grid(
    samples: list[tuple[Path, list[tuple[int, float, float, float, float]], str]], out: Path
) -> None:
    cell_w, cell_h = 420, 230
    cols = 2
    rows = (len(samples) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, (image_path, boxes, title) in enumerate(samples):
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            W, H = img.size
            for cid, cx, cy, bw, bh in boxes:
                box = ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H)
                draw.rectangle(box, outline=PALETTE[cid], width=3)
                draw.text((box[0], box[1]), str(cid), fill=PALETTE[cid])
            img.thumbnail((cell_w - 10, cell_h - 40), Image.Resampling.LANCZOS)
            x, y = (idx % cols) * cell_w + 5, (idx // cols) * cell_h + 5
            sheet.paste(img, (x, y))
            draw.text((x, y + cell_h - 35), title, fill="black")
    ensure_dir(out.parent)
    sheet.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    root = repo_root()
    splits_dir = root / cfg["splits_dir"]
    manifest = pd.read_csv(splits_dir / "detection_split.csv")
    processed = ensure_dir(root / cfg["processed_dir"])

    yolo_root = ensure_dir(processed / "yolo")
    coco_root = ensure_dir(processed / "coco")
    records: list[dict[str, object]] = []
    coco_data: dict[str, dict[str, object]] = {}
    samples_by_class: dict[int, tuple[Path, list[tuple[int, float, float, float, float]], str]] = {}

    for split in ("train", "val", "test"):
        split_dir = ensure_dir(yolo_root / split)
        image_dir = ensure_dir(split_dir / "images")
        label_dir = ensure_dir(split_dir / "labels")
        sub = manifest[manifest["split"] == split]
        images_meta: list[dict[str, object]] = []
        annotations: list[dict[str, object]] = []
        ann_id = 1

        for source_stem, group in sub.groupby("source_stem", sort=True):
            candidates = [root / p for p in group["label_path"]]
            canonical_rel = str(group["canonical_image"].iloc[0])
            canonical = resolve_canonical(root, cfg["classification_root"], canonical_rel)
            if not canonical.exists():
                raise FileNotFoundError(canonical)
            chosen_label, distance = choose_label_source(root, canonical, candidates)
            boxes = convert_boxes(chosen_label)

            stem = str(source_stem)
            dest_image = image_dir / f"{stem}.jpg"
            dest_label = label_dir / f"{stem}.txt"
            if not dest_image.exists():
                shutil.copyfile(canonical, dest_image)
            label_text = "\n".join(
                f"{cid} {cx:.9f} {cy:.9f} {w:.9f} {h:.9f}" for cid, cx, cy, w, h in boxes
            )
            dest_label.write_text(label_text + ("\n" if label_text else ""), encoding="utf-8")

            with Image.open(dest_image) as img:
                width, height = img.size
            image_id = int(stem)
            images_meta.append(
                {"id": image_id, "file_name": f"{stem}.jpg", "width": width, "height": height}
            )
            for cid, cx, cy, bw, bh in boxes:
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": cid + 1,
                        "bbox": [
                            round((cx - bw / 2) * width, 3),
                            round((cy - bh / 2) * height, 3),
                            round(bw * width, 3),
                            round(bh * height, 3),
                        ],
                        "area": round(bw * bh * width * height, 3),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
                if split == "train" and cid not in samples_by_class:
                    samples_by_class[cid] = (
                        dest_image,
                        boxes,
                        f"id {cid} {CLASS_ORDER[cid]} — stem {stem} (pHash Δ={distance})",
                    )

            counts = collections.Counter(b[0] for b in boxes)
            records.append(
                {
                    "split": split,
                    "source_stem": stem,
                    "group_id": str(group["group_id"].iloc[0]),
                    "source_label": str(chosen_label.relative_to(root)).replace("\\", "/"),
                    "phash_distance": distance,
                    "boxes": len(boxes),
                    **{f"boxes_{name.replace(' ', '_')}": counts[i] for i, name in enumerate(CLASS_ORDER)},
                }
            )

        coco = {
            "info": {"description": "Dental OPG detection (BDC-BDR removed)", "version": "1.0"},
            "licenses": [{"name": "CC BY 4.0"}],
            "images": images_meta,
            "annotations": annotations,
            "categories": [
                {"id": i + 1, "name": name, "supercategory": "dental"} for i, name in enumerate(CLASS_ORDER)
            ],
        }
        (coco_root / f"instances_{split}.json").write_text(
            json.dumps(coco, indent=2), encoding="utf-8"
        )
        coco_data[split] = coco

    (yolo_root / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {yolo_root.relative_to(root).as_posix()}",
                "train: train/images",
                "val: val/images",
                "test: test/images",
                "nc: 5",
                "names: [" + ", ".join(f"'{c}'" for c in CLASS_ORDER) + "]",
                "",
            ]
        ),
        encoding="utf-8",
    )

    records_df = pd.DataFrame(records)
    records_df.to_csv(splits_dir / "detection_conversion.csv", index=False)
    write_verification_grid(
        [samples_by_class[i] for i in sorted(samples_by_class)],
        root / cfg["reports_dir"] / "figures" / "yolo_boxes_verified.png",
    )

    summary = []
    for split in ("train", "val", "test"):
        sub = records_df[records_df["split"] == split]
        row: dict[str, object] = {
            "split": split,
            "images": len(sub),
            "boxes": int(sub["boxes"].sum()),
            "mean_phash_distance": round(float(sub["phash_distance"].mean()), 3),
        }
        for name in CLASS_ORDER:
            col = f"boxes_{name.replace(' ', '_')}"
            row[name] = int(sub[col].sum())
        summary.append(row)
    summary_df = pd.DataFrame(summary)

    report = [
        "# Phase 2 — preprocessing and splits",
        "",
        "Generated by `python -m src.data.split` followed by `python -m src.data.convert`.",
        "",
        "## Split method",
        "",
        "- One group per distinct decoded OPG. Accepted near-duplicate copies are unioned into the same group.",
        "- Multi-label iterative stratification assigns groups to 70% train / 15% val / 15% test with seed 42.",
        "- The shipped augmented split is never used for evaluation; only source groups determine a split.",
        "- All augmented copies of a source stem inherit its split, so no source image can appear in two splits.",
        "- 5-fold CV is built only from the 85% train+val pool (`data/splits/cv_folds.csv`).",
        "",
        "## Counts per split — classification (all duplicate copies)",
        "",
        pd.read_csv(splits_dir / "split_summary.csv")[
            ["split", "classification_files", "classification_groups"]
            + [f"cls_{name.replace(' ', '_')}" for name in CLASS_ORDER]
        ].to_markdown(index=False),
        "",
        "## Counts per split — detection (canonical OPGs, BDC-BDR removed)",
        "",
        summary_df.to_markdown(index=False),
        "",
        "## Conversion notes",
        "",
        "- BDC-BDR (source id 4) boxes are deleted; ids are remapped to `0=Healthy Teeth, 1=Caries, 2=Impacted Teeth, 3=Infection, 4=Fractured Teeth`.",
        "- Original detection JSON labels are missing from this checkout. For each source stem the augmented label whose image has the smallest pHash distance to the canonical original is selected; its normalised boxes are transferred to the original OPG. The mean distance per split is shown above (0 = visually identical framing).",
        "- YOLO files: `data/processed/yolo/{split}/images|labels`; COCO files: `data/processed/coco/instances_{split}.json`.",
        "- Visual verification of one example per class: `reports/figures/yolo_boxes_verified.png`.",
        "- The test split is untouched until final evaluation; no model is trained in this phase.",
        "",
        "## Manifests",
        "",
        "- `data/splits/groups.csv` — group id, split and multi-hot labels.",
        "- `data/splits/classification_split.csv` — one row per classification image (all duplicate copies kept).",
        "- `data/splits/detection_split.csv` — every augmented copy with its inherited split.",
        "- `data/splits/detection_conversion.csv` — chosen label source and per-class box counts.",
        "- `data/splits/split_summary.csv`, `data/splits/cv_folds.csv`.",
        "",
    ]
    (root / cfg["reports_dir"] / "phase2_preprocessing.md").write_text("\n".join(report), encoding="utf-8")
    print(summary_df.to_string(index=False))
    print(f"Wrote YOLO/COCO datasets under {processed}")


if __name__ == "__main__":
    main()
