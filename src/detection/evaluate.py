"""Evaluation for Phase 3 detectors (mAP, per-class P/R/AP, confusion matrix)."""

from __future__ import annotations

import argparse
import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from src.data.split import CLASS_ORDER
from src.utils.common import ensure_dir, load_config, repo_root, set_seed


def _array(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    return arr.reshape(-1)


def evaluate_detector(weights: str, name: str, split: str, device: str, save_plots: bool = True) -> dict[str, Any]:
    cfg = load_config()
    det_cfg = load_config(repo_root() / "configs" / "detection.yaml")
    set_seed(int(cfg["seed"]))
    root = repo_root()
    model = YOLO(weights)
    report_dir = ensure_dir(root / cfg["reports_dir"] / "detection")
    metrics = model.val(
        data=str(root / det_cfg["data_yaml"]),
        split=split,
        imgsz=int(det_cfg["imgsz"]),
        conf=float(det_cfg["eval"]["conf"]),
        iou=float(det_cfg["eval"]["iou"]),
        device=device,
        seed=int(cfg["seed"]),
        verbose=True,
        plots=save_plots,
        project=str(root / det_cfg["project"]),
        name=f"eval_{name}_{split}",
        exist_ok=True,
    )

    box = metrics.box
    per_class_ap = _array(box.maps)
    per_class_p = _array(box.p)
    per_class_r = _array(box.r)
    table = pd.DataFrame(
        [
            {
                "class": class_name,
                "precision": float(per_class_p[i]) if i < len(per_class_p) else float("nan"),
                "recall": float(per_class_r[i]) if i < len(per_class_r) else float("nan"),
                "AP50_95": float(per_class_ap[i]) if i < len(per_class_ap) else float("nan"),
            }
            for i, class_name in enumerate(CLASS_ORDER)
        ]
    )
    summary = {
        "model": name,
        "split": split,
        "weights": weights,
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "mAP75": float(getattr(box, "map75", float("nan"))),
        "mean_precision": float(box.mp),
        "mean_recall": float(box.mr),
        "per_class": table.to_dict(orient="records"),
    }
    table.to_csv(report_dir / f"{name}_{split}_per_class.csv", index=False)
    (report_dir / f"{name}_{split}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    matrix = getattr(metrics.confusion_matrix, "matrix", None)
    if matrix is not None:
        cm = np.asarray(matrix)
        pd.DataFrame(cm).to_csv(report_dir / f"{name}_{split}_confusion_matrix.csv", index=False)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(CLASS_ORDER) + 1), labels=CLASS_ORDER + ["background"], rotation=45, ha="right")
        ax.set_yticks(range(len(CLASS_ORDER) + 1), labels=CLASS_ORDER + ["background"])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=8)
        ax.set(xlabel="Predicted", ylabel="Actual", title=f"{name} — {split} confusion matrix")
        fig.tight_layout()
        fig.savefig(report_dir / f"{name}_{split}_confusion_matrix.png", dpi=120)
        plt.close(fig)

    print(json.dumps({k: v for k, v in summary.items() if k != "per_class"}, indent=2))
    print(table.to_string(index=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    evaluate_detector(args.weights, args.name, args.split, args.device)


if __name__ == "__main__":
    main()
