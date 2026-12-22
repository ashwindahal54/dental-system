"""Object-detection training entry point (Phase 3)."""

from __future__ import annotations

import argparse
import json

from ultralytics import YOLO

from src.utils.common import ensure_dir, load_config, repo_root, set_seed


def train_detector(
    weights: str,
    name: str,
    epochs: int,
    patience: int,
    imgsz: int,
    batch: int,
    device: str,
) -> dict[str, object]:
    cfg = load_config()
    det_cfg = load_config(repo_root() / "configs" / "detection.yaml")
    set_seed(int(cfg["seed"]))
    root = repo_root()
    data_yaml = root / det_cfg["data_yaml"]
    if not data_yaml.exists():
        raise FileNotFoundError(f"run Phase 2 first: {data_yaml}")

    model = YOLO(weights)
    project = ensure_dir(root / det_cfg["project"])
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        patience=patience,
        batch=batch,
        imgsz=imgsz,
        device=device,
        seed=int(cfg["seed"]),
        optimizer=det_cfg["optimizer"],
        lr0=float(det_cfg["lr0"]),
        weight_decay=float(det_cfg["weight_decay"]),
        cos_lr=bool(det_cfg["cos_lr"]),
        workers=int(det_cfg["workers"]),
        pretrained=bool(det_cfg["pretrained"]),
        project=str(project),
        name=name,
        exist_ok=True,
        verbose=True,
        **{k: v for k, v in det_cfg["augment"].items()},
    )

    out = {
        "model": weights,
        "name": name,
        "epochs": epochs,
        "patience": patience,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "metrics": {k: float(v) for k, v in results.results_dict.items()},
        "best_weights": str((project / name / "weights" / "best.pt").relative_to(root)).replace("\\", "/"),
    }
    report_dir = ensure_dir(root / cfg["reports_dir"] / "detection")
    (report_dir / f"{name}_train.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"name": name, "best_weights": out["best_weights"], "metrics": out["metrics"]}, indent=2))
    return out


def main() -> None:
    det_cfg = load_config(repo_root() / "configs" / "detection.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--name", default="yolo11n")
    parser.add_argument("--epochs", type=int, default=int(det_cfg["epochs"]))
    parser.add_argument("--patience", type=int, default=int(det_cfg["patience"]))
    parser.add_argument("--imgsz", type=int, default=int(det_cfg["imgsz"]))
    parser.add_argument("--batch", type=int, default=int(det_cfg["batch"]))
    parser.add_argument("--device", default=str(det_cfg["device"]))
    args = parser.parse_args()
    train_detector(args.weights, args.name, args.epochs, args.patience, args.imgsz, args.batch, args.device)


if __name__ == "__main__":
    main()
