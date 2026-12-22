"""Export the selected detector to ONNX."""

from __future__ import annotations

import argparse

from ultralytics import YOLO

from src.utils.common import load_config, repo_root


def export_onnx(weights: str, imgsz: int, opset: int) -> str:
    det_cfg = load_config(repo_root() / "configs" / "detection.yaml")
    model = YOLO(weights)
    path = model.export(format="onnx", opset=opset, imgsz=imgsz, device="cpu")
    print(f"Exported ONNX model: {path} ({det_cfg['onnx_note'] if 'onnx_note' in det_cfg else 'opset ' + str(opset)})")
    return str(path)


def main() -> None:
    det_cfg = load_config(repo_root() / "configs" / "detection.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=int(det_cfg["imgsz"]))
    parser.add_argument("--opset", type=int, default=int(det_cfg["eval"]["onnx_opset"]))
    args = parser.parse_args()
    export_onnx(args.weights, args.imgsz, args.opset)


if __name__ == "__main__":
    main()
