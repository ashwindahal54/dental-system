"""Grad-CAM / attention overlays for the multi-label classifiers."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from src.classification.dataset import DentalClassificationDataset
from src.classification.evaluate import _load
from src.data.split import CLASS_ORDER
from src.utils.common import load_config, repo_root


def _find_conv(model: torch.nn.Module) -> torch.nn.Module | None:
    for module in reversed(list(model.modules())):
        if isinstance(module, torch.nn.Conv2d):
            return module
    return None


def grad_cam(model: torch.nn.Module, tensor: torch.Tensor, class_idx: int, device: str) -> np.ndarray:
    target = _find_conv(model)
    if target is None:
        raise ValueError("no Conv2d layer for Grad-CAM")
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    handle_f = target.register_forward_hook(lambda _m, _i, out: activations.append(out.detach()))
    handle_b = target.register_full_backward_hook(
        lambda _m, _i, out: gradients.append(out[0].detach())
    )
    try:
        model.zero_grad(set_to_none=True)
        logits = model(tensor.to(device))
        score = logits[0, class_idx]
        score.backward(retain_graph=False)
        act = activations[-1]
        grad = gradients[-1]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))[0, 0]
        cam = F.interpolate(cam[None, None], size=tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        arr = cam.detach().cpu().numpy()
        return (arr - arr.min()) / max(arr.max() - arr.min(), 1e-8)
    finally:
        handle_f.remove()
        handle_b.remove()


def attention_map(model: torch.nn.Module, tensor: torch.Tensor, class_idx: int, device: str) -> np.ndarray:
    """Use the final ViT block's attention from the CLS token."""
    attn = model.blocks[-1].attn
    captured: list[torch.Tensor] = []
    original_forward = attn.forward

    def patched_forward(
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        batch, tokens, _ = x.shape
        qkv = attn.qkv(x).reshape(batch, tokens, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
        query, key, _ = qkv.unbind(0)
        query, key = attn.q_norm(query), attn.k_norm(key)
        scores = (query * attn.scale) @ key.transpose(-2, -1)
        captured.append(scores.softmax(dim=-1).detach())
        return original_forward(x, attn_mask, is_causal)

    attn.forward = patched_forward
    try:
        with torch.no_grad():
            model(tensor.to(device))
    finally:
        attn.forward = original_forward
    if not captured:
        raise ValueError("attention weights unavailable")
    weights = captured[-1]
    if weights.ndim == 4:
        weights = weights[:, :, 0, 1:].mean(dim=1)[0]
    elif weights.ndim == 3:
        weights = weights[0].mean(dim=0)[0, 1:]
    else:
        raise ValueError(f"unexpected attention shape {tuple(weights.shape)}")
    side = int(weights.numel() ** 0.5)
    arr = weights[: side * side].reshape(side, side).cpu().numpy()
    arr = (arr - arr.min()) / max(arr.max() - arr.min(), 1e-8)
    return arr


def _overlay(image: Image.Image, heatmap: np.ndarray, title: str) -> Image.Image:
    rgb = image.convert("RGB")
    base = np.asarray(rgb).astype(np.float32) / 255
    heat = np.asarray(Image.fromarray((heatmap * 255).astype(np.uint8)).resize(rgb.size))
    colored = plt.cm.jet(heat / 255)[:, :, :3]
    blended = Image.fromarray(np.uint8(np.clip(0.55 * base + 0.45 * colored, 0, 1) * 255))
    draw = ImageDraw.Draw(blended)
    draw.rectangle((0, 0, blended.width, 18), fill="black")
    draw.text((4, 2), title, fill="white")
    return blended


def make_overlays(weights: str, name: str) -> Path:
    cfg = load_config()
    clf_cfg = load_config(repo_root() / "configs" / "classification.yaml")
    root = repo_root()
    device = str(clf_cfg["device"])
    imgsz = int(clf_cfg["imgsz"])
    model, _ = _load(weights, device)
    ds = DentalClassificationDataset("test", imgsz=imgsz)
    groups_path = root / clf_cfg["groups_csv"]
    import pandas as pd

    groups = pd.read_csv(groups_path).set_index("group_id")
    label_cols = [f"label_{c.replace(' ', '_')}" for c in CLASS_ORDER]
    rows = pd.read_csv(root / clf_cfg["data_csv"])
    splits = dict(zip(rows["image_path"], rows["group_id"]))

    tiles: list[Image.Image] = []
    for idx, class_name in enumerate(CLASS_ORDER):
        matches = []
        for path, labels in ds.samples:
            key = path.relative_to(root / clf_cfg["image_root"]).as_posix()
            if groups.loc[splits[key], label_cols[idx]] == 1:
                matches.append((path, labels))
        if not matches:
            continue
        path, _ = matches[0]
        with Image.open(path) as image:
            original = image.convert("RGB")
        tensor = ds.transform(image=np.asarray(original))["image"].unsqueeze(0)
        if hasattr(model, "blocks"):
            heatmap = attention_map(model, tensor, idx, device)
        else:
            heatmap = grad_cam(model, tensor, idx, device)
        tiles.append(_overlay(original, heatmap, class_name))

    fig, axes = plt.subplots(1, len(tiles), figsize=(4 * len(tiles), 4))
    for ax, tile in zip(np.atleast_1d(axes), tiles):
        ax.imshow(tile)
        ax.axis("off")
    out_dir = root / cfg["reports_dir"] / "classification"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}_gradcam.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved overlays: {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    make_overlays(args.weights, args.name)


if __name__ == "__main__":
    main()
