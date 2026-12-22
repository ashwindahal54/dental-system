"""Multi-label metrics with explicit handling for very rare classes."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.data.split import CLASS_ORDER


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    per_class: list[dict[str, Any]] = []
    aucs: list[float] = []
    f1s: list[float] = []
    for i, name in enumerate(CLASS_ORDER):
        yt, yp, ypr = y_true[:, i], y_pred[:, i], y_prob[:, i]
        try:
            auc = float(roc_auc_score(yt, ypr)) if len(np.unique(yt)) > 1 else float("nan")
        except ValueError:
            auc = float("nan")
        if np.isfinite(auc):
            aucs.append(auc)
        f1 = float(f1_score(yt, yp, zero_division=0))
        f1s.append(f1)
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        per_class.append(
            {
                "class": name,
                "support": int(np.sum(yt)),
                "precision": float(precision_score(yt, yp, zero_division=0)),
                "recall": float(recall_score(yt, yp, zero_division=0)),
                "f1": f1,
                "auc": auc,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
            }
        )
    return {
        "per_class": per_class,
        "macro_f1": float(np.mean(f1s)),
        "mean_auc": float(np.nanmean(aucs)) if aucs else float("nan"),
        "hamming_loss": float(np.mean(y_pred != y_true)),
        "subset_accuracy": float(np.mean(np.all(y_pred == y_true, axis=1))),
        "threshold": threshold,
    }
