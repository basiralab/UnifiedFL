"""Segmentation metrics from a pixel confusion matrix (K + 1, K + 1), rows = truth, class 0 = background; pooled over the pixels of a test set.

miou, dice: mean over the foreground classes with pixels in this test set (for a client's own test, the classes of that test; the counterpart of own_f1).
miou_all: also counts foreground classes that are only predicted, as zeros (the counterpart of macro_f1). miou_held and miou_unheld split miou by the classes of the client's training images.
fg_iou: lesion against background, all foreground classes merged, so a model that finds lesions and confuses their classes shows. fg_pred_share: the share of pixels predicted as any foreground class.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch


def add_confusion(conf: torch.Tensor, truth: torch.Tensor, pred: torch.Tensor) -> None:
    n = conf.shape[0]
    conf += torch.bincount((n * truth + pred).flatten(), minlength=n * n).reshape(n, n).to(conf.dtype)


def seg_metrics(conf: np.ndarray, held: Optional[np.ndarray] = None) -> Dict:
    tp = np.diag(conf).astype(float)
    truth, pred = conf.sum(1).astype(float), conf.sum(0).astype(float)
    union = truth + pred - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    dice = np.divide(2 * tp, truth + pred, out=np.zeros_like(tp), where=truth + pred > 0)
    present = truth > 0
    fg = np.arange(len(tp)) > 0
    mean = lambda v, m: float(v[m].mean()) if m.any() else float("nan")
    fg_union = float(conf.sum() - conf[0, 0])
    out = {"miou": mean(iou, present & fg), "dice": mean(dice, present & fg), "miou_all": mean(iou, (union > 0) & fg),
           "iou_background": float(iou[0]), "pixel_accuracy": float(tp.sum() / max(truth.sum(), 1.0)), "n_classes": int((present & fg).sum()),
           "fg_iou": float(conf[1:, 1:].sum()) / fg_union if fg_union > 0 else float("nan"), "fg_pred_share": float(pred[1:].sum() / max(pred.sum(), 1.0)),
           "iou_per_class": [round(float(v), 5) if p else None for v, p in zip(iou[1:], present[1:])]}
    if held is not None:
        out["miou_held"], out["miou_unheld"] = mean(iou, present & fg & held), mean(iou, present & fg & ~held)
    return out
