"""Classification metrics in pure numpy (no sklearn dependency on cluster).

accuracy, macro-F1, and macro one-vs-rest ROC-AUC (rank/Mann-Whitney
formulation with average ranks for ties — equivalent to
sklearn.metrics.roc_auc_score(..., average="macro", multi_class="ovr")).
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean()) if len(y_true) else float("nan")


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((y_pred == c) & (y_true == c)))
        fp = int(np.sum((y_pred == c) & (y_true != c)))
        fn = int(np.sum((y_pred != c) & (y_true == c)))
        if tp == 0 and fp == 0 and fn == 0:
            continue  # class absent from both truth and predictions
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s)) if f1s else float("nan")


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> list:
    """F1 of every class (None if the class is absent from truth and predictions), for seen vs. unseen classes."""
    out = []
    for c in range(num_classes):
        tp = int(np.sum((y_pred == c) & (y_true == c)))
        fp = int(np.sum((y_pred == c) & (y_true != c)))
        fn = int(np.sum((y_pred != c) & (y_true == c)))
        out.append(round(2 * tp / (2 * tp + fp + fn), 5) if tp + fp + fn else None)
    return out


def _average_ranks(scores: np.ndarray) -> np.ndarray:
    """1-based ranks with ties assigned the mean rank of their group."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def binary_auc(scores: np.ndarray, y: np.ndarray) -> float:
    """AUC via the rank formulation. y in {0,1}."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(scores.astype(np.float64))
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def macro_ovr_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Macro-averaged one-vs-rest AUC. probs: (N, n_classes)."""
    aucs = []
    for c in range(probs.shape[1]):
        y_bin = (y_true == c).astype(np.int64)
        a = binary_auc(probs[:, c], y_bin)
        if not np.isnan(a):
            aucs.append(a)
    return float(np.mean(aucs)) if aucs else float("nan")


def macro_precision_recall(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    """Macro precision and recall over classes present in truth or predictions
    (same class set as macro_f1)."""
    ps, rs = [], []
    for c in range(num_classes):
        tp = int(np.sum((y_pred == c) & (y_true == c)))
        fp = int(np.sum((y_pred == c) & (y_true != c)))
        fn = int(np.sum((y_pred != c) & (y_true == c)))
        if tp == 0 and fp == 0 and fn == 0:
            continue
        ps.append(tp / (tp + fp) if tp + fp else 0.0)
        rs.append(tp / (tp + fn) if tp + fn else 0.0)
    return (float(np.mean(ps)) if ps else float("nan"),
            float(np.mean(rs)) if rs else float("nan"))


def classification_metrics(
    y_true: np.ndarray, probs: np.ndarray, num_classes: int
) -> Dict[str, float]:
    y_pred = probs.argmax(axis=1)
    prec, rec = macro_precision_recall(y_true, y_pred, num_classes)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_precision": prec,
        "macro_recall": rec,
        "macro_f1": macro_f1(y_true, y_pred, num_classes),
        "macro_auc": macro_ovr_auc(y_true, probs),
        "per_class_f1": per_class_f1(y_true, y_pred, num_classes),
        "n": int(len(y_true)),
    }
