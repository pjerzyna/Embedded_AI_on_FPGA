"""Evaluation metrics and reporting helpers (Macro-F1, per-class F1/P/R, confusion matrix)."""

from __future__ import annotations

from typing import Dict
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .data import CLASS_NAMES


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    """Compute Macro-F1, accuracy, per-class precision/recall/F1, and confusion matrix."""
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    per_class = {}
    for idx, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        }

    return {
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "accuracy": round(acc, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def format_metrics_summary(tag: str, m: Dict[str, object]) -> str:
    """Format a compact multi-line summary for console logging."""
    pc = m["per_class"]
    lines = [
        f"[{tag}] Macro-F1: {m['macro_f1']:.4f} | Acc: {m['accuracy']*100:.2f}% | Weighted-F1: {m['weighted_f1']:.4f}",
    ]
    for name in CLASS_NAMES:
        c = pc[name]
        lines.append(
            f"    {name:<12} P={c['precision']:.4f}  R={c['recall']:.4f}  F1={c['f1']:.4f}  (n={c['support']:,})"
        )
    return "\n".join(lines)
