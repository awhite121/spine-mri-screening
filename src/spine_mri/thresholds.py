from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import binary_classification_report


def threshold_sweep(y_true, y_prob, thresholds=None) -> pd.DataFrame:
    """Evaluate a probability threshold sweep."""
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    rows = []
    for threshold in thresholds:
        metrics = binary_classification_report(y_true, y_prob, threshold=float(threshold))
        rows.append({
            "threshold": float(threshold),
            "accuracy": metrics.accuracy,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "f1": metrics.f1,
            "auroc": metrics.auroc,
            "average_precision": metrics.average_precision,
        })
    return pd.DataFrame(rows)


def select_threshold(df: pd.DataFrame, target_recall: float | None = None, target_precision: float | None = None) -> float:
    """Select a threshold for a screening objective."""
    if target_recall is not None:
        candidates = df[df["recall"] >= target_recall]
        if candidates.empty:
            raise ValueError("No threshold met the requested recall target.")
        return float(candidates.sort_values(["precision", "f1"], ascending=False).iloc[0]["threshold"])

    if target_precision is not None:
        candidates = df[df["precision"] >= target_precision]
        if candidates.empty:
            raise ValueError("No threshold met the requested precision target.")
        return float(candidates.sort_values(["recall", "f1"], ascending=False).iloc[0]["threshold"])

    return float(df.sort_values("f1", ascending=False).iloc[0]["threshold"])
