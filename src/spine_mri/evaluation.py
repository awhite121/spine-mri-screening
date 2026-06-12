from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class BinaryMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    auroc: float | None
    average_precision: float | None


def binary_classification_report(y_true, y_prob, threshold: float = 0.5) -> BinaryMetrics:
    """Compute binary classification metrics from probabilities."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else None
    ap = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else None

    return BinaryMetrics(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        auroc=auroc,
        average_precision=ap,
    )


def aggregate_to_study(df: pd.DataFrame, prob_col: str = "prob", label_col: str = "severe") -> pd.DataFrame:
    """Aggregate slice predictions to study-level labels and probabilities."""
    return (
        df.groupby("study_id")
        .agg(y_true=(label_col, "max"), y_prob=(prob_col, "max"))
        .reset_index()
    )
