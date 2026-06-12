from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def build_dicom_path(row: pd.Series, root: str) -> str:
    """Build a DICOM path from study, series, and instance identifiers."""
    return f"{root}/{row['study_id']}/{row['series_id']}/{row['instance_number']}.dcm"


def sample_fixed_slices(paths: Sequence[str], k: int = 15) -> list[str]:
    """Sample or pad a series to a fixed number of slice paths."""
    paths = list(paths)
    if len(paths) == 0:
        raise ValueError("Cannot sample from an empty slice list.")
    if len(paths) >= k:
        idx = np.linspace(0, len(paths) - 1, k).round().astype(int)
        return [paths[i] for i in idx]
    return paths + [paths[-1]] * (k - len(paths))


def study_level_labels(df: pd.DataFrame, label_col: str = "severe") -> pd.DataFrame:
    """Collapse slice-level labels to one study-level max label."""
    return (
        df.groupby("study_id")[label_col]
        .max()
        .reset_index()
        .rename(columns={label_col: "label"})
    )
