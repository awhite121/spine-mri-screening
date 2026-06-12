from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SlicePrediction:
    study_id: int
    series_id: int
    instance_number: int
    probability: float
    x_pred: float | None = None
    y_pred: float | None = None
    bbox: tuple[float, float, float, float] | None = None


def make_box_from_xy(x: float, y: float, radius: int = 60):
    """Create a square prompt box around an x/y coordinate."""
    return (x - radius, y - radius, x + radius, y + radius)
