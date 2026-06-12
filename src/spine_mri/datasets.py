from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset


class ROIDataset(Dataset):
    """Dataset for ROI crop image classification."""

    def __init__(self, dataframe, root_dir: str | Path = ".", transform: Callable | None = None):
        self.df = dataframe.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = self.root_dir / row["roi_path"]
        image = Image.open(image_path).convert("RGB")
        label = torch.tensor(row["severe"], dtype=torch.float32)
        if self.transform:
            image = self.transform(image)
        return image, label, int(row["study_id"])
