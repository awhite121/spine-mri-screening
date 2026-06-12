from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    """Centralized paths and modeling defaults.

    Keep private data paths outside GitHub. Override these values in notebooks or
    environment-specific scripts when running against a private bucket.
    """

    data_root: Path = Path("data")
    raw_image_dir: Path = Path("data/raw/train_images")
    processed_dir: Path = Path("data/processed")
    model_dir: Path = Path("models")
    image_size: int = 224
    num_slices: int = 15
    seed: int = 42
