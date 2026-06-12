from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom


def normalize_to_uint8(pixel_array: np.ndarray) -> np.ndarray:
    """Normalize a DICOM pixel array to uint8 for computer vision models."""
    arr = pixel_array.astype(np.float32)
    arr -= np.nanmin(arr)
    denom = np.nanmax(arr) + 1e-8
    arr = arr / denom
    return (arr * 255).clip(0, 255).astype(np.uint8)


def load_dicom_uint8(path: str | Path) -> np.ndarray:
    """Load a local DICOM file and return a normalized uint8 image."""
    dcm = pydicom.dcmread(str(path))
    return normalize_to_uint8(dcm.pixel_array)


def load_dicom_uint8_from_fileobj(file_obj) -> np.ndarray:
    """Load a DICOM object from an already-open file handle."""
    dcm = pydicom.dcmread(file_obj)
    return normalize_to_uint8(dcm.pixel_array)


def to_rgb(gray: np.ndarray) -> np.ndarray:
    """Convert a single-channel image to RGB by channel repetition."""
    if gray.ndim == 3 and gray.shape[-1] == 3:
        return gray
    return np.repeat(gray[..., None], 3, axis=-1)
