"""PyTorch dataset and transforms for MRI images stored in Parquet rows."""

from __future__ import annotations

import io
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_bytes(entry: Any) -> bytes:
    """Extract image bytes from common Hugging Face/Kaggle Parquet encodings."""
    if isinstance(entry, Mapping):
        entry = entry.get("bytes")
    if isinstance(entry, memoryview):
        entry = entry.tobytes()
    if not isinstance(entry, (bytes, bytearray)):
        raise TypeError(f"Expected encoded image bytes or a mapping containing 'bytes'; got {type(entry).__name__}")
    return bytes(entry)


def decode_image(entry: Any, *, io_retries: int = 3) -> Image.Image:
    """Decode an image path or encoded Parquet image value as RGB.

    PIL's RGB conversion handles both grayscale (including ``L``) and RGB
    inputs, giving the model a consistent three-channel image.
    """
    last_error = None
    for attempt in range(max(1, io_retries)):
        try:
            if isinstance(entry, (str, Path)):
                with Image.open(entry) as decoded:
                    return ImageOps.exif_transpose(decoded).convert("RGB")

            with Image.open(io.BytesIO(image_bytes(entry))) as decoded:
                return ImageOps.exif_transpose(decoded).convert("RGB")
        except OSError as exc:
            last_error = exc
            if attempt + 1 < max(1, io_retries):
                time.sleep(0.25 * (attempt + 1))
    raise last_error


def build_transforms(*, training: bool, image_size: int | None = None):
    ops = []
    if image_size is not None:
        ops.append(transforms.Resize((image_size, image_size)))
    if training:
        ops.extend((transforms.RandomRotation(degrees=10), transforms.RandomHorizontalFlip(p=0.5)))
    ops.extend((transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)))
    return transforms.Compose(ops)


class AlzheimerParquetDataset(Dataset):
    """Decode path or Parquet MRI records (grayscale/RGB) to normalized RGB tensors."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform=None,
        *,
        image_column: str = "image",
        label_column: str = "label",
        num_classes: int = 4,
        io_retries: int = 3,
    ) -> None:
        missing = {image_column, label_column} - set(dataframe.columns)
        if missing:
            raise ValueError(f"DataFrame is missing required columns: {sorted(missing)}")
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.image_column = image_column
        self.label_column = label_column
        self.num_classes = num_classes
        self.io_retries = int(io_retries)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        try:
            image = decode_image(row[self.image_column], io_retries=self.io_retries)
        except (TypeError, UnidentifiedImageError, OSError) as exc:
            raise RuntimeError(f"Could not decode image at dataset row {idx}") from exc
        if self.transform is not None:
            image = self.transform(image)
        label = int(row[self.label_column])
        if not 0 <= label < self.num_classes:
            raise ValueError(f"Label {label} at row {idx} is outside [0, {self.num_classes - 1}]")
        return image, torch.tensor(label, dtype=torch.long)
