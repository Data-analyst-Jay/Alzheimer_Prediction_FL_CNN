"""Validate source Parquet files or CSV manifests without copying them."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image, UnidentifiedImageError

from src.data.parquet_dataset import image_bytes


def verify_image(entry) -> None:
    """Check image structure without decoding pixels or converting color mode."""
    if isinstance(entry, (str, Path)):
        with Image.open(entry) as image:
            image.verify()
        return

    with Image.open(io.BytesIO(image_bytes(entry))) as image:
        image.verify()


def validate_frame(df: pd.DataFrame, *, name: str, image_column: str, label_column: str,
                   num_classes: int, verify_images: bool) -> dict:
    missing = {image_column, label_column} - set(df.columns)
    if missing:
        raise ValueError(f"{name} source is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{name} source contains no rows")
    if df[label_column].isna().any():
        raise ValueError(f"{name} source contains null labels")
    labels = pd.to_numeric(df[label_column], errors="raise").astype(int)
    invalid = sorted(set(labels.unique()) - set(range(num_classes)))
    if invalid:
        raise ValueError(f"{name} source has labels outside 0..{num_classes - 1}: {invalid}")
    if verify_images:
        bad_rows = []
        for idx, entry in enumerate(df[image_column]):
            try:
                # verify() checks file integrity without full pixel decoding;
                # RGB conversion remains in the training dataset loader.
                verify_image(entry)
            except (TypeError, UnidentifiedImageError, OSError, ValueError):
                bad_rows.append(idx)
                if len(bad_rows) == 10:
                    break
        if bad_rows:
            raise ValueError(f"{name} source has unreadable images at row indices (first 10): {bad_rows}")
    return {"rows": len(df), "class_counts": labels.value_counts().sort_index().to_dict()}


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    return cfg["data"] if "data" in cfg else cfg


def read_source(source: Path) -> pd.DataFrame:
    """Read a Parquet dataset or CSV manifest (e.g. image_path,label)."""
    if not source.is_file():
        raise FileNotFoundError(f"Data source not found: {source}")
    suffix = source.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(source)
    if suffix == ".csv":
        frame = pd.read_csv(source)
        # Resolve relative image paths against the manifest's directory so
        # the manifest works regardless of Colab's current working directory.
        for column in ("image_path", "image"):
            if column in frame.columns:
                frame[column] = frame[column].map(
                    lambda value: str((source.parent / value).resolve())
                    if isinstance(value, str) and not Path(value).is_absolute()
                    else value
                )
        return frame
    raise ValueError(f"Unsupported source format {source.suffix!r}: {source}. Use .parquet or .csv.")


def ingest(config: dict) -> None:
    image_col, label_col = config.get("image_column", "image"), config.get("label_column", "label")
    n_classes = int(config.get("num_classes", 4))
    do_verify = bool(config.get("verify_images", True))
    # New configs may use train_source/test_source for either format. Existing
    # configs using train_parquet/test_parquet continue to work unchanged.
    train_value = config.get("train_source", config.get("train_parquet"))
    test_value = config.get("test_source", config.get("test_parquet"))
    if not train_value or not test_value:
        raise KeyError("Configure train_source/test_source (or legacy train_parquet/test_parquet).")
    train_source, test_source = Path(train_value), Path(test_value)
    for name, source in (("train", train_source), ("test", test_source)):
        frame = read_source(source)
        # Accept mixed schemas (for example train CSV image_path + test
        # Parquet image); validation reads sources only and writes no copies.
        source_image_col = image_col if image_col in frame.columns else next(
            (column for column in ("image_path", "image") if column in frame.columns),
            image_col,
        )
        stats = validate_frame(frame, name=name, image_column=source_image_col, label_column=label_col,
                               num_classes=n_classes, verify_images=do_verify)
        print(f"{name}: validation passed; rows={stats['rows']}; class counts={stats['class_counts']}; source={source}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    ingest(load_config(args.config))


if __name__ == "__main__":
    main()
