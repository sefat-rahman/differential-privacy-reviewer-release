"""Dataset loading and CSV output helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_DATASETS = ("iris", "HC", "Garch")


def load_points(csv_path: Path) -> np.ndarray:
    """Load the first two numeric CSV columns as x/y point coordinates."""
    df = pd.read_csv(csv_path)
    if len(df.columns) == 0:
        raise ValueError(f"{csv_path} has no columns.")
    if df.columns[0] in {"Unnamed: 0", "index"}:
        df = df.drop(columns=df.columns[0])

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 2:
        raise ValueError(f"{csv_path} must contain at least two numeric columns.")

    points = df[numeric_cols[:2]].dropna().astype(np.float64).to_numpy()
    if len(points) == 0:
        raise ValueError(f"{csv_path} has no valid points after dropping NaN rows.")
    if points.shape[1] != 2:
        raise ValueError(f"Expected 2D points, got shape {points.shape}.")
    return points


def save_points(points: np.ndarray, csv_path: Path) -> None:
    """Write x/y point coordinates to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(points, columns=["x", "y"]).to_csv(csv_path, index=False)


def resolve_dataset_paths(dataset_dir: Path, dataset_names: list[str]) -> list[Path]:
    """Resolve clean dataset names such as Garch, HC, and iris to CSV paths."""
    paths: list[Path] = []
    for name in dataset_names:
        path = dataset_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing dataset CSV: {path}")
        paths.append(path)
    return paths
