"""Pixel-space transformation helpers."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


PIXEL_MODE_CHOICES = ("shared", "independent")


def build_pixel_transform(
    data: np.ndarray,
    pixel_mode: str = "independent",
    pixel_max_span: float = 1000.0,
    pixel_x_span: float = 1000.0,
    pixel_y_span: float = 1000.0,
) -> Dict[str, float | str]:
    """Build metadata for mapping raw 2D coordinates into pixel space."""
    if pixel_mode not in PIXEL_MODE_CHOICES:
        raise ValueError(f"Unknown pixel mode: {pixel_mode}")
    if pixel_max_span <= 0 or pixel_x_span <= 0 or pixel_y_span <= 0:
        raise ValueError("Pixel spans must be positive.")

    x = data[:, 0]
    y = data[:, 1]
    x_min = float(x.min())
    x_max = float(x.max())
    y_min = float(y.min())
    y_max = float(y.max())
    x_span = float(x_max - x_min)
    y_span = float(y_max - y_min)

    if pixel_mode == "shared":
        base_span = max(x_span, y_span, 1.0)
        scale = pixel_max_span / base_span
        return {
            "mode": pixel_mode,
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
            "x_span": x_span,
            "y_span": y_span,
            "pixel_max_span": float(pixel_max_span),
            "pixel_x_span": float(x_span * scale),
            "pixel_y_span": float(y_span * scale),
            "x_scale_factor": float(scale),
            "y_scale_factor": float(scale),
        }

    x_den = x_span if x_span > 0 else 1.0
    y_den = y_span if y_span > 0 else 1.0
    return {
        "mode": pixel_mode,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "x_span": x_span,
        "y_span": y_span,
        "pixel_max_span": float(max(pixel_x_span, pixel_y_span)),
        "pixel_x_span": float(pixel_x_span),
        "pixel_y_span": float(pixel_y_span),
        "x_scale_factor": float(pixel_x_span / x_den),
        "y_scale_factor": float(pixel_y_span / y_den),
    }


def apply_pixel_transform(data: np.ndarray, transform: Dict[str, float | str]) -> np.ndarray:
    """Apply a stored pixel transform to 2D data."""
    scaled = np.empty_like(data, dtype=np.float64)
    scaled[:, 0] = (data[:, 0] - float(transform["x_min"])) * float(
        transform["x_scale_factor"]
    )
    scaled[:, 1] = (data[:, 1] - float(transform["y_min"])) * float(
        transform["y_scale_factor"]
    )
    return scaled


def scale_to_pixel_space(
    data: np.ndarray,
    pixel_mode: str = "independent",
    pixel_max_span: float = 1000.0,
    pixel_x_span: float = 1000.0,
    pixel_y_span: float = 1000.0,
) -> Tuple[np.ndarray, Dict[str, float | str]]:
    """Scale a raw 2D dataset into pixel space."""
    transform = build_pixel_transform(
        data=data,
        pixel_mode=pixel_mode,
        pixel_max_span=pixel_max_span,
        pixel_x_span=pixel_x_span,
        pixel_y_span=pixel_y_span,
    )
    return apply_pixel_transform(data, transform), transform

