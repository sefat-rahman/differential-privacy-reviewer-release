"""Statistical, density, and metric definitions for error checking."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr

from .models import StatisticalProperties


PROPERTY_CHOICES = ("topology", "statistics", "density")
OBJECTIVE_PRESETS = {
    "topology": ("topology",),
    "statistics": ("statistics",),
    "density": ("density",),
    "combined": ("topology", "statistics", "density"),
}
PROPERTY_METRICS = {
    "topology": ("topo_bottleneck_h0", "topo_bottleneck_h1"),
    "statistics": (
        "stat_mean_x",
        "stat_mean_y",
        "stat_std_x",
        "stat_std_y",
        "stat_corr",
    ),
    "density": ("density_l2", "density_linf"),
}


class StatisticsAnalyzer:
    """Compute simple 2D scatterplot summary statistics."""

    def compute(self, data: np.ndarray) -> StatisticalProperties:
        data = np.asarray(data, dtype=np.float64)
        x = data[:, 0]
        y = data[:, 1]
        try:
            corr, _ = pearsonr(x, y)
            if np.isnan(corr):
                corr = 0.0
        except Exception:
            corr = 0.0
        return StatisticalProperties(
            x_mean=float(np.mean(x)),
            y_mean=float(np.mean(y)),
            x_std=float(np.std(x, ddof=1)),
            y_std=float(np.std(y, ddof=1)),
            correlation=float(corr),
        )


class DensityAnalyzer:
    """Compute and compare grid-density maps."""

    def __init__(self, grid_size: int = 20) -> None:
        self.grid_size = grid_size

    def compute(
        self,
        data: np.ndarray,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
    ) -> np.ndarray:
        x_edges = np.linspace(x_range[0], x_range[1], self.grid_size + 1)
        y_edges = np.linspace(y_range[0], y_range[1], self.grid_size + 1)
        density, _, _ = np.histogram2d(data[:, 0], data[:, 1], bins=[x_edges, y_edges])
        return density

    @staticmethod
    def distance(density1: np.ndarray, density2: np.ndarray, method: str) -> float:
        diff = density1 - density2
        if method == "l2":
            return float(np.sqrt(np.sum(diff**2)))
        if method == "linf":
            return float(np.max(np.abs(diff)))
        if method == "mae":
            return float(np.mean(np.abs(diff)))
        raise ValueError(f"Unknown density distance method: {method}")


def family_summary_from_raw(metrics: dict[str, float]) -> dict[str, float]:
    """Return compact family errors used by the paper table."""
    summary: dict[str, float] = {}
    if "topo_bottleneck_h0" in metrics and "topo_bottleneck_h1" in metrics:
        summary["structural_error"] = (
            metrics["topo_bottleneck_h0"] + metrics["topo_bottleneck_h1"]
        ) / 2.0
    stat_keys = ("stat_mean_x", "stat_mean_y", "stat_std_x", "stat_std_y", "stat_corr")
    if all(key in metrics for key in stat_keys):
        summary["statistical_error"] = float(np.mean([abs(metrics[key]) for key in stat_keys]))
    if "density_l2" in metrics and "density_linf" in metrics:
        summary["distribution_error"] = (metrics["density_l2"] + metrics["density_linf"]) / 2.0
    return summary

