"""Error checking and candidate selection."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .metrics import DensityAnalyzer, PROPERTY_CHOICES, PROPERTY_METRICS, StatisticsAnalyzer
from .models import StepResult
from .modification import data_scale, per_point_displacement_pct
from .topology import TopologyAnalyzer


def parse_weights(weight_args: Sequence[str] | None, properties: Sequence[str]) -> dict[str, float]:
    """Parse optional property weights. Defaults to equal weights."""
    selected = [name for name in PROPERTY_CHOICES if name in properties]
    if not selected:
        raise ValueError("At least one property must be selected.")
    if not weight_args:
        equal = 1.0 / len(selected)
        return {name: equal if name in selected else 0.0 for name in PROPERTY_CHOICES}

    weights = {name: 0.0 for name in PROPERTY_CHOICES}
    for item in weight_args:
        if "=" not in item:
            raise ValueError(f"Invalid weight specifier '{item}'. Use property=value.")
        name, value = item.split("=", 1)
        name = name.strip().lower()
        if name not in PROPERTY_CHOICES:
            raise ValueError(f"Unknown property weight '{name}'.")
        weights[name] = float(value)

    missing = [name for name in selected if weights[name] <= 0]
    if missing:
        raise ValueError("Missing positive weights for: " + ", ".join(missing))
    total = sum(weights[name] for name in selected)
    return {name: weights[name] / total if name in selected else 0.0 for name in PROPERTY_CHOICES}


def weighted_average(arrays_by_property: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    combined = np.zeros_like(next(iter(arrays_by_property.values())))
    total = 0.0
    for property_name, values in arrays_by_property.items():
        weight = weights.get(property_name, 0.0)
        if weight <= 0:
            continue
        combined += weight * values
        total += weight
    if total <= 0:
        raise ValueError("At least one property must have positive weight.")
    return combined / total


class ObjectiveScorer:
    """Score candidate frames against the original data."""

    def __init__(
        self,
        original_data: np.ndarray,
        properties: Sequence[str],
        property_weights: dict[str, float],
        grid_size: int,
    ) -> None:
        self.original_data = np.asarray(original_data, dtype=np.float64)
        self.properties = list(properties)
        self.property_weights = dict(property_weights)
        self.scale = data_scale(self.original_data)
        self.x_range = (float(self.original_data[:, 0].min()), float(self.original_data[:, 0].max()))
        self.y_range = (float(self.original_data[:, 1].min()), float(self.original_data[:, 1].max()))
        self.active_metrics: list[str] = []
        for property_name in self.properties:
            self.active_metrics.extend(PROPERTY_METRICS[property_name])

        self.stats = StatisticsAnalyzer()
        self.density = DensityAnalyzer(grid_size)
        self.topology = TopologyAnalyzer(max_dimension=1)
        self.ref_stats = self.stats.compute(self.original_data) if "statistics" in self.properties else None
        self.ref_diagram = (
            self.topology.compute_persistent_diagram(self.original_data)
            if "topology" in self.properties
            else None
        )
        self.ref_density = (
            self.density.compute(self.original_data, self.x_range, self.y_range)
            if "density" in self.properties
            else None
        )

    def compute_metrics(self, candidate: np.ndarray) -> dict[str, float]:
        metrics: dict[str, float] = {}
        candidate = np.asarray(candidate, dtype=np.float64)

        if "statistics" in self.properties:
            assert self.ref_stats is not None
            candidate_stats = self.stats.compute(candidate)
            metrics.update(
                {
                    "stat_mean_x": abs(self.ref_stats.x_mean - candidate_stats.x_mean),
                    "stat_mean_y": abs(self.ref_stats.y_mean - candidate_stats.y_mean),
                    "stat_std_x": abs(self.ref_stats.x_std - candidate_stats.x_std),
                    "stat_std_y": abs(self.ref_stats.y_std - candidate_stats.y_std),
                    "stat_corr": abs(self.ref_stats.correlation - candidate_stats.correlation),
                }
            )

        if "topology" in self.properties:
            assert self.ref_diagram is not None
            candidate_diagram = self.topology.compute_persistent_diagram(candidate)
            metrics.update(
                {
                    "topo_bottleneck_h0": self.topology.calculate_bottleneck_distance(
                        self.ref_diagram, candidate_diagram, dimension=0
                    ),
                    "topo_bottleneck_h1": self.topology.calculate_bottleneck_distance(
                        self.ref_diagram, candidate_diagram, dimension=1
                    ),
                }
            )

        if "density" in self.properties:
            assert self.ref_density is not None
            candidate_density = self.density.compute(candidate, self.x_range, self.y_range)
            metrics.update(
                {
                    "density_l2": self.density.distance(self.ref_density, candidate_density, "l2"),
                    "density_linf": self.density.distance(self.ref_density, candidate_density, "linf"),
                }
            )
        return metrics

    def score_candidates(
        self,
        candidates: Sequence[np.ndarray],
        aggregation: str,
        step_num: int,
        step_size_pct: float,
        target_pct_override: float | None = None,
        step_label_override: int | None = None,
    ) -> StepResult:
        metrics_list = [self.compute_metrics(candidate) for candidate in candidates]
        displacements_pct = [
            per_point_displacement_pct(candidate, self.original_data, self.scale)
            for candidate in candidates
        ]
        raw_arrays = {
            metric_name: np.array(
                [metrics[metric_name] for metrics in metrics_list], dtype=np.float64
            )
            for metric_name in self.active_metrics
        }
        normalized_arrays: dict[str, np.ndarray] = {}
        for metric_name, values in raw_arrays.items():
            lo = float(values.min())
            hi = float(values.max())
            normalized_arrays[metric_name] = (
                np.zeros(len(values), dtype=np.float64)
                if hi - lo < 1e-12
                else (values - lo) / (hi - lo)
            )

        property_scores_mean: dict[str, np.ndarray] = {}
        property_scores_worst: dict[str, np.ndarray] = {}
        for property_name in self.properties:
            stacked = np.vstack(
                [normalized_arrays[metric_name] for metric_name in PROPERTY_METRICS[property_name]]
            )
            property_scores_mean[property_name] = np.mean(stacked, axis=0)
            property_scores_worst[property_name] = np.max(stacked, axis=0)

        final_mean_scores = weighted_average(property_scores_mean, self.property_weights)
        final_worst_scores = weighted_average(property_scores_worst, self.property_weights)
        selected_scores = final_mean_scores if aggregation == "mean" else final_worst_scores
        best_idx = int(np.argmin(selected_scores))
        best_displacement = displacements_pct[best_idx]
        target_pct = float(target_pct_override) if target_pct_override is not None else step_num * step_size_pct
        threshold_pct = 0.5 * target_pct
        stored_step = int(step_label_override) if step_label_override is not None else step_num

        return StepResult(
            step=stored_step,
            target_pct=target_pct,
            selected_score=float(selected_scores[best_idx]),
            final_mean_score=float(final_mean_scores[best_idx]),
            final_worst_score=float(final_worst_scores[best_idx]),
            mean_displacement_pct=float(best_displacement.mean()),
            min_displacement_pct=float(best_displacement.min()),
            median_displacement_pct=float(np.median(best_displacement)),
            max_displacement_pct=float(best_displacement.max()),
            threshold_pct=float(threshold_pct),
            n_below_threshold=int(np.sum(best_displacement < threshold_pct)),
            data=np.asarray(candidates[best_idx], dtype=np.float64),
            metrics_raw={name: float(raw_arrays[name][best_idx]) for name in self.active_metrics},
            metrics_normalized={
                name: float(normalized_arrays[name][best_idx]) for name in self.active_metrics
            },
            property_scores_mean={
                name: float(property_scores_mean[name][best_idx]) for name in self.properties
            },
            property_scores_worst={
                name: float(property_scores_worst[name][best_idx]) for name in self.properties
            },
        )

