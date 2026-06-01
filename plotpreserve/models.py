"""Small data models used by the supplementary implementation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np


@dataclass
class StatisticalProperties:
    x_mean: float
    y_mean: float
    x_std: float
    y_std: float
    correlation: float


@dataclass
class PersistentDiagram:
    h0: np.ndarray
    h1: np.ndarray


@dataclass
class StepResult:
    step: int
    target_pct: float
    selected_score: float
    final_mean_score: float
    final_worst_score: float
    mean_displacement_pct: float
    min_displacement_pct: float
    median_displacement_pct: float
    max_displacement_pct: float
    threshold_pct: float
    n_below_threshold: int
    data: np.ndarray
    metrics_raw: Dict[str, float]
    metrics_normalized: Dict[str, float]
    property_scores_mean: Dict[str, float]
    property_scores_worst: Dict[str, float]


@dataclass
class RunResult:
    dataset: str
    target_pct: float
    aggregation: str
    workflow: str
    objective: str
    csv_dir: Path
    figure_path: Path | None
    final_step: StepResult
    active_metrics: List[str]

