"""Data modification operators for privacy-motivated perturbation."""

from __future__ import annotations

import numpy as np


class PerturbationEngine:
    """Apply per-point perturbation magnitudes in uniformly random directions."""

    def __init__(self, random_state: int = 42) -> None:
        self.rng = np.random.RandomState(random_state)

    def random_unit_directions(self, n_points: int) -> np.ndarray:
        angles = self.rng.uniform(0.0, 2.0 * np.pi, size=n_points)
        return np.column_stack([np.cos(angles), np.sin(angles)])

    def apply(self, data: np.ndarray, magnitudes: np.ndarray) -> np.ndarray:
        directions = self.random_unit_directions(len(data))
        return np.asarray(data, dtype=np.float64) + directions * magnitudes[:, np.newaxis]


def data_scale(data: np.ndarray) -> float:
    """Use the smaller pixel span as the displacement scale."""
    x_span = float(np.max(data[:, 0]) - np.min(data[:, 0]))
    y_span = float(np.max(data[:, 1]) - np.min(data[:, 1]))
    return min(x_span, y_span)


def validate_target(target_pct: float, step_size_pct: float) -> int:
    """Return the number of increments needed for a clean target."""
    n_steps = int(round(target_pct / step_size_pct))
    if n_steps <= 0:
        raise ValueError("Target displacement must be positive.")
    if abs(n_steps * step_size_pct - target_pct) > 1e-9:
        raise ValueError(
            f"Target {target_pct} is not an exact multiple of step size {step_size_pct}."
        )
    return n_steps


def per_point_displacement_pct(
    candidate: np.ndarray,
    original: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Return cumulative source-to-candidate displacement in percent units."""
    return np.linalg.norm(candidate - original, axis=1) / scale * 100.0


def compute_step_magnitudes_pct(
    current_data: np.ndarray,
    original_data: np.ndarray,
    step_num: int,
    step_size_pct: float,
    scale: float,
    adaptive: bool,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Compute next-step perturbation magnitudes as percentages of data scale."""
    n_points = len(current_data)
    if not adaptive:
        return np.full(n_points, step_size_pct, dtype=np.float64)

    desired_target = step_num * step_size_pct
    threshold = 0.5 * desired_target
    current_disp_pct = per_point_displacement_pct(current_data, original_data, scale)

    magnitudes_pct = np.full(n_points, step_size_pct, dtype=np.float64)
    for idx, displacement_pct in enumerate(current_disp_pct):
        if displacement_pct >= threshold:
            continue
        lower = max(step_size_pct, threshold - displacement_pct)
        upper = desired_target - displacement_pct
        magnitudes_pct[idx] = lower if upper <= lower else rng.uniform(lower, upper)

    return magnitudes_pct

