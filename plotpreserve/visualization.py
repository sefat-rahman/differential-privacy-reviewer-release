"""Final comparison visualization for supplementary experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import DensityAnalyzer, StatisticsAnalyzer
from .models import PersistentDiagram
from .topology import TopologyAnalyzer


INPUT_COLOR = "#2563EB"
DIRECT_JUMP_COLOR = "#D62728"
INCREMENTAL_UNGUIDED_COLOR = "#E69F00"
ADAPTIVE_COLOR = "#009E73"
PD_COLOR = "#2563EB"

WORKFLOW_LABELS = {
    "adaptive": "Adaptive",
    "direct_jump": "Direct Jump",
    "incremental_unguided": "Incremental Unguided",
}
WORKFLOW_COLORS = {
    "adaptive": ADAPTIVE_COLOR,
    "direct_jump": DIRECT_JUMP_COLOR,
    "incremental_unguided": INCREMENTAL_UNGUIDED_COLOR,
}


def workflow_label(workflow: str) -> str:
    return WORKFLOW_LABELS[workflow]


def objective_label(objective: str) -> str:
    return {
        "topology": "Topology",
        "statistics": "Statistics",
        "density": "Density",
        "combined": "Combined",
    }[objective]


def _finite(diagram: np.ndarray) -> np.ndarray:
    if diagram.size == 0:
        return np.empty((0, 2))
    return diagram[diagram[:, 1] < np.inf]


def _draw_diagram(ax: plt.Axes, diagram: PersistentDiagram, title: str) -> None:
    h0 = _finite(diagram.h0)
    h1 = _finite(diagram.h1)
    max_value = 1.0
    if len(h0):
        ax.scatter(h0[:, 0], h0[:, 1], s=18, alpha=0.65, color=PD_COLOR, label=f"H0 ({len(h0)})")
        max_value = max(max_value, float(np.max(h0[:, 1])))
    if len(h1):
        ax.scatter(
            h1[:, 0],
            h1[:, 1],
            s=30,
            alpha=0.75,
            marker="^",
            facecolors="none",
            edgecolors=PD_COLOR,
            label=f"H1 ({len(h1)})",
        )
        max_value = max(max_value, float(np.max(h1[:, 1])))
    ax.plot([0, max_value], [0, max_value], color="#6B7280", linestyle="--", linewidth=1.2)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Birth")
    ax.set_ylabel("Death")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left")


def write_comparison_figure(
    original_data: np.ndarray,
    final_data: np.ndarray,
    dataset_name: str,
    target_pct: float,
    aggregation: str,
    workflow: str,
    objective: str,
    grid_size: int,
    output_path: Path,
) -> None:
    """Write a compact final comparison figure."""
    stats = StatisticsAnalyzer()
    density = DensityAnalyzer(grid_size)
    topology = TopologyAnalyzer(max_dimension=1)
    original_stats = stats.compute(original_data)
    final_stats = stats.compute(final_data)
    x_range = (float(original_data[:, 0].min()), float(original_data[:, 0].max()))
    y_range = (float(original_data[:, 1].min()), float(original_data[:, 1].max()))
    original_density = density.compute(original_data, x_range, y_range)
    final_density = density.compute(final_data, x_range, y_range)
    original_diagram = topology.compute_persistent_diagram(original_data)
    final_diagram = topology.compute_persistent_diagram(final_data)
    bottleneck_h0 = topology.calculate_bottleneck_distance(original_diagram, final_diagram, 0)
    bottleneck_h1 = topology.calculate_bottleneck_distance(original_diagram, final_diagram, 1)

    final_color = WORKFLOW_COLORS[workflow]
    displacements = np.linalg.norm(final_data - original_data, axis=1)

    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    ax = axes.ravel()

    ax[0].scatter(original_data[:, 0], original_data[:, 1], s=16, alpha=0.65, color=INPUT_COLOR)
    ax[0].set_title("Input Data", fontweight="bold")
    ax[0].set_xlabel("X")
    ax[0].set_ylabel("Y")
    ax[0].grid(True, alpha=0.25)
    ax[0].text(
        0.02,
        0.98,
        f"Mean: ({original_stats.x_mean:.2f}, {original_stats.y_mean:.2f})\n"
        f"Std: ({original_stats.x_std:.2f}, {original_stats.y_std:.2f})\n"
        f"Corr: {original_stats.correlation:.3f}",
        transform=ax[0].transAxes,
        va="top",
        bbox=dict(boxstyle="round", facecolor="#DBEAFE", alpha=0.75),
    )

    _draw_diagram(ax[1], original_diagram, "Input Persistence Diagram")

    im0 = ax[2].imshow(original_density.T, cmap="Blues", origin="lower", aspect="auto")
    ax[2].set_title("Input Density Map", fontweight="bold")
    ax[2].set_xlabel("X Grid")
    ax[2].set_ylabel("Y Grid")
    fig.colorbar(im0, ax=ax[2], fraction=0.046, pad=0.04)

    ax[3].scatter(final_data[:, 0], final_data[:, 1], s=16, alpha=0.65, color=final_color)
    ax[3].set_title("Final Perturbed Data", fontweight="bold")
    ax[3].set_xlabel("X")
    ax[3].set_ylabel("Y")
    ax[3].grid(True, alpha=0.25)
    ax[3].text(
        0.02,
        0.98,
        f"Mean: ({final_stats.x_mean:.2f}, {final_stats.y_mean:.2f})\n"
        f"Std: ({final_stats.x_std:.2f}, {final_stats.y_std:.2f})\n"
        f"Corr: {final_stats.correlation:.3f}",
        transform=ax[3].transAxes,
        va="top",
        bbox=dict(boxstyle="round", facecolor="#ECFDF5", alpha=0.75),
    )

    _draw_diagram(ax[4], final_diagram, "Final Persistence Diagram")

    cmap = "Greens" if workflow == "adaptive" else "Oranges" if workflow == "incremental_unguided" else "Reds"
    im1 = ax[5].imshow(final_density.T, cmap=cmap, origin="lower", aspect="auto")
    ax[5].set_title("Final Density Map", fontweight="bold")
    ax[5].set_xlabel("X Grid")
    ax[5].set_ylabel("Y Grid")
    fig.colorbar(im1, ax=ax[5], fraction=0.046, pad=0.04)

    ax[6].scatter(original_data[:, 0], original_data[:, 1], s=12, alpha=0.45, color=INPUT_COLOR, label="Input")
    ax[6].scatter(final_data[:, 0], final_data[:, 1], s=12, alpha=0.55, color=final_color, label=workflow_label(workflow))
    step = max(1, len(original_data) // min(len(original_data), 250))
    for idx in range(0, len(original_data), step):
        ax[6].plot(
            [original_data[idx, 0], final_data[idx, 0]],
            [original_data[idx, 1], final_data[idx, 1]],
            color="#6B7280",
            alpha=0.25,
            linewidth=0.6,
        )
    ax[6].set_title("Displacement Visualization", fontweight="bold")
    ax[6].set_xlabel("X")
    ax[6].set_ylabel("Y")
    ax[6].grid(True, alpha=0.25)
    ax[6].legend()

    ax[7].axis("off")
    density_l2 = density.distance(original_density, final_density, "l2")
    density_linf = density.distance(original_density, final_density, "linf")
    stat_text = (
        "Statistical Changes:\n\n"
        f"X Mean: {final_stats.x_mean - original_stats.x_mean:+.3f}\n"
        f"Y Mean: {final_stats.y_mean - original_stats.y_mean:+.3f}\n"
        f"X Std: {final_stats.x_std - original_stats.x_std:+.3f}\n"
        f"Y Std: {final_stats.y_std - original_stats.y_std:+.3f}\n"
        f"Correlation: {final_stats.correlation - original_stats.correlation:+.4f}\n\n"
        "Topological Distances:\n\n"
        f"Bottleneck H0: {bottleneck_h0:.6f}\n"
        f"Bottleneck H1: {bottleneck_h1:.6f}\n\n"
        "Density Distances:\n\n"
        f"L2: {density_l2:.4f}\n"
        f"Linf: {density_linf:.4f}"
    )
    ax[7].text(
        0.04,
        0.96,
        stat_text,
        transform=ax[7].transAxes,
        va="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="#F9FAFB", edgecolor="#D1D5DB"),
    )
    ax[7].set_title("Quantitative Comparison", fontweight="bold")

    ax[8].axis("off")
    disp_text = (
        "Displacement Statistics:\n\n"
        f"Mean: {float(np.mean(displacements)):.4f}\n"
        f"Max: {float(np.max(displacements)):.4f}\n"
        f"Min: {float(np.min(displacements)):.4f}\n"
        f"Std: {float(np.std(displacements)):.4f}\n"
        f"Total: {float(np.sum(displacements)):.2f}\n\n"
        f"Points moved: {int(np.sum(displacements > 0.001))}\n"
        f"Avg distance: {float(np.mean(displacements[displacements > 0.001])):.4f}"
    )
    ax[8].text(
        0.04,
        0.96,
        disp_text,
        transform=ax[8].transAxes,
        va="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="#F9FAFB", edgecolor="#D1D5DB"),
    )
    ax[8].set_title("Displacement Analysis", fontweight="bold")

    title = (
        "Original vs Final Perturbed Data (Pixel Space)|"
        f"Dataset:{dataset_name}|Target:{target_pct:g}%|"
        f"Aggregation:{aggregation}|Mode: {workflow_label(workflow)}"
    )
    subtitle = f"Preservation Objective: {objective_label(objective)}"
    fig.suptitle(f"{title}\n{subtitle}", fontsize=16, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

