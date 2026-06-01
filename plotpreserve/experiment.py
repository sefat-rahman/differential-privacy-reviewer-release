"""Experiment orchestration for the clean supplementary codebase."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .data import load_points, save_points
from .error_checking import ObjectiveScorer, parse_weights
from .metrics import OBJECTIVE_PRESETS, family_summary_from_raw
from .models import RunResult, StepResult
from .modification import (
    PerturbationEngine,
    compute_step_magnitudes_pct,
    data_scale,
    per_point_displacement_pct,
    validate_target,
)
from .pixel_space import scale_to_pixel_space
from .visualization import write_comparison_figure


WORKFLOWS = ("adaptive", "direct_jump", "incremental_unguided")
AGGREGATIONS = ("mean", "worst")


def pct_token(value: float) -> str:
    return f"{int(value):02d}pct" if float(value).is_integer() else f"{value:g}pct".replace(".", "p")


def workflow_token(workflow: str) -> str:
    return workflow


def iter_grid(
    datasets: Sequence[Path],
    targets: Sequence[float],
    aggregations: Sequence[str],
    workflows: Sequence[str],
    objectives: Sequence[str],
) -> Iterable[tuple[Path, float, str, str, str]]:
    for dataset_path in datasets:
        for target in targets:
            for aggregation in aggregations:
                for workflow in workflows:
                    for objective in objectives:
                        yield dataset_path, float(target), aggregation, workflow, objective


def make_csv_dir(
    output_dir: Path,
    dataset_name: str,
    target_pct: float,
    aggregation: str,
    workflow: str,
    objective: str,
) -> Path:
    return (
        output_dir
        / "csv"
        / dataset_name
        / f"target_{pct_token(target_pct)}"
        / f"aggregation_{aggregation}"
        / f"mode_{workflow_token(workflow)}"
        / f"objective_{objective}"
    )


def make_figure_path(
    output_dir: Path,
    dataset_name: str,
    target_pct: float,
    aggregation: str,
    workflow: str,
    objective: str,
) -> Path:
    filename = (
        f"{dataset_name}"
        f"__target_{pct_token(target_pct)}"
        f"__aggregation_{aggregation}"
        f"__mode_{workflow_token(workflow)}"
        f"__objective_{objective}.png"
    )
    return output_dir / "figures" / dataset_name / filename


def required_output_paths(
    output_dir: Path,
    dataset_name: str,
    target_pct: float,
    aggregation: str,
    workflow: str,
    objective: str,
    make_figure: bool,
) -> list[Path]:
    """Return the files that mark one run as complete."""
    csv_dir = make_csv_dir(output_dir, dataset_name, target_pct, aggregation, workflow, objective)
    paths = [
        csv_dir / f"{dataset_name}_original_pixel.csv",
        csv_dir / f"{dataset_name}_final.csv",
        csv_dir / "step_summary.csv",
    ]
    if make_figure:
        paths.append(make_figure_path(output_dir, dataset_name, target_pct, aggregation, workflow, objective))
    return paths


def run_outputs_complete(
    output_dir: Path,
    dataset_name: str,
    target_pct: float,
    aggregation: str,
    workflow: str,
    objective: str,
    make_figure: bool,
) -> bool:
    """Return True if all expected output files for a run already exist."""
    return all(
        path.is_file() and path.stat().st_size > 0
        for path in required_output_paths(
            output_dir,
            dataset_name,
            target_pct,
            aggregation,
            workflow,
            objective,
            make_figure,
        )
    )


def existing_run_summary_row(
    output_dir: Path,
    dataset_name: str,
    target_pct: float,
    aggregation: str,
    workflow: str,
    objective: str,
    make_figure: bool,
) -> dict[str, object]:
    """Reconstruct the experiment-summary row for a skipped completed run."""
    csv_dir = make_csv_dir(output_dir, dataset_name, target_pct, aggregation, workflow, objective)
    step_summary_path = csv_dir / "step_summary.csv"
    step_summary = pd.read_csv(step_summary_path)
    if step_summary.empty:
        raise ValueError(f"Cannot summarize empty step summary: {step_summary_path}")

    final = step_summary.tail(1).iloc[0]
    raw_metrics = {
        column.removeprefix("raw_"): float(final[column])
        for column in step_summary.columns
        if column.startswith("raw_") and pd.notna(final[column])
    }
    figure_path = make_figure_path(output_dir, dataset_name, target_pct, aggregation, workflow, objective)
    row: dict[str, object] = {
        "dataset": dataset_name,
        "target_pct": target_pct,
        "aggregation": aggregation,
        "workflow": workflow,
        "objective": objective,
        "achieved_mean_displacement_pct": float(final["mean_displacement_pct"]),
        "achieved_ratio": float(final["mean_displacement_pct"]) / target_pct,
        "csv_dir": str(csv_dir),
        "figure_path": str(figure_path) if make_figure and figure_path.is_file() else "",
    }
    for key, value in family_summary_from_raw(raw_metrics).items():
        row[key] = value
    for key, value in raw_metrics.items():
        row[f"raw_{key}"] = value
    return row


def make_unguided_step_result(
    step_num: int,
    target_pct: float,
    data: np.ndarray,
    original_data: np.ndarray,
    scale: float,
    properties: Sequence[str],
    active_metrics: Sequence[str],
    metrics_raw: dict[str, float] | None = None,
) -> StepResult:
    displacement_pct = per_point_displacement_pct(data, original_data, scale)
    threshold_pct = 0.5 * target_pct
    return StepResult(
        step=step_num,
        target_pct=float(target_pct),
        selected_score=np.nan,
        final_mean_score=np.nan,
        final_worst_score=np.nan,
        mean_displacement_pct=float(displacement_pct.mean()),
        min_displacement_pct=float(displacement_pct.min()),
        median_displacement_pct=float(np.median(displacement_pct)),
        max_displacement_pct=float(displacement_pct.max()),
        threshold_pct=float(threshold_pct),
        n_below_threshold=int(np.sum(displacement_pct < threshold_pct)),
        data=np.asarray(data, dtype=np.float64),
        metrics_raw=dict(metrics_raw or {}),
        metrics_normalized={metric_name: np.nan for metric_name in active_metrics},
        property_scores_mean={property_name: np.nan for property_name in properties},
        property_scores_worst={property_name: np.nan for property_name in properties},
    )


def step_summary_rows(history: Sequence[StepResult]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for step in history:
        row: dict[str, float] = {
            "step": step.step,
            "target_pct": step.target_pct,
            "selected_score": step.selected_score,
            "final_mean_score": step.final_mean_score,
            "final_worst_score": step.final_worst_score,
            "mean_displacement_pct": step.mean_displacement_pct,
            "min_displacement_pct": step.min_displacement_pct,
            "median_displacement_pct": step.median_displacement_pct,
            "max_displacement_pct": step.max_displacement_pct,
            "threshold_pct": step.threshold_pct,
            "n_below_threshold": step.n_below_threshold,
        }
        for name, value in step.property_scores_mean.items():
            row[f"{name}_mean_score"] = value
        for name, value in step.property_scores_worst.items():
            row[f"{name}_worst_score"] = value
        for name, value in step.metrics_raw.items():
            row[f"raw_{name}"] = value
        for name, value in step.metrics_normalized.items():
            row[f"norm_{name}"] = value
        rows.append(row)
    return rows


def run_summary_row(result: RunResult) -> dict[str, object]:
    final = result.final_step
    row: dict[str, object] = {
        "dataset": result.dataset,
        "target_pct": result.target_pct,
        "aggregation": result.aggregation,
        "workflow": result.workflow,
        "objective": result.objective,
        "achieved_mean_displacement_pct": final.mean_displacement_pct,
        "achieved_ratio": final.mean_displacement_pct / result.target_pct,
        "csv_dir": str(result.csv_dir),
        "figure_path": str(result.figure_path) if result.figure_path else "",
    }
    for key, value in family_summary_from_raw(final.metrics_raw).items():
        row[key] = value
    for key, value in final.metrics_raw.items():
        row[f"raw_{key}"] = value
    return row


def run_single(
    dataset_path: Path,
    output_dir: Path,
    target_pct: float,
    aggregation: str,
    workflow: str,
    objective: str,
    candidates: int,
    step_size_pct: float,
    grid_size: int,
    random_state: int,
    pixel_mode: str,
    pixel_x_scale: float,
    pixel_y_scale: float,
    pixel_max_span: float,
    make_figure: bool,
    weight_args: Sequence[str] | None = None,
    progress: bool = True,
) -> RunResult:
    dataset_name = dataset_path.stem
    properties = list(OBJECTIVE_PRESETS[objective])
    weights = parse_weights(weight_args, properties)
    requested_steps = validate_target(target_pct, step_size_pct)
    n_steps = 1 if workflow == "direct_jump" else requested_steps
    csv_dir = make_csv_dir(output_dir, dataset_name, target_pct, aggregation, workflow, objective)

    raw_data = load_points(dataset_path)
    original_data, _transform = scale_to_pixel_space(
        raw_data,
        pixel_mode=pixel_mode,
        pixel_x_span=pixel_x_scale,
        pixel_y_span=pixel_y_scale,
        pixel_max_span=pixel_max_span,
    )
    save_points(original_data, csv_dir / f"{dataset_name}_original_pixel.csv")
    if progress:
        print(
            f"  loaded {len(original_data)} points; steps={n_steps}; "
            f"candidates={candidates}; csv={csv_dir}",
            flush=True,
        )

    scorer = ObjectiveScorer(original_data, properties, weights, grid_size)
    engine = PerturbationEngine(random_state=random_state)
    magnitude_rng = np.random.RandomState(random_state)
    current_data = np.asarray(original_data, dtype=np.float64)
    history: list[StepResult] = []

    if workflow == "adaptive":
        for step_num in range(1, n_steps + 1):
            magnitudes_pct = compute_step_magnitudes_pct(
                current_data=current_data,
                original_data=original_data,
                step_num=step_num,
                step_size_pct=step_size_pct,
                scale=scorer.scale,
                adaptive=True,
                rng=magnitude_rng,
            )
            magnitudes = magnitudes_pct / 100.0 * scorer.scale
            candidate_data = [engine.apply(current_data, magnitudes) for _ in range(candidates)]
            selected = scorer.score_candidates(
                candidate_data,
                aggregation=aggregation,
                step_num=step_num,
                step_size_pct=step_size_pct,
            )
            current_data = selected.data.copy()
            history.append(selected)
            if progress:
                print(
                    f"  step {step_num}/{n_steps}: "
                    f"achieved={selected.mean_displacement_pct:.3f}% "
                    f"score={selected.selected_score:.4f}",
                    flush=True,
                )

    elif workflow == "direct_jump":
        magnitudes = np.full(len(current_data), target_pct / 100.0 * scorer.scale, dtype=np.float64)
        candidate_data = [engine.apply(current_data, magnitudes) for _ in range(candidates)]
        selected = scorer.score_candidates(
            candidate_data,
            aggregation=aggregation,
            step_num=1,
            step_size_pct=step_size_pct,
            target_pct_override=target_pct,
            step_label_override=1,
        )
        current_data = selected.data.copy()
        history.append(selected)
        if progress:
            print(
                f"  direct jump: achieved={selected.mean_displacement_pct:.3f}% "
                f"score={selected.selected_score:.4f}",
                flush=True,
            )

    elif workflow == "incremental_unguided":
        scale = data_scale(original_data)
        for step_num in range(1, n_steps + 1):
            magnitudes = np.full(len(current_data), step_size_pct / 100.0 * scale, dtype=np.float64)
            current_data = engine.apply(current_data, magnitudes)
            metrics = scorer.compute_metrics(current_data) if step_num == n_steps else None
            history.append(
                make_unguided_step_result(
                    step_num=step_num,
                    target_pct=step_num * step_size_pct,
                    data=current_data,
                    original_data=original_data,
                    scale=scorer.scale,
                    properties=properties,
                    active_metrics=scorer.active_metrics,
                    metrics_raw=metrics,
                )
            )
            if progress:
                print(
                    f"  step {step_num}/{n_steps}: "
                    f"achieved={history[-1].mean_displacement_pct:.3f}% "
                    "unguided",
                    flush=True,
                )
    else:
        raise ValueError(f"Unknown workflow: {workflow}")

    save_points(history[-1].data, csv_dir / f"{dataset_name}_final.csv")
    pd.DataFrame(step_summary_rows(history)).to_csv(csv_dir / "step_summary.csv", index=False)
    if progress:
        print(f"  wrote CSV outputs: {csv_dir}", flush=True)

    figure_path = None
    if make_figure:
        figure_path = make_figure_path(output_dir, dataset_name, target_pct, aggregation, workflow, objective)
        if progress:
            print(f"  writing figure: {figure_path}", flush=True)
        write_comparison_figure(
            original_data=original_data,
            final_data=history[-1].data,
            dataset_name=dataset_name,
            target_pct=target_pct,
            aggregation=aggregation,
            workflow=workflow,
            objective=objective,
            grid_size=grid_size,
            output_path=figure_path,
        )
        if progress:
            print(f"  wrote figure: {figure_path}", flush=True)

    return RunResult(
        dataset=dataset_name,
        target_pct=target_pct,
        aggregation=aggregation,
        workflow=workflow,
        objective=objective,
        csv_dir=csv_dir,
        figure_path=figure_path,
        final_step=history[-1],
        active_metrics=list(scorer.active_metrics),
    )
