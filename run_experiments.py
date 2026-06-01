#!/usr/bin/env python3
"""Run PlotPreserve supplementary privacy-motivated perturbation experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from plotpreserve.data import DEFAULT_DATASETS, resolve_dataset_paths
from plotpreserve.experiment import (
    AGGREGATIONS,
    WORKFLOWS,
    existing_run_summary_row,
    iter_grid,
    run_outputs_complete,
    run_single,
    run_summary_row,
)
from plotpreserve.metrics import OBJECTIVE_PRESETS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate property-preserving scatterplot perturbation results. "
            "Defaults reproduce the balanced TVCG supplementary experiment grid."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("datasets"),
        help="Folder containing Garch.csv, HC.csv, and iris.csv.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DEFAULT_DATASETS),
        default=list(DEFAULT_DATASETS),
        help="Datasets to run.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        type=float,
        default=[5.0, 10.0, 15.0],
        help="Target displacement percentages.",
    )
    parser.add_argument(
        "--objectives",
        nargs="+",
        choices=list(OBJECTIVE_PRESETS),
        default=list(OBJECTIVE_PRESETS),
        help="Preservation objectives to evaluate.",
    )
    parser.add_argument(
        "--workflows",
        nargs="+",
        choices=list(WORKFLOWS),
        default=list(WORKFLOWS),
        help="Perturbation workflows.",
    )
    parser.add_argument(
        "--aggregations",
        nargs="+",
        choices=list(AGGREGATIONS),
        default=list(AGGREGATIONS),
        help="Candidate score aggregation modes.",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=20,
        help="Candidate frames per adaptive/direct-jump step.",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=0.5,
        help="Incremental displacement step size in percent.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=20,
        help="Density grid size.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used independently for each run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Output folder for csv/ and figures/.",
    )
    parser.add_argument(
        "--pixel-mode",
        choices=["independent", "shared"],
        default="independent",
        help="Pixel-space transform mode.",
    )
    parser.add_argument("--pixel-x-scale", type=float, default=1000.0)
    parser.add_argument("--pixel-y-scale", type=float, default=1000.0)
    parser.add_argument("--pixel-max-span", type=float, default=1000.0)
    parser.add_argument(
        "--weights",
        nargs="*",
        default=None,
        metavar="PROPERTY=WEIGHT",
        help="Optional weights for selected properties, e.g. topology=1 statistics=2.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Generate CSV outputs only.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate runs even when their expected output files already exist.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.candidates <= 0:
        raise ValueError("--candidates must be positive.")
    if args.step_size <= 0:
        raise ValueError("--step-size must be positive.")
    if args.grid_size <= 0:
        raise ValueError("--grid-size must be positive.")
    if args.pixel_x_scale <= 0 or args.pixel_y_scale <= 0 or args.pixel_max_span <= 0:
        raise ValueError("Pixel-scale parameters must be positive.")


def main() -> None:
    args = parse_args()
    validate_args(args)
    dataset_paths = resolve_dataset_paths(args.dataset_dir, args.datasets)
    runs = list(
        iter_grid(
            datasets=dataset_paths,
            targets=args.targets,
            aggregations=args.aggregations,
            workflows=args.workflows,
            objectives=args.objectives,
        )
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running {len(runs)} experiment(s). Output: {args.output_dir}", flush=True)

    summary_rows = []
    for idx, (dataset_path, target, aggregation, workflow, objective) in enumerate(runs, start=1):
        make_figure = not args.no_figures
        print(
            f"[{idx}/{len(runs)}] {dataset_path.stem} | target={target:g}% | "
            f"aggregation={aggregation} | workflow={workflow} | objective={objective}",
            flush=True,
        )
        if not args.overwrite and run_outputs_complete(
            output_dir=args.output_dir,
            dataset_name=dataset_path.stem,
            target_pct=target,
            aggregation=aggregation,
            workflow=workflow,
            objective=objective,
            make_figure=make_figure,
        ):
            print("  skipped: completed outputs already exist", flush=True)
            summary_rows.append(
                existing_run_summary_row(
                    output_dir=args.output_dir,
                    dataset_name=dataset_path.stem,
                    target_pct=target,
                    aggregation=aggregation,
                    workflow=workflow,
                    objective=objective,
                    make_figure=make_figure,
                )
            )
            continue

        result = run_single(
            dataset_path=dataset_path,
            output_dir=args.output_dir,
            target_pct=target,
            aggregation=aggregation,
            workflow=workflow,
            objective=objective,
            candidates=args.candidates,
            step_size_pct=args.step_size,
            grid_size=args.grid_size,
            random_state=args.random_state,
            pixel_mode=args.pixel_mode,
            pixel_x_scale=args.pixel_x_scale,
            pixel_y_scale=args.pixel_y_scale,
            pixel_max_span=args.pixel_max_span,
            make_figure=make_figure,
            weight_args=args.weights,
            progress=True,
        )
        summary_rows.append(run_summary_row(result))

    summary_path = args.output_dir / "experiment_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Done. Wrote summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
