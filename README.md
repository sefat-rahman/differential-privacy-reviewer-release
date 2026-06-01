# Differential Privacy Reviewer Release

This repository contains the reviewer-facing dashboard and clean reproduction code for the PlotPreserve privacy-motivated scatterplot perturbation experiments.

## Reviewer Dashboard

The dashboard is served from `index.html` and is ready for GitHub Pages.

It shows precomputed results for:

- datasets: `iris`, `HC`, `Garch`
- target displacements: `5%`, `10%`, `15%`
- aggregation modes: `mean`, `worst`
- preservation objectives: `Structural`, `Statistics`, `Distributional`, `Combined`
- workflows: `Input`, `Adaptive`, `Direct Jump`, `Incremental Unguided`

Each dashboard view includes separate scatterplot, persistence diagram, distributional map, and summary-statistic panels. Scatterplots, persistence diagrams, and distributional maps are rendered in original data coordinates. The achieved displacement percentage follows the pixel-space displacement definition used by the perturbation experiments.

When published with GitHub Pages, the dashboard will be available at:

```text
https://sefat-rahman.github.io/differential-privacy-reviewer-release/
```

To preview locally, serve the repository over HTTP:

```bash
python -m http.server 8017
```

Then open:

```text
http://localhost:8017/
```

## Important Note on Privacy

The experiments perturb point positions in a setting motivated by differentially private scatterplots, but this implementation is not a formal epsilon-differential-privacy mechanism. It does not calibrate Laplace or Gaussian noise to a privacy budget. Instead, it evaluates property-preserving positional perturbation as an application of the PlotPreserve framework.

## Repository Contents

```text
differential-privacy-reviewer-release/
  index.html
  assets/
    app.js
    styles.css
    manifest.json
    visualizations/
  README.md
  requirements.txt
  run_experiments.py
  datasets/
    Garch.csv
    HC.csv
    iris.csv
  plotpreserve/
    data.py
    error_checking.py
    experiment.py
    metrics.py
    models.py
    modification.py
    pixel_space.py
    topology.py
    visualization.py
```

The `assets/visualizations/` folder contains the pre-rendered dashboard panels. The older combined comparison PNGs are intentionally omitted to keep this release focused.

## Install

From the repository root:

```bash
python -m pip install -r requirements.txt
```

## Reproduce the Experiment Outputs

Run the default experiment grid:

```bash
python run_experiments.py
```

By default, this runs:

- datasets: `iris`, `HC`, `Garch`
- target displacements: `5%`, `10%`, `15%`
- objectives: `topology`, `statistics`, `density`, `combined`
- workflows: `adaptive`, `direct_jump`, `incremental_unguided`
- aggregations: `mean`, `worst`
- candidates per guided/direct-jump step: `20`
- incremental step size: `0.5%`
- pixel space: independent `1000 x 1000`

The full default grid is computationally expensive, especially structural/topology-based runs on `Garch`. The script runs datasets in the order `iris`, `HC`, then `Garch`, and prints progress during each run.

The runner is resume-safe by default. If a variant has already produced its expected files, the script skips that variant on the next run. Use `--overwrite` to force regeneration.

Outputs are written to:

```text
outputs/
  csv/
  figures/
  experiment_summary.csv
```

## Example Runs

Run only the structural/topology objective for iris with 10 candidates:

```bash
python run_experiments.py --datasets iris --objectives topology --candidates 10
```

Run Garch and HC at 10% with 25 candidates, adaptive workflow only:

```bash
python run_experiments.py --datasets Garch HC --targets 10 --workflows adaptive --candidates 25
```

Generate CSVs only, without figures:

```bash
python run_experiments.py --no-figures
```

Force regeneration even when outputs already exist:

```bash
python run_experiments.py --overwrite
```

## Parameter Tokens

- `target_05pct` means a requested cumulative displacement target of `5%`.
- `target_10pct` means `10%`.
- `target_15pct` means `15%`.
- `aggregation_mean` means candidates are selected by the mean of the normalized active metrics.
- `aggregation_worst` means candidates are selected by the worst normalized active metric.
- `mode_adaptive` means guided incremental perturbation with candidate selection at each step.
- `mode_direct_jump` means one final-target perturbation followed by one candidate-selection step.
- `mode_incremental_unguided` means repeated random increments without error-guided candidate acceptance.
- `objective_topology`, `objective_statistics`, `objective_density`, and `objective_combined` correspond to reviewer-facing `Structural`, `Statistics`, `Distributional`, and `Combined`.
