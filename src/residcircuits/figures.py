"""Region figures from cached results: one config in, one figure plus its source data out.

    python -m residcircuits.figures <config.yaml> --out DIR

writes DIR/<config stem>.{png,pdf,csv}. A config with all 8 sizes draws the size curve (S5); every other config
draws the region grid.
"""

import argparse
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from residcircuits import stats
from residcircuits.config import Aggregation, Config, Dataset, Fdr, Resolution, load_config
from residcircuits.paths import load_paths
from residcircuits.plots import region_grid, size_curve
from residcircuits.plots.region_grid import Item
from residcircuits.plots.style import BLUE, DPI, GREY, ORANGE, task_styles
from residcircuits.registry import PERCENTS, TASKS
from residcircuits.stats import LANGLOC, RANDOM

TASK_MEAN = "task_mean"

_MOTH = [("IFGorb_Lana", "IFGorb"), ("IFG_Lana", "IFG"), ("MFG_Lana", "MFG"), ("AntTemp_Lana", "AntTemp"),
         ("PostTemp_Lana", "PostTemp"), ("SupPrecuneus_Lana", "Sup. precuneus"),
         ("MedialFrontal_Lana", "Medial frontal")]
_TUCKUTE = [("lang_LH_netw", "Language network"), ("lang_LH_IFGorb", "IFGorb"), ("lang_LH_IFG", "IFG"),
            ("lang_LH_MFG", "MFG"), ("lang_LH_AntTemp", "AntTemp"), ("lang_LH_PostTemp", "PostTemp")]


@dataclass(frozen=True)
class Layout:
    regions: list[tuple[str, str]]  # (region id, panel title); the first is the language network
    y_axis: object
    ylabel: str = "encoding r"
    figsize: tuple[float, float] = (6.3, 3.7)
    legend_y: tuple[float, float] = (1.05, .42)


LAYOUTS = {
    (Dataset.moth, Resolution.roi, Aggregation.group):
        Layout([("lang_netw", "Language network")] + _MOTH, region_grid.fixed_04),
    (Dataset.moth, Resolution.voxel, Aggregation.group):
        Layout([("all", "Language network")] + _MOTH, region_grid.step_02, ylabel="mean voxel r"),
    (Dataset.tuckute, Resolution.roi, Aggregation.group):
        Layout(_TUCKUTE + [("lang_LH_AngG", "AngG")], region_grid.step_05, legend_y=(1.08, .30)),
    (Dataset.tuckute, Resolution.roi, Aggregation.persubj):
        Layout(_TUCKUTE + [("lang_LH_AngG", "AngG (n=9)")], region_grid.step_05, legend_y=(1.08, .30)),
    (Dataset.tuckute, Resolution.roi, Aggregation.wholebrain):
        Layout(_TUCKUTE + [("lang_LH_AngG", "AngG"), ("wholebrain_mean", "Whole brain (mean)")],
               region_grid.step_05, figsize=(6.2, 3.9), legend_y=(1.08, .30)),
}


def is_size_curve(config: Config) -> bool:
    return config.percents == PERCENTS


def drawn_tasks(config: Config, held: list[str]) -> list[str]:
    """The task:* sets a grid draws: the config's tasks (every task of the set by default) that the results hold.

    Warns, naming them, about requested tasks the results lack.
    """
    prefix = f"task:{stats.PREFIX[config.task_set]}"
    requested = [prefix + t for t in (config.tasks or TASKS[config.task_set])]
    if missing := [s.removeprefix(prefix) for s in requested if s not in held]:
        dirs = ", ".join(stats.results_dirs(config))
        warnings.warn(f"{dirs} holds no results for requested {config.task_set} tasks {missing}; "
                      "drawing the tasks it holds", stacklevel=2)
    return [s for s in requested if s in held]


@dataclass(frozen=True)
class FigureData:
    cells: pd.DataFrame  # [model, unit_set, region, pct, r], every set of the figure's test family plus random
    stars: pd.DataFrame  # stats.star_table over the whole test family: langloc and every task the results hold
    shown: list[str]  # unit sets drawn, random excluded; a subset of the family, so drawing fewer keeps the stars
    regions: list[tuple[str, str]]
    layout: Layout


def figure_data(config: Config, reference_results: Path) -> FigureData:
    layout = LAYOUTS[(config.dataset, config.resolution, config.aggregation)]
    cells = stats.load_cells(config, reference_results)
    tasks = sorted(s for s in cells.unit_set.unique() if s.startswith("task:"))
    if is_size_curve(config):
        task_mean = cells[cells.unit_set.isin(tasks)].groupby(["model", "region", "pct"], as_index=False).r.mean()
        cells = pd.concat([cells, task_mean.assign(unit_set=TASK_MEAN)])[stats.CELL_COLUMNS]
        regions, family = layout.regions[:1], [LANGLOC, TASK_MEAN]
    else:
        regions, family = layout.regions, [LANGLOC] + tasks
    stars = stats.star_table(cells, family, config.percents, [r for r, _ in regions], config.fdr)
    shown = family if is_size_curve(config) else [LANGLOC] + drawn_tasks(config, tasks)
    return FigureData(cells, stars, shown, regions, layout)


def _items(data: FigureData) -> list[Item]:
    n_models = data.cells.model.nunique()
    present = data.cells.dropna(subset=["r"]).groupby("unit_set").model.nunique()
    styles = task_styles([s for s in data.shown if s.startswith("task:")])
    items = [Item(LANGLOC, "Langloc units", BLUE)]
    for s, (label, colour) in styles.items():
        items.append(Item(s, label + (f" (n={present[s]})" if present[s] < n_models else ""), colour))
    return items + [Item(RANDOM, "Random units", GREY, "////")]


def _legend_y(layout: Layout, n_items: int) -> tuple[float, float]:
    """Lower the size legend by one row height for each unit-set legend row beyond the paper's four."""
    rows = -(-n_items // 2)
    return layout.legend_y[0], layout.legend_y[1] - 0.12 * max(0, rows - 4)


def render(config: Config, reference_results: Path | None = None):
    """-> (Figure, DataFrame[model, unit_set, region, pct, r, p, star]) for the drawn sets, regions and sizes."""
    root = reference_results or load_paths().reference_results
    data = figure_data(config, root)
    region_ids = [r for r, _ in data.regions]
    drawn = data.cells[data.cells.unit_set.isin(data.shown + [RANDOM]) & data.cells.region.isin(region_ids)
                       & data.cells.pct.isin(config.percents)]
    if is_size_curve(config):
        n_tasks = sum(s.startswith("task:") for s in data.cells.unit_set.unique())
        n_models = data.cells.model.nunique()
        test = "Welch t, p" if config.fdr is Fdr.none else "one-sided Welch t, BH-FDR q"
        fig = size_curve.draw(
            drawn, data.stars,
            [(LANGLOC, "Langloc units", BLUE), (TASK_MEAN, f"Task-circuit units (mean of {n_tasks} tasks)", ORANGE)],
            region_ids[0], config.percents, f"{config.dataset.value.capitalize()} · language network",
            f"* (filled marker) better than random units, {test} < .05 across {n_models} LLMs. "
            "Band = 95% CI across LLMs.")
    else:
        items = _items(data)
        layout = data.layout
        fig = region_grid.draw(drawn, data.stars, items, data.regions, config.percents, layout.y_axis,
                               layout.ylabel, layout.figsize, _legend_y(layout, len(items)))
    source = drawn.merge(data.stars, on=["unit_set", "region", "pct"], how="left")
    source["star"] = source.star.fillna(False).astype(bool)
    return fig, source.sort_values(stats.CELL_COLUMNS[1:4] + ["model"]).reset_index(drop=True)


def write(config_path: Path, out: Path, reference_results: Path | None = None) -> list[Path]:
    fig, source = render(load_config(config_path), reference_results)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / Path(config_path).stem
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf"), stem.with_suffix(".csv")]
    for p in paths[:2]:
        fig.savefig(p, bbox_inches="tight", dpi=DPI)
    source.to_csv(paths[2], index=False)
    return paths


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m residcircuits.figures", description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        for p in write(args.config, args.out):
            print(p)
    except stats.MissingResults as e:
        print(f"missing results: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
