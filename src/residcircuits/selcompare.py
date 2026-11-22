"""Task units' encoding r under one task selection minus another, paired per model (C4 vs C2).

Each side is the cells of one encoding Config (stats.load). A task cell joins on (model, task, region, pct), so a
model counts for a task only when it has that task under both selections. Per (task, region, pct): the mean of the
model deltas, its 95% CI, and a two-sided one-sample t of the deltas against 0, star at p < .05 uncorrected.
Langloc and random units do not depend on the task selection, so both sides must hold the same r for them.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

from residcircuits.config import SelectionCompareConfig
from residcircuits.registry import TASKS
from residcircuits.stats import ALPHA, LANGLOC, PREFIX, RANDOM, ci95

KEY = ["model", "unit_set", "region", "pct"]
DELTA_COLUMNS = KEY + ["r_first", "r_second", "delta"]
TEST_COLUMNS = ["unit_set", "region", "pct", "n", "mean", "ci95", "p", "star"]
# Separate runs of the same GPU encoder differ by at most 4.1e-10 in r (DECISIONS.md, golden tolerance).
SHARED_TOL = 1e-6


class SharedSetsDiffer(ValueError):
    """The two sides hold different langloc or random cells, so they did not come from the same encoder inputs."""


def check_shared(first: pd.DataFrame, second: pd.DataFrame) -> None:
    """Raise SharedSetsDiffer unless langloc and random cells have the same keys and r within SHARED_TOL."""
    a, b = (c[c.unit_set.isin([LANGLOC, RANDOM])].set_index(KEY).r.sort_index() for c in (first, second))
    if not a.index.equals(b.index):
        raise SharedSetsDiffer(f"langloc/random cells differ in keys: {len(a.index.difference(b.index))} only in the "
                               f"first, {len(b.index.difference(a.index))} only in the second")
    diff = (a - b).abs().max()
    if not diff <= SHARED_TOL:
        raise SharedSetsDiffer(f"langloc/random r differ by up to {diff:.3g} > {SHARED_TOL:g} between selections")


def deltas(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """DataFrame[model, unit_set, region, pct, r_first, r_second, delta]: task cells present under both sides.

    first, second: stats cells [model, unit_set, region, pct, r]. Checks the shared sets first (check_shared).
    """
    check_shared(first, second)
    a, b = (c[c.unit_set.str.startswith("task:")].dropna(subset=["r"]) for c in (first, second))
    d = a.merge(b, on=KEY, suffixes=("_first", "_second"))
    d["delta"] = d.r_first - d.r_second
    return d[DELTA_COLUMNS].sort_values(KEY).reset_index(drop=True)


def _one_sample_p(v: np.ndarray) -> float:
    return float(sps.ttest_1samp(v, 0).pvalue) if len(v) >= 2 else np.nan


def tests(d: pd.DataFrame) -> pd.DataFrame:
    """DataFrame[unit_set, region, pct, n, mean, ci95, p, star] over the model deltas of each cell."""
    rows = [(*k, len(g), g.delta.mean(), ci95(g.delta), _one_sample_p(g.delta.to_numpy()))
            for k, g in d.groupby(["unit_set", "region", "pct"])]
    t = pd.DataFrame(rows, columns=TEST_COLUMNS[:-1])
    t["star"] = t.p < ALPHA
    return t


@dataclass(frozen=True)
class Description:
    """What a selection comparison draws, from the config and both sides' cells. render draws exactly this."""

    figure: str  # selection_compare
    dataset: str
    resolution: str
    task_set: str
    selections: tuple[str, str]  # drawn as first minus second
    results_dirs: tuple[tuple[str, ...], tuple[str, ...]]  # per selection
    regions: tuple[tuple[str, str], ...]  # (region id, panel label), in draw order
    tasks_drawn: tuple[str, ...]
    tasks_missing: tuple[str, ...]  # tasks of the task set with no model under both selections
    per_task_models: Mapping[str, int]  # drawn task -> models that have it under both selections
    unpaired: Mapping[str, tuple[int, int]]  # task -> (models with it only under the first, only under the second)
    n_models: int
    pcts: tuple[float, ...]
    fdr: str
    n_tests: int  # cells with a test (2+ paired models)

    def __str__(self) -> str:
        few = [f"{t} ({n})" for t, n in self.per_task_models.items() if n < self.n_models]
        unpaired = [f"{t} ({a} only {self.selections[0]}, {b} only {self.selections[1]})"
                    for t, (a, b) in self.unpaired.items()]
        return "\n".join([
            f"{self.figure} · {self.dataset} / {self.resolution} · {self.task_set} task units, "
            f"{self.selections[0]} minus {self.selections[1]} · results: "
            + " vs ".join(", ".join(d) for d in self.results_dirs) + f" ({self.n_models} models)",
            f"{len(self.regions)} regions: {', '.join(label for _, label in self.regions)}",
            f"{len(self.tasks_drawn)} tasks drawn: {', '.join(self.tasks_drawn)}",
            f"tasks paired in fewer than {self.n_models} models: {', '.join(few) or 'none'}",
            f"models with a task under one selection only: {', '.join(unpaired) or 'none'}",
            f"missing: {', '.join(self.tasks_missing) or 'none'}",
            f"sizes: {', '.join(f'{p:g}%' for p in self.pcts)} · FDR: {self.fdr} · {self.n_tests} tests "
            "(paired t of the model deltas vs 0, two-sided)",
        ])


def describe(config: SelectionCompareConfig, regions, results_dirs, first: pd.DataFrame,
             second: pd.DataFrame) -> Description:
    """regions: the layout's (region id, label) pairs; results_dirs: stats.results_dirs of each side."""
    prefix = f"task:{PREFIX[config.task_set]}"
    d = deltas(first, second)
    region_ids = [r for r, _ in regions]
    d = d[d.region.isin(region_ids) & d.pct.isin(config.percents)]
    paired = d.groupby("unit_set").model.nunique()
    have = [c.dropna(subset=["r"]).groupby("unit_set").model.unique().map(set) for c in (first, second)]
    unpaired = {}
    for t in TASKS[config.task_set]:
        a, b = (h.get(prefix + t, set()) for h in have)
        if a ^ b:
            unpaired[t] = (len(a - b), len(b - a))
    drawn = tuple(t for t in TASKS[config.task_set] if prefix + t in paired.index)
    return Description(
        figure=str(config.figure), dataset=str(config.dataset), resolution=str(config.resolution),
        task_set=str(config.task_set), selections=tuple(map(str, config.selections)),
        results_dirs=tuple(results_dirs), regions=tuple(regions),
        tasks_drawn=drawn,
        tasks_missing=tuple(t for t in TASKS[config.task_set] if t not in drawn),
        per_task_models={t: int(paired[prefix + t]) for t in drawn},
        unpaired=unpaired,
        n_models=int(pd.concat([first, second]).model.nunique()),
        pcts=config.percents,
        fdr=str(config.fdr),
        n_tests=int(tests(d).p.notna().sum()),
    )
