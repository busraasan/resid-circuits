"""Encoding cells and the star tests the region figures draw.

A cell is the r of one unit set in one region at one size for one model. Stars test a set against `rand_alk` across
models: Welch's t (two-sided, p < .05, set above random), or with `fdr: bh` a one-sided p corrected by
Benjamini-Hochberg over every test of the figure (q < .05).
"""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from residcircuits.config import Aggregation, Config, Dataset, Fdr, Resolution, TaskSelection, TaskSet

ALPHA = 0.05
RANDOM = "rand_alk"
LANGLOC = "langloc_last"
CELL_COLUMNS = ["model", "unit_set", "region", "pct", "r"]
STAR_COLUMNS = ["unit_set", "region", "pct", "p", "star"]

PREFIX = {TaskSet.lan: "Lan__", TaskSet.sem: "Sem__", TaskSet.tom: "ToM__", TaskSet.phys: "phys__"}

# Results subdirectories under reference_results: one base per data view, one suffix per (selection, task set).
# ToM circuits were encoded in the same runs as the semantic ones.
_BASE = {
    (Dataset.moth, Resolution.roi, Aggregation.group): ("encoding_moth",),
    (Dataset.moth, Resolution.voxel, Aggregation.group): ("moth_voxel_encode",),
    (Dataset.tuckute, Resolution.roi, Aggregation.group): ("encoding",),
    (Dataset.tuckute, Resolution.roi, Aggregation.persubj): ("encoding_persubj", "encoding_persubj_angg"),
    (Dataset.tuckute, Resolution.roi, Aggregation.wholebrain): ("encoding_wholebrain",),
}
_SUFFIX = {
    (TaskSelection.attribution, TaskSet.lan): "",
    (TaskSelection.attribution, TaskSet.sem): "_sem",
    (TaskSelection.attribution, TaskSet.tom): "_sem",
    (TaskSelection.attribution, TaskSet.phys): "_phys",
    (TaskSelection.ttest, TaskSet.lan): "_ttest",
}
# Sources that do not follow base + suffix. The Moth voxel Lan run with all 8 tasks replaced the 5-task run.
_OVERRIDE = {
    (Dataset.moth, Resolution.voxel, Aggregation.group, TaskSelection.attribution, TaskSet.lan):
        ("moth_voxel_encode_lan8",),
}


class MissingResults(FileNotFoundError):
    pass


def results_dirs(config: Config) -> tuple[str, ...]:
    """The results subdirectories a config reads, in the order their files are concatenated."""
    key = (config.task_selection, config.task_set)
    view = (config.dataset, config.resolution, config.aggregation)
    if view + key in _OVERRIDE:
        return _OVERRIDE[view + key]
    if key not in _SUFFIX:
        raise MissingResults(f"no results source registered for task_selection={key[0]}, task_set={key[1]}")
    return tuple(base + _SUFFIX[key] for base in _BASE[view])


@dataclass(frozen=True)
class Results:
    cells: pd.DataFrame  # [model, unit_set, region, pct, r]
    files: tuple[Path, ...]  # every results file read, in read order
    groups: dict[str, int]  # region -> brain groups its r averages (Moth/Tuckute A and B, participants, subjects)


def _files(dirs: Sequence[Path], resolution: Resolution, models: Sequence[str]) -> tuple[Path, ...]:
    ext = ".npz" if resolution is Resolution.voxel else ".csv"
    for d in dirs:
        if not d.is_dir():
            raise MissingResults(f"results directory missing: {d}")
        if missing := [m for m in models if not (d / f"{m}{ext}").exists()]:
            raise MissingResults(f"results incomplete in {d}: no {ext} for {missing}")
    return tuple(d / f"{m}{ext}" for d in dirs for m in sorted(models))


def _roi_cells(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean r over brain groups, after averaging the random seeds within each group."""
    t = raw.groupby(["roi", "pct", "model", "selection", "group"]).r.mean() \
           .groupby(["roi", "pct", "model", "selection"]).mean()
    return t.reset_index().rename(columns={"roi": "region", "selection": "unit_set"})


def _voxel_cells(npz: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Mean voxel r per region pooled over every subject's voxels, plus region 'all' over every voxel.

    Also -> {region: subjects with voxels in it}.
    """
    z = np.load(npz, allow_pickle=True)
    subs = [k[2:] for k in z.files if k.startswith("r_")]
    r = np.concatenate([z[f"r_{s}"] for s in subs], 1)
    rois = {s: z[f"roi_{s}"] for s in subs}
    roi = np.concatenate(list(rois.values()))
    regions = sorted(set(roi.tolist()))
    means = np.stack([r[:, roi == g].mean(1) for g in regions] + [r.mean(1)], 1)
    groups = {g: sum(bool((v == g).any()) for v in rois.values()) for g in regions} | {"all": len(subs)}
    return pd.DataFrame({
        "model": npz.stem,
        "unit_set": np.repeat(z["set_sel"].astype(str), len(regions) + 1),
        "region": np.tile(regions + ["all"], len(z["set_sel"])),
        "pct": np.repeat(z["set_pct"].astype(float), len(regions) + 1),
        "r": means.ravel(),
    }), groups


def _keep(d: pd.DataFrame, prefix: str = "task:") -> pd.DataFrame:
    d = d[d.unit_set.isin([LANGLOC, RANDOM]) | d.unit_set.str.startswith(prefix)]
    return d[CELL_COLUMNS].sort_values(CELL_COLUMNS[:4]).reset_index(drop=True)


def cells(raw: pd.DataFrame) -> pd.DataFrame:
    """DataFrame[model, unit_set, region, pct, r] for langloc_last, rand_alk and every task:* set.

    raw holds ROI rows (model, group, roi, pct, selection, r). Random seeds are averaged per group.
    """
    return _keep(_roi_cells(raw))


def load(config: Config, reference_results: Path) -> Results:
    """The config's cells: its models, langloc, random and the task:<prefix>* sets of its task set.

    Raises MissingResults, naming the directory, when a results directory lacks a file for any of the models.
    """
    files = _files([Path(reference_results) / d for d in results_dirs(config)], config.resolution, config.models)
    if config.resolution is Resolution.voxel:
        parts = [_voxel_cells(f) for f in files]
        d = pd.concat(c for c, _ in parts).groupby(["model", "region", "pct", "unit_set"], as_index=False).r.mean()
        groups = {g: max(p[1].get(g, 0) for p in parts) for g in set().union(*(p[1] for p in parts))}
    else:
        cols = ["model", "group", "roi", "r", "pct", "selection"]
        raw = pd.concat(pd.read_csv(f, usecols=cols) for f in files)
        d = _roi_cells(raw)
        groups = raw.groupby(["roi", "model"]).group.nunique().groupby("roi").max().astype(int).to_dict()
    return Results(_keep(d, f"task:{PREFIX[config.task_set]}"), files, groups)


def ci95(v) -> float:
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan
    return stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def _welch(a, b) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def star_table(cells: pd.DataFrame, unit_sets: Sequence[str], pcts: Sequence[float], regions: Sequence[str],
               fdr: Fdr) -> pd.DataFrame:
    """DataFrame[unit_set, region, pct, p, star]: one test of each set against rand_alk per (region, pct).

    Each test uses the models that have the set. none: p is Welch's two-sided p, star = above random and p < .05.
    bh: p is the one-sided p, star = BH q < .05 over every finite test in the table.
    """
    t = cells.set_index(["region", "pct", "model", "unit_set"]).r.unstack()
    rows = []
    for region in regions:
        for pct in pcts:
            y = t.loc[(region, pct)]
            for s in unit_sets:
                ok = y[s].notna()
                a, r = y[s][ok], y[RANDOM][ok]
                rows.append((s, region, pct, a.mean() > r.mean(), _welch(a, r)))
    d = pd.DataFrame(rows, columns=["unit_set", "region", "pct", "above", "p"])
    if fdr is Fdr.none:
        d["star"] = d.above & (d.p < ALPHA)
        return d[STAR_COLUMNS]
    d["p"] = np.where(d.above, d.p / 2, 1 - d.p / 2)
    finite = np.isfinite(d.p)
    q = np.full(len(d), np.nan)
    q[finite] = stats.false_discovery_control(d.p[finite], method="bh")
    d["star"] = q < ALPHA
    return d[STAR_COLUMNS]
