"""Unit-set overlap among the langloc units and the 8 Lan attribution circuits, from the cached rankings.

A set is the top-k units of a ranking over every residual unit of a model, k = k_of(pct, units). Langloc ranks by
the localizer t (langloc/<model>/langloc_last.npz), a task by its attribution score
(attribution/<model>/Lan__<task>/resid_attribution.npy, descending, stable). A task without a circuit in a model
(it failed the accuracy filter) has no file there and is left out for that model only.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from residcircuits.config import Fdr, Figure, OverlapConfig
from residcircuits.registry import TASKS, k_of
from residcircuits.stats import MissingResults

LANGLOC = "langloc"
NULL = "rand_null"  # mean overlap of langloc with N_NULL_SEEDS random size-k sets
N_NULL_SEEDS = 10
ALPHA = 0.05
RESULTS_DIRS = ("moth_feats", "langloc", "attribution")  # unit counts, langloc ranking, task rankings
FRACTION_COLUMNS = ["model", "unit_set", "pct", "k", "units", "fraction"]
TEST_COLUMNS = ["unit_set", "pct", "p", "q", "star"]
SHARE_COLUMNS = ["pct", "measure", "unit_set", "partner", "percent", "n_models"]


def _shape_file(root: Path, model: str) -> Path:
    return root / "moth_feats" / model / "shape.npy"


def _langloc_file(root: Path, model: str) -> Path:
    return root / "langloc" / model / "langloc_last.npz"


def _task_file(root: Path, model: str, task: str) -> Path:
    return root / "attribution" / model / f"Lan__{task}" / "resid_attribution.npy"


def n_units(root: Path, model: str) -> int:
    n_layers, dim = np.load(_shape_file(root, model))
    return int(n_layers * dim)


@dataclass(frozen=True)
class Description:
    """What an overlap figure draws, from the config and the rankings present. render draws exactly this."""

    figure: str  # overlap | chord
    results_dirs: tuple[str, ...]
    sets: tuple[str, ...]  # langloc then the tasks drawn, in paper order
    tasks_drawn: tuple[str, ...]
    tasks_missing: tuple[str, ...]  # Lan tasks with a circuit in no model
    per_task_models: Mapping[str, int]  # drawn task -> models that have a circuit for it
    n_models: int
    pcts: tuple[float, ...]
    k_range: tuple[tuple[float, int, int], ...]  # (pct, smallest k, largest k) over models
    fdr: str
    n_tests: int  # task-vs-random tests in the star family (the BH family under fdr: bh); 0 for a chord

    def __str__(self) -> str:
        few = [f"{t} ({n})" for t, n in self.per_task_models.items() if n < self.n_models]
        test = (f"FDR: {self.fdr} · star family: {self.n_tests} tests (task vs random, paired across models)"
                if self.figure == Figure.overlap else "no test")
        return "\n".join([
            f"{self.figure} · langloc vs Lan attribution circuits · results: {', '.join(self.results_dirs)} "
            f"({self.n_models} models)",
            f"{len(self.tasks_drawn)} tasks drawn: {', '.join(self.tasks_drawn)}",
            f"tasks in fewer than {self.n_models} models: {', '.join(few) or 'none'}",
            f"missing: {', '.join(self.tasks_missing) or 'none'}",
            "sizes: " + ", ".join(f"{p:g}% (k {lo}-{hi})" for p, lo, hi in self.k_range) + f" · {test}",
        ])


def describe(config: OverlapConfig, root: Path) -> Description:
    """Reads only which ranking files exist and the unit counts. Raises MissingResults for a model without them."""
    root = Path(root)
    for model in config.models:
        if missing := [f for f in (_shape_file(root, model), _langloc_file(root, model)) if not f.exists()]:
            raise MissingResults(f"rankings incomplete for {model}: no {', '.join(map(str, missing))}")
    have = {t: sum(_task_file(root, m, t).exists() for m in config.models) for t in TASKS["lan"]}
    drawn = tuple(t for t in TASKS["lan"] if have[t])
    units = [n_units(root, m) for m in config.models]
    tested = config.figure == Figure.overlap
    return Description(
        figure=config.figure.value,
        results_dirs=RESULTS_DIRS,
        sets=(LANGLOC,) + drawn,
        tasks_drawn=drawn,
        tasks_missing=tuple(t for t in TASKS["lan"] if not have[t]),
        per_task_models={t: have[t] for t in drawn},
        n_models=len(config.models),
        pcts=config.percents,
        k_range=tuple((p, min(k_of(p, u) for u in units), max(k_of(p, u) for u in units)) for p in config.percents),
        fdr=config.fdr.value,
        n_tests=len(config.percents) * sum(have[t] >= 2 for t in drawn) if tested else 0,
    )


@dataclass(frozen=True)
class Rankings:
    units: Mapping[str, int]  # model -> residual units
    orders: Mapping[str, Mapping[str, np.ndarray]]  # model -> {set: unit ids, best first}; tasks with a circuit
    files: tuple[Path, ...]  # every file read, in read order


def load(config: OverlapConfig, root: Path) -> Rankings:
    root = Path(root)
    units, orders, files = {}, {}, []
    for model in config.models:
        units[model] = n_units(root, model)
        files += [_shape_file(root, model), _langloc_file(root, model)]
        orders[model] = {LANGLOC: np.load(_langloc_file(root, model))["order"]}
        for task in TASKS["lan"]:
            if (f := _task_file(root, model, task)).exists():
                files.append(f)
                orders[model][task] = np.argsort(-np.load(f).ravel(), kind="stable")
    return Rankings(units, orders, tuple(files))


def _shared(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.intersect1d(a, b, assume_unique=True).size)


def fractions(rankings: Rankings, pcts: Sequence[float]) -> pd.DataFrame:
    """DataFrame[model, unit_set, pct, k, units, fraction]: |langloc top-k ∩ task top-k| / k per task with a circuit,
    and for rand_null the mean of that fraction over N_NULL_SEEDS random size-k sets (seeds 42, 43, ...)."""
    rows = []
    for model, orders in rankings.orders.items():
        u = rankings.units[model]
        for pct in pcts:
            k = k_of(pct, u)
            top = orders[LANGLOC][:k]
            for task in TASKS["lan"]:
                if task in orders:
                    rows.append((model, task, pct, k, u, _shared(top, orders[task][:k]) / k))
            null = [_shared(top, np.random.default_rng(42 + s).choice(u, k, replace=False)) / k
                    for s in range(N_NULL_SEEDS)]
            rows.append((model, NULL, pct, k, u, float(np.mean(null))))
    return pd.DataFrame(rows, columns=FRACTION_COLUMNS)


def _paired_p(a: np.ndarray, b: np.ndarray) -> float:
    """One-sided paired t that a > b: 1.0 when a is not above b on average, NaN with fewer than 2 pairs."""
    if len(a) < 2:
        return np.nan
    p = stats.ttest_rel(a, b).pvalue
    return p / 2 if a.mean() > b.mean() else 1.0


def tests(frac: pd.DataFrame, tasks: Sequence[str], fdr: Fdr) -> pd.DataFrame:
    """DataFrame[unit_set, pct, p, q, star]: each task's overlap against rand_null at each size, paired over the
    models that have the task. none: star = p < .05, q is NaN. bh: q is Benjamini-Hochberg over every finite p of
    the table, star = q < .05."""
    t = frac.set_index(["pct", "model", "unit_set"]).fraction.unstack() * 100
    rows = []
    for pct in t.index.get_level_values("pct").unique():
        y = t.loc[pct]
        for task in tasks:
            ok = y[task].notna()
            rows.append((task, pct, _paired_p(y[task][ok].values, y[NULL][ok].values)))
    d = pd.DataFrame(rows, columns=["unit_set", "pct", "p"])
    d["q"] = np.nan
    if fdr is Fdr.bh:
        finite = np.isfinite(d.p)
        d.loc[finite, "q"] = stats.false_discovery_control(d.p[finite], method="bh")
    d["star"] = (d.q if fdr is Fdr.bh else d.p) < ALPHA
    return d[TEST_COLUMNS]


def shares(rankings: Rankings, pct: float, sets: Sequence[str]) -> pd.DataFrame:
    """DataFrame[pct, measure, unit_set, partner, percent, n_models] at one size, means over models.

    pairwise: |A top-k ∩ B top-k| / k * 100 for each pair of sets (A before B in `sets`), over the models that have
    both. unique: the % of a set's top-k units that no other set of the same model holds; partner is empty.
    """
    pair, uniq = {}, {s: [] for s in sets}
    for model, orders in rankings.orders.items():
        k = k_of(pct, rankings.units[model])
        top = {s: orders[s][:k] for s in sets if s in orders}
        for i, a in enumerate(sets):
            for b in sets[i + 1:]:
                if a in top and b in top:
                    pair.setdefault((a, b), []).append(_shared(top[a], top[b]) / k)
        for s, units in top.items():
            others = np.concatenate([u for o, u in top.items() if o != s])
            uniq[s].append(np.setdiff1d(units, others, assume_unique=False).size / k * 100)
    rows = [(pct, "pairwise", a, b, float(np.mean(v)) * 100, len(v)) for (a, b), v in pair.items()]
    rows += [(pct, "unique", s, "", float(np.mean(v)), len(v)) for s, v in uniq.items()]
    return pd.DataFrame(rows, columns=SHARE_COLUMNS)
