"""Golden numbers for the release scope: recompute every frozen quantity from a results root.

Each quantity is computed exactly as the reference figure scripts in hp_encoding_pipeline/paper_draft/figures do,
so the goldens equal what the figures show. freeze_goldens.py writes compute_row() output to golden/<row>.json;
check_goldens.py recomputes it from any results root and diffs the two with flatten().
"""
import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MODELS = ("gpt2-large", "gpt2-xl", "gemma-2b", "gemma-7b", "phi-3.5-mini-instruct", "mistral-7b-v0.3",
          "llama-2-7b", "llama-2-13b", "llama-3.1-8b-instruct", "falcon-7b")
LAN_TASKS = ("anaphor_gender_agreement", "det_noun_agreement_irregular", "det_noun_agreement_regular",
             "det_noun_agreement_with_adjective", "hypernymy", "npi", "subject_verb_agreement", "wug")
SMALL_PCTS = (0.03125, 0.0625, 0.125)
OVERLAP_PCTS = (0.03125, 0.0625, 1, 5)
UNIQUE_PCTS = (1, 5)
N_NULL_SEEDS = 10
ALPHA = 0.05

# name -> (results subdir, kind)
SOURCES = {
    "moth_roi_lan": ("encoding_moth", "moth_roi"),
    "tuckute_roi_lan": ("encoding", "tuckute_roi"),
    "moth_voxel_lan": ("moth_voxel_encode_lan8", "moth_voxel"),
    "moth_roi_sem": ("encoding_moth_sem", "moth_roi"),
    "tuckute_roi_sem": ("encoding_sem", "tuckute_roi"),
    "moth_voxel_sem": ("moth_voxel_encode_sem", "moth_voxel"),
    "tuckute_roi_ttest": ("encoding_ttest", "tuckute_roi"),
    "moth_roi_ttest": ("encoding_moth_ttest", "moth_roi"),
    "tuckute_persubj": ("encoding_persubj", "tuckute_persubj"),   # + encoding_persubj_angg for lang_LH_AngG
    "tuckute_wholebrain": ("encoding_wholebrain", "tuckute_roi"),
    "tuckute_roi_phys": ("encoding_phys", "tuckute_roi"),
    "moth_roi_phys": ("encoding_moth_phys", "moth_roi"),
}

# Regions the Tuckute figures draw (the CSVs also hold md_* regions, which no figure shows). Moth figures draw every
# region in their data, so star tests there run over all regions present.
TUCKUTE_FIGURE_REGIONS = ("lang_LH_netw", "lang_LH_IFGorb", "lang_LH_IFG", "lang_LH_MFG", "lang_LH_AntTemp",
                          "lang_LH_PostTemp", "lang_LH_AngG", "wholebrain_mean")
STAR_REGIONS = {"moth_roi": None, "moth_voxel": None, "tuckute_roi": TUCKUTE_FIGURE_REGIONS,
                "tuckute_persubj": TUCKUTE_FIGURE_REGIONS}

# row -> ("encoding", task prefix, sources) | ("overlap",) | ("accuracies",) | ("ttest_selection",)
ROWS = {
    "C2": ("encoding", "Lan__", ("moth_roi_lan", "tuckute_roi_lan", "moth_voxel_lan")),
    "C3": ("encoding", "Sem__", ("moth_roi_sem", "tuckute_roi_sem", "moth_voxel_sem")),
    "C4": ("encoding", "Lan__", ("tuckute_roi_ttest", "moth_roi_ttest")),
    "C5": ("overlap",),
    "S1": ("encoding", "ToM__", ("moth_roi_sem", "tuckute_roi_sem")),
    "S2": ("encoding", "phys__", ("tuckute_roi_phys", "moth_roi_phys")),
    "S3": ("encoding", "Lan__", ("tuckute_persubj",)),
    "S4": ("encoding", "Lan__", ("tuckute_wholebrain",)),
    "accuracies": ("accuracies",),
    "ttest_selection": ("ttest_selection",),
}

CELL_COLUMNS = ["model", "unit_set", "region", "pct", "r"]


def model_files(results_root, source, models=None):
    """Model result files of a source (of `models` only, if given); for per-subject Tuckute, those present in both
    of its directories."""
    subdir, kind = SOURCES[source]
    root = Path(results_root)

    def glob(pattern):
        return [f for f in sorted(root.glob(pattern)) if models is None or f.stem in models]

    if kind == "moth_voxel":
        return glob(f"{subdir}/*.npz")
    files = glob(f"{subdir}/*.csv")
    if kind == "tuckute_persubj":
        angg = glob(f"{subdir}_angg/*.csv")
        return files if len(files) <= len(angg) else angg
    return files


def _roi_cells(csvs):
    d = pd.concat(pd.read_csv(f, usecols=["model", "group", "roi", "r", "pct", "selection"]) for f in csvs)
    t = d.groupby(["roi", "pct", "model", "selection", "group"]).r.mean() \
         .groupby(["roi", "pct", "model", "selection"]).mean()
    return t.reset_index().rename(columns={"roi": "region", "selection": "unit_set"})


def _voxel_region_means(npz):
    """make_moth_voxel_smallk_acl_all.region_means: mean voxel r per region pooled over subjects, plus 'all'."""
    z = np.load(npz, allow_pickle=True)
    subs = [k[2:] for k in z.files if k.startswith("r_")]
    nsets = z[f"r_{subs[0]}"].shape[0]
    r = np.concatenate([z[f"r_{s}"] for s in subs], 1)
    roi = np.concatenate([z[f"roi_{s}"] for s in subs])
    out = {}
    for rname in set(roi.tolist()):
        m = roi == rname
        for i in range(nsets):
            out[(rname, i)] = float(r[i, m].mean())
    for i in range(nsets):
        out[("all", i)] = float(r[i].mean())
    return z["set_pct"], z["set_sel"], out


def _voxel_cells(npzs):
    recs = []
    for f in npzs:
        pct, sel, rm = _voxel_region_means(f)
        for (rname, i), r in rm.items():
            recs.append(dict(model=f.stem, region=rname, pct=float(pct[i]), unit_set=str(sel[i]), r=r))
    return pd.DataFrame(recs).groupby(["model", "region", "pct", "unit_set"], as_index=False).r.mean()


@lru_cache(maxsize=None)
def cell_table(results_root, source):
    """DataFrame[model, unit_set, region, pct, r] as the source's figure computes r. Callers must not mutate it."""
    subdir, kind = SOURCES[source]
    files = model_files(results_root, source)
    if not files:
        return pd.DataFrame(columns=CELL_COLUMNS)
    if kind == "moth_voxel":
        d = _voxel_cells(files)
    elif kind == "tuckute_persubj":
        root = Path(results_root)
        d = _roi_cells(sorted(root.glob(f"{subdir}/*.csv")) + sorted(root.glob(f"{subdir}_angg/*.csv")))
    else:
        d = _roi_cells(files)
    d = d[d.unit_set.isin(["langloc_last", "rand_alk"]) | d.unit_set.str.startswith("task:")]
    return d[CELL_COLUMNS].sort_values(CELL_COLUMNS[:4]).reset_index(drop=True)


def _welch(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return stats.ttest_ind(a, b, equal_var=False).pvalue


def star_counts(cells, task_prefix, regions=None, pcts=SMALL_PCTS, fdr="none"):
    """{unit_set: number of (region, pct) panels where the set beats rand_alk}, over langloc_last + task:<prefix>*.

    none: Welch t across models (models where the set exists), star if mean above random and p < .05.
    bh: one-sided p, BH over every finite (region, pct, set) test of the figure, star if q < .05.
    """
    t = cells.set_index(["region", "pct", "model", "unit_set"]).r.unstack()
    sets = ["langloc_last"] + sorted(c for c in t.columns if c.startswith(f"task:{task_prefix}"))
    present = t.index.get_level_values("region").unique()
    regions = [r for r in (regions or sorted(present)) if r in present]
    tests = []
    for region in regions:
        for pct in pcts:
            y = t.loc[(region, pct)]
            for s in sets:
                ok = y[s].notna()
                a, r = y[s][ok], y.rand_alk[ok]
                tests.append((s, a.mean() > r.mean(), _welch(a, r)))
    counts = dict.fromkeys(sets, 0)
    if fdr == "none":
        for s, above, p in tests:
            counts[s] += int(above and p < ALPHA)
        return counts
    if fdr != "bh":
        raise ValueError(f"fdr must be 'none' or 'bh', got {fdr!r}")
    valid = [(s, p / 2 if above else 1 - p / 2) for s, above, p in tests if np.isfinite(p)]
    q = stats.false_discovery_control([p for _, p in valid], method="bh")
    for (s, _), qi in zip(valid, q):
        counts[s] += int(qi < ALPHA)
    return counts


def _rows(df):
    return [[str(m), str(u), str(g), float(p), float(r)] for m, u, g, p, r in df[CELL_COLUMNS].itertuples(index=False)]


def encoding_source(results_root, source, task_prefix, models=None):
    """One encoding source of a row: cells restricted to langloc_last, rand_alk and task:<prefix>*, plus stars.

    With `models`, only those models' cells and no stars (stars are tests across all models)."""
    n = len(model_files(results_root, source, models))
    if n < len(models or MODELS):
        return {"status": "pending", "n_models": n}
    cells = cell_table(str(results_root), source)
    cells = cells[cells.unit_set.isin(["langloc_last", "rand_alk"]) | cells.unit_set.str.startswith(f"task:{task_prefix}")]
    if models is not None:
        return {"status": "frozen", "n_models": n, "cells": _rows(cells[cells.model.isin(models)])}
    regions = STAR_REGIONS[SOURCES[source][1]]
    return {"status": "frozen", "n_models": n, "cells": _rows(cells),
            "stars": {fdr: star_counts(cells, task_prefix, regions, fdr=fdr) for fdr in ("none", "bh")}}


def _unit_orders(root, model):
    """langloc rank order, {task: attribution rank order or None}, and U for one model (residual units)."""
    n_layers, dim = np.load(root / "moth_feats" / model / "shape.npy")
    u = int(n_layers * dim)
    loc = np.load(root / "langloc" / model / "langloc_last.npz")["order"]
    orders = {}
    for task in LAN_TASKS:
        f = root / "attribution" / model / f"Lan__{task}" / "resid_attribution.npy"
        orders[task] = np.argsort(-np.load(f).ravel(), kind="stable") if f.exists() else None
    return loc, orders, u


def k_of(pct, n_units):
    return int(pct / 100 * n_units)


def _paired_p(a, b):
    """make_langloc_task_overlap(_fdr): one-sided paired t that a > b (1.0 if not above, NaN if < 2 pairs)."""
    if len(a) < 2:
        return np.nan
    p = stats.ttest_rel(a, b).pvalue
    return p / 2 if a.mean() > b.mean() else 1.0


def overlap_source(results_root, models=MODELS):
    """C5: langloc-vs-task top-k overlap fractions with the random null, their stars, and unique fractions."""
    root = Path(results_root)
    frac = {}
    uniq = {(pct, n): [] for pct in UNIQUE_PCTS for n in ("langloc",) + LAN_TASKS}
    for model in models:
        loc, orders, u = _unit_orders(root, model)
        for pct in OVERLAP_PCTS:
            k = k_of(pct, u)
            top = set(loc[:k].tolist())
            for task in LAN_TASKS:
                if orders[task] is not None:
                    frac[(model, task, pct)] = len(top & set(orders[task][:k].tolist())) / k
            null = [len(top & set(np.random.default_rng(42 + s).choice(u, k, replace=False).tolist())) / k
                    for s in range(N_NULL_SEEDS)]
            frac[(model, "rand_null", pct)] = float(np.mean(null))
        for pct in UNIQUE_PCTS:
            k = k_of(pct, u)
            sets = {"langloc": set(loc[:k].tolist())} | \
                   {t: set(o[:k].tolist()) for t, o in orders.items() if o is not None}
            for n, s in sets.items():
                others = set().union(*[o for m, o in sets.items() if m != n])
                uniq[(pct, n)].append(len(s - others) / k * 100)
    cells = [[m, t, float(p), float(v)] for (m, t, p), v in sorted(frac.items())]
    tests = []
    for pct in OVERLAP_PCTS:
        null = np.array([frac[(m, "rand_null", pct)] for m in models]) * 100
        for task in LAN_TASKS:
            vals = np.array([frac.get((m, task, pct), np.nan) for m in models]) * 100
            ok = ~np.isnan(vals)
            tests.append((task, _paired_p(vals[ok], null[ok])))
    none = dict.fromkeys(LAN_TASKS, 0)
    for task, p in tests:
        none[task] += int(p < ALPHA)
    valid = [(t, p) for t, p in tests if np.isfinite(p)]
    bh = dict.fromkeys(LAN_TASKS, 0)
    for (task, _), q in zip(valid, stats.false_discovery_control([p for _, p in valid], method="bh")):
        bh[task] += int(q < ALPHA)
    unique = [[float(p), n, float(np.mean(v))] for (p, n), v in uniq.items()]
    return {"status": "frozen", "n_models": len(models), "cells": cells, "unique": unique,
            "stars": {"none": none, "bh": bh}}


ACCURACY_FIELDS = ("n_total", "n_after_alignment_filter", "both_correct_accuracy", "passes_filter")
TTEST_FIELDS = ("max_t", "n_aligned")


def _json_fields(paths, fields):
    """[model, task, field, value] for every <model>/<task>/<file> path."""
    cells = []
    for f in paths:
        meta = json.loads(f.read_text())
        cells += [[f.parent.parent.name, f.parent.name, k, meta[k]] for k in fields]
    return cells


def accuracies_source(results_root):
    paths = [f for f in sorted(Path(results_root).glob("attribution/*/*/baselines.json"))
             if "_verify_" not in f.parent.name]
    return {"status": "frozen", "n_models": len({f.parent.parent.name for f in paths}),
            "cells": _json_fields(paths, ACCURACY_FIELDS)}


def ttest_selection_source(results_root):
    paths = sorted(Path(results_root).glob("tasksel_ttest/*/*/meta.json"))
    return {"status": "frozen", "n_models": len({f.parent.parent.name for f in paths}),
            "cells": _json_fields(paths, TTEST_FIELDS)}


def compute_row(results_root, row, models=None):
    """{source name: {"status", "n_models", "cells", ["unique"], ["stars"]}} for one scope row.

    With `models`, encoding and overlap sources are computed from those models alone."""
    spec = ROWS[row]
    if spec[0] == "encoding":
        _, prefix, sources = spec
        return {s: encoding_source(results_root, s, prefix, models) for s in sources}
    if spec[0] == "overlap":
        return {"overlap_lan": overlap_source(results_root, models or MODELS)}
    if spec[0] == "accuracies":
        return {"attribution": accuracies_source(results_root)}
    return {"tasksel_ttest": ttest_selection_source(results_root)}


def flatten(sources):
    """{key tuple: value} over one row's sources; cell keys are every column but the last."""
    flat = {}
    for name, src in sources.items():
        flat[(name, "status")] = src["status"]
        flat[(name, "n_models")] = src["n_models"]
        for table in ("cells", "unique"):
            for row in src.get(table, []):
                flat[(name, table, *row[:-1])] = row[-1]
        for fdr, counts in src.get("stars", {}).items():
            for unit_set, n in counts.items():
                flat[(name, "stars", fdr, unit_set)] = n
    return flat


def diff(golden, fresh, tol):
    """[(kind, key, golden value, fresh value)] where kind is missing, extra or mismatch. Floats within tol match."""
    out = []
    for key, g in golden.items():
        if key not in fresh:
            out.append(("missing", key, g, None))
            continue
        f = fresh[key]
        if isinstance(g, float) and isinstance(f, float):
            same = abs(g - f) <= tol
        else:
            same = type(g) is type(f) and g == f
        if not same:
            out.append(("mismatch", key, g, f))
    out += [("extra", key, None, f) for key, f in fresh.items() if key not in golden]
    return out


def dumps(obj, indent=0):
    """JSON with one line per scalar list (one cell per line), nested containers indented."""
    pad, inner = " " * indent, " " * (indent + 1)
    if isinstance(obj, dict) and obj:
        items = [f"{inner}{json.dumps(k)}: {dumps(v, indent + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(obj, list) and obj and any(isinstance(x, (dict, list)) for x in obj):
        return "[\n" + ",\n".join(inner + dumps(x, indent + 1) for x in obj) + f"\n{pad}]"
    return json.dumps(obj, allow_nan=False)
