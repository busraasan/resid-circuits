"""Brain encoders: residual-stream unit sets -> Pearson r of cross-validated kernel ridge, per target.

    python -m residcircuits.encode --model gpt2-large --what moth_roi --task-set lan --selection attribution

Inputs come from two roots, both defaulting to paths.reference_results:
- features root: tuckute_feats/<model>.npy (n_items, nL, D) + item_ids.npy, moth_feats/<model>/tr_story<sid>.npy
  (n_TR, nL * D) + shape.npy;
- rankings root: langloc/<model>/langloc_{last,mean}.npz ("order"), and per task
  {attribution,tasksel_ttest}/<model>/<task>/resid_attribution.npy (higher = more selective).
Targets come from residcircuits.data. Outputs go to <results root>/<subdir>/<model>.{csv,npz}, with the subdirectory
and the schema of the reference results.
"""

import argparse
import time
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import gamma

from residcircuits.config import Aggregation, TaskSelection, TaskSet
from residcircuits.data.moth import EDGE_TRS, STORIES, SUBJECTS, load_moth_roi_targets, load_moth_voxel_targets, \
    story_lengths
from residcircuits.data.tuckute import load_tuckute_targets
from residcircuits.paths import Paths, load_paths
from residcircuits.registry import MODELS, PERCENTS
from residcircuits.ridge import cv_r, kfold, loso_cv_r, loso_folds
from residcircuits.unitsets import UnitSet, build_unit_sets

WHATS = ("tuckute", "tuckute_persubj", "tuckute_wholebrain", "moth_roi", "moth_voxel")

# (what, task set, selection) -> results subdirectory. The ToM tasks were encoded in the semantic run, so `tom`
# and `sem` name the same run. tuckute_persubj also writes <subdir>_angg (AngG alone, on the 9 subjects that have it).
_A, _T = TaskSelection.attribution, TaskSelection.ttest
OUT_DIRS = {
    ("tuckute", TaskSet.lan, _A): "encoding",
    ("tuckute", TaskSet.sem, _A): "encoding_sem",
    ("tuckute", TaskSet.tom, _A): "encoding_sem",
    ("tuckute", TaskSet.phys, _A): "encoding_phys",
    ("tuckute", TaskSet.lan, _T): "encoding_ttest",
    ("tuckute_persubj", TaskSet.lan, _A): "encoding_persubj",
    ("tuckute_wholebrain", TaskSet.lan, _A): "encoding_wholebrain",
    ("moth_roi", TaskSet.lan, _A): "encoding_moth",
    ("moth_roi", TaskSet.sem, _A): "encoding_moth_sem",
    ("moth_roi", TaskSet.tom, _A): "encoding_moth_sem",
    ("moth_roi", TaskSet.phys, _A): "encoding_moth_phys",
    ("moth_roi", TaskSet.lan, _T): "encoding_moth_ttest",
    ("moth_voxel", TaskSet.lan, _A): "moth_voxel_encode",
    ("moth_voxel", TaskSet.sem, _A): "moth_voxel_encode_sem",
}

# ROI encoders score every task of the set that has a ranking file
TASK_PATTERNS = {
    TaskSet.lan: ("Lan__*",),
    TaskSet.sem: ("Sem__*", "ToM__*"),
    TaskSet.tom: ("Sem__*", "ToM__*"),
    TaskSet.phys: ("phys__*",),
}
# voxel encoders score the tasks their figure draws
VOXEL_TASKS = {
    TaskSet.lan: ("Lan__det_noun_agreement_irregular", "Lan__det_noun_agreement_regular", "Lan__hypernymy",
                  "Lan__npi", "Lan__subject_verb_agreement"),
    TaskSet.sem: ("Sem__animacy", "Sem__quantifiers", "Sem__binding"),
}
VOXEL_PCTS = PERCENTS[:3]

RANKING_DIRS = {TaskSelection.attribution: "attribution", TaskSelection.ttest: "tasksel_ttest"}
RANKING_FILE = "resid_attribution.npy"
ALL_UNITS_MAX = 250_000  # Tuckute also scores all units at once when there are at most this many

TUCKUTE_COLUMNS = ["model", "pct", "k", "selection", "kind", "seed", "group", "roi", "r"]
MOTH_COLUMNS = ["model", "group", "roi", "r", "pct", "k", "selection", "kind", "seed"]

TR_SECONDS = 2.0045


@dataclass(frozen=True)
class Inputs:
    features: Path  # holds tuckute_feats/ and moth_feats/
    rankings: Path  # holds langloc/, attribution/ and tasksel_ttest/
    selection: TaskSelection


def find_tasks(inputs: Inputs, model: str, patterns) -> list[str]:
    root = inputs.rankings / RANKING_DIRS[inputs.selection] / model
    have = sorted(p.parent.name for p in root.glob(f"*/{RANKING_FILE}"))
    return [t for t in have if any(fnmatchcase(t, pat) for pat in patterns)]


def load_orders(inputs: Inputs, model: str, tasks, langloc=("last", "mean")) -> dict[str, np.ndarray]:
    """{selection: rank order over all units, best first}: langloc_<pool>, then task:<task> for each task with a
    ranking file (ties keep unit order)."""
    orders = {f"langloc_{p}": np.load(inputs.rankings / "langloc" / model / f"langloc_{p}.npz")["order"]
              for p in langloc}
    for t in tasks:
        f = inputs.rankings / RANKING_DIRS[inputs.selection] / model / t / RANKING_FILE
        if f.exists():
            orders[f"task:{t}"] = np.argsort(-np.load(f).ravel(), kind="stable")
    return orders


def _columns(X, idx, device):
    return X[:, torch.as_tensor(np.sort(idx), device=device)]


def _rows(model, targets, r, **meta):
    return [dict(model=model, group=g, roi=roi, r=float(v), **meta) for (g, roi), v in zip(targets, r)]


def _score_sets(model, sets, targets, score):
    """Rows for every unit set; score(idx) -> (t,) r. Logs once per size."""
    rows, t0, pct = [], time.perf_counter(), None
    for u in sets:
        if u.pct != pct:
            pct = u.pct
            print(f"  {pct:g}% k={u.k}  ({time.perf_counter() - t0:.0f} s)", flush=True)
        rows += _rows(model, targets, score(u.idx), pct=u.pct, k=u.k, selection=u.selection, kind=u.kind, seed=u.seed)
    return rows


def encode_tuckute(model: str, inputs: Inputs, paths: Paths, aggregation: Aggregation, task_set: TaskSet, device,
                   rois=None, pcts=PERCENTS) -> pd.DataFrame:
    """Tuckute 1000-sentence encoding: 10-fold KFold (shuffle, seed 42), GCV kernel ridge. Targets per aggregation
    (group A/B means, per participant, or the whole-brain ROI set); persubj keeps the items every participant has."""
    feats = inputs.features / "tuckute_feats"
    F = np.load(feats / f"{model}.npy")
    n, nL, D = F.shape
    U = nL * D
    X = torch.from_numpy(np.nan_to_num(F.reshape(n, U).astype(np.float32))).to(device).double()
    del F
    item_ids = np.load(feats / "item_ids.npy")
    T = load_tuckute_targets(paths, item_ids, aggregation, rois)
    keep = np.isin(item_ids, T.item_ids)
    if not np.array_equal(item_ids[keep], T.item_ids):
        raise ValueError("targets' items are not a subsequence of the feature items")
    if not keep.all():
        X = X[torch.as_tensor(keep, device=device)]
    Y = torch.from_numpy(T.Y).to(device).double()
    folds = kfold(len(T.item_ids))
    tasks = find_tasks(inputs, model, TASK_PATTERNS[task_set])
    print(f"{model}: tuckute {aggregation} {len(T.item_ids)} items x {len(T.columns)} targets, tasks {tasks}", flush=True)
    orders = load_orders(inputs, model, tasks)

    rows = []
    if U <= ALL_UNITS_MAX:
        rows += _rows(model, T.columns, cv_r(X, Y, folds, device),
                      pct=100.0, k=U, selection="all_units", kind="all", seed=-1)
    sets = build_unit_sets(orders, U, D, nL, pcts)
    rows += _score_sets(model, sets, T.columns, lambda idx: cv_r(_columns(X, idx, device), Y, folds, device))
    return pd.DataFrame(rows, columns=TUCKUTE_COLUMNS)


def moth_features(inputs: Inputs, model: str, n_keep: dict[str, int]) -> tuple[np.ndarray, int, int]:
    """(n_TR, nL * D) per-TR features convolved with a canonical HRF within each story, edge TRs dropped; nL; D."""
    root = inputs.features / "moth_feats" / model
    nL, D = (int(v) for v in np.load(root / "shape.npy"))
    tt = np.arange(0, 32, TR_SECONDS)
    hrf = gamma.pdf(tt, 6) - gamma.pdf(tt, 16) / 6
    hrf /= hrf.sum()
    Xs = []
    for sid in STORIES:
        A = np.load(root / f"tr_story{sid}.npy").astype(np.float32)
        if A.shape != (n_keep[sid], nL * D):
            raise ValueError(f"{root}/tr_story{sid}.npy: shape {A.shape}, want ({n_keep[sid]}, {nL * D})")
        Cv = np.zeros_like(A)
        for lag, h in enumerate(hrf):
            Cv[lag:] += h * A[: len(A) - lag]
        Xs.append(Cv[EDGE_TRS:-EDGE_TRS])
    return np.concatenate(Xs), nL, D


def _moth_X(inputs, model, n_keep, device):
    Xnp, nL, D = moth_features(inputs, model, n_keep)
    return torch.from_numpy(np.nan_to_num(Xnp)).to(device).double(), nL, D


def encode_moth_roi(model: str, inputs: Inputs, paths: Paths, task_set: TaskSet, device, pcts=PERCENTS
                    ) -> pd.DataFrame:
    """Moth ROI encoding: group A/B ROI means, leave-one-story-out kernel ridge with inner story-wise alpha."""
    T = load_moth_roi_targets(paths)
    X, nL, D = _moth_X(inputs, model, T.n_keep, device)
    Y = torch.from_numpy(np.concatenate([T.Y["A"], T.Y["B"]], 1)).to(device).double()
    targets = [(g, r) for g in T.Y for r in T.rois]
    folds = loso_folds(T.story_of)
    tasks = find_tasks(inputs, model, TASK_PATTERNS[task_set])
    print(f"{model}: moth roi X {tuple(X.shape)}, {len(targets)} targets, tasks {tasks}", flush=True)
    sets = build_unit_sets(load_orders(inputs, model, tasks), nL * D, D, nL, pcts)
    score = lambda idx: loso_cv_r(_columns(X, idx, device), Y, folds, T.story_of, device)  # noqa: E731
    return pd.DataFrame(_score_sets(model, sets, targets, score), columns=MOTH_COLUMNS)


def voxel_unit_sets(inputs: Inputs, model: str, task_set: TaskSet, nL: int, D: int, pcts=VOXEL_PCTS) -> list[UnitSet]:
    """Per size: langloc_last, the figure's tasks that have a ranking, then 10 rand_alk. No layer-matched sets."""
    orders = load_orders(inputs, model, VOXEL_TASKS[task_set], langloc=("last",))
    sets = build_unit_sets(orders, nL * D, D, nL, pcts, layer_matched=False)
    return sorted(sets, key=lambda u: (u.pct, u.kind == "random"))


def encode_moth_voxel(model: str, inputs: Inputs, paths: Paths, task_set: TaskSet, device, pcts=VOXEL_PCTS
                      ) -> dict[str, np.ndarray]:
    """Moth voxelwise encoding of every LanA voxel of the 9 subjects, fitted together as one target matrix.

    The ridge's prediction products run in float32 with TF32 matmuls, as in the reference run.
    -> NPZ fields r_<subj> (n_sets, n_vox) float32, roi_<subj> (n_vox,), set_pct, set_sel, set_seed.
    """
    n_keep = story_lengths(paths.moth_data)
    story_of = np.concatenate([[sid] * (n_keep[sid] - 2 * EDGE_TRS) for sid in STORIES])
    X, nL, D = _moth_X(inputs, model, n_keep, device)
    sets = voxel_unit_sets(inputs, model, task_set, nL, D, pcts)
    labels, spans, Ys = {}, {}, []
    for subj in SUBJECTS:
        V = load_moth_voxel_targets(paths, subj)
        if len(V.Y) != len(story_of):
            raise ValueError(f"subject {subj}: {len(V.Y)} TRs, features have {len(story_of)}")
        start = sum(y.shape[1] for y in Ys)
        spans[subj] = (start, start + V.Y.shape[1])
        Ys.append(V.Y)
        labels[subj] = V.labels
    Y = torch.from_numpy(np.concatenate(Ys, 1)).to(device)
    del Ys
    folds = loso_folds(story_of)
    print(f"{model}: moth voxel {len(sets)} unit sets x {Y.shape[1]} voxels ({len(SUBJECTS)} subjects)", flush=True)
    R = np.zeros((len(sets), Y.shape[1]), np.float32)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        for i, u in enumerate(sets):
            R[i] = loso_cv_r(_columns(X, u.idx, device), Y, folds, story_of, device)
            print(f"  set {i + 1}/{len(sets)} {u.pct:g}% {u.selection} seed {u.seed}: mean voxel r {R[i].mean():.4f}",
                  flush=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    out = dict(set_pct=np.array([u.pct for u in sets]), set_sel=np.array([u.selection for u in sets]),
               set_seed=np.array([u.seed for u in sets]))
    for subj, (lo, hi) in spans.items():
        out[f"r_{subj}"], out[f"roi_{subj}"] = R[:, lo:hi], labels[subj]
    return out


def out_dir(what: str, task_set: TaskSet, selection: TaskSelection) -> str:
    if (what, task_set, selection) not in OUT_DIRS:
        raise ValueError(f"no run for --what {what} --task-set {task_set} --selection {selection}; runs: "
                         + ", ".join(f"{w} {t} {s}" for w, t, s in sorted(OUT_DIRS)))
    return OUT_DIRS[what, task_set, selection]


def run(model: str, what: str, task_set: TaskSet, inputs: Inputs, paths: Paths, results: Path, device) -> list[Path]:
    """Encode one (model, what, task set, selection) and write its file(s) under `results`; returns the paths."""
    subdir = out_dir(what, task_set, inputs.selection)
    if what == "moth_voxel":
        path = results / subdir / f"{model}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **encode_moth_voxel(model, inputs, paths, task_set, device))
        return [path]
    if what == "moth_roi":
        tables = {subdir: encode_moth_roi(model, inputs, paths, task_set, device)}
    elif what == "tuckute_persubj":
        tables = {subdir: encode_tuckute(model, inputs, paths, Aggregation.persubj, task_set, device),
                  f"{subdir}_angg": encode_tuckute(model, inputs, paths, Aggregation.persubj, task_set, device,
                                                   rois=("lang_LH_AngG",))}
    else:
        aggregation = Aggregation.wholebrain if what == "tuckute_wholebrain" else Aggregation.group
        tables = {subdir: encode_tuckute(model, inputs, paths, aggregation, task_set, device)}
    written = []
    for sub, df in tables.items():
        path = results / sub / f"{model}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        written.append(path)
    return written


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--what", required=True, choices=WHATS)
    ap.add_argument("--task-set", required=True, type=TaskSet, choices=list(TaskSet))
    ap.add_argument("--selection", default=TaskSelection.attribution, type=TaskSelection, choices=list(TaskSelection))
    ap.add_argument("--features-root", type=Path, help="default: paths.reference_results")
    ap.add_argument("--rankings-root", type=Path, help="default: paths.reference_results")
    ap.add_argument("--results-root", type=Path, help="default: paths.results")
    args = ap.parse_args(argv)
    try:
        out_dir(args.what, args.task_set, args.selection)
    except ValueError as e:
        ap.error(str(e))
    paths = load_paths()
    inputs = Inputs(features=args.features_root or paths.reference_results,
                    rankings=args.rankings_root or paths.reference_results, selection=args.selection)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    t0 = time.perf_counter()
    written = run(args.model, args.what, args.task_set, inputs, paths, args.results_root or paths.results, device)
    print(f"done {args.model} {args.what} {args.task_set} {args.selection}: {time.perf_counter() - t0:.1f} s on {gpu}; "
          f"features {inputs.features}, rankings {inputs.rankings}; wrote {', '.join(map(str, written))}", flush=True)


if __name__ == "__main__":
    main()
