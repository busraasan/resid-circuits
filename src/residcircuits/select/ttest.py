"""Localizer-style task selection: Welch t on |activation|, well-formed vs ill-formed, ranked by signed t.

Per task, over every token-aligned example (a localizer does not condition on behaviour):
  well-formed  clean prompt + clean_correct,   corrupted prompt + clean_incorrect (its correct answer)
  ill-formed   clean prompt + clean_incorrect, corrupted prompt + clean_correct
at the last token of the appended answer. Only tasks with an attribution circuit under paths.results are ranked,
so the task set matches attribution patching.

Writes tasksel_ttest/<alias>/<Domain>__<task>/resid_attribution.npy (signed t, L x D), resid_t_abs.npy, meta.json.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from residcircuits.models import blocks, hook_residual
from residcircuits.paths import Paths
from residcircuits.registry import MODELS
from residcircuits.select import Ranking
from residcircuits.select.attribution import SCORE_FILE
from residcircuits.select.tasks import Task, aligned, load_task, n_bos, pad, sequences

BATCH = 16


@torch.no_grad()
def _moments(model, ids: list[torch.Tensor]) -> tuple[int, torch.Tensor, torch.Tensor]:
    """(n, mean, unbiased variance) per unit of |activation| at each sequence's last token, streamed in float64."""
    n_layers = len(blocks(model))
    s = ss = None
    for i in range(0, len(ids), BATCH):
        batch = ids[i : i + BATCH]
        store = {}
        handles = hook_residual(model, store)
        model(pad(batch).to(model.device))
        for h in handles:
            h.remove()
        a = torch.stack([torch.stack([store[layer][j, len(x) - 1] for layer in range(n_layers)])
                         for j, x in enumerate(batch)])
        a = a.double().abs().flatten(1)  # (B, L * D)
        s = a.sum(0) if s is None else s + a.sum(0)
        ss = (a * a).sum(0) if ss is None else ss + (a * a).sum(0)
    n = len(ids)
    m = s / n
    return n, m, ((ss - n * m * m) / (n - 1)).clamp_min(0)


def rank_task(model, tok, task: Task, bos: int) -> Ranking:
    if task.single_answer:
        raise ValueError(f"{task.dirname}: the well- vs ill-formed contrast needs a dual-answer task")
    keep = aligned(tok, task)
    prompts = [task.clean_prompts[i] for i in keep] + [task.corrupted_prompts[i] for i in keep]
    cc, ci = [task.correct[i] for i in keep], [task.incorrect[i] for i in keep]
    good, _ = sequences(tok, prompts, cc + ci, bos)
    bad, _ = sequences(tok, prompts, ci + cc, bos)
    n1, m1, v1 = _moments(model, good)
    n2, m2, v2 = _moments(model, bad)
    t = ((m1 - m2) / torch.sqrt(v1 / n1 + v2 / n2)).cpu().numpy()
    n_layers, d = len(blocks(model)), model.config.hidden_size
    t = np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0).reshape(n_layers, d).astype(np.float32)
    if np.abs(t).max() <= 1e-6:
        raise ValueError(f"{task.dirname}: degenerate contrast (t == 0 everywhere)")
    ranking = Ranking.of(t, {})
    ranking.meta.update(
        method="welch_t_abs_activation_answer_last_token", contrast="well_formed_vs_ill_formed", rank="signed_t",
        n_well=n1, n_ill=n2, n_total=len(task), n_aligned=len(keep), max_t=float(t.max()),
        max_abs_t=float(np.abs(t).max()), top1pct_mean_layer=float((ranking.top(1) // d).mean()), n_layers=n_layers,
        n_bos=bos, source=task.source,
    )
    return ranking


def write(out: Path, ranking: Ranking) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / SCORE_FILE, ranking.score)
    np.save(out / "resid_t_abs.npy", np.abs(ranking.score))
    (out / "meta.json").write_text(json.dumps(ranking.meta, indent=2))


def run(alias: str, paths: Paths, model, tok, specs: list[tuple[str, str]]) -> None:
    for domain, name in specs:
        t0 = time.time()
        dirname = f"{domain}__{name}"
        if not (paths.results / "attribution" / alias / dirname / SCORE_FILE).exists():
            print(f"ttest {dirname}: no attribution circuit (failed the accuracy filter or not run), skipped", flush=True)
            continue
        ranking = rank_task(model, tok, load_task(paths, domain, name), n_bos(MODELS[alias], "ttest", domain))
        write(paths.results / "tasksel_ttest" / alias / dirname, ranking)
        print(f"ttest {dirname}: n_aligned {ranking.meta['n_aligned']} max t {ranking.meta['max_t']:.1f} "
              f"({time.time() - t0:.1f}s)", flush=True)
