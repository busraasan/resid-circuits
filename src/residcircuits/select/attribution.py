"""Attribution patching on the residual stream (LLM_Modularity scripts/run_attribution.py, ported to HF hooks).

Per task, over the token-aligned examples:
  dual-answer   correct when lp(correct | clean) > lp(incorrect | clean) and lp(incorrect | corrupted) >
                lp(correct | corrupted); baselines are the mean lp(correct) - lp(incorrect) on clean and corrupted
  single-answer correct when the joint lp of clean prompt + answer beats corrupted prompt + answer (BLiMP);
                baselines are the mean lp(answer | prompt) on clean and corrupted
The task passes when the both-correct share is at least MIN_ACCURACY. Over the both-correct examples, the metric
(mean corrupted difference - corrupted baseline) / (clean baseline - corrupted baseline) is backpropagated and

    score[layer, d] = sum_i grad[i, last prompt token, d] * (clean_act - corrupted_act)[i, last prompt token, d]

Writes attribution/<alias>/<Domain>__<task>/baselines.json, and resid_attribution.npy (L, D) float32 if it passes.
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
from residcircuits.select.tasks import Task, aligned, answer_logprob, joint_logprob, load_task, n_bos, pad, sequences

BATCH = 8
MIN_ACCURACY = 0.60
SCORE_FILE = "resid_attribution.npy"

Seqs = tuple[list[torch.Tensor], list[int]]  # (token ids, prompt lengths)


@torch.no_grad()
def _logprobs(model, seqs: Seqs, joint_too: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(answer lp, joint lp if joint_too) per sequence, in batches of BATCH, as float32 tensors."""
    ids, plens = seqs
    cond, joint = [], []
    for s in range(0, len(ids), BATCH):
        logits = model(pad(ids[s : s + BATCH]).to(model.device)).logits.float()
        for i, x in enumerate(ids[s : s + BATCH]):
            lg, x = logits[i, : len(x)], x.to(model.device)
            cond.append(answer_logprob(lg, x, plens[s + i]).item())
            if joint_too:
                joint.append(joint_logprob(lg, x).item())
    return torch.tensor(cond), torch.tensor(joint) if joint_too else None


def _batch_answer_lp(logits: torch.Tensor, seqs: Seqs, idx) -> torch.Tensor:
    ids, plens = seqs
    return torch.stack([answer_logprob(logits[b, : len(ids[j])].float(), ids[j].to(logits.device), plens[j])
                        for b, j in enumerate(idx)])


def _attribute(model, clean: Seqs, corrupted: Seqs, examples: np.ndarray, base: dict,
               corrupted_incorrect: Seqs | None) -> np.ndarray:
    """(L, D) float32 attribution summed over `examples`, at each sequence's last prompt token."""
    n_layers = len(blocks(model))
    attr = torch.zeros(n_layers, model.config.hidden_size, dtype=torch.float64, device=model.device)
    cb, rb = base["clean_baseline"], base["corrupted_baseline"]
    for s in range(0, len(examples), BATCH):
        idx = examples[s : s + BATCH]
        with torch.no_grad():
            if corrupted_incorrect is not None:
                ri = pad([corrupted_incorrect[0][j] for j in idx]).to(model.device)
                ri_lp = _batch_answer_lp(model(ri).logits, corrupted_incorrect, idx)
            store = {}
            handles = hook_residual(model, store)
            model(pad([clean[0][j] for j in idx]).to(model.device))
            for h in handles:
                h.remove()
            clean_act = torch.stack([torch.stack([store[layer][b, clean[1][j] - 1] for layer in range(n_layers)])
                                     for b, j in enumerate(idx)])  # (B, L, D)
        store = {}
        handles = hook_residual(model, store, keep_grad=True)
        logits = model(pad([corrupted[0][j] for j in idx]).to(model.device)).logits
        for h in handles:
            h.remove()
        lp = _batch_answer_lp(logits, corrupted, idx)
        diff = lp if corrupted_incorrect is None else lp - ri_lp
        ((diff.mean() - rb) / (cb - rb)).backward()
        for b, j in enumerate(idx):
            p = corrupted[1][j] - 1
            for layer in range(n_layers):
                h = store[layer]
                attr[layer] += h.grad[b, p].double() * (clean_act[b, layer].double() - h[b, p].detach().double())
        del store, logits
    if attr.is_cuda:
        torch.cuda.empty_cache()
    return attr.cpu().numpy().astype(np.float32)


def _dual(model, task: Task, keep: list[int], tok, bos: int) -> tuple[dict, tuple]:
    cp, rp = [task.clean_prompts[i] for i in keep], [task.corrupted_prompts[i] for i in keep]
    cc, ci = [task.correct[i] for i in keep], [task.incorrect[i] for i in keep]
    seqs = {k: sequences(tok, p, a, bos) for k, p, a in (("cc", cp, cc), ("ci", cp, ci), ("rc", rp, cc), ("ri", rp, ci))}
    lp = {k: _logprobs(model, v)[0] for k, v in seqs.items()}
    clean_ok, corr_ok = lp["cc"] > lp["ci"], lp["ri"] > lp["rc"]
    both = (clean_ok & corr_ok).numpy()
    bc = np.flatnonzero(both)
    base = dict(n_total=len(task), n_after_alignment_filter=len(keep),
                clean_accuracy=clean_ok.float().mean().item(), corrupted_accuracy=corr_ok.float().mean().item(),
                both_correct_accuracy=float(both.mean()) if keep else 0.0, n_both_correct=len(bc))
    if len(bc):
        base["clean_baseline"] = (lp["cc"][bc] - lp["ci"][bc]).mean().item()
        base["corrupted_baseline"] = (lp["rc"][bc] - lp["ri"][bc]).mean().item()
    return base, (seqs["cc"], seqs["rc"], bc, seqs["ri"])


def _single(model, task: Task, keep: list[int], tok, bos: int) -> tuple[dict, tuple]:
    ans = [task.correct[i] for i in keep]
    clean = sequences(tok, [task.clean_prompts[i] for i in keep], ans, bos)
    corrupted = sequences(tok, [task.corrupted_prompts[i] for i in keep], ans, bos)
    (c_cond, c_joint), (r_cond, r_joint) = _logprobs(model, clean, True), _logprobs(model, corrupted, True)
    ok = (c_joint > r_joint).numpy()
    bc = np.flatnonzero(ok)
    acc = float(ok.mean()) if keep else 0.0
    base = dict(mode="single_answer", n_total=len(task), n_after_alignment_filter=len(keep), clean_accuracy=acc,
                corrupted_accuracy=acc, both_correct_accuracy=acc, n_both_correct=len(bc))
    if len(bc):
        base["clean_baseline"] = c_cond[bc].mean().item()
        base["corrupted_baseline"] = r_cond[bc].mean().item()
    return base, (clean, corrupted, bc, None)


def rank_task(model, tok, task: Task, bos: int) -> tuple[dict, Ranking | None]:
    """(baselines, ranking or None when the task fails the accuracy filter)."""
    keep = aligned(tok, task)
    base, (clean, corrupted, bc, ri) = (_single if task.single_answer else _dual)(model, task, keep, tok, bos)
    base["passes_filter"] = base["both_correct_accuracy"] >= MIN_ACCURACY
    base["n_bos"] = bos
    base["source"] = task.source
    if not base["passes_filter"]:
        return base, None
    return base, Ranking.of(_attribute(model, clean, corrupted, bc, base, ri), base)


def write(out: Path, base: dict, ranking: Ranking | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "baselines.json").write_text(json.dumps(base, indent=2))
    if ranking is None:
        (out / SCORE_FILE).unlink(missing_ok=True)
    else:
        np.save(out / SCORE_FILE, ranking.score)


def run(alias: str, paths: Paths, model, tok, specs: list[tuple[str, str]]) -> None:
    # make activations differentiable although the parameters are frozen
    hook = model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    try:
        for domain, name in specs:
            t0 = time.time()
            task = load_task(paths, domain, name)
            base, ranking = rank_task(model, tok, task, n_bos(MODELS[alias], "attribution", domain))
            write(paths.results / "attribution" / alias / task.dirname, base, ranking)
            print(f"attribution {task.dirname}: aligned {base['n_after_alignment_filter']}/{base['n_total']} "
                  f"both-correct {base['both_correct_accuracy']:.4f} pass={base['passes_filter']} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    finally:
        hook.remove()
