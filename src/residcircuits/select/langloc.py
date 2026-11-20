"""AlKhamissi language localizer: Welch t on |activation|, 240 sentences vs 240 nonword lists, ranked by signed t.

Writes langloc/<alias>/langloc_{last,mean}.npz with t, p, p_fdr (BH), order, n_layers, d_model, percents and
sets_<pct> (the top-k unit ids at each size).
"""

from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, ttest_ind

from residcircuits.activations import langloc_reps, langloc_stimuli
from residcircuits.models import blocks
from residcircuits.paths import Paths
from residcircuits.registry import PERCENTS
from residcircuits.select import Ranking

POOLS = ("last", "mean")


def welch_abs(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(t, p) per unit of Welch's t-test on |a| vs |b|, each (n, L, D). A NaN t (constant unit) becomes -inf."""
    t, p = ttest_ind(np.abs(a.reshape(len(a), -1)), np.abs(b.reshape(len(b), -1)), axis=0, equal_var=False)
    return np.nan_to_num(t, nan=-np.inf), p


def rank(sentences: np.ndarray, nonwords: np.ndarray, pool: str) -> tuple[Ranking, np.ndarray]:
    """(ranking by float64 t, p-values) for one pooling of the (n, L, D) representations."""
    t, p = welch_abs(sentences, nonwords)
    shape = sentences.shape[1:]
    return Ranking.of(t.reshape(shape), {"method": "langloc", "pool": pool}), p


def write(out: Path, ranking: Ranking, p: np.ndarray) -> None:
    n_layers, d = ranking.score.shape
    p_fdr = false_discovery_control(np.nan_to_num(p, nan=1.0))
    sets = {f"sets_{pct:g}": ranking.top(pct) for pct in PERCENTS}
    np.savez_compressed(out / f"langloc_{ranking.meta['pool']}.npz", t=ranking.score.ravel(), p=p, p_fdr=p_fdr,
                        order=ranking.order, n_layers=n_layers, d_model=d, percents=np.array(PERCENTS), **sets)


def run(alias: str, paths: Paths, model, tok) -> None:
    sentences, nonwords = langloc_stimuli(paths.langloc_stimuli)
    s_last, s_mean = langloc_reps(model, tok, sentences)
    n_last, n_mean = langloc_reps(model, tok, nonwords)
    out = paths.results / "langloc" / alias
    out.mkdir(parents=True, exist_ok=True)
    for pool, s, n in (("last", s_last, n_last), ("mean", s_mean, n_mean)):
        ranking, p = rank(s, n, pool)
        write(out, ranking, p)
        top = ranking.top(1) // ranking.score.shape[1]
        print(f"langloc {pool}: max t {ranking.score.max():.1f}; top-1% mean layer {top.mean():.1f}/{len(blocks(model))}",
              flush=True)
