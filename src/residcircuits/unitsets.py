"""Unit sets scored by the encoders: the top-k of each ranking, plus two random controls per size.

- `rand_alk` (AlKhamissi random_mask.py): k units drawn uniformly over every unit of every layer, excluding the
  langloc_last top-k. Seeds 42 to 51, shared by every selection.
- `rand_lm:<selection>`: layer-matched to the selection (same count per layer), excluding the selection's units.
  Seeds 1000 to 1009.

Units are indexed layer-major: unit u is dimension u % D of layer u // D.
"""

from dataclasses import dataclass

import numpy as np

from residcircuits.registry import k_of

N_SEEDS = 10
RAND_ALK_SEED = 42
RAND_LM_SEED = 1000


@dataclass(frozen=True, eq=False)
class UnitSet:
    selection: str  # "langloc_last", "task:Lan__npi", "rand_alk", "rand_lm:<selection>"
    kind: str  # "selected" or "random"
    seed: int  # -1 for a selected set
    pct: float
    k: int
    idx: np.ndarray  # (k,) unit indices, in draw order


def _layer_matched(sel: np.ndarray, D: int, nL: int, seed: int) -> np.ndarray:
    counts = np.bincount(sel // D, minlength=nL)
    taken = np.zeros(nL * D, bool)
    taken[sel] = True
    rng = np.random.default_rng(seed)
    return np.concatenate([L * D + rng.choice(np.flatnonzero(~taken[L * D : (L + 1) * D]), c, replace=False)
                           for L, c in enumerate(counts) if c > 0])


def build_unit_sets(orders: dict[str, np.ndarray], U: int, D: int, nL: int, pcts, layer_matched: bool = True
                    ) -> list[UnitSet]:
    """Per size: 10 rand_alk sets, then per ranking (in `orders` order) its top-k and, if layer_matched, its 10
    rand_lm sets. `orders` maps a selection name to a full rank order over the U = nL * D units and must hold
    "langloc_last"."""
    if U != nL * D:
        raise ValueError(f"U = {U} is not nL * D = {nL} * {D}")
    sets = []
    for pct in pcts:
        k = k_of(pct, U)
        pool = np.ones(U, bool)
        pool[orders["langloc_last"][:k]] = False
        pool = np.flatnonzero(pool)
        sets += [UnitSet("rand_alk", "random", s, pct, k,
                         np.random.default_rng(RAND_ALK_SEED + s).choice(pool, k, replace=False))
                 for s in range(N_SEEDS)]
        for name, order in orders.items():
            sel = order[:k]
            sets.append(UnitSet(name, "selected", -1, pct, k, sel))
            if layer_matched:
                sets += [UnitSet(f"rand_lm:{name}", "random", s, pct, k, _layer_matched(sel, D, nL, RAND_LM_SEED + s))
                         for s in range(N_SEEDS)]
    return sets
