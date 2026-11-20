"""Unit selection: rank every residual unit (layer, dim) by how selective it is for a contrast or a task."""

from dataclasses import dataclass

import numpy as np

from residcircuits.registry import k_of


@dataclass(frozen=True)
class Ranking:
    order: np.ndarray  # (U,) int32 flat unit ids (layer * D + dim), most selective first
    score: np.ndarray  # (L, D) float32, as written to disk
    meta: dict

    @classmethod
    def of(cls, score: np.ndarray, meta: dict) -> "Ranking":
        """Rank by score descending, stable, at the precision of `score`: a float64 score ranks before the float32
        cast, as the langloc reference does."""
        order = np.argsort(-score.ravel(), kind="stable").astype(np.int32)
        return cls(order=order, score=score.astype(np.float32), meta=meta)

    def top(self, pct: float) -> np.ndarray:
        return self.order[: k_of(pct, self.order.size)]
