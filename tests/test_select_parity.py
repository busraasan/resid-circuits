"""Rankings under paths.results equal the reference rankings and the goldens.

Top-k sets must be identical at all 8 sizes; a failure names the overlap fraction of each differing (task, size).
Needs paths.yaml with reference_results and this pipeline's selection results (python -m residcircuits.select).
Print the full comparison with: PYTHONPATH=src python tests/test_select_parity.py --report
"""

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

from residcircuits.paths import load_paths
from residcircuits.registry import PERCENTS, k_of

REPO = Path(__file__).resolve().parents[1]
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
PATHS = load_paths(PATHS_FILE) if PATHS_FILE.exists() else None
ALIASES = ("gpt2-large", "gemma-2b")
ATTR_FIELDS = ("n_total", "n_after_alignment_filter", "both_correct_accuracy", "passes_filter")
TTEST_FIELDS = ("max_t", "n_aligned")


def _golden(name: str) -> dict:
    data = json.loads((REPO / "golden" / f"{name}.json").read_text())
    (source,) = data["sources"].values()
    return {(m, t, f): v for m, t, f, v in source["cells"]}


def _order(score: np.ndarray) -> np.ndarray:
    return np.argsort(-score.ravel(), kind="stable")


def overlaps(new_order: np.ndarray, ref_order: np.ndarray) -> dict[float, float]:
    """|new top-k ∩ ref top-k| / k at each size."""
    out = {}
    for pct in PERCENTS:
        k = k_of(pct, ref_order.size)
        out[pct] = len(np.intersect1d(new_order[:k], ref_order[:k])) / k
    return out


def _dirs(method: str, alias: str):
    new, ref = PATHS.results / method / alias, PATHS.reference_results / method / alias
    return new, ref


def langloc_rows(alias):
    new, ref = _dirs("langloc", alias)
    rows = []
    for pool in ("last", "mean"):
        if (new / f"langloc_{pool}.npz").exists():
            a, b = np.load(new / f"langloc_{pool}.npz"), np.load(ref / f"langloc_{pool}.npz")
            rows.append((f"langloc_{pool}", overlaps(a["order"], b["order"]),
                         {"order_equal": bool(np.array_equal(a["order"], b["order"])),
                          "t_max_abs_diff": float(np.nanmax(np.abs(np.where(np.isinf(b["t"]), 0, a["t"] - b["t"]))))}))
    return rows


def score_rows(method, alias, meta_file, fields, golden):
    new, ref = _dirs(method, alias)
    rows = []
    for task in sorted({t for m, t, _ in golden if m == alias}):
        if not (new / task / meta_file).exists():
            continue
        meta = json.loads((new / task / meta_file).read_text())
        diffs = {f: (meta[f], golden[(alias, task, f)]) for f in fields if meta[f] != golden[(alias, task, f)]}
        ov = None
        if (ref / task / "resid_attribution.npy").exists():
            new_score = new / task / "resid_attribution.npy"
            ov = overlaps(_order(np.load(new_score)), _order(np.load(ref / task / "resid_attribution.npy"))) \
                if new_score.exists() else "missing"
        rows.append((task, ov, diffs))
    return rows


def all_rows(alias):
    return {
        "langloc": langloc_rows(alias),
        "attribution": score_rows("attribution", alias, "baselines.json", ATTR_FIELDS, _golden("accuracies")),
        "ttest": score_rows("tasksel_ttest", alias, "meta.json", TTEST_FIELDS, _golden("ttest_selection")),
    }


def _have(method, alias):
    return PATHS is not None and (PATHS.results / method / alias).exists()


class Parity(unittest.TestCase):
    def check(self, rows, n_expected):
        self.assertEqual(len(rows), n_expected, "missing outputs")
        for name, ov, diffs in rows:
            with self.subTest(name=name):
                self.assertNotEqual(ov, "missing", "reference has a score, new run has none")
                if isinstance(ov, dict):
                    bad = {pct: f for pct, f in ov.items() if f != 1.0}
                    self.assertFalse(bad, f"top-k overlap fraction below 1 at {bad}")
                if name.startswith("langloc"):
                    continue
                self.assertFalse(diffs, f"field (new, golden) differ: {diffs}")

    def test_langloc_last(self):
        for alias in ALIASES:
            if _have("langloc", alias):
                with self.subTest(alias=alias):
                    self.check([r for r in langloc_rows(alias) if r[0] == "langloc_last"], 1)

    def test_attribution(self):
        for alias in ALIASES:
            if _have("attribution", alias):
                with self.subTest(alias=alias):
                    self.check(all_rows(alias)["attribution"], 29)

    def test_ttest(self):
        for alias in ALIASES:
            if _have("tasksel_ttest", alias):
                with self.subTest(alias=alias):
                    self.check(all_rows(alias)["ttest"], 8)


def report():
    for alias in ALIASES:
        for method, rows in all_rows(alias).items():
            for name, ov, diffs in rows:
                ovs = "n/a" if ov is None else ov if isinstance(ov, str) else \
                    " ".join(f"{f:.4f}" for f in ov.values())
                print(f"{alias:11s} {method:11s} {name:42s} overlap@8 sizes: {ovs}  diffs: {diffs or 'none'}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        unittest.main()
