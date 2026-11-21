"""Unit sets: the random controls keep their contract, and for gpt2-large they equal the reference code's draws."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from residcircuits.config import TaskSelection, TaskSet
from residcircuits.encode import Inputs, load_orders, voxel_unit_sets
from residcircuits.paths import load_paths
from residcircuits.unitsets import N_SEEDS, build_unit_sets
from residcircuits.registry import TASKS

REPO = Path(__file__).resolve().parents[1]
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
PATHS = load_paths(PATHS_FILE) if PATHS_FILE.exists() else None
HAVE_DATA = PATHS is not None and PATHS.reference_results.exists() and PATHS.tuckute_allroi_csv.exists()
MODEL = "gpt2-large"


class Contract(unittest.TestCase):
    nL, D = 6, 50

    def setUp(self):
        rng = np.random.default_rng(0)
        U = self.nL * self.D
        self.orders = {"langloc_last": rng.permutation(U), "task:x": rng.permutation(U)}
        self.sets = build_unit_sets(self.orders, U, self.D, self.nL, (2, 10))

    def test_order_per_size(self):
        names = [(u.pct, u.selection, u.seed) for u in self.sets]
        per_size = ([("rand_alk", s) for s in range(N_SEEDS)]
                    + [(n, -1) if s is None else (f"rand_lm:{n}", s)
                       for n in self.orders for s in [None, *range(N_SEEDS)]])
        self.assertEqual(names, [(p, n, s) for p in (2, 10) for n, s in per_size])

    def test_rand_alk_avoids_langloc_top_k(self):
        for u in self.sets:
            if u.selection == "rand_alk":
                self.assertEqual(len(set(u.idx.tolist())), u.k)
                self.assertFalse(set(u.idx.tolist()) & set(self.orders["langloc_last"][: u.k].tolist()))

    def test_rand_lm_matches_layers_and_avoids_the_selection(self):
        for u in self.sets:
            if u.selection.startswith("rand_lm:"):
                sel = self.orders[u.selection.removeprefix("rand_lm:")][: u.k]
                self.assertTrue(np.array_equal(np.bincount(u.idx // self.D, minlength=self.nL),
                                               np.bincount(sel // self.D, minlength=self.nL)))
                self.assertFalse(set(u.idx.tolist()) & set(sel.tolist()))

    def test_seeds_differ_and_repeat(self):
        alk = [u.idx for u in self.sets if u.selection == "rand_alk" and u.pct == 10]
        self.assertFalse(np.array_equal(alk[0], alk[1]))
        again = build_unit_sets(self.orders, self.nL * self.D, self.D, self.nL, (10,))
        self.assertTrue(np.array_equal(again[0].idx, alk[0]))


class _TorchRecorder:
    """Stands in for `torch` inside the reference module and records every index array given to as_tensor."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return getattr(torch, name)

    def as_tensor(self, a, **kw):
        self.calls.append(np.array(a))
        return torch.as_tensor(a, **kw)


@unittest.skipUnless(HAVE_DATA, "needs paths.yaml with reference_results and tuckute_allroi_csv")
class EqualsReference(unittest.TestCase):
    """gpt2-large, 2 sizes each. Inputs are read from the reference results root; nothing is written there."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(PATHS.reference_results.parent / "scripts"))
        cls.ref = PATHS.reference_results
        cls.inputs = Inputs(cls.ref, cls.ref, TaskSelection.attribution)
        _, cls.nL, cls.D = np.load(cls.ref / "tuckute_feats" / f"{MODEL}.npy", mmap_mode="r").shape

    def test_roi_sets_equal_encode_tuckute_draws(self):
        """Run the reference encode_tuckute.main with its ridge stubbed out; record the unit columns it scores."""
        import common_alk
        import encode_tuckute

        pcts, tasks = [0.03125, 1], ["Lan__npi", "Lan__wug"]
        rec = _TorchRecorder()
        stub = lambda X, Y, folds, dev: np.zeros(Y.shape[1])  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(common_alk, "PERCENTS", pcts), \
                mock.patch.object(common_alk, "RESULTS", Path(tmp)), \
                mock.patch.object(common_alk, "rdir", lambda name, kind: self.ref / name), \
                mock.patch.object(encode_tuckute, "cv_r", stub), \
                mock.patch.object(encode_tuckute, "torch", rec), \
                mock.patch.object(sys, "argv", ["encode_tuckute.py", "--model", MODEL, "--tasks", *tasks]):
            encode_tuckute.main()
            ref = pd.read_csv(Path(tmp) / "encoding" / f"{MODEL}.csv")
        n_targets = (ref.selection == "all_units").sum()
        meta = ref.iloc[n_targets::n_targets]  # one row per scored set, in call order

        ours = build_unit_sets(load_orders(self.inputs, MODEL, tasks), self.nL * self.D, self.D, self.nL, pcts)
        self.assertEqual(len(ours), len(rec.calls))
        self.assertEqual([(u.pct, u.k, u.selection, u.kind, u.seed) for u in ours],
                         list(meta[["pct", "k", "selection", "kind", "seed"]].itertuples(index=False, name=None)))
        for u, cols in zip(ours, rec.calls):
            self.assertTrue(np.array_equal(np.sort(u.idx), cols), (u.pct, u.selection, u.seed))

    def test_voxel_sets_equal_moth_voxel_encode_unit_sets(self):
        import moth_voxel_encode

        pcts = [0.0625, 0.125]
        # Every Lan task, as in the reference run that wrote moth_voxel_encode_lan8 (its --tasks flag sets TASKS).
        with mock.patch.object(moth_voxel_encode, "PCTS", pcts), \
                mock.patch.object(moth_voxel_encode, "TASKS", list(TASKS["lan"])):
            ref = moth_voxel_encode.unit_sets(MODEL, "resid", self.nL * self.D)
        ours = voxel_unit_sets(self.inputs, MODEL, TaskSet.lan, self.nL, self.D, pcts)
        self.assertEqual([(u.pct, u.selection, u.seed) for u in ours], [(p, n, s) for p, n, s, _ in ref])
        for u, (_, _, _, idx) in zip(ours, ref):
            self.assertTrue(np.array_equal(u.idx, idx), (u.pct, u.selection, u.seed))


if __name__ == "__main__":
    unittest.main()
