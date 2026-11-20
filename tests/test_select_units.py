"""Ranking order and sizes; t-test and attribution behaviour on a tiny random gpt2 on CPU (gpt2 tokenizer from the HF
cache)."""

import os
import unittest
from pathlib import Path

import numpy as np
import torch
import transformers

from residcircuits.paths import load_paths
from residcircuits.registry import PERCENTS, k_of
from residcircuits.select import Ranking, attribution, ttest
from residcircuits.select.langloc import welch_abs
from residcircuits.select.tasks import Task

REPO = Path(__file__).resolve().parents[1]
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
PATHS = load_paths(PATHS_FILE) if PATHS_FILE.exists() else None
HAVE_TOK = PATHS is not None and (PATHS.hf_cache / "hub" / "models--gpt2-large").exists()


class RankingOrder(unittest.TestCase):
    def test_descending_stable_and_sized(self):
        score = np.array([[1.0, 3.0, 3.0], [-np.inf, 2.0, 0.0]])
        r = Ranking.of(score, {})
        self.assertEqual(r.order.tolist(), [1, 2, 4, 0, 5, 3])
        self.assertEqual((r.order.dtype, r.score.dtype), (np.int32, np.float32))
        big = Ranking.of(np.random.default_rng(0).normal(size=(36, 1280)), {})
        for pct in PERCENTS:
            self.assertEqual(len(big.top(pct)), k_of(pct, 36 * 1280))

    def test_float64_score_ranks_before_the_cast(self):
        a, b = 1.0 + 1e-12, 1.0  # equal in float32, ordered in float64
        self.assertEqual(Ranking.of(np.array([[b, a]]), {}).order.tolist(), [1, 0])
        self.assertEqual(Ranking.of(np.array([[b, a]], np.float32), {}).order.tolist(), [0, 1])

    def test_welch_marks_constant_units_minus_inf(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(20, 2, 3)), rng.normal(size=(20, 2, 3))
        a[:, 0, 0] = b[:, 0, 0] = 1.0
        t, _ = welch_abs(a, b)
        self.assertEqual(t[0], -np.inf)
        self.assertTrue(np.isfinite(t[1:]).all())


@unittest.skipUnless(HAVE_TOK, "needs the gpt2 tokenizer in the HF cache")
class TinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = transformers.AutoTokenizer.from_pretrained("gpt2-large", cache_dir=PATHS.hf_cache / "hub")
        torch.manual_seed(0)
        cfg = transformers.GPT2Config(n_layer=2, n_embd=16, n_head=2, n_positions=64)
        cls.model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
        for p in cls.model.parameters():
            p.requires_grad_(False)

    def task(self, clean, corrupted, correct, incorrect):
        return Task("Lan", "toy", clean, corrupted, correct, incorrect, {})

    def test_ttest_fails_loudly_on_a_degenerate_contrast(self):
        same = self.task(["The keys"] * 4, ["The keys"] * 4, [" are"] * 4, [" are"] * 4)
        with self.assertRaisesRegex(ValueError, "degenerate contrast"):
            ttest.rank_task(self.model, self.tok, same, bos=0)

    def test_ttest_ranks_a_real_contrast(self):
        t = self.task(["The key", "The keys", "A dog", "The dogs"], ["The keys", "The key", "The dogs", "A dog"],
                      [" is", " are", " runs", " run"], [" are", " is", " run", " runs"])
        r = ttest.rank_task(self.model, self.tok, t, bos=0)
        self.assertEqual(r.score.shape, (2, 16))
        self.assertEqual((r.meta["n_well"], r.meta["n_ill"], r.meta["n_aligned"]), (8, 8, 4))

    def test_attribution_writes_baselines_and_a_score_only_when_passing(self):
        hook = self.model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
        try:
            t = self.task(["The key"] * 3, ["The keys"] * 3, [" is"] * 3, [" are"] * 3)
            base, ranking = attribution.rank_task(self.model, self.tok, t, bos=0)
        finally:
            hook.remove()
        self.assertEqual((base["n_total"], base["n_after_alignment_filter"]), (3, 3))
        self.assertEqual(base["passes_filter"], ranking is not None)
        if ranking is not None:
            self.assertEqual(ranking.score.shape, (2, 16))
            self.assertTrue(np.isfinite(ranking.score).all())


if __name__ == "__main__":
    unittest.main()
