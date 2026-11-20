"""Residual hooks capture every block output; the Moth word timing and the features equal the reference.

The hook tests build tiny random models on CPU. The parity tests need paths.yaml with the data, the reference
results, and this pipeline's results (python -m residcircuits.activations on a GPU node).
"""

import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import transformers

from residcircuits import activations as A
from residcircuits.data.moth import STORIES
from residcircuits.models import blocks, hook_residual
from residcircuits.paths import load_paths

REPO = Path(__file__).resolve().parents[1]
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
PATHS = load_paths(PATHS_FILE) if PATHS_FILE.exists() else None
HAVE_DATA = PATHS is not None and PATHS.moth_data.exists() and PATHS.reference_results.exists()
PARITY_MODELS = ("gpt2-large",)

TINY = {
    "gpt2": transformers.GPT2Config(n_layer=3, n_embd=16, n_head=2, vocab_size=50, n_positions=32),
    "llama": transformers.LlamaConfig(num_hidden_layers=3, hidden_size=16, intermediate_size=32,
                                      num_attention_heads=2, num_key_value_heads=2, vocab_size=50),
    "gemma": transformers.GemmaConfig(num_hidden_layers=3, hidden_size=16, intermediate_size=32, head_dim=8,
                                      num_attention_heads=2, num_key_value_heads=1, vocab_size=50),
    "phi3": transformers.Phi3Config(num_hidden_layers=3, hidden_size=16, intermediate_size=32,
                                    num_attention_heads=2, num_key_value_heads=2, vocab_size=50, pad_token_id=0),
    "falcon": transformers.FalconConfig(num_hidden_layers=3, hidden_size=16, num_attention_heads=2, vocab_size=50),
}


class HookShapes(unittest.TestCase):
    def test_every_block_output_is_captured(self):
        for family, cfg in TINY.items():
            with self.subTest(family=family):
                torch.manual_seed(0)
                model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
                store = {}
                handles = hook_residual(model, store)
                ids = torch.randint(0, 50, (2, 5))
                with torch.no_grad():
                    hidden = model(ids, output_hidden_states=True).hidden_states
                for h in handles:
                    h.remove()
                self.assertEqual(len(blocks(model)), 3)
                self.assertEqual(sorted(store), [0, 1, 2])
                for i in range(3):
                    self.assertEqual(tuple(store[i].shape), (2, 5, 16))
                # hidden_states[i + 1] is block i's output, except the last, which has the final norm applied
                for i in range(2):
                    torch.testing.assert_close(store[i], hidden[i + 1], rtol=0, atol=0)

    def test_keep_grad_retains_the_gradient(self):
        model = transformers.AutoModelForCausalLM.from_config(TINY["gpt2"])
        model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
        store = {}
        hook_residual(model, store, keep_grad=True)
        model(torch.randint(0, 50, (1, 4))).logits.sum().backward()
        self.assertEqual(tuple(store[0].grad.shape), (1, 4, 16))


def _reference_moth():
    ref = PATHS.reference_results.parents[1]
    sys.path.insert(0, str(ref))
    import circuit_brain.utils  # noqa: F401  (the reference's import order)

    spec = importlib.util.spec_from_file_location("ref_moth", ref / "moth_encoding_pipeline" / "dproc" / "moth.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ds = object.__new__(mod.MothReading)
    ds.ddir, ds.subject_idxs = PATHS.moth_data, ["01"]
    ds._story_to_textgrid = ds._match_stories_to_textgrids()
    return ds


@unittest.skipUnless(HAVE_DATA, "needs paths.yaml with moth_data and reference_results")
class MothWords(unittest.TestCase):
    def test_textgrids_and_words_equal_the_reference(self):
        ref = _reference_moth()
        got = A.story_textgrids(PATHS.moth_data)
        self.assertEqual(list(got), list(STORIES))
        for sid in STORIES:
            self.assertEqual(got[sid], ref._story_to_textgrid[sid])
            self.assertEqual(A.story_words(got[sid]), ref._load_story_words(sid))


def _have_results(*parts):
    return HAVE_DATA and (PATHS.results.joinpath(*parts)).exists()


def _max_diff(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).max())


class FeatureParity(unittest.TestCase):
    """New features equal the reference artifacts within 1e-5 after the fp16 cast."""

    @unittest.skipUnless(_have_results("tuckute_feats"), "needs tuckute_feats under paths.results")
    def test_tuckute(self):
        new, ref = PATHS.results / "tuckute_feats", PATHS.reference_results / "tuckute_feats"
        np.testing.assert_array_equal(np.load(new / "item_ids.npy"), np.load(ref / "item_ids.npy"))
        for alias in PARITY_MODELS:
            a, b = np.load(new / f"{alias}.npy"), np.load(ref / f"{alias}.npy")
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
            self.assertLessEqual(_max_diff(a, b), 1e-5, alias)

    @unittest.skipUnless(_have_results("moth_feats"), "needs moth_feats under paths.results")
    def test_moth(self):
        for alias in PARITY_MODELS:
            new, ref = PATHS.results / "moth_feats" / alias, PATHS.reference_results / "moth_feats" / alias
            np.testing.assert_array_equal(np.load(new / "shape.npy"), np.load(ref / "shape.npy"))
            for sid in STORIES:
                a, b = np.load(new / f"tr_story{sid}.npy"), np.load(ref / f"tr_story{sid}.npy")
                self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
                self.assertLessEqual(_max_diff(a, b), 1e-5, f"{alias} story {sid}")


if __name__ == "__main__":
    unittest.main()
