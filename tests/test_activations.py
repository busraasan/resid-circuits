"""Residual hooks capture every block output. The tests build tiny random models on CPU."""

import unittest

import torch
import transformers

from residcircuits.models import blocks, hook_residual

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


if __name__ == "__main__":
    unittest.main()
