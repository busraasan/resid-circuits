"""Load a registry model and hook its residual stream: the output of every transformer block."""

import torch
import transformers

from residcircuits.paths import Paths
from residcircuits.registry import MODELS


def load_model(alias: str, paths: Paths):
    """(model, tokenizer): fp32 on cuda, eval mode, parameters frozen."""
    name, cache = MODELS[alias].hf_name, paths.hf_cache / "hub"
    tok = transformers.AutoTokenizer.from_pretrained(name, cache_dir=cache)
    model = transformers.AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, cache_dir=cache)
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def blocks(model) -> list[torch.nn.Module]:
    """The transformer blocks: transformer.h (gpt2, falcon) or model.layers (llama, gemma, mistral, phi)."""
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    return list(model.model.layers)


def hook_residual(model, store: dict[int, torch.Tensor], keep_grad: bool = False):
    """Forward hooks that put block i's output hidden state (B, T, D) in store[i]. Returns the hook handles."""

    def make(i):
        def fn(module, inputs, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            if keep_grad:
                h.retain_grad()
            store[i] = h

        return fn

    return [b.register_forward_hook(make(i)) for i, b in enumerate(blocks(model))]
