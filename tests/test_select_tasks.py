"""Task prompts, sequences and alignment counts equal LLM_Modularity's and the golden counts. CPU, tokenizers only.

Needs paths.yaml with llm_modularity, the Sem tasks under paths.results/tasks (python -m residcircuits.select.tasks)
and the gpt2-large and gemma-2b tokenizers in the HF cache.
"""

import json
import os
import sys
import unittest
from pathlib import Path

import transformers

from residcircuits.paths import load_paths
from residcircuits.registry import MODELS
from residcircuits.select.tasks import DOMAINS, aligned, load_task, n_bos, sequences, task_names, task_root

REPO = Path(__file__).resolve().parents[1]
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
PATHS = load_paths(PATHS_FILE) if PATHS_FILE.exists() else None
HAVE_TASKS = PATHS is not None and PATHS.llm_modularity.exists() and (task_root(PATHS, "Sem") / "config").exists()
ALIASES = ("gpt2-large", "gemma-2b")


def golden_accuracies() -> dict:
    cells = json.loads((REPO / "golden" / "accuracies.json").read_text())["sources"]["attribution"]["cells"]
    return {(m, t, f): v for m, t, f, v in cells}


def tokenizer(alias):
    return transformers.AutoTokenizer.from_pretrained(MODELS[alias].hf_name, cache_dir=PATHS.hf_cache / "hub")


def all_tasks():
    return [(d, n) for d in DOMAINS for n in task_names(PATHS, d)]


class BosRule(unittest.TestCase):
    def test_bos_counts_follow_each_reference_run(self):
        gpt2, gemma, llama = MODELS["gpt2-large"], MODELS["gemma-2b"], MODELS["llama-2-7b"]
        self.assertEqual([n_bos(gpt2, m, d) for m, d in (("attribution", "Lan"), ("ttest", "Lan"))], [0, 0])
        self.assertEqual([n_bos(llama, m, d) for m, d in (("attribution", "Lan"), ("attribution", "Sem"))], [1, 1])
        self.assertEqual(n_bos(gemma, "attribution", "Lan"), 1)
        self.assertEqual([n_bos(gemma, "attribution", d) for d in ("Sem", "ToM", "phys")], [2, 2, 2])
        self.assertEqual(n_bos(gemma, "ttest", "Lan"), 2)


@unittest.skipUnless(HAVE_TASKS, "needs paths.yaml with llm_modularity and the built Sem tasks")
class Tasks(unittest.TestCase):
    def test_release_has_29_tasks(self):
        self.assertEqual(len(all_tasks()), 29)

    def test_alignment_counts_equal_goldens(self):
        gold = golden_accuracies()
        for alias in ALIASES:
            tok = tokenizer(alias)
            for domain, name in all_tasks():
                task = load_task(PATHS, domain, name)
                with self.subTest(alias=alias, task=task.dirname):
                    self.assertEqual(len(task), gold[(alias, task.dirname, "n_total")])
                    self.assertEqual(len(aligned(tok, task)), gold[(alias, task.dirname, "n_after_alignment_filter")])

    def test_prompts_and_sequences_equal_llm_modularity(self):
        """Raw-text prompts as format_prompts with force_base_evaluation; sequences as prepare_sequence_inputs, whose
        local copy prepends one BOS for gemma tokenizers."""
        sys.path.insert(0, str(PATHS.llm_modularity))
        from src.data_utils import format_prompts, load_task_config, load_task_data, prepare_sequence_inputs

        for alias, bos in (("gpt2-large", 0), ("gemma-2b", 1)):
            tok = tokenizer(alias)
            for domain, name in all_tasks():
                root = task_root(PATHS, domain)
                cfg = dict(load_task_config(str(root / "config"), domain)[name], force_base_evaluation=True)
                ref = format_prompts(load_task_data(str(root / "data"), domain, cfg), cfg, MODELS[alias].hf_name, tok)
                task = load_task(PATHS, domain, name)
                with self.subTest(alias=alias, task=task.dirname):
                    self.assertEqual(task.clean_prompts, ref["clean_prompts"])
                    self.assertEqual(task.corrupted_prompts, ref["corrupted_prompts"])
                    answers = ref["answers"] if ref["single_answer"] else ref["clean_correct"]
                    self.assertEqual(task.correct, answers)
                    self.assertEqual(task.incorrect, None if ref["single_answer"] else ref["clean_incorrect"])
                    ids, plens = sequences(tok, task.corrupted_prompts[:50], task.correct[:50], bos)
                    ref_ids, ref_plens = prepare_sequence_inputs(ref["corrupted_prompts"][:50], answers[:50], tok)
                    self.assertEqual([x.tolist() for x in ids], [x.tolist() for x in ref_ids])
                    self.assertEqual(plens, ref_plens)


if __name__ == "__main__":
    unittest.main()
