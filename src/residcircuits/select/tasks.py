"""Task stimuli for attribution and t-test selection: LLM_Modularity's Lan, ToM and phys tasks, and BLiMP semantic
tasks built here. Prompt formatting and teacher-forced log-probs follow LLM_Modularity (src/data_utils.py,
src/metrics.py) on raw text: every task in the release runs with force_base_evaluation.

    python -m residcircuits.select.tasks    # build the Sem tasks under paths.results/tasks
"""

import json
import os
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

import torch

from residcircuits.paths import Paths, load_paths
from residcircuits.registry import Model

DOMAINS = ("Lan", "Sem", "ToM", "phys")
BUILT_DOMAINS = ("Sem",)  # built by build_sem_tasks under paths.results/tasks; the rest live in LLM_Modularity


@dataclass(frozen=True)
class Task:
    domain: str
    name: str
    clean_prompts: list[str]
    corrupted_prompts: list[str]
    correct: list[str]  # dual-answer: clean_correct; single-answer: the answer shared by both prompts
    incorrect: list[str] | None  # dual-answer: clean_incorrect; None in single-answer (BLiMP) mode
    source: dict  # where the stimuli came from, for the output metadata

    @property
    def dirname(self) -> str:
        return f"{self.domain}__{self.name}"

    @property
    def single_answer(self) -> bool:
        return self.incorrect is None

    def __len__(self) -> int:
        return len(self.clean_prompts)


def task_root(paths: Paths, domain: str) -> Path:
    return paths.results / "tasks" if domain in BUILT_DOMAINS else paths.llm_modularity


def _config(paths: Paths, domain: str) -> dict:
    return json.loads((task_root(paths, domain) / "config" / domain / "config.json").read_text())


def task_names(paths: Paths, domain: str) -> list[str]:
    return list(_config(paths, domain))


def _commit(repo: Path, files: list[Path]) -> str:
    """HEAD of `repo`, after checking that `files` have no uncommitted changes there."""
    git = ["git", "-C", str(repo)]
    if subprocess.run([*git, "diff", "--quiet", "HEAD", "--", *map(str, files)]).returncode:
        raise ValueError(f"{repo}: uncommitted changes in {[str(f) for f in files]}")
    return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def load_task(paths: Paths, domain: str, name: str) -> Task:
    root = task_root(paths, domain)
    cfg = _config(paths, domain)[name]
    data_file = root / "data" / domain / cfg["path"]
    data = json.loads(data_file.read_text())
    prefix, concat = cfg.get("prefix") or "", cfg.get("concatenation") or ""
    suffix = cfg.get("suffix") or ""

    def prompt(item, problem, correct_key, incorrect_key):
        msg = prefix + item[problem] + concat
        if suffix and not cfg.get("single_answer"):
            msg += " " + suffix.format(correct_answer=str(item[correct_key]), incorrect_answer=str(item[incorrect_key]))
        return msg

    clean = [prompt(d, "clean_problem", "clean_correct", "clean_incorrect") for d in data]
    corrupted = [prompt(d, "corrupted_problem", "corrupted_correct", "corrupted_incorrect") for d in data]
    source = {"task_root": str(root)}
    if domain not in BUILT_DOMAINS:
        config_file = root / "config" / domain / "config.json"
        source["llm_modularity_commit"] = _commit(root, [config_file, data_file])
    if cfg.get("single_answer"):
        return Task(domain, name, clean, corrupted, [d["answer"] for d in data], None, source)
    return Task(domain, name, clean, corrupted, [d["clean_correct"] for d in data],
                [d["clean_incorrect"] for d in data], source)


def aligned(tok, task: Task) -> list[int]:
    """Indices whose clean and corrupted prompts have the same token count, so positions line up."""
    n = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
    return [i for i in range(len(task)) if n(task.clean_prompts[i]) == n(task.corrupted_prompts[i])]


def n_bos(model: Model, method: str, domain: str) -> int:
    """BOS tokens before every task sequence, as each reference run had them.

    Registry prepend_bos models get one (the reference's --prepend-bos). On 2026-10-27 the reference's LLM_Modularity
    checkout gained an uncommitted patch that adds one more BOS for gemma tokenizers in prepare_sequence_inputs.
    The Lan attribution runs (2026-10-20) predate it; the Sem, ToM and phys attribution runs and every t-test run
    (2026-11-20) have it, so gemma sees two BOS tokens there.
    """
    gemma_patch = "gemma" in model.hf_name.lower() and not (method == "attribution" and domain == "Lan")
    return int(model.prepend_bos) + int(gemma_patch)


def sequences(tok, prompts: list[str], answers: list[str], bos: int) -> tuple[list[torch.Tensor], list[int]]:
    """(ids, prompt lengths): `bos` BOS tokens + prompt + answer, each tokenized without special tokens."""
    ids, plens = [], []
    for p, a in zip(prompts, answers):
        prompt_ids = [tok.bos_token_id] * bos + tok(p, add_special_tokens=False)["input_ids"]
        ids.append(torch.tensor(prompt_ids + tok(str(a), add_special_tokens=False)["input_ids"]))
        plens.append(len(prompt_ids))
    return ids, plens


def pad(ids: list[torch.Tensor]) -> torch.Tensor:
    """Right-pad with token 0 to the longest sequence (no attention mask, as LLM_Modularity)."""
    out = torch.zeros(len(ids), max(x.shape[0] for x in ids), dtype=torch.long)
    for i, x in enumerate(ids):
        out[i, : x.shape[0]] = x
    return out


def answer_logprob(logits: torch.Tensor, ids: torch.Tensor, plen: int) -> torch.Tensor:
    """Sum of log P(token | prefix) over the answer tokens. logits (T, V), ids (T,)."""
    lp = torch.log_softmax(logits[plen - 1 : -1], dim=-1)
    return lp.gather(1, ids[plen:].unsqueeze(1)).squeeze(1).sum()


def joint_logprob(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Sum of log P(token | prefix) over every token after the first."""
    lp = torch.log_softmax(logits[:-1], dim=-1)
    return lp.gather(1, ids[1:].unsqueeze(1)).squeeze(1).sum()


# ---- BLiMP semantic tasks in LLM_Modularity's single-answer format

SEM_PARADIGMS = {
    "animacy": ["animate_subject_trans"],
    "quantifiers": ["existential_there_quantifiers_1", "superlative_quantifiers_1", "superlative_quantifiers_2"],
    "binding": ["principle_A_domain_3", "principle_A_case_1"],
}
SEM_PER_TASK = 1100  # split evenly across a task's paradigms


def split_pair(good: str, bad: str) -> tuple[str, str, str] | None:
    """(prefix + good span, prefix + bad span, " " + shared suffix) of a word-level minimal pair, or None when the
    pair has no shared continuation or no differing span."""
    g, b = good.split(), bad.split()
    p = 0
    while p < min(len(g), len(b)) and g[p] == b[p]:
        p += 1
    s = 0
    while s < min(len(g), len(b)) - p and g[-1 - s] == b[-1 - s]:
        s += 1
    if s == 0 or p == len(g) - s or p == len(b) - s:
        return None
    return " ".join(g[: len(g) - s]), " ".join(b[: len(b) - s]), " " + " ".join(g[len(g) - s :])


def _replace(path: Path, text: str) -> None:
    """Write text to path atomically: every model's chain rebuilds the same files while others read them."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def build_sem_tasks(out: Path) -> None:
    """Write out/data/Sem/<task>.json and out/config/Sem/config.json: up to SEM_PER_TASK BLiMP pairs per task,
    shuffled per paradigm by one random.Random(0) in SEM_PARADIGMS order."""
    from datasets import load_dataset

    (out / "data" / "Sem").mkdir(parents=True, exist_ok=True)
    (out / "config" / "Sem").mkdir(parents=True, exist_ok=True)
    cfg, rng = {}, random.Random(0)
    for task, paradigms in SEM_PARADIGMS.items():
        items = []
        for par in paradigms:
            ok = []
            for r in load_dataset("blimp", par, split="train"):
                if sp := split_pair(r["sentence_good"], r["sentence_bad"]):
                    ok.append(dict(clean_problem=sp[0], corrupted_problem=sp[1], answer=sp[2], paradigm=par,
                                   source_pairID=str(r.get("pair_id", r.get("pairID", ""))),
                                   sentence_good=r["sentence_good"], sentence_bad=r["sentence_bad"]))
            rng.shuffle(ok)
            items += ok[: SEM_PER_TASK // len(paradigms)]
        _replace(out / "data" / "Sem" / f"{task}.json", json.dumps(items, indent=1))
        cfg[task] = {"path": f"{task}.json", "merging_sign": "", "force_base_evaluation": True, "single_answer": True}
        print(f"Sem/{task}: {len(items)} items", flush=True)
    _replace(out / "config" / "Sem" / "config.json", json.dumps(cfg, indent=4))


if __name__ == "__main__":
    paths = load_paths()
    build_sem_tasks(task_root(paths, "Sem"))
