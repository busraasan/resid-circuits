"""The 10 models of the release, the tasks of each task set and the unit-set sizes, as one table each."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Model:
    alias: str
    hf_name: str
    prepend_bos: bool  # True when the model's own tokenizer adds BOS by default


_ROWS = [
    ("gpt2-large", "gpt2-large", False),
    ("gpt2-xl", "gpt2-xl", False),
    ("gemma-2b", "google/gemma-2b", True),
    ("gemma-7b", "google/gemma-7b", True),
    ("phi-3.5-mini-instruct", "microsoft/Phi-3.5-mini-instruct", False),
    ("mistral-7b-v0.3", "mistralai/Mistral-7B-v0.3", True),
    ("llama-2-7b", "meta-llama/Llama-2-7b-hf", True),
    ("llama-2-13b", "meta-llama/Llama-2-13b-hf", True),
    ("llama-3.1-8b-instruct", "meta-llama/Llama-3.1-8B-Instruct", True),
    ("falcon-7b", "tiiuae/falcon-7b", False),
]

MODELS: dict[str, Model] = {alias: Model(alias, hf, bos) for alias, hf, bos in _ROWS}

# Unit-set sizes, in percent of all residual units.
PERCENTS = (0.03125, 0.0625, 0.125, 0.25, 0.5, 1, 2, 5)


def k_of(pct: float, n_units: int) -> int:
    """AlKhamissi convention: int(pct / 100 * n_units)."""
    return int(pct / 100 * n_units)


# Task names per task set, as the attribution and results directories spell them after the "<prefix>__".
TASKS: dict[str, tuple[str, ...]] = {
    "lan": ("anaphor_gender_agreement", "det_noun_agreement_irregular", "det_noun_agreement_regular",
            "det_noun_agreement_with_adjective", "hypernymy", "npi", "subject_verb_agreement", "wug"),
    "sem": ("animacy", "quantifiers", "binding"),
    "tom": ("agent", "desires_goals", "emotion_fewshot", "norm_appropriate", "norm_moral", "primary_emotions",
            "secondary_emotions", "social_interactions", "social_relations"),
    "phys": ("phys_newton", "phys_prost", "physics_buoyancy", "physics_brightness", "physics_elasticity",
             "physics_solubility", "physics_speed", "physics_stability", "physics_temperature"),
}


@dataclass(frozen=True)
class Resources:
    """One SLURM job's request. gpu is a GPU type (sinfo %G: h200, b200) the job is pinned to, or None for any."""

    time: str
    mem: str
    cpus: int = 8
    gpu: str | None = None


# (stage, part) -> the request of each job of a `residcircuits run` chain. part names what the job computes: the
# feature set, the selection run, or the encoder input (encode --what). The pins are the GPU type each reference run
# used, on which new-code features and rankings are bit-identical to it. Encoders reproduce on either type.
RESOURCES: dict[tuple[str, str], Resources] = {
    ("features", "moth"): Resources("02:00:00", "120G", gpu="b200"),
    ("features", "tuckute"): Resources("02:00:00", "120G", gpu="h200"),
    ("select", "langloc"): Resources("01:00:00", "120G", gpu="h200"),
    ("select", "attribution-lan"): Resources("04:00:00", "160G", gpu="h200"),
    ("select", "attribution-sem-tom-phys"): Resources("04:00:00", "160G", gpu="b200"),
    ("select", "ttest-lan"): Resources("02:00:00", "160G", gpu="b200"),
    ("encode", "tuckute"): Resources("02:00:00", "120G"),
    ("encode", "tuckute_persubj"): Resources("04:00:00", "120G"),
    ("encode", "tuckute_wholebrain"): Resources("02:00:00", "120G"),
    ("encode", "moth_roi"): Resources("08:00:00", "120G"),
    ("encode", "moth_voxel"): Resources("12:00:00", "240G"),
}

# (model, stage, part) -> GPU type of that model's reference run, where it differs from the pin in RESOURCES.
# Reference Moth features ran on rtx_pro_6000 for these models (jobs 698960-698968).
GPU_PINS: dict[tuple[str, str, str], str] = {
    (m, "features", "moth"): "rtx_pro_6000"
    for m in ("gpt2-xl", "gemma-7b", "phi-3.5-mini-instruct", "llama-2-7b", "llama-2-13b", "falcon-7b")
}


def resources(model: str, stage: str, part: str) -> Resources:
    res = RESOURCES[stage, part]
    return replace(res, gpu=GPU_PINS.get((model, stage, part), res.gpu))
