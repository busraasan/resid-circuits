"""Every absolute path the pipeline reads or writes, loaded from one YAML file."""

import os
from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Paths:
    reference_results: Path
    results: Path
    moth_data: Path
    tuckute_allroi_csv: Path
    langloc_stimuli: Path
    llm_modularity: Path
    hf_cache: Path

    def missing(self) -> list[str]:
        return [f.name for f in fields(self) if not getattr(self, f.name).exists()]


def load_paths(path: str | Path | None = None) -> Paths:
    """Read $RC_PATHS, else ./paths.yaml. Every field is required; unknown keys are rejected."""
    path = Path(path or os.environ.get("RC_PATHS", "paths.yaml"))
    raw = yaml.safe_load(path.read_text()) or {}
    names = {f.name for f in fields(Paths)}
    if unknown := sorted(set(raw) - names):
        raise ValueError(f"{path}: unknown keys {unknown}")
    if absent := sorted(names - set(raw)):
        raise ValueError(f"{path}: missing keys {absent}")
    return Paths(**{k: Path(v).expanduser() for k, v in raw.items()})
