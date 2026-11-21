"""Typed figure configs, parsed from YAML at the boundary.

A config without a `figure` key is an encoding Config (region grid or size curve). `figure: overlap` or
`figure: chord` is an OverlapConfig: unit-set overlap among langloc and the Lan task circuits, read from the
rankings alone.

    python -m residcircuits.config show <config.yaml>
"""

import sys
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path

import yaml

from residcircuits.paths import load_paths
from residcircuits.registry import MODELS, PERCENTS, TASKS


class Dataset(StrEnum):
    moth = "moth"
    tuckute = "tuckute"


class Resolution(StrEnum):
    roi = "roi"
    voxel = "voxel"


class Aggregation(StrEnum):
    group = "group"
    persubj = "persubj"
    wholebrain = "wholebrain"


class TaskSelection(StrEnum):
    """How task units are chosen. Langloc units are always the baseline."""

    attribution = "attribution"
    ttest = "ttest"


class TaskSet(StrEnum):
    lan = "lan"
    sem = "sem"
    tom = "tom"
    phys = "phys"


class Fdr(StrEnum):
    none = "none"
    bh = "bh"


class Figure(StrEnum):
    overlap = "overlap"  # langloc vs each task: overlap bars per size, tested against random sets
    chord = "chord"  # every pair of langloc and the tasks at one size, with each set's unique share


# The (dataset, resolution, aggregation) combinations that have data.
# Tuckute releases ROI-averaged data only; per-subject and whole-brain views exist only for Tuckute.
ALLOWED_DATA = {
    (Dataset.moth, Resolution.roi, Aggregation.group),
    (Dataset.moth, Resolution.voxel, Aggregation.group),
    (Dataset.tuckute, Resolution.roi, Aggregation.group),
    (Dataset.tuckute, Resolution.roi, Aggregation.persubj),
    (Dataset.tuckute, Resolution.roi, Aggregation.wholebrain),
}


def _check_models_and_percents(models, percents):
    if unknown := [m for m in models if m not in MODELS]:
        raise ValueError(f"models-in-registry: unknown models {unknown}; known: {list(MODELS)}")
    if bad := [p for p in percents if p not in PERCENTS]:
        raise ValueError(f"percents-in-PERCENTS: {bad} not in {PERCENTS}")


@dataclass(frozen=True)
class Config:
    dataset: Dataset
    resolution: Resolution
    aggregation: Aggregation
    task_selection: TaskSelection
    task_set: TaskSet
    percents: tuple[float, ...]
    fdr: Fdr
    models: tuple[str, ...]
    tasks: tuple[str, ...] | None = None  # task columns a figure draws; None draws every task of the task set

    def __post_init__(self):
        data = (self.dataset, self.resolution, self.aggregation)
        if data not in ALLOWED_DATA:
            raise ValueError(
                f"ALLOWED_DATA: (dataset, resolution, aggregation) = {tuple(map(str, data))} has no data; "
                f"allowed: {sorted(tuple(map(str, d)) for d in ALLOWED_DATA)}"
            )
        _check_models_and_percents(self.models, self.percents)
        if self.tasks is not None and (bad := [t for t in self.tasks if t not in TASKS[self.task_set]]):
            raise ValueError(f"tasks-in-task-set: {bad} not in task set {self.task_set}: {list(TASKS[self.task_set])}")


@dataclass(frozen=True)
class OverlapConfig:
    """Overlap of the top-k units of langloc and of the 8 Lan attribution circuits. Reads no brain data."""

    figure: Figure
    percents: tuple[float, ...]
    fdr: Fdr  # the overlap bars' star test; the chord draws no test
    models: tuple[str, ...]

    def __post_init__(self):
        _check_models_and_percents(self.models, self.percents)
        if self.figure == Figure.chord and (len(self.percents) != 1 or self.fdr != Fdr.none):
            raise ValueError(f"chord-one-size: a chord draws one size and no test; got percents={self.percents}, "
                             f"fdr={self.fdr}")


DEFAULTS = {
    "aggregation": "group",
    "percents": (0.03125, 0.0625, 0.125),
    "fdr": "none",
    "models": tuple(MODELS),
    "tasks": None,
}

OVERLAP_DEFAULTS = {
    "percents": (0.03125, 0.0625, 1, 5),
    "fdr": "none",
    "models": tuple(MODELS),
}

_ENUMS = {
    "figure": Figure,
    "dataset": Dataset,
    "resolution": Resolution,
    "aggregation": Aggregation,
    "task_selection": TaskSelection,
    "task_set": TaskSet,
    "fdr": Fdr,
}


def load_config(path: str | Path) -> Config | OverlapConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    cls, defaults = (OverlapConfig, OVERLAP_DEFAULTS) if "figure" in raw else (Config, DEFAULTS)
    names = [f.name for f in fields(cls)]
    if unknown := sorted(set(raw) - set(names)):
        raise ValueError(f"known-keys: unknown keys {unknown}; known: {names}")
    values = {**defaults, **raw}
    if absent := [n for n in names if n not in values]:
        raise ValueError(f"required-keys: missing {absent}")
    for name, enum in _ENUMS.items():
        if name not in values:
            continue
        try:
            values[name] = enum(values[name])
        except ValueError:
            raise ValueError(f"{name}: {values[name]!r} not in {[e.value for e in enum]}") from None
    values["percents"] = tuple(float(p) for p in values["percents"])
    values["models"] = tuple(values["models"])
    if values.get("tasks") is not None:
        values["tasks"] = tuple(values["tasks"])
    return cls(**values)


def show(config_path: str) -> None:
    cfg = load_config(config_path)
    print(f"config: {config_path}")
    for f in fields(cfg):
        v = getattr(cfg, f.name)
        if v is None:
            v = f"every task of {cfg.task_set}"
        print(f"  {f.name}: {', '.join(map(str, v)) if isinstance(v, tuple) else v}")
    paths = load_paths()
    print("paths:")
    for f in fields(paths):
        p = getattr(paths, f.name)
        print(f"  {f.name}: {p} exists={p.exists()}")


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] != "show":
        print("usage: python -m residcircuits.config show <config.yaml>", file=sys.stderr)
        return 2
    try:
        show(argv[1])
    except (ValueError, OSError) as e:
        print(f"invalid: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
