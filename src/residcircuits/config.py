"""Typed run config: one frozen dataclass, one validity table, parsed from YAML at the boundary.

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


# The (dataset, resolution, aggregation) combinations that have data.
# Tuckute releases ROI-averaged data only; per-subject and whole-brain views exist only for Tuckute.
ALLOWED_DATA = {
    (Dataset.moth, Resolution.roi, Aggregation.group),
    (Dataset.moth, Resolution.voxel, Aggregation.group),
    (Dataset.tuckute, Resolution.roi, Aggregation.group),
    (Dataset.tuckute, Resolution.roi, Aggregation.persubj),
    (Dataset.tuckute, Resolution.roi, Aggregation.wholebrain),
}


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
        if unknown := [m for m in self.models if m not in MODELS]:
            raise ValueError(f"models-in-registry: unknown models {unknown}; known: {list(MODELS)}")
        if bad := [p for p in self.percents if p not in PERCENTS]:
            raise ValueError(f"percents-in-PERCENTS: {bad} not in {PERCENTS}")
        if self.tasks is not None and (bad := [t for t in self.tasks if t not in TASKS[self.task_set]]):
            raise ValueError(f"tasks-in-task-set: {bad} not in task set {self.task_set}: {list(TASKS[self.task_set])}")


DEFAULTS = {
    "aggregation": "group",
    "percents": (0.03125, 0.0625, 0.125),
    "fdr": "none",
    "models": tuple(MODELS),
    "tasks": None,
}

_ENUMS = {
    "dataset": Dataset,
    "resolution": Resolution,
    "aggregation": Aggregation,
    "task_selection": TaskSelection,
    "task_set": TaskSet,
    "fdr": Fdr,
}


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    names = [f.name for f in fields(Config)]
    if unknown := sorted(set(raw) - set(names)):
        raise ValueError(f"known-keys: unknown keys {unknown}; known: {names}")
    values = {**DEFAULTS, **raw}
    if absent := [n for n in names if n not in values]:
        raise ValueError(f"required-keys: missing {absent}")
    for name, enum in _ENUMS.items():
        try:
            values[name] = enum(values[name])
        except ValueError:
            raise ValueError(f"{name}: {values[name]!r} not in {[e.value for e in enum]}") from None
    values["percents"] = tuple(float(p) for p in values["percents"])
    values["models"] = tuple(values["models"])
    if values["tasks"] is not None:
        values["tasks"] = tuple(values["tasks"])
    return Config(**values)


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
