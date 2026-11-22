"""Region figures from cached results. One figure is one config file tracked in git.

    python -m residcircuits.figures describe <config.yaml>   what the figure will draw; renders nothing
    python -m residcircuits.figures render <config.yaml>     [--draft for a config not yet committed]
    python -m residcircuits.figures all                      every figure in paper/figures.yaml
                                                             [--profile cross-hardware, as tools/check_goldens.py]
    python -m residcircuits.figures check                    orphan and stale figure folders
    python -m residcircuits.figures bundle <dir>             copy the results `all` and the golden check read

render writes <results>/figures/<config stem>/ with <stem>.png, .pdf, .csv (drawn cells and stars) and
manifest.json. A config with all 8 sizes draws the size curve (S5); every other encoding config draws the region
grid. An overlap config (`figure: overlap | chord`) draws unit-set overlap from the rankings (C5). A
`figure: selection_compare` config draws the task units' r under one selection minus another on the region grid.
"""

import argparse
import json
import sys
import time
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import pandas as pd
import yaml

from residcircuits import manifest, overlap, selcompare, stats
from residcircuits.config import (Aggregation, Config, Dataset, Fdr, Figure, OverlapConfig, Resolution,
                                  SelectionCompareConfig, TaskSelection, load_config)
from residcircuits.paths import Paths, load_paths
from residcircuits.plots import overlap as overlap_plot
from residcircuits.plots import region_grid, size_curve
from residcircuits.plots.region_grid import Item
from residcircuits.plots.style import BLUE, DPI, GREY, ORANGE, task_styles
from residcircuits.registry import PERCENTS, TASKS
from residcircuits.stats import LANGLOC, RANDOM

TASK_MEAN = "task_mean"
REGISTRY = Path("paper") / "figures.yaml"
DRAFT = "_draft"

_MOTH = [("IFGorb_Lana", "IFGorb"), ("IFG_Lana", "IFG"), ("MFG_Lana", "MFG"), ("AntTemp_Lana", "AntTemp"),
         ("PostTemp_Lana", "PostTemp"), ("SupPrecuneus_Lana", "Sup. precuneus"),
         ("MedialFrontal_Lana", "Medial frontal")]
_TUCKUTE = [("lang_LH_netw", "Language network"), ("lang_LH_IFGorb", "IFGorb"), ("lang_LH_IFG", "IFG"),
            ("lang_LH_MFG", "MFG"), ("lang_LH_AntTemp", "AntTemp"), ("lang_LH_PostTemp", "PostTemp"),
            ("lang_LH_AngG", "AngG")]


@dataclass(frozen=True)
class Layout:
    regions: list[tuple[str, str]]  # (region id, panel title); the first is the language network
    y_axis: object
    ylabel: str = "encoding r"
    figsize: tuple[float, float] = (6.3, 3.7)
    legend_y: tuple[float, float] = (1.05, .42)


LAYOUTS = {
    (Dataset.moth, Resolution.roi, Aggregation.group):
        Layout([("lang_netw", "Language network")] + _MOTH, region_grid.fixed_04),
    (Dataset.moth, Resolution.voxel, Aggregation.group):
        Layout([("all", "Language network")] + _MOTH, region_grid.step_02, ylabel="mean voxel r"),
    (Dataset.tuckute, Resolution.roi, Aggregation.group):
        Layout(_TUCKUTE, region_grid.step_05, legend_y=(1.08, .30)),
    (Dataset.tuckute, Resolution.roi, Aggregation.persubj):
        Layout(_TUCKUTE, region_grid.step_05, legend_y=(1.08, .30)),
    (Dataset.tuckute, Resolution.roi, Aggregation.wholebrain):
        Layout(_TUCKUTE + [("wholebrain_mean", "Whole brain (mean)")], region_grid.step_05, figsize=(6.2, 3.9),
               legend_y=(1.08, .30)),
}

GRID, CURVE = "region grid", "size curve"


class FigureError(Exception):
    """A figure request the pipeline refuses, such as an untracked config."""


@dataclass(frozen=True)
class Description:
    """What a figure draws, computed from the config and the results it reads. render draws exactly this."""

    dataset: str
    resolution: str
    aggregation: str
    task_selection: str
    task_set: str
    layout: str  # GRID or CURVE
    results_dirs: tuple[str, ...]
    regions: tuple[tuple[str, str], ...]  # (region id, panel label), in draw order
    region_groups: Mapping[str, int]  # drawn region -> brain groups (or participants) its r averages
    tasks_drawn: tuple[str, ...]  # task names; the size curve draws their mean
    tasks_missing: tuple[str, ...]  # requested by the config, absent from the results
    per_task_models: Mapping[str, int]  # drawn task -> models that have a circuit for it
    n_models: int
    pcts: tuple[float, ...]
    fdr: str
    star_family: tuple[str, ...]  # unit sets in the star test family (the BH family under fdr: bh)

    def __str__(self) -> str:
        few = [f"{t} ({n})" for t, n in self.per_task_models.items() if n < self.n_models]
        undrawn = [s.split("__", 1)[1] for s in self.star_family
                   if s.startswith("task:") and s.split("__", 1)[1] not in self.tasks_drawn]
        family = f"{len(self.star_family)} sets" + (f", incl. undrawn {', '.join(undrawn)}" if undrawn else "")
        tasks = f"{len(self.tasks_drawn)} tasks " + ("averaged" if self.layout == CURVE else "drawn")
        return "\n".join([
            f"{self.dataset} / {self.resolution} / {self.aggregation} · {self.task_set} {self.task_selection} · "
            f"{self.layout} · results: {', '.join(self.results_dirs)} ({self.n_models} models)",
            f"{len(self.regions)} region{'s' * (len(self.regions) != 1)}: "
            f"{', '.join(label for _, label in self.regions)}",
            f"{tasks}: {', '.join(self.tasks_drawn)}",
            f"tasks in fewer than {self.n_models} models: {', '.join(few) or 'none'}",
            f"missing: {', '.join(self.tasks_missing) or 'none'}",
            f"sizes: {', '.join(f'{p:g}%' for p in self.pcts)} · FDR: {self.fdr} · star family: {family}",
        ])


def is_size_curve(config: Config) -> bool:
    return config.percents == PERCENTS


AnyConfig = Config | OverlapConfig | SelectionCompareConfig
AnyDescription = Description | overlap.Description | selcompare.Description


def _compare_sides(config: SelectionCompareConfig, reference_results: Path) -> tuple[stats.Results, stats.Results]:
    return tuple(stats.load(side, reference_results) for side in config.sides)


def _describe_compare(config: SelectionCompareConfig, reference_results: Path,
                      sides: tuple[stats.Results, stats.Results] | None = None) -> selcompare.Description:
    first, second = sides or _compare_sides(config, reference_results)
    regions = LAYOUTS[(config.dataset, config.resolution, Aggregation.group)].regions
    return selcompare.describe(config, regions, [stats.results_dirs(c) for c in config.sides], first.cells,
                               second.cells)


def describe(config: AnyConfig, reference_results: Path, results: stats.Results | None = None) -> AnyDescription:
    """The figure the config draws from the results. Pass results to reuse a stats.load of the same config."""
    if isinstance(config, OverlapConfig):
        return overlap.describe(config, reference_results)
    if isinstance(config, SelectionCompareConfig):
        return _describe_compare(config, reference_results)
    results = results or stats.load(config, reference_results)
    cells = results.cells
    layout = LAYOUTS[(config.dataset, config.resolution, config.aggregation)]
    curve = is_size_curve(config)
    prefix = f"task:{stats.PREFIX[config.task_set]}"
    held = sorted(s.removeprefix(prefix) for s in cells.unit_set.unique() if s.startswith(prefix))
    requested = config.tasks or TASKS[config.task_set]
    drawn = tuple(t for t in requested if t in held)
    present = cells.dropna(subset=["r"]).groupby("unit_set").model.nunique()
    regions = layout.regions[:1] if curve else layout.regions
    groups = {r: results.groups[r] for r, _ in regions}
    full = max(groups.values())
    return Description(
        dataset=config.dataset.value, resolution=config.resolution.value, aggregation=config.aggregation.value,
        task_selection=config.task_selection.value, task_set=config.task_set.value, layout=CURVE if curve else GRID,
        results_dirs=stats.results_dirs(config),
        regions=tuple((r, label if groups[r] == full else f"{label} (n={groups[r]})") for r, label in regions),
        region_groups=groups,
        tasks_drawn=drawn,
        tasks_missing=tuple(t for t in requested if t not in held),
        per_task_models={t: int(present[prefix + t]) for t in drawn},
        n_models=int(cells.model.nunique()),
        pcts=config.percents,
        fdr=config.fdr.value,
        star_family=(LANGLOC, TASK_MEAN) if curve else (LANGLOC,) + tuple(prefix + t for t in held),
    )


@dataclass(frozen=True)
class Drawing:
    figure: object  # matplotlib Figure
    source: pd.DataFrame  # the drawn values: [model, unit_set, region, pct, r, p, star] for an encoding figure
    stars: pd.DataFrame  # stats.star_table (or overlap.tests) over the whole star family
    description: Description | overlap.Description
    inputs: tuple[Path, ...]


def _task_items(d: Description | selcompare.Description) -> list[Item]:
    prefix = f"task:{stats.PREFIX[d.task_set]}"
    items = []
    for s, (label, colour) in task_styles([prefix + t for t in d.tasks_drawn]).items():
        n = d.per_task_models[s.removeprefix(prefix)]
        items.append(Item(s, label + (f" (n={n})" if n < d.n_models else ""), colour))
    return items


def _items(d: Description) -> list[Item]:
    return [Item(LANGLOC, "Langloc units", BLUE)] + _task_items(d) + [Item(RANDOM, "Random units", GREY, "////")]


def _legend_y(layout: Layout, n_items: int) -> tuple[float, float]:
    """Lower the size legend by one row height for each unit-set legend row beyond the paper's four."""
    rows = -(-n_items // 2)
    return layout.legend_y[0], layout.legend_y[1] - 0.12 * max(0, rows - 4)


def _render_overlap(config: OverlapConfig, reference_results: Path) -> Drawing:
    d = overlap.describe(config, reference_results)
    rankings = overlap.load(config, reference_results)
    if d.figure == Figure.chord:
        shares = overlap.shares(rankings, d.pcts[0], d.sets)
        fig = overlap_plot.draw_chord(shares, list(d.sets), d.pcts[0], d.k_range[0][1:], d.n_models)
        return Drawing(fig, shares, pd.DataFrame(columns=overlap.TEST_COLUMNS), d, rankings.files)
    frac = overlap.fractions(rankings, d.pcts)
    tests = overlap.tests(frac, d.tasks_drawn, Fdr(d.fdr))
    fig = overlap_plot.draw_bars(frac, tests, list(d.tasks_drawn), dict(d.per_task_models), d.n_models, d.n_tests,
                                 d.fdr == Fdr.bh)
    source = frac.merge(tests, on=["unit_set", "pct"], how="left")
    source["star"] = source.star.fillna(False).astype(bool)
    return Drawing(fig, source, tests, d, rankings.files)


SELECTION_LABEL = {TaskSelection.ttest: "t-test", TaskSelection.attribution: "attribution"}


def _render_compare(config: SelectionCompareConfig, reference_results: Path) -> Drawing:
    sides = _compare_sides(config, reference_results)
    d = _describe_compare(config, reference_results, sides)
    region_ids = [r for r, _ in d.regions]
    deltas = selcompare.deltas(*(s.cells for s in sides))
    deltas = deltas[deltas.region.isin(region_ids) & deltas.pct.isin(d.pcts)]
    tests = selcompare.tests(deltas)
    first, second = (SELECTION_LABEL[s] for s in config.selections)
    layout = LAYOUTS[(config.dataset, config.resolution, Aggregation.group)]
    items = _task_items(d)
    full = d.n_models
    note = (f"Bar: mean over LLMs of Δr = r({first} task units) − r({second} task units), paired by model, region "
            f"and size; above 0 = {first} units predict the brain better. Error bar: 95% CI across LLMs. "
            f"* p < .05, two-sided one-sample t of Δr vs 0 across LLMs, uncorrected; drawn on the side of the bar. "
            f"n = LLMs with the task under both selections: {full} unless the legend gives (n=…).")
    fig = region_grid.draw(deltas.rename(columns={"delta": "r"}), tests, items, list(d.regions), d.pcts,
                           region_grid.signed, f"Δ encoding r\n({first} − {second})", layout.figsize,
                           _legend_y(layout, len(items)), note)
    source = deltas.rename(columns={"r_first": f"r_{config.selections[0]}", "r_second": f"r_{config.selections[1]}"})
    source = source.merge(tests, on=["unit_set", "region", "pct"], how="left")
    source = source.sort_values(["unit_set", "region", "pct", "model"]).reset_index(drop=True)
    return Drawing(fig, source, tests, d, tuple(f for s in sides for f in s.files))


def render(config: AnyConfig, reference_results: Path) -> Drawing:
    """Draw the figure describe(config) describes: its regions, tasks, sizes and star family, nothing else."""
    if isinstance(config, OverlapConfig):
        return _render_overlap(config, reference_results)
    if isinstance(config, SelectionCompareConfig):
        return _render_compare(config, reference_results)
    results = stats.load(config, reference_results)
    d = describe(config, reference_results, results)
    cells = results.cells
    region_ids = [r for r, _ in d.regions]
    prefix = f"task:{stats.PREFIX[d.task_set]}"
    task_sets = [prefix + t for t in d.tasks_drawn]
    if d.layout == CURVE:
        task_mean = cells[cells.unit_set.isin(task_sets)].groupby(["model", "region", "pct"], as_index=False).r.mean()
        cells = pd.concat([cells, task_mean.assign(unit_set=TASK_MEAN)])[stats.CELL_COLUMNS]
        shown = list(d.star_family)
    else:
        shown = [LANGLOC] + task_sets
    stars = stats.star_table(cells, d.star_family, d.pcts, region_ids, Fdr(d.fdr))
    drawn = cells[cells.unit_set.isin(shown + [RANDOM]) & cells.region.isin(region_ids) & cells.pct.isin(d.pcts)]
    if d.layout == CURVE:
        test = "Welch t, p" if d.fdr == Fdr.none else "one-sided Welch t, BH-FDR q"
        fig = size_curve.draw(
            drawn, stars,
            [(LANGLOC, "Langloc units", BLUE),
             (TASK_MEAN, f"Task-circuit units (mean of {len(d.tasks_drawn)} tasks)", ORANGE)],
            region_ids[0], d.pcts, f"{d.dataset.capitalize()} · language network",
            f"* (filled marker) better than random units, {test} < .05 across {d.n_models} LLMs. "
            "Band = 95% CI across LLMs.")
    else:
        items = _items(d)
        layout = LAYOUTS[(Dataset(d.dataset), Resolution(d.resolution), Aggregation(d.aggregation))]
        fig = region_grid.draw(drawn, stars, items, list(d.regions), d.pcts, layout.y_axis, layout.ylabel,
                               layout.figsize, _legend_y(layout, len(items)))
    source = drawn.merge(stars, on=["unit_set", "region", "pct"], how="left")
    source["star"] = source.star.fillna(False).astype(bool)
    source = source.sort_values(stats.CELL_COLUMNS[1:4] + ["model"]).reset_index(drop=True)
    return Drawing(fig, source, stars, d, results.files)


def _plain(v):
    if isinstance(v, Enum):
        return v.value
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    if isinstance(v, Mapping):
        return {k: _plain(x) for k, x in v.items()}
    return v


def figure_dir(paths: Paths, stem: str, draft: bool = False) -> Path:
    return paths.results / "figures" / (DRAFT if draft else "") / stem


def _overlap_golden(doc: dict | None, drawing: Drawing, profile: str) -> dict:
    """Bars: every fraction, and the star counts when the 4 golden sizes are drawn. Chord: the unique shares."""
    d, source = drawing.description, drawing.source
    if d.figure == Figure.chord:
        unique = source[source.measure == "unique"][["pct", "unit_set", "percent"]]
        return manifest.compare_golden(doc, manifest.OVERLAP_SOURCE, unique, None, d.fdr, table="unique",
                                       profile=profile)
    stars = None
    if d.pcts == manifest.OVERLAP_STAR_PCTS:
        stars = drawing.stars.groupby("unit_set").star.sum().astype(int).to_dict()
    return manifest.compare_golden(doc, manifest.OVERLAP_SOURCE, source[["model", "unit_set", "pct", "fraction"]],
                                   stars, d.fdr, profile=profile)


def _golden(stem: str, drawing: Drawing, profile: str) -> dict:
    d = drawing.description
    row = manifest.golden_row(stem)
    if isinstance(d, overlap.Description):
        return {"row": row, "profile": profile} | _overlap_golden(manifest.load_golden(row), drawing, profile)
    if isinstance(d, selcompare.Description):
        return {"row": row, "status": "NO_GOLDEN", "detail": "a selection comparison has no golden source"}
    cells = drawing.source[drawing.source.unit_set != TASK_MEAN][stats.CELL_COLUMNS]
    stars = None
    if d.layout == GRID and d.pcts == manifest.GOLDEN_STAR_PCTS:
        stars = drawing.stars.groupby("unit_set").star.sum().astype(int).to_dict()
    status = manifest.compare_golden(manifest.load_golden(row), manifest.GOLDEN_SOURCE.get(d.results_dirs[0]),
                                     cells, stars, d.fdr, profile=profile)
    return {"row": row, "profile": profile} | status


def write(config_path: Path, paths: Paths, *, draft: bool = False, profile: str = "strict",
          repo: Path = manifest.REPO) -> tuple[dict, Description]:
    """Render a config into its figure folder; -> (the manifest written there, the figure's description).

    Refuses a config that git does not track in repo, unless draft, which renders into figures/_draft/.
    """
    config_path = Path(config_path).resolve()
    tracked = manifest.is_tracked(config_path, repo)
    if not tracked and not draft:
        raise FigureError(f"{config_path} is not tracked by git: commit it under configs/ to render it, "
                          "or pass --draft to render it into figures/_draft/")
    config_dirty = tracked and manifest.is_modified(config_path, repo)
    if config_dirty:
        warnings.warn(f"{config_path.name} has uncommitted changes; the manifest records config_dirty", stacklevel=2)
    config = load_config(config_path)
    drawing = render(config, paths.reference_results)
    stem = config_path.stem
    out = figure_dir(paths, stem, draft)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        drawing.figure.savefig(out / f"{stem}.{ext}", bbox_inches="tight", dpi=DPI)
    drawing.source.to_csv(out / f"{stem}.csv", index=False)
    try:
        rel = str(config_path.relative_to(Path(repo).resolve()))
    except ValueError:
        rel = str(config_path)
    record = {
        "figure": stem,
        "draft": draft,
        "config_path": rel,
        "config": {f.name: _plain(getattr(config, f.name)) for f in fields(config)},
        "config_sha256": manifest.sha256(config_path),
        "config_dirty": config_dirty,
        "description": _plain(asdict(drawing.description)),
        "code": manifest.code_state(),
        "inputs": [{"path": str(p), "sha256": manifest.sha256(p)} for p in drawing.inputs],
        "golden": _golden(stem, drawing, profile),
        "rendered_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
    }
    (out / "manifest.json").write_text(json.dumps(record, indent=1) + "\n")
    import matplotlib.pyplot as plt
    plt.close(drawing.figure)
    return record, drawing.description


def load_registry(repo: Path = manifest.REPO) -> dict[str, Path]:
    """paper/figures.yaml: figure id -> config path, in paper order."""
    raw = yaml.safe_load((Path(repo) / REGISTRY).read_text()) or {}
    return {str(k): Path(repo) / v for k, v in raw.items()}


def check(paths: Paths, repo: Path = manifest.REPO) -> list[tuple[str, str, str]]:
    """[(kind, path, detail)]: orphan folders, stale manifests and registry entries without a config."""
    registry = load_registry(repo)
    problems = [("missing-config", str(p), f"paper/figures.yaml entry {fid!r}") for fid, p in registry.items()
                if not p.exists()]
    stems = {p.stem for p in registry.values()}
    root = paths.results / "figures"
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name != DRAFT) if root.is_dir() else []:
        if folder.name not in stems:
            problems.append(("orphan", str(folder), "no config in paper/figures.yaml has this stem"))
            continue
        man = folder / "manifest.json"
        if not man.exists():
            problems.append(("stale", str(folder), "no manifest.json"))
            continue
        record = json.loads(man.read_text())
        config = Path(repo) / record["config_path"]
        if not config.exists() or manifest.sha256(config) != record["config_sha256"]:
            problems.append(("stale", str(man), f"{record['config_path']} changed since rendered_at "
                                                f"{record['rendered_at']}; re-render it"))
    return problems


def figure_inputs(reference_results: Path, repo: Path = manifest.REPO) -> list[Path]:
    """Every results file the figures in paper/figures.yaml read, the same files their manifests hash."""
    files = set()
    for config_path in load_registry(repo).values():
        config = load_config(config_path)
        if isinstance(config, SelectionCompareConfig):
            files.update(f for side in _compare_sides(config, reference_results) for f in side.files)
        else:
            load = overlap.load if isinstance(config, OverlapConfig) else stats.load
            files.update(load(config, reference_results).files)
    return sorted(files)


def _bundle_cmd(args, paths) -> int:
    root = paths.reference_results
    record = manifest.write_bundle(figure_inputs(root) + manifest.golden_only_files(root), root, args.dir)
    print(f"{record['n_files']} files, {record['total_bytes'] / 1e6:.1f} MB -> {Path(args.dir).resolve()}")
    print(f"use it as the results: set reference_results: {Path(args.dir).resolve()} in paths.yaml")
    return 0


def _render_cmd(args, paths) -> int:
    record, description = write(args.config, paths, draft=args.draft, profile=args.profile)
    print(description)
    print(f"golden {record['golden']['status']}: {record['golden']['detail']}")
    print(figure_dir(paths, record["figure"], args.draft))
    return 1 if record["golden"]["status"] == "FAIL" else 0


def _all_cmd(args, paths) -> int:
    failed = False
    t_all = time.perf_counter()
    for fid, config in load_registry().items():
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                record, _ = write(config, paths, profile=args.profile)
            status, detail = record["golden"]["status"], record["golden"]["detail"]
            if record["config_dirty"]:
                detail += " (config has uncommitted changes)"
        except (FigureError, stats.MissingResults, ValueError, OSError) as e:
            status, detail = "ERROR", str(e)
        failed |= status in ("FAIL", "ERROR")
        print(f"{status:9s} {fid:24s} {time.perf_counter() - t0:5.1f}s  {detail}", flush=True)
    print(f"{len(load_registry())} figures in {time.perf_counter() - t_all:.1f}s -> {paths.results / 'figures'}")
    return 1 if failed else 0


def _check_cmd(args, paths) -> int:
    problems = check(paths)
    for kind, path, detail in problems:
        print(f"{kind:14s} {path}  {detail}")
    if not problems:
        print(f"ok: {len(load_registry())} figures in paper/figures.yaml, no orphan or stale folder")
    return 1 if problems else 0


def _describe_cmd(args, paths) -> int:
    print(describe(load_config(args.config), paths.reference_results))
    return 0


def add_profile(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", choices=list(manifest.PROFILES), default="strict",
                        help="golden check profile, as in tools/check_goldens.py; cross-hardware relaxes r cells to "
                             "1e-2 and overlap values to 0.05, star counts stay exact")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m residcircuits.figures", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("render", help="render one config into <results>/figures/<stem>/")
    p.add_argument("config", type=Path)
    p.add_argument("--draft", action="store_true", help="render an uncommitted config into figures/_draft/")
    add_profile(p)
    p.set_defaults(run=_render_cmd)
    p = sub.add_parser("describe", help="print what the config draws; renders nothing")
    p.add_argument("config", type=Path)
    p.set_defaults(run=_describe_cmd)
    p = sub.add_parser("all", help="render every figure in paper/figures.yaml")
    add_profile(p)
    p.set_defaults(run=_all_cmd)
    sub.add_parser("check", help="list orphan and stale figure folders").set_defaults(run=_check_cmd)
    p = sub.add_parser("bundle", help="copy every results file `all` and the golden check read into an empty dir")
    p.add_argument("dir", type=Path)
    p.set_defaults(run=_bundle_cmd)
    args = ap.parse_args(argv)
    try:
        return args.run(args, load_paths())
    except FigureError as e:
        print(f"refused: {e}", file=sys.stderr)
    except stats.MissingResults as e:
        print(f"missing results: {e}", file=sys.stderr)
    except ValueError as e:
        print(f"invalid: {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
