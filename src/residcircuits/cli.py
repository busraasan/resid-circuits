"""Submit one model's chain, weights to brain-encoding results, as SLURM jobs with dependencies.

    python -m residcircuits.cli run --model gpt2-large [--stage features select encode] [--config <c.yaml> ...]
        [--results <root>] [--dry-run]

The configs (default: every figure in paper/figures.yaml that draws the model) decide which encoders run. Each
encoder needs one features job and the selection jobs its rankings come from; only the jobs of the given stages are
submitted, chained with afterok. Every output goes under <root> (default paths.results): the stage CLIs read a
paths file there whose `results` is <root>. Per job, <root>/run/<model>/ holds its spec and sbatch script,
<root>/logs/ its log, and <root>/manifests/<model>/<job>.json what it ran on: spec, git commit, model revision,
and the sha256 of every input and output file. --dry-run prints the sbatch commands and scripts and writes nothing.
"""

import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

from residcircuits.config import (Aggregation, Config, Dataset, Resolution, SelectionCompareConfig, TaskSelection,
                                  TaskSet, load_config)
from residcircuits.encode import out_dir
from residcircuits.manifest import REPO, code_state, sha256
from residcircuits.paths import Paths, load_paths
from residcircuits.registry import MODELS, resources

STAGES = ("features", "select", "encode")
PARTITION = "gpu"
OFFLINE = "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1"

# (dataset, resolution, aggregation) of a figure config -> encode --what
WHAT = {
    (Dataset.moth, Resolution.roi, Aggregation.group): "moth_roi",
    (Dataset.moth, Resolution.voxel, Aggregation.group): "moth_voxel",
    (Dataset.tuckute, Resolution.roi, Aggregation.group): "tuckute",
    (Dataset.tuckute, Resolution.roi, Aggregation.persubj): "tuckute_persubj",
    (Dataset.tuckute, Resolution.roi, Aggregation.wholebrain): "tuckute_wholebrain",
}
# (task selection, task set) of an encoder -> the selection job that writes its task rankings
SELECT_OF = {
    (TaskSelection.attribution, TaskSet.lan): "attribution-lan",
    (TaskSelection.attribution, TaskSet.sem): "attribution-sem-tom-phys",
    (TaskSelection.attribution, TaskSet.tom): "attribution-sem-tom-phys",
    (TaskSelection.attribution, TaskSet.phys): "attribution-sem-tom-phys",
    (TaskSelection.ttest, TaskSet.lan): "ttest-lan",
}


@dataclass(frozen=True)
class Job:
    name: str  # unique within a model's chain
    stage: str
    part: str  # with model and stage, the key into registry.resources
    commands: tuple[tuple[str, ...], ...]  # each is `python -m <module> <args>`
    needs: tuple[str, ...]  # jobs whose outputs this one reads
    outputs: tuple[str, ...]  # globs under the results root; each must match a file when the job ends


def _features(model: str, what: str) -> Job:
    outputs = (f"moth_feats/{model}/*",) if what == "moth" else (f"tuckute_feats/{model}.npy", "tuckute_feats/item_ids.npy")
    return Job(f"features-{what}", "features", what,
               (("residcircuits.activations", "--model", model, "--what", what),), (), outputs)


def _select(model: str) -> dict[str, Job]:
    sel = ("residcircuits.select", "--model", model, "--method")
    jobs = [
        Job("langloc", "select", "langloc", ((*sel, "langloc"),), (), (f"langloc/{model}/*",)),
        Job("attribution-lan", "select", "attribution-lan", ((*sel, "attribution", "--tasks", "Lan"),), (),
            (f"attribution/{model}/Lan__*/*",)),
        Job("attribution-sem-tom-phys", "select", "attribution-sem-tom-phys",
            (("residcircuits.select.tasks",), (*sel, "attribution", "--tasks", "Sem", "ToM", "phys")), (),
            ("tasks/config/Sem/config.json", "tasks/data/Sem/*",
             *(f"attribution/{model}/{d}__*/*" for d in ("Sem", "ToM", "phys")))),
        # t-test ranks only the tasks that have an attribution circuit
        Job("ttest-lan", "select", "ttest-lan", ((*sel, "ttest", "--tasks", "Lan"),), ("attribution-lan",),
            (f"tasksel_ttest/{model}/Lan__*/*",)),
    ]
    return {j.name: j for j in jobs}


def _encode(model: str, cfg: Config) -> Job:
    what = WHAT[cfg.dataset, cfg.resolution, cfg.aggregation]
    subdir = out_dir(what, cfg.task_set, cfg.task_selection)
    ext = "npz" if what == "moth_voxel" else "csv"
    outputs = (f"{subdir}/{model}.{ext}",) + ((f"{subdir}_angg/{model}.csv",) if what == "tuckute_persubj" else ())
    command = ("residcircuits.encode", "--model", model, "--what", what, "--task-set", str(cfg.task_set),
               "--selection", str(cfg.task_selection), "--features-root", "{root}", "--rankings-root", "{root}",
               "--results-root", "{root}")
    needs = (f"features-{cfg.dataset}", "langloc", SELECT_OF[cfg.task_selection, cfg.task_set])
    return Job(f"encode-{what}-{cfg.task_set}-{cfg.task_selection}", "encode", what, (command,), needs, outputs)


def paper_configs() -> list[Path]:
    return [REPO / p for p in yaml.safe_load((REPO / "paper" / "figures.yaml").read_text()).values()]


def chain(model: str, configs: list[Path]) -> list[Job]:
    """Every job the configs need for model, in dependency order. An encoder with the results directory of an
    earlier one (the ToM run is the semantic run) is not repeated."""
    select, encoders, wanted = _select(model), {}, set()
    for path in configs:
        cfg = load_config(path)
        if model not in cfg.models:
            continue
        if isinstance(cfg, (Config, SelectionCompareConfig)):
            for side in cfg.sides if isinstance(cfg, SelectionCompareConfig) else (cfg,):
                job = _encode(model, side)
                encoders.setdefault(job.outputs, job)
        else:  # an overlap figure reads the langloc and Lan attribution rankings alone
            wanted |= {"langloc", "attribution-lan"}
    jobs = list(encoders.values())
    wanted |= {n for j in jobs for n in j.needs}
    wanted |= {need for name in wanted & set(select) for need in select[name].needs}
    features = [_features(model, w) for w in ("moth", "tuckute") if f"features-{w}" in wanted]
    return features + [j for n, j in select.items() if n in wanted] + jobs


def run_paths(paths: Paths, root: Path) -> dict[str, str]:
    """The paths file of a chain: the user's paths with results set to the chain's root."""
    return {**{k: str(v) for k, v in asdict(paths).items()}, "results": str(root)}


def sbatch_script(job: Job, model: str, root: Path) -> str:
    res = resources(model, job.stage, job.part)
    spec = root / "run" / model / f"{job.name}.json"
    m = MODELS[model]
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name=rc_{model}_{job.name}",
        f"#SBATCH --partition={PARTITION}",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={res.cpus}",
        f"#SBATCH --mem={res.mem}",
        f"#SBATCH --gres=gpu:{res.gpu + ':' if res.gpu else ''}1",
        f"#SBATCH --time={res.time}",
        f"#SBATCH --output={root}/logs/%x_%j.out",
        f"# {job.stage} {job.part} for {model} ({m.hf_name}, prepend_bos={m.prepend_bos}); written by residcircuits run",
        "set -euo pipefail",
        f"export PYTHONPATH={shlex.quote(str(REPO / 'src'))} RC_PATHS={shlex.quote(str(root / 'run' / 'paths.yaml'))} "
        + OFFLINE,
        f"cd {shlex.quote(str(REPO))}",
        "started=$(date +%s)",
    ]
    py = shlex.quote(sys.executable)
    for cmd in job.commands:
        lines.append(f"{py} -m " + shlex.join(a.format(root=root) for a in cmd))
    lines.append(f"{py} -m residcircuits.cli manifest {shlex.quote(str(spec))} --started $started")
    return "\n".join(lines) + "\n"


def spec_of(job: Job, model: str, root: Path, jobs: dict[str, Job]) -> dict:
    """What a job's manifest records about it. inputs are the outputs of every job it needs, submitted or not."""
    return {"model": model, "hf_name": MODELS[model].hf_name, "prepend_bos": MODELS[model].prepend_bos,
            "root": str(root), **asdict(job), "resources": asdict(resources(model, job.stage, job.part)),
            "inputs": [g for n in job.needs for g in jobs[n].outputs]}


def submit(model: str, stages: list[str], configs: list[Path], root: Path, paths: Paths, dry_run: bool) -> dict:
    """Submit (or print) the jobs of the given stages; -> {job name: SLURM id (a <name> placeholder in a dry run)}.

    Refuses a job whose spec already exists under root, so a chain never overwrites a submitted one.
    """
    all_jobs = chain(model, configs)
    by_name = {j.name: j for j in all_jobs}
    jobs = [j for j in all_jobs if j.stage in stages]
    run_dir = root / "run" / model
    if not dry_run:
        if done := [j.name for j in jobs if (run_dir / f"{j.name}.json").exists()]:
            raise SystemExit(f"{root}: already submitted for {model}: {done}; use a fresh --results root")
        for d in (run_dir, root / "logs", root / "manifests" / model):
            d.mkdir(parents=True, exist_ok=True)
        pf = root / "run" / "paths.yaml"
        want = run_paths(paths, root)
        if pf.exists() and yaml.safe_load(pf.read_text()) != want:
            raise SystemExit(f"{pf} differs from this run's paths")
        pf.write_text(yaml.safe_dump(want, sort_keys=False))
    ids = {}
    for job in jobs:
        script = sbatch_script(job, model, root)
        path = run_dir / f"{job.name}.sbatch"
        cmd = ["sbatch", "--parsable"]
        if deps := [ids[n] for n in job.needs if n in ids]:
            cmd += ["--kill-on-invalid-dep=yes", "--dependency=afterok:" + ":".join(deps)]
        cmd.append(str(path))
        if dry_run:
            ids[job.name] = f"<{job.name}>"
            print(f"$ {shlex.join(cmd)}\n{script}")
            continue
        (run_dir / f"{job.name}.json").write_text(json.dumps(spec_of(job, model, root, by_name), indent=1) + "\n")
        path.write_text(script)
        ids[job.name] = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().split(";")[0]
        print(f"{ids[job.name]}  {job.name}", flush=True)
    if not dry_run:
        (run_dir / f"submitted_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(ids, indent=1) + "\n")
    return ids


def _hashes(root: Path, patterns: list[str]) -> tuple[dict[str, str], list[str]]:
    """({path under root: sha256} of every file the globs match, the globs that match no file)."""
    out, empty = {}, []
    for pat in patterns:
        files = sorted(Path(f) for f in glob.glob(str(root / pat)) if Path(f).is_file())
        if not files:
            empty.append(pat)
        out |= {str(f.relative_to(root)): sha256(f) for f in files}
    return out, empty


def _model_revision(paths: Paths, hf_name: str) -> str | None:
    ref = paths.hf_cache / "hub" / f"models--{hf_name.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def _gpu() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return out.stdout.strip() or None


def write_manifest(spec_path: Path, started: float | None = None) -> Path:
    """<root>/manifests/<model>/<job>.json for a finished job. Fails when an input or output glob matches no file."""
    spec = json.loads(Path(spec_path).read_text())
    root = Path(spec["root"])
    paths = load_paths(root / "run" / "paths.yaml")
    inputs, no_input = _hashes(root, spec["inputs"])
    outputs, no_output = _hashes(root, spec["outputs"])
    if no_input or no_output:
        raise SystemExit(f"{spec['name']}: no file matches inputs {no_input} or outputs {no_output} under {root}")
    now = time.time()
    record = {
        "job": spec,
        "slurm": {"job_id": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"), "gpu": _gpu()},
        "started_at": datetime.fromtimestamp(started or now, timezone.utc).isoformat(timespec="seconds"),
        "finished_at": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"),
        "wall_seconds": round(now - started, 1) if started else None,
        "code": code_state(),
        "paths": {k: str(v) for k, v in asdict(paths).items()},
        "model_revision": _model_revision(paths, spec["hf_name"]) if spec["stage"] != "encode" else None,
        "inputs": inputs,
        "outputs": outputs,
    }
    out = root / "manifests" / spec["model"] / f"{spec['name']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m residcircuits.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="submit one model's chain")
    r.add_argument("--model", required=True, choices=list(MODELS))
    r.add_argument("--stage", nargs="+", choices=STAGES, default=list(STAGES))
    r.add_argument("--config", nargs="+", type=Path, help="default: every config in paper/figures.yaml")
    r.add_argument("--results", type=Path, help="results root; default paths.results")
    r.add_argument("--dry-run", action="store_true", help="print the sbatch commands and scripts, submit nothing")
    m = sub.add_parser("manifest", help="write a finished job's manifest (the last line of every job script)")
    m.add_argument("spec", type=Path)
    m.add_argument("--started", type=float)
    args = ap.parse_args(argv)
    if args.command == "manifest":
        print(f"manifest {write_manifest(args.spec, args.started)}")
        return
    paths = load_paths()
    configs = args.config or paper_configs()
    if args.config and (skip := [str(c) for c in configs if args.model not in load_config(c).models]):
        ap.error(f"{args.model} is not in the models of {skip}")
    root = (args.results or paths.results).resolve()
    submit(args.model, args.stage, configs, root, paths, args.dry_run)


if __name__ == "__main__":
    main()
