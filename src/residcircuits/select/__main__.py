"""python -m residcircuits.select --method {langloc,attribution,ttest} --model <alias> [--tasks Lan Sem/animacy ...]

--tasks takes a domain (every task in its config, in config order) or Domain/task. langloc takes no tasks.
"""

import argparse
import time

from residcircuits.models import load_model
from residcircuits.paths import load_paths
from residcircuits.registry import MODELS
from residcircuits.select import attribution, langloc, ttest
from residcircuits.select.tasks import DOMAINS, task_names


def task_specs(paths, items: list[str]) -> list[tuple[str, str]]:
    specs = []
    for item in items:
        domain, _, name = item.partition("/")
        if domain not in DOMAINS:
            raise SystemExit(f"--tasks {item}: domain must be one of {DOMAINS}")
        specs += [(domain, name)] if name else [(domain, n) for n in task_names(paths, domain)]
    return specs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m residcircuits.select")
    ap.add_argument("--method", required=True, choices=("langloc", "attribution", "ttest"))
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--tasks", nargs="+", default=[])
    args = ap.parse_args(argv)
    paths = load_paths()
    if (args.method == "langloc") == bool(args.tasks):
        raise SystemExit("langloc takes no --tasks; attribution and ttest need them")
    specs = task_specs(paths, args.tasks)
    model, tok = load_model(args.model, paths)
    t0 = time.time()
    if args.method == "langloc":
        langloc.run(args.model, paths, model, tok)
    else:
        {"attribution": attribution, "ttest": ttest}[args.method].run(args.model, paths, model, tok, specs)
    print(f"{args.method} {args.model}: {time.time() - t0:.1f}s after model load", flush=True)


if __name__ == "__main__":
    main()
