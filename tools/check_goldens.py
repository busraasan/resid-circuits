#!/usr/bin/env python3
"""Check a results root against the frozen goldens: one PASS / FAIL / PENDING line per scope row, exit 1 on any FAIL.

r and other floats match within the golden's tolerance_r; counts, flags and statuses match exactly; a missing or
extra cell is a failure. A source frozen as pending is skipped and makes its row PENDING.

--models compares only those models' cells, for a results root that holds a subset of the models. Star counts,
unique fractions, statuses and model counts are computed across all 10 models, so they are skipped then.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import goldens_lib as G  # noqa: E402

SHOW = 10


def only_cells_of(flat, models):
    return {k: v for k, v in flat.items() if k[1] == "cells" and k[2] in models}


def check_row(results, golden_dir, row, models=None):
    """-> (status, report lines). With models, only those models' cells are compared."""
    path = Path(golden_dir) / f"{row}.json"
    if not path.exists():
        return "FAIL", [f"  no golden file {path}"]
    doc = json.loads(path.read_text())
    frozen = [n for n, s in doc["sources"].items() if s["status"] == "frozen"]
    pending = [n for n, s in doc["sources"].items() if s["status"] != "frozen"]
    fresh = G.compute_row(results, row, models)
    golden = G.flatten({n: doc["sources"][n] for n in frozen})
    fresh = G.flatten({n: fresh[n] for n in frozen if n in fresh})
    if models:
        golden, fresh = only_cells_of(golden, models), only_cells_of(fresh, models)
    problems = G.diff(golden, fresh, doc["tolerance_r"])
    lines = [f"  {kind} {key}: golden={g!r} fresh={f!r}" for kind, key, g, f in problems[:SHOW]]
    if len(problems) > SHOW:
        lines.append(f"  ... {len(problems) - SHOW} more")
    summary = f"{len(golden)} values in {', '.join(frozen) or 'no frozen source'}"
    if models:
        summary += f" (cells of {', '.join(models)} only; cross-model stars skipped)"
    if pending:
        summary += f"; pending: {', '.join(pending)}"
    if problems:
        return "FAIL", [f"{len(problems)} of {summary} differ"] + lines
    return ("PENDING" if pending else "PASS"), [summary]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True, help="results root to check")
    ap.add_argument("--golden", default=str(Path(__file__).resolve().parent.parent / "golden"))
    ap.add_argument("--rows", nargs="+", default=list(G.ROWS), choices=list(G.ROWS))
    ap.add_argument("--models", nargs="+", choices=list(G.MODELS),
                    help="compare only these models' cells; star counts and other cross-model values are skipped")
    args = ap.parse_args()
    if args.models:
        print(f"--models {' '.join(args.models)}: comparing those models' cells only. Star counts, unique fractions, "
              "statuses and model counts are computed across all 10 models and are skipped.")
    failed = False
    for row in args.rows:
        status, lines = check_row(args.results, args.golden, row, args.models)
        failed |= status == "FAIL"
        print(f"{status:7s} {row}  {lines[0]}")
        for line in lines[1:]:
            print(line)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
