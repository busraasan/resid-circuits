#!/usr/bin/env python3
"""Check a results root against the frozen goldens: one PASS / FAIL / PENDING line per scope row, exit 1 on any FAIL.

r and other floats match within the golden's tolerance_r; counts, flags and statuses match exactly; a missing or
extra cell is a failure. A source frozen as pending is skipped and makes its row PENDING.

--profile cross-hardware is for a rerun on GPU types other than the reference's: the r cells of the encoding rows
may differ by at most 1e-2, and the C5 overlap fractions and chord unique shares by at most 0.05. Every other value
(stars, FDR pass counts, statuses, model counts, accuracies, t-test values) is held to the strict check. It also reports the strict result of each row. The default profile, strict,
holds every float to the golden's tolerance_r.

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
# profile -> {(row kind, table): tolerance} for the continuous values it relaxes; every other value is held to the
# golden's tolerance_r. Encoding cells are r; overlap cells are overlap fractions and its unique table chord shares.
PROFILES = {
    "strict": {},
    "cross-hardware": {("encoding", "cells"): 1e-2, ("overlap", "cells"): 0.05, ("overlap", "unique"): 0.05},
}


def only_cells_of(flat, models):
    return {k: v for k, v in flat.items() if k[1] == "cells" and k[2] in models}


def relaxed_tolerance(profile, row, key, value):
    """The profile's tolerance for this golden value, or None when it is held to the strict check."""
    return PROFILES[profile].get((G.ROWS[row][0], key[1])) if isinstance(value, float) else None


def strict_summary(golden, fresh, problems):
    """'<n> differ, max |diff| <x>' over the values the strict check rejects."""
    d = [abs(g - f) for _, k, g, f in problems if isinstance(g, float) and isinstance(f, float)]
    return f"strict: {len(problems)} of {len(golden)} differ" + (f", max |diff| {max(d):.2e}" if d else "")


def check_row(results, golden_dir, row, models=None, profile="strict"):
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
    strict_line = strict_summary(golden, fresh, problems)
    if PROFILES[profile]:
        def still_fails(kind, key, g, f):
            tol = relaxed_tolerance(profile, row, key, g)
            return tol is None or not isinstance(f, float) or abs(g - f) > tol
        problems = [p for p in problems if still_fails(*p)]
    lines = [f"  {kind} {key}: golden={g!r} fresh={f!r}" for kind, key, g, f in problems[:SHOW]]
    if len(problems) > SHOW:
        lines.append(f"  ... {len(problems) - SHOW} more")
    summary = f"{len(golden)} values in {', '.join(frozen) or 'no frozen source'}"
    if models:
        summary += f" (cells of {', '.join(models)} only; cross-model stars skipped)"
    if pending:
        summary += f"; pending: {', '.join(pending)}"
    if PROFILES[profile]:
        summary += f"; {strict_line}"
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
    ap.add_argument("--profile", choices=list(PROFILES), default="strict",
                    help="cross-hardware: r cells within 1e-2, overlap fractions and shares within 0.05, the rest strict")
    args = ap.parse_args()
    if args.models:
        print(f"--models {' '.join(args.models)}: comparing those models' cells only. Star counts, unique fractions, "
              "statuses and model counts are computed across all 10 models and are skipped.")
    failed = False
    for row in args.rows:
        status, lines = check_row(args.results, args.golden, row, args.models, args.profile)
        failed |= status == "FAIL"
        print(f"{status:7s} {row}  {lines[0]}")
        for line in lines[1:]:
            print(line)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
