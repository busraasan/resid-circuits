#!/usr/bin/env python3
"""Freeze the golden numbers of every scope row from a reference results root into <out>/<row>.json."""
import argparse
import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import goldens_lib as G  # noqa: E402

TOLERANCE_R = 1e-6
REFERENCE = {"repo": "hp_encoding_pipeline", "tag": "pre-cleanup-2026-11-20"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True, help="reference results root (read only)")
    ap.add_argument("--out", default="golden", help="golden directory to write")
    ap.add_argument("--rows", nargs="+", default=list(G.ROWS), choices=list(G.ROWS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for row in args.rows:
        sources = G.compute_row(args.results, row)
        doc = {"row": row, "frozen": datetime.date.today().isoformat(),
               "reference": REFERENCE | {"results_root": str(Path(args.results).resolve())},
               "tolerance_r": TOLERANCE_R, "sources": sources}
        (out / f"{row}.json").write_text(G.dumps(doc) + "\n")
        print(row, ", ".join(f"{name}={s['status']}" for name, s in sources.items()))


if __name__ == "__main__":
    main()
