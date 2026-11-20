"""Run-to-run drift of the old GPU encoders: compare the langloc_last / rand_alk rows that two separate runs of the
same encoder recomputed (e.g. encoding/ vs encoding_sem/). Prints the largest |r difference| per model.
usage: python measure_rerun_drift.py <results_dir> <dirA> <dirB> [<dirA> <dirB> ...]"""
import glob
import os
import sys

import pandas as pd

root, pairs = sys.argv[1], sys.argv[2:]
for a_dir, b_dir in zip(pairs[::2], pairs[1::2]):
    worst = 0.0
    for f in sorted(glob.glob(f"{root}/{b_dir}/*.csv")):
        g = f"{root}/{a_dir}/{os.path.basename(f)}"
        if not os.path.exists(g):
            continue
        keep = lambda d: d[d.selection.isin(["langloc_last", "rand_alk"])]
        j = keep(pd.read_csv(g)).merge(keep(pd.read_csv(f)), on=["pct", "selection", "seed", "group", "roi"])
        d = (j.r_x - j.r_y).abs().max()
        worst = max(worst, d)
        print(f"{a_dir} vs {b_dir}  {os.path.basename(f)[:-4]:24s} rows {len(j):5d}  max|diff| {d:.2e}")
    print(f"== {a_dir} vs {b_dir}: max |diff| {worst:.2e}\n")
