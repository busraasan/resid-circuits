"""The Tuckute encoder, run on CPU on the reference inputs for gpt2-large at the smallest size, reproduces the
reference r of every unit set and target (all_units included) within 1e-6. Needs paths.yaml and the data."""

import os
import unittest
from pathlib import Path

import pandas as pd

from residcircuits.config import Aggregation, TaskSelection, TaskSet
from residcircuits.encode import TUCKUTE_COLUMNS, Inputs, encode_tuckute
from residcircuits.paths import load_paths

REPO = Path(__file__).resolve().parents[1]
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
PATHS = load_paths(PATHS_FILE) if PATHS_FILE.exists() else None
HAVE_DATA = PATHS is not None and PATHS.reference_results.exists() and PATHS.tuckute_allroi_csv.exists()
MODEL, PCT, TOL = "gpt2-large", 0.03125, 1e-6
KEY = ["pct", "k", "selection", "kind", "seed", "group", "roi"]


@unittest.skipUnless(HAVE_DATA, "needs paths.yaml with reference_results and tuckute_allroi_csv")
class TuckuteEqualsReference(unittest.TestCase):
    def test_group_lan_smallest_size(self):
        ref_root = PATHS.reference_results
        got = encode_tuckute(MODEL, Inputs(ref_root, ref_root, TaskSelection.attribution), PATHS, Aggregation.group,
                             TaskSet.lan, "cpu", pcts=(PCT,))
        self.assertEqual(list(got.columns), TUCKUTE_COLUMNS)
        ref = pd.read_csv(ref_root / "encoding" / f"{MODEL}.csv")
        self.assertEqual(list(ref.columns), TUCKUTE_COLUMNS)
        ref = ref[ref.pct.isin([PCT, 100.0])]
        both = got.merge(ref, on=KEY, how="outer", suffixes=("", "_ref"), indicator=True)
        self.assertTrue((both._merge == "both").all(), both[both._merge != "both"].head())
        self.assertLessEqual((both.r - both.r_ref).abs().max(), TOL)


if __name__ == "__main__":
    unittest.main()
