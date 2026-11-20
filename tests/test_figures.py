"""The figure CLI writes PNG, PDF and source CSV per config, and fails clearly on missing results."""

import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

from residcircuits import figures
from residcircuits.config import Fdr, load_config
from residcircuits.paths import load_paths
from test_stats import FIGURE_OF, SMALL, frozen_sources

REPO = Path(__file__).resolve().parent.parent
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src"), "RC_PATHS": str(PATHS_FILE)}
MODULES = ["residcircuits.stats", "residcircuits.figures", "residcircuits.plots.style",
           "residcircuits.plots.region_grid", "residcircuits.plots.size_curve"]


def cli(*args, cwd, env=ENV):
    return subprocess.run([sys.executable, "-m", "residcircuits.figures", *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True)


class Imports(unittest.TestCase):
    def test_importing_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = "; ".join(f"import {m}" for m in MODULES)
            res = subprocess.run([sys.executable, "-c", code], cwd=tmp, env=ENV, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])


@unittest.skipUnless(PATHS_FILE.exists(), "needs paths.yaml to locate the reference results")
class Render(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = load_paths(PATHS_FILE).reference_results

    def source(self, stem):
        return figures.render(load_config(REPO / "configs" / f"{stem}.yaml"), self.root)[1]

    def test_star_counts_equal_golden(self):
        for row, name, src, _ in frozen_sources():
            if src["status"] != "frozen":
                continue
            config = load_config(REPO / "configs" / f"{FIGURE_OF[(row, name)]}.yaml")
            for fdr in Fdr:
                with self.subTest(row=row, source=name, fdr=fdr.value):
                    data = figures.figure_data(dataclasses.replace(config, percents=SMALL, fdr=fdr), self.root)
                    counts = data.stars.groupby("unit_set").star.sum().astype(int).to_dict()
                    self.assertEqual(counts, src["stars"][fdr.value])

    def test_cli_writes_png_pdf_and_csv_whose_stars_match_golden(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = cli(REPO / "configs" / "c3_tuckute_roi.yaml", "--out", tmp, cwd=REPO)
            self.assertEqual(res.returncode, 0, res.stderr)
            names = sorted(p.name for p in Path(tmp).iterdir())
            self.assertEqual(names, ["c3_tuckute_roi.csv", "c3_tuckute_roi.pdf", "c3_tuckute_roi.png"])
            csv = pd.read_csv(Path(tmp) / "c3_tuckute_roi.csv")
        self.assertEqual(list(csv.columns), ["model", "unit_set", "region", "pct", "r", "p", "star"])
        stars = csv.drop_duplicates(["unit_set", "region", "pct"]).groupby("unit_set").star.sum().to_dict()
        golden = json.loads((REPO / "golden" / "C3.json").read_text())["sources"]["tuckute_roi_sem"]["stars"]["none"]
        self.assertEqual({k: v for k, v in stars.items() if k != "rand_alk"}, golden)
        self.assertEqual(stars["rand_alk"], 0)

    def test_missing_results_exit_1_naming_the_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "results", Path(tmp) / "out"
            (root / "encoding_moth_ttest").mkdir(parents=True)
            (root / "encoding_moth_ttest" / "gpt2-xl.csv").touch()
            paths = yaml.safe_load(PATHS_FILE.read_text()) | {"reference_results": str(root)}
            (Path(tmp) / "paths.yaml").write_text(yaml.safe_dump(paths))
            res = cli(REPO / "configs" / "c4_moth_roi.yaml", "--out", out, cwd=REPO,
                      env=ENV | {"RC_PATHS": str(Path(tmp) / "paths.yaml")})
            self.assertFalse(out.exists())
        self.assertEqual(res.returncode, 1)
        self.assertIn("missing results", res.stderr)
        self.assertIn("encoding_moth_ttest", res.stderr)

    def test_moth_syntactic_grid_shows_tasks_that_beat_random(self):
        shown = set(self.source("c2_moth_roi").unit_set)
        self.assertEqual(shown, {"langloc_last", "rand_alk", "task:Lan__det_noun_agreement_irregular",
                                 "task:Lan__det_noun_agreement_regular", "task:Lan__hypernymy", "task:Lan__npi",
                                 "task:Lan__subject_verb_agreement"})

    def test_tuckute_grid_shows_every_task_of_the_set(self):
        s = self.source("c2_tuckute_roi")
        self.assertEqual(sum(u.startswith("task:Lan__") for u in s.unit_set.unique()), 8)
        self.assertEqual(s.region.nunique(), 7)

    def test_size_curve_compares_langloc_and_task_mean_on_the_language_network(self):
        s = self.source("s5_moth_roi_allpct")
        self.assertEqual(set(s.unit_set), {"langloc_last", "task_mean", "rand_alk"})
        self.assertEqual(set(s.region), {"lang_netw"})
        self.assertEqual(s.pct.nunique(), 8)


if __name__ == "__main__":
    unittest.main()
