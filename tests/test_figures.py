"""The figure CLI writes PNG, PDF and source CSV per config, and fails clearly on missing results."""

import dataclasses
import json
import os
import pkgutil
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
from residcircuits.registry import TASKS
from test_stats import FIGURE_OF, SMALL, frozen_sources

REPO = Path(__file__).resolve().parent.parent
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src"), "RC_PATHS": str(PATHS_FILE)}
def cli(*args, cwd, env=ENV):
    return subprocess.run([sys.executable, "-m", "residcircuits.figures", *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True)


class Imports(unittest.TestCase):
    def test_importing_every_module_writes_nothing(self):
        modules = [m.name for m in pkgutil.walk_packages([str(REPO / "src" / "residcircuits")], "residcircuits.")]
        self.assertIn("residcircuits.plots.region_grid", modules)
        with tempfile.TemporaryDirectory() as tmp:
            cwd, home, results = (Path(tmp) / d for d in ("cwd", "home", "results"))
            for d in (cwd, home, results):
                d.mkdir()
            paths = yaml.safe_load(PATHS_FILE.read_text()) if PATHS_FILE.exists() else {}
            (Path(tmp) / "paths.yaml").write_text(yaml.safe_dump(paths | {"results": str(results)}))
            env = {k: v for k, v in ENV.items() if not k.startswith(("XDG_", "MPL"))}
            env |= {"HOME": str(home), "RC_PATHS": str(Path(tmp) / "paths.yaml"), "PYTHONDONTWRITEBYTECODE": "1"}
            code = "; ".join(f"import {m}" for m in modules)
            res = subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            for d in (cwd, home, results):
                self.assertEqual(list(d.rglob("*")), [], d.name)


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

    def lan_tasks(self, source):
        return {u.removeprefix("task:Lan__") for u in source.unit_set.unique() if u.startswith("task:")}

    def test_moth_and_tuckute_grids_draw_every_lan_task_by_default(self):
        for stem, n_regions in (("c2_moth_roi", 8), ("c2_tuckute_roi", 7)):
            with self.subTest(stem):
                s = self.source(stem)
                self.assertEqual(self.lan_tasks(s), set(TASKS["lan"]))
                self.assertEqual(s.region.nunique(), n_regions)

    def test_drawing_fewer_tasks_keeps_their_stars(self):
        config = load_config(REPO / "configs" / "c2_moth_roi.yaml")
        every = figures.render(config, self.root)[1]
        two = figures.render(dataclasses.replace(config, tasks=("npi", "hypernymy")), self.root)[1]
        self.assertEqual(self.lan_tasks(two), {"npi", "hypernymy"})
        key = ["unit_set", "region", "pct", "model"]
        pd.testing.assert_frame_equal(two.set_index(key), every.set_index(key).loc[two.set_index(key).index])

    def test_voxel_grid_draws_every_lan_task(self):
        self.assertEqual(self.lan_tasks(self.source("c2_moth_voxel")), set(TASKS["lan"]))

    def test_grid_draws_the_tasks_its_results_hold_and_warns_about_the_rest(self):
        # The phys results hold circuits for 6 of the 9 phys tasks: no model passed the other 3.
        absent = {"phys_newton", "physics_buoyancy", "physics_stability"}
        with self.assertWarnsRegex(UserWarning, "holds no results for requested phys tasks") as w:
            s = self.source("s2_moth_roi")
        drawn = {u.split("__", 1)[1] for u in s.unit_set.unique() if u.startswith("task:")}
        self.assertEqual(drawn, set(TASKS["phys"]) - absent)
        for t in absent:
            self.assertIn(t, str(w.warning))

    def test_tom_grids_draw_the_three_configured_tasks(self):
        for stem in ("s1_moth_roi", "s1_tuckute_roi"):
            with self.subTest(stem):
                tasks = {u for u in self.source(stem).unit_set.unique() if u.startswith("task:")}
                self.assertEqual(tasks, {"task:ToM__emotion_fewshot", "task:ToM__norm_moral",
                                         "task:ToM__norm_appropriate"})

    def test_size_curve_compares_langloc_and_task_mean_on_the_language_network(self):
        s = self.source("s5_moth_roi_allpct")
        self.assertEqual(set(s.unit_set), {"langloc_last", "task_mean", "rand_alk"})
        self.assertEqual(set(s.region), {"lang_netw"})
        self.assertEqual(s.pct.nunique(), 8)


if __name__ == "__main__":
    unittest.main()
