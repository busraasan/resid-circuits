"""Figures render from a tracked config into one tracked folder whose manifest says what was drawn from what.

Every test writes figures under a temporary results root, never the real one.
"""

import dataclasses
import json
import os
import pkgutil
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from residcircuits import figures, manifest, selcompare
from residcircuits.config import Fdr, load_config
from residcircuits.paths import load_paths
from residcircuits.registry import TASKS
from test_stats import FIGURE_OF, SMALL, frozen_sources

REPO = Path(__file__).resolve().parent.parent
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src"), "RC_PATHS": str(PATHS_FILE)}
FILES = ["manifest.json", "{}.csv", "{}.pdf", "{}.png"]
needs_paths = unittest.skipUnless(PATHS_FILE.exists(), "needs paths.yaml to locate the reference results")


def cli(*args, env=ENV):
    return subprocess.run([sys.executable, "-m", "residcircuits.figures", *map(str, args)], cwd=REPO, env=env,
                          capture_output=True, text=True)


def temp_paths(tmp):
    """(Paths, RC_PATHS env) with results under tmp and the real reference results."""
    raw = yaml.safe_load(PATHS_FILE.read_text()) | {"results": str(Path(tmp) / "results")}
    (Path(tmp) / "paths.yaml").write_text(yaml.safe_dump(raw))
    return load_paths(Path(tmp) / "paths.yaml"), ENV | {"RC_PATHS": str(Path(tmp) / "paths.yaml")}


def folder_files(folder):
    return sorted(p.name for p in folder.iterdir())


def task_names(source):
    return {u.split("__", 1)[1] for u in source.unit_set.unique() if u.startswith("task:")}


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


class Golden(unittest.TestCase):
    DOC = {"row": "C9", "tolerance_r": 1e-6, "sources": {"src": {
        "status": "frozen", "cells": [["m", "langloc_last", "R", 0.03125, 0.5]], "stars": {"none": {"langloc_last": 1}}}}}

    def cells(self, r):
        return pd.DataFrame([["m", "langloc_last", "R", 0.03125, r]], columns=["model", "unit_set", "region", "pct", "r"])

    def test_pass_within_tolerance_and_equal_stars(self):
        self.assertEqual(manifest.compare_golden(self.DOC, "src", self.cells(0.5 + 1e-7), {"langloc_last": 1},
                                                 "none")["status"], "PASS")

    def test_fail_on_moved_cell_extra_cell_or_star_count(self):
        extra = pd.concat([self.cells(0.5), self.cells(0.5).assign(region="Q")])
        for cells, stars in ((self.cells(0.5 + 1e-5), {"langloc_last": 1}), (extra, None),
                             (self.cells(0.5), {"langloc_last": 2})):
            self.assertEqual(manifest.compare_golden(self.DOC, "src", cells, stars, "none")["status"], "FAIL")

    def test_cross_hardware_accepts_r_drift_below_1e_2_but_not_a_star_or_more_drift(self):
        def status(r, stars={"langloc_last": 1}):
            return manifest.compare_golden(self.DOC, "src", self.cells(r), stars, "none", profile="cross-hardware")
        self.assertEqual(status(0.5 + 5e-3)["status"], "PASS")
        self.assertIn("strict FAIL", status(0.5 + 5e-3)["detail"])
        self.assertEqual(status(0.5 + 2e-2)["status"], "FAIL")
        self.assertEqual(status(0.5, {"langloc_last": 2})["status"], "FAIL")
        self.assertEqual(manifest.compare_golden(self.DOC, "src", self.cells(0.5 + 5e-3), None, "none")["status"],
                         "FAIL")

    def test_cross_hardware_overlap_tolerance_is_0_05(self):
        doc = {"row": "C5", "tolerance_r": 1e-6, "sources": {manifest.OVERLAP_SOURCE: {
            "status": "frozen", "unique": [[1.0, "npi", 40.0]]}}}

        def status(share):
            cells = pd.DataFrame([[1.0, "npi", share]], columns=["pct", "unit_set", "percent"])
            return manifest.compare_golden(doc, manifest.OVERLAP_SOURCE, cells, None, "bh", table="unique",
                                           profile="cross-hardware")["status"]
        self.assertEqual((status(40.03), status(40.1)), ("PASS", "FAIL"))

    def test_no_golden_for_unknown_source_or_row(self):
        self.assertEqual(manifest.compare_golden(self.DOC, "other", self.cells(.5), None, "none")["status"],
                         "NO_GOLDEN")
        self.assertEqual(manifest.compare_golden(None, "src", self.cells(.5), None, "none")["status"], "NO_GOLDEN")

    def test_row_from_stem(self):
        self.assertEqual([manifest.golden_row(s) for s in ("c2_moth_roi", "s5_moth_roi_allpct", "s3_x", "draft")],
                         ["C2", "C2", "S3", None])


@needs_paths
class Describe(unittest.TestCase):
    """describe shows the surprises that once reached a figure unnoticed."""

    @classmethod
    def setUpClass(cls):
        cls.root = load_paths(PATHS_FILE).reference_results

    def describe(self, stem):
        return figures.describe(load_config(REPO / "configs" / f"{stem}.yaml"), self.root)

    def test_moth_voxel_draws_eight_regions_with_the_language_network_and_eight_tasks(self):
        d = self.describe("c2_moth_voxel")
        self.assertEqual(len(d.regions), 8)
        self.assertEqual(d.regions[0], ("all", "Language network"))
        self.assertEqual(d.tasks_drawn, TASKS["lan"])
        self.assertIn("8 regions: Language network, IFGorb", str(d))
        self.assertIn("8 tasks drawn", str(d))

    def test_persubj_angg_averages_nine_participants(self):
        d = self.describe("s3_tuckute_persubj")
        self.assertEqual(d.region_groups["lang_LH_AngG"], 9)
        self.assertEqual(dict(d.regions)["lang_LH_AngG"], "AngG (n=9)")
        self.assertEqual({r for r, n in d.region_groups.items() if n == 10}, {r for r, _ in d.regions} - {"lang_LH_AngG"})
        self.assertIn("AngG (n=9)", str(d))

    def test_tom_figures_draw_exactly_three_tasks(self):
        for stem in ("s1_moth_roi", "s1_tuckute_roi"):
            with self.subTest(stem):
                self.assertEqual(self.describe(stem).tasks_drawn, ("emotion_fewshot", "norm_moral", "norm_appropriate"))

    def test_phys_figures_list_the_three_missing_tasks(self):
        for stem in ("s2_moth_roi", "s2_tuckute_roi"):
            with self.subTest(stem):
                d = self.describe(stem)
                self.assertEqual(set(d.tasks_missing), {"phys_newton", "physics_buoyancy", "physics_stability"})
                self.assertIn("missing: phys_newton, physics_buoyancy, physics_stability", str(d))

    def test_tasks_in_fewer_models_are_named_with_their_count(self):
        d = self.describe("c2_moth_roi")
        self.assertEqual(d.per_task_models["wug"], 6)
        self.assertIn("wug (6)", str(d))

    def test_tuckute_voxel_config_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "tuckute_voxel.yaml"
            bad.write_text("dataset: tuckute\nresolution: voxel\ntask_selection: attribution\ntask_set: lan\n")
            res = cli("describe", bad)
        self.assertEqual(res.returncode, 1)
        self.assertIn("ALLOWED_DATA", res.stderr)

    def test_describe_cli_prints_the_description_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, env = temp_paths(tmp)
            res = cli("describe", REPO / "configs" / "s2_tuckute_roi.yaml", env=env)
            self.assertFalse(paths.results.exists())
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("missing: phys_newton", res.stdout)


@needs_paths
class PaperFigures(unittest.TestCase):
    """Render every figure of paper/figures.yaml once, then check each folder against describe and the goldens."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.paths, _ = temp_paths(cls.tmp.name)
        cls.registry = figures.load_registry()
        cls.records = {}
        for fid, config in cls.registry.items():
            cls.records[fid], _ = figures.write(config, cls.paths)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_registry_holds_every_config_with_results(self):
        stems = {p.stem for p in (REPO / "configs").glob("*.yaml")} - {"c4_moth_voxel"}
        self.assertEqual({p.stem for p in self.registry.values()}, stems)

    def test_each_figure_is_one_folder_of_four_files(self):
        root = self.paths.results / "figures"
        self.assertEqual(sorted(p.name for p in root.iterdir()), sorted(p.stem for p in self.registry.values()))
        for config in self.registry.values():
            self.assertEqual(folder_files(root / config.stem), sorted(f.format(config.stem) for f in FILES))

    def test_describe_equals_what_render_drew(self):
        root = self.paths.reference_results
        for fid, config in self.registry.items():
            with self.subTest(fid):
                d = figures.describe(load_config(config), root)
                self.assertEqual(self.records[fid]["description"], json.loads(json.dumps(dataclasses.asdict(d))))
                if isinstance(d, selcompare.Description):
                    csv = pd.read_csv(self.paths.results / "figures" / config.stem / f"{config.stem}.csv")
                    self.assertEqual(sorted(csv.region.unique()), sorted(r for r, _ in d.regions))
                    self.assertEqual(sorted(csv.pct.unique()), sorted(d.pcts))
                    self.assertEqual(task_names(csv), set(d.tasks_drawn))
                    self.assertEqual(int(csv.drop_duplicates(["unit_set", "region", "pct"]).p.notna().sum()),
                                     d.n_tests)
                    continue
                if not isinstance(d, figures.Description):
                    continue  # overlap figures: tests/test_overlap.py checks what they drew
                csv = pd.read_csv(self.paths.results / "figures" / config.stem / f"{config.stem}.csv")
                self.assertEqual(sorted(csv.region.unique()), sorted(r for r, _ in d.regions))
                self.assertEqual(sorted(csv.pct.unique()), sorted(d.pcts))
                self.assertEqual(csv.model.nunique(), d.n_models)
                if d.layout == figures.GRID:
                    self.assertEqual(task_names(csv), set(d.tasks_drawn))
                    counts = {u.split("__", 1)[1]: n for u, n in csv.groupby("unit_set").model.nunique().items()
                              if u.startswith("task:")}
                    self.assertEqual(counts, dict(d.per_task_models))
                else:
                    self.assertEqual(set(csv.unit_set), set(d.star_family) | {"rand_alk"})

    def test_every_paper_figure_passes_its_golden(self):
        for fid, record in self.records.items():
            with self.subTest(fid):
                compare = record["config"].get("figure") == "selection_compare"  # has no golden source
                self.assertEqual(record["golden"]["status"], "NO_GOLDEN" if compare else "PASS",
                                 record["golden"]["detail"])
                self.assertEqual(record["golden"]["row"], fid[:2].upper().replace("S5", "C2"))

    def test_manifest_input_hashes_match_the_files(self):
        for fid, record in self.records.items():
            with self.subTest(fid):
                self.assertTrue(record["inputs"])
                for entry in record["inputs"]:
                    self.assertEqual(manifest.sha256(Path(entry["path"])), entry["sha256"])

    def test_manifest_records_the_config_and_the_code(self):
        record = self.records["c2_moth_roi"]
        self.assertEqual(record["config_path"], "configs/c2_moth_roi.yaml")
        self.assertEqual(record["config_sha256"], manifest.sha256(REPO / "configs" / "c2_moth_roi.yaml"))
        self.assertEqual(record["config"]["dataset"], "moth")
        self.assertFalse(record["draft"])
        self.assertEqual(len(record["code"]["git_commit"]), 40)
        self.assertIsInstance(record["code"]["git_dirty"], bool)

    def test_check_passes_on_a_fresh_render(self):
        self.assertEqual(figures.check(self.paths), [])


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   capture_output=True)


@needs_paths
class Tracking(unittest.TestCase):
    """One supported way to define a figure, and check catches the folders that drifted from it."""

    STEM = "c2_tuckute_roi"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.paths, self.env = temp_paths(tmp.name)
        self.repo = self.tmp / "repo"
        (self.repo / "configs").mkdir(parents=True)
        (self.repo / "paper").mkdir()
        shutil.copy(REPO / "configs" / f"{self.STEM}.yaml", self.repo / "configs")
        self.config = self.repo / "configs" / f"{self.STEM}.yaml"
        (self.repo / "paper" / "figures.yaml").write_text(f"{self.STEM}: configs/{self.STEM}.yaml\n")
        git(self.repo, "init", "-q")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-q", "-m", "init")

    def write(self, config=None, **kw):
        return figures.write(config or self.config, self.paths, repo=self.repo, **kw)[0]

    def test_untracked_config_is_refused_and_renders_as_draft(self):
        new = self.repo / "configs" / "c2_new.yaml"
        new.write_text(self.config.read_text())
        with self.assertRaisesRegex(figures.FigureError, "commit it under configs/"):
            self.write(new)
        self.assertFalse((self.paths.results / "figures" / "c2_new").exists())
        record = self.write(new, draft=True)
        folder = self.paths.results / "figures" / "_draft" / "c2_new"
        self.assertEqual(folder_files(folder), sorted(f.format("c2_new") for f in FILES))
        self.assertTrue(record["draft"])
        self.assertTrue(json.loads((folder / "manifest.json").read_text())["draft"])
        self.assertEqual(figures.check(self.paths, self.repo), [])

    def test_cli_refuses_an_untracked_config(self):
        new = REPO / "configs" / f"_untracked_test_{os.getpid()}.yaml"
        new.write_text(self.config.read_text())
        self.addCleanup(new.unlink)
        res = cli("render", new, env=self.env)
        self.assertEqual(res.returncode, 1)
        self.assertIn("commit it under configs/", res.stderr)
        self.assertFalse((self.paths.results / "figures").exists())

    def test_rerender_overwrites_the_same_four_files(self):
        first = self.write()
        folder = self.paths.results / "figures" / self.STEM
        before = folder_files(folder)
        second = self.write()
        self.assertEqual(folder_files(folder), before)
        self.assertEqual(sorted(p.name for p in (self.paths.results / "figures").iterdir()), [self.STEM])
        self.assertGreater(second["rendered_at"], first["rendered_at"])
        self.assertEqual(json.loads((folder / "manifest.json").read_text())["rendered_at"], second["rendered_at"])

    def test_check_flags_an_old_variant_folder_as_orphan(self):
        self.write()
        (self.paths.results / "figures" / "fig_moth_resid_smallk_onepanel").mkdir()
        problems = figures.check(self.paths, self.repo)
        self.assertEqual([(k, Path(p).name) for k, p, _ in problems], [("orphan", "fig_moth_resid_smallk_onepanel")])

    def test_editing_the_config_after_rendering_makes_the_manifest_stale(self):
        self.write()
        self.config.write_text(self.config.read_text() + "fdr: bh\n")
        problems = figures.check(self.paths, self.repo)
        self.assertEqual([(k, Path(p).parent.name) for k, p, _ in problems], [("stale", self.STEM)])
        with self.assertWarnsRegex(UserWarning, "uncommitted changes"):
            record = self.write()
        self.assertTrue(record["config_dirty"])
        self.assertEqual(figures.check(self.paths, self.repo), [])

    def test_check_flags_a_registry_entry_without_a_config(self):
        (self.repo / "paper" / "figures.yaml").write_text(f"{self.STEM}: configs/{self.STEM}.yaml\n"
                                                          "fig9: configs/gone.yaml\n")
        self.assertEqual([k for k, _, _ in figures.check(self.paths, self.repo)], ["missing-config"])


@needs_paths
class Render(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = load_paths(PATHS_FILE).reference_results

    def render(self, config):
        drawing = figures.render(config, self.root)
        plt.close(drawing.figure)
        return drawing

    def source(self, config):
        return self.render(config).source

    def test_star_counts_equal_golden(self):
        for row, name, src, _ in frozen_sources():
            if src["status"] != "frozen":
                continue
            config = load_config(REPO / "configs" / f"{FIGURE_OF[(row, name)]}.yaml")
            for fdr in Fdr:
                with self.subTest(row=row, source=name, fdr=fdr.value):
                    drawing = self.render(dataclasses.replace(config, percents=SMALL, fdr=fdr))
                    counts = drawing.stars.groupby("unit_set").star.sum().astype(int).to_dict()
                    self.assertEqual(counts, src["stars"][fdr.value])

    def test_cli_render_writes_the_figure_folder_and_has_no_out_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, env = temp_paths(tmp)
            self.assertEqual(cli("render", REPO / "configs" / "c3_tuckute_roi.yaml", "--out", tmp, env=env).returncode, 2)
            res = cli("render", REPO / "configs" / "c3_tuckute_roi.yaml", env=env)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("golden PASS", res.stdout)
            folder = paths.results / "figures" / "c3_tuckute_roi"
            self.assertEqual(folder_files(folder), sorted(f.format("c3_tuckute_roi") for f in FILES))
            csv = pd.read_csv(folder / "c3_tuckute_roi.csv")
        self.assertEqual(list(csv.columns), ["model", "unit_set", "region", "pct", "r", "p", "star"])
        stars = csv.drop_duplicates(["unit_set", "region", "pct"]).groupby("unit_set").star.sum().to_dict()
        golden = json.loads((REPO / "golden" / "C3.json").read_text())["sources"]["tuckute_roi_sem"]["stars"]["none"]
        self.assertEqual({k: v for k, v in stars.items() if k != "rand_alk"}, golden)
        self.assertEqual(stars["rand_alk"], 0)

    def test_missing_results_exit_1_naming_the_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "reference"
            (root / "encoding_moth_ttest").mkdir(parents=True)
            (root / "encoding_moth_ttest" / "gpt2-xl.csv").touch()
            raw = yaml.safe_load(PATHS_FILE.read_text()) | {"reference_results": str(root),
                                                            "results": str(Path(tmp) / "results")}
            (Path(tmp) / "paths.yaml").write_text(yaml.safe_dump(raw))
            res = cli("render", REPO / "configs" / "c4_moth_roi.yaml", env=ENV | {"RC_PATHS": str(Path(tmp) / "paths.yaml")})
            self.assertFalse((Path(tmp) / "results").exists())
        self.assertEqual(res.returncode, 1)
        self.assertIn("missing results", res.stderr)
        self.assertIn("encoding_moth_ttest", res.stderr)

    def test_drawing_fewer_tasks_keeps_their_stars(self):
        config = load_config(REPO / "configs" / "c2_moth_roi.yaml")
        every = self.source(config)
        two = self.source(dataclasses.replace(config, tasks=("npi", "hypernymy")))
        self.assertEqual(task_names(two), {"npi", "hypernymy"})
        key = ["unit_set", "region", "pct", "model"]
        pd.testing.assert_frame_equal(two.set_index(key), every.set_index(key).loc[two.set_index(key).index])

    def test_size_curve_compares_langloc_and_task_mean_on_the_language_network(self):
        s = self.source(load_config(REPO / "configs" / "s5_moth_roi_allpct.yaml"))
        self.assertEqual(set(s.unit_set), {"langloc_last", "task_mean", "rand_alk"})
        self.assertEqual(set(s.region), {"lang_netw"})
        self.assertEqual(s.pct.nunique(), 8)


if __name__ == "__main__":
    unittest.main()
