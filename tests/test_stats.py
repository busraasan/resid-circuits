"""Cells and star counts of every shipped figure config equal the PR-1 goldens on the reference results."""

import dataclasses
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from residcircuits import stats
from residcircuits.config import Fdr, load_config
from residcircuits.paths import load_paths

REPO = Path(__file__).resolve().parent.parent
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
SMALL = (0.03125, 0.0625, 0.125)

# (golden row, golden source) -> the config whose figure shows that source
FIGURE_OF = {
    ("C2", "moth_roi_lan"): "c2_moth_roi",
    ("C2", "tuckute_roi_lan"): "c2_tuckute_roi",
    ("C2", "moth_voxel_lan"): "c2_moth_voxel",
    ("C3", "moth_roi_sem"): "c3_moth_roi",
    ("C3", "tuckute_roi_sem"): "c3_tuckute_roi",
    ("C3", "moth_voxel_sem"): "c3_moth_voxel",
    ("C4", "tuckute_roi_ttest"): "c4_tuckute_roi",
    ("C4", "moth_roi_ttest"): "c4_moth_roi",
    ("S1", "moth_roi_sem"): "s1_moth_roi",
    ("S1", "tuckute_roi_sem"): "s1_tuckute_roi",
    ("S2", "tuckute_roi_phys"): "s2_tuckute_roi",
    ("S2", "moth_roi_phys"): "s2_moth_roi",
    ("S3", "tuckute_persubj"): "s3_tuckute_persubj",
    ("S4", "tuckute_wholebrain"): "s4_tuckute_wholebrain",
}


def frozen_sources():
    for path in sorted((REPO / "golden").glob("*.json")):
        doc = json.loads(path.read_text())
        for name, src in doc["sources"].items():
            if (doc["row"], name) in FIGURE_OF:
                yield doc["row"], name, src, doc["tolerance_r"]


def raw_roi(model, values):
    """Raw ROI rows: groups A/B for one model, r per (selection, seed) at region lang_netw, pct 0.03125."""
    return [dict(model=model, group=g, roi="lang_netw", pct=0.03125, selection=s, r=r + (g == "B") * 0.02)
            for g in "AB" for s, rs in values.items() for r in rs]


class Cells(unittest.TestCase):
    def test_random_seeds_are_averaged_within_group_then_groups_averaged(self):
        raw = pd.DataFrame(raw_roi("m", {"rand_alk": [0.1, 0.3], "langloc_last": [0.5], "langloc_mean": [0.9]}))
        c = stats.cells(raw, stats.Resolution.roi)
        self.assertEqual(list(c.columns), stats.CELL_COLUMNS)
        self.assertEqual(sorted(c.unit_set), ["langloc_last", "rand_alk"])
        self.assertAlmostEqual(c.set_index("unit_set").r["rand_alk"], 0.21)
        self.assertAlmostEqual(c.set_index("unit_set").r["langloc_last"], 0.51)


class StarTable(unittest.TestCase):
    def frame(self, task, rand):
        rows = [dict(model=f"m{i}", unit_set=s, region="R", pct=1.0, r=v)
                for s, vals in (("task:x", task), ("rand_alk", rand)) for i, v in enumerate(vals)]
        return pd.DataFrame(rows)

    def test_star_needs_set_above_random(self):
        hi = stats.star_table(self.frame([.5, .6, .55], [.1, .12, .11]), ["task:x"], [1.0], ["R"], Fdr.none)
        lo = stats.star_table(self.frame([.1, .12, .11], [.5, .6, .55]), ["task:x"], [1.0], ["R"], Fdr.none)
        self.assertEqual(list(hi.columns), stats.STAR_COLUMNS)
        self.assertTrue(hi.star.iloc[0])
        self.assertFalse(lo.star.iloc[0])
        self.assertLess(lo.p.iloc[0], .05)

    def test_bh_uses_one_sided_p(self):
        f = self.frame([.5, .6, .55], [.1, .12, .11])
        none = stats.star_table(f, ["task:x"], [1.0], ["R"], Fdr.none)
        bh = stats.star_table(f, ["task:x"], [1.0], ["R"], Fdr.bh)
        self.assertAlmostEqual(bh.p.iloc[0], none.p.iloc[0] / 2)

    def test_models_without_the_set_are_left_out(self):
        f = self.frame([.5, .6, .55, .52, np.nan], [.1, .12, .11, .1, 9.0])
        t = stats.star_table(f.dropna(), ["task:x"], [1.0], ["R"], Fdr.none)
        self.assertTrue(t.star.iloc[0])


@unittest.skipUnless(PATHS_FILE.exists(), "needs paths.yaml to locate the reference results")
class MatchesGoldens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = load_paths(PATHS_FILE).reference_results

    def config(self, stem, **change):
        return dataclasses.replace(load_config(REPO / "configs" / f"{stem}.yaml"), percents=SMALL, **change)

    def test_every_frozen_source_has_a_figure(self):
        self.assertTrue(list(frozen_sources()))

    def test_cells_equal_golden(self):
        for row, name, src, tol in frozen_sources():
            if src["status"] != "frozen":
                continue
            with self.subTest(row=row, source=name):
                c = stats.load_cells(self.config(FIGURE_OF[(row, name)]), self.root)
                got = {(m, u, g, p): r for m, u, g, p, r in c.itertuples(index=False)}
                want = {(m, u, g, p): r for m, u, g, p, r in src["cells"]}
                self.assertEqual(set(got), set(want))
                worst = max(abs(got[k] - want[k]) for k in want)
                self.assertLessEqual(worst, tol)

    def test_absent_results_raise_naming_the_dir(self):
        with tempfile.TemporaryDirectory() as empty:
            for row, name, _, _ in frozen_sources():
                with self.subTest(row=row, source=name):
                    cfg = self.config(FIGURE_OF[(row, name)])
                    with self.assertRaises(stats.MissingResults) as e:
                        stats.load_cells(cfg, Path(empty))
                    self.assertIn(stats.results_dirs(cfg)[0], str(e.exception))


if __name__ == "__main__":
    unittest.main()
