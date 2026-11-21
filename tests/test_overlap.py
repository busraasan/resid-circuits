"""Overlap figures (C5): fractions, unique shares and star tests on known sets, then the paper figures on the
reference rankings against golden/C5.json."""

import dataclasses
import json
import os
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from residcircuits import figures, overlap
from residcircuits.config import Fdr, load_config
from residcircuits.paths import load_paths
from residcircuits.registry import TASKS

REPO = Path(__file__).resolve().parent.parent
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
GOLDEN = json.loads((REPO / "golden" / "C5.json").read_text())["sources"]["overlap_lan"]
TOL = json.loads((REPO / "golden" / "C5.json").read_text())["tolerance_r"]
UNITS = 1000  # k = 10 at 1%


def rankings(orders_per_model):
    return overlap.Rankings({m: UNITS for m in orders_per_model}, orders_per_model, ())


class KnownSets(unittest.TestCase):
    """langloc = units 0..9 at 1%; the anaphor task ranks the same units first, hypernymy the last ten."""

    def setUp(self):
        same, rev = np.arange(UNITS), np.arange(UNITS)[::-1]
        half = np.r_[np.arange(5), np.arange(500, UNITS), np.arange(5, 500)]  # top 10 = 0..4 and 500..504
        self.r = rankings({"m": {overlap.LANGLOC: same, "anaphor_gender_agreement": same, "hypernymy": rev,
                                 "npi": half}})

    def test_fraction_is_shared_top_k_over_k(self):
        f = overlap.fractions(self.r, [1]).set_index("unit_set")
        self.assertEqual(f.fraction["anaphor_gender_agreement"], 1.0)
        self.assertEqual(f.fraction["hypernymy"], 0.0)
        self.assertEqual(f.fraction["npi"], 0.5)
        self.assertEqual(f.k.unique().tolist(), [10])
        self.assertNotIn("wug", f.index)  # a task without a circuit in the model has no row

    def test_unique_share_counts_units_no_other_set_holds(self):
        sets = (overlap.LANGLOC, "anaphor_gender_agreement", "hypernymy", "npi")
        s = overlap.shares(self.r, 1, sets)
        unique = s[s.measure == "unique"].set_index("unit_set").percent
        self.assertEqual(unique.to_dict(), {overlap.LANGLOC: 0.0, "anaphor_gender_agreement": 0.0,
                                            "hypernymy": 100.0, "npi": 50.0})
        pair = s[s.measure == "pairwise"].set_index(["unit_set", "partner"]).percent
        self.assertEqual(pair[(overlap.LANGLOC, "npi")], 50.0)
        self.assertEqual(pair[(overlap.LANGLOC, "hypernymy")], 0.0)
        self.assertEqual(len(pair), 6)

    def test_null_is_near_chance(self):
        big = rankings({"m": {overlap.LANGLOC: np.arange(UNITS)}})
        null = overlap.fractions(big, [5]).set_index("unit_set").fraction[overlap.NULL]
        self.assertAlmostEqual(null, 0.05, delta=0.03)


class StarTests(unittest.TestCase):
    def frac(self, task_values, null_values):
        rows = [(f"m{i}", "npi", 1.0, 10, UNITS, v) for i, v in enumerate(task_values)]
        rows += [(f"m{i}", overlap.NULL, 1.0, 10, UNITS, v) for i, v in enumerate(null_values)]
        return pd.DataFrame(rows, columns=overlap.FRACTION_COLUMNS)

    def test_star_only_when_task_overlap_is_above_random(self):
        above = overlap.tests(self.frac([.3, .4, .35, .32], [.01, .012, .011, .009]), ["npi"], Fdr.none)
        below = overlap.tests(self.frac([.01, .012, .011, .009], [.3, .4, .35, .32]), ["npi"], Fdr.none)
        self.assertTrue(above.star.item())
        self.assertFalse(below.star.item())
        self.assertEqual(below.p.item(), 1.0)

    def test_a_task_in_one_model_has_no_test(self):
        t = overlap.tests(self.frac([.3, np.nan, np.nan], [.01, .01, .01]), ["npi"], Fdr.bh)
        self.assertTrue(np.isnan(t.p.item()))
        self.assertFalse(t.star.item())


@unittest.skipUnless(PATHS_FILE.exists(), "needs paths.yaml to locate the reference rankings")
class PaperOverlapFigures(unittest.TestCase):
    """The C5 configs drawn from the reference rankings equal golden/C5.json."""

    @classmethod
    def setUpClass(cls):
        cls.root = load_paths(PATHS_FILE).reference_results
        cls.drawings = {}
        for stem in ("c5_overlap", "c5_overlap_fdr", "c5_chord_1pct", "c5_chord_5pct"):
            cls.drawings[stem] = figures.render(load_config(REPO / "configs" / f"{stem}.yaml"), cls.root)
            plt.close(cls.drawings[stem].figure)

    def test_overlap_fractions_equal_golden(self):
        want = {(m, t, p): v for m, t, p, v in GOLDEN["cells"]}
        got = {(m, t, p): v for m, t, p, v in
               self.drawings["c5_overlap"].source[["model", "unit_set", "pct", "fraction"]].itertuples(index=False)}
        self.assertEqual(set(got), set(want))
        self.assertLessEqual(max(abs(got[k] - want[k]) for k in want), TOL)

    def test_star_counts_equal_golden_over_32_tests(self):
        for stem, fdr in (("c5_overlap", "none"), ("c5_overlap_fdr", "bh")):
            with self.subTest(fdr):
                d = self.drawings[stem]
                self.assertEqual(d.description.n_tests, 32)
                self.assertEqual(int(np.isfinite(d.stars.p).sum()), 32)
                self.assertEqual(d.stars.groupby("unit_set").star.sum().astype(int).to_dict(), GOLDEN["stars"][fdr])

    def test_unique_shares_equal_golden(self):
        for stem, pct in (("c5_chord_1pct", 1.0), ("c5_chord_5pct", 5.0)):
            with self.subTest(stem):
                s = self.drawings[stem].source
                got = s[s.measure == "unique"].set_index("unit_set").percent.to_dict()
                want = {n: v for p, n, v in GOLDEN["unique"] if p == pct}
                self.assertEqual(set(got), set(want))
                self.assertLessEqual(max(abs(got[n] - want[n]) for n in want), TOL)

    def test_chord_langloc_ribbons_are_the_mean_golden_fraction(self):
        s = self.drawings["c5_chord_1pct"].source
        ribbons = s[(s.measure == "pairwise") & (s.unit_set == overlap.LANGLOC)].set_index("partner").percent
        for task in TASKS["lan"]:
            want = np.mean([v for m, t, p, v in GOLDEN["cells"] if t == task and p == 1.0]) * 100
            self.assertAlmostEqual(ribbons[task], want, delta=TOL)

    def test_every_figure_draws_all_eight_tasks(self):
        for stem, d in self.drawings.items():
            with self.subTest(stem):
                self.assertEqual(d.description.tasks_drawn, TASKS["lan"])
                self.assertEqual(d.description.tasks_missing, ())

    def test_describe_equals_what_render_drew(self):
        for stem, d in self.drawings.items():
            with self.subTest(stem):
                config = load_config(REPO / "configs" / f"{stem}.yaml")
                self.assertEqual(figures.describe(config, self.root), d.description)
        bars = self.drawings["c5_overlap"]
        self.assertEqual(sorted(bars.source.pct.unique()), sorted(bars.description.pcts))
        self.assertEqual(bars.source.model.nunique(), bars.description.n_models)
        counts = bars.source[bars.source.unit_set != overlap.NULL].groupby("unit_set").model.nunique().to_dict()
        self.assertEqual(counts, dict(bars.description.per_task_models))

    def test_fewer_models_draw_fewer_and_keep_their_fractions(self):
        config = load_config(REPO / "configs" / "c5_overlap.yaml")
        two = figures.render(dataclasses.replace(config, models=("gpt2-xl", "gemma-2b")), self.root)
        plt.close(two.figure)
        self.assertEqual(set(two.source.model), {"gpt2-xl", "gemma-2b"})
        key = ["model", "unit_set", "pct"]
        every = self.drawings["c5_overlap"].source.set_index(key).fraction
        pd.testing.assert_series_equal(two.source.set_index(key).fraction, every.loc[two.source.set_index(key).index])


if __name__ == "__main__":
    unittest.main()
