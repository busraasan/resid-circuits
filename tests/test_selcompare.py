"""The selection comparison: per-model deltas of task-unit r, their paired test, and the shared-set guard."""

import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from residcircuits import selcompare
from residcircuits.config import SelectionCompareConfig
from residcircuits.plots import region_grid
from residcircuits.plots.region_grid import Item

NPI, WUG = "task:Lan__npi", "task:Lan__wug"
MODELS = ["m1", "m2", "m3", "m4"]


def cells(task_r: dict[str, list[float]], shared=0.3) -> pd.DataFrame:
    """Cells of region R at 0.0625%: each task's r per model (NaN = no circuit), langloc and random at shared."""
    rows = [(m, s, "R", 0.0625, r) for s, rs in task_r.items() for m, r in zip(MODELS, rs)]
    rows += [(m, s, "R", 0.0625, shared) for s in ("langloc_last", "rand_alk") for m in MODELS]
    return pd.DataFrame(rows, columns=["model", "unit_set", "region", "pct", "r"])


FIRST = cells({NPI: [.30, .25, .40, .35], WUG: [.1, .2, np.nan, .3]})
SECOND = cells({NPI: [.20, .20, .20, .20], WUG: [.1, .1, .1, np.nan]})
CONFIG = SelectionCompareConfig("selection_compare", "moth", "roi", "lan", ("ttest", "attribution"), (0.0625,),
                                "none", ("gpt2-large", "gpt2-xl"))


class Deltas(unittest.TestCase):
    def test_delta_is_first_minus_second_over_models_with_both(self):
        d = selcompare.deltas(FIRST, SECOND)
        npi = d[d.unit_set == NPI].set_index("model").delta
        np.testing.assert_allclose(npi.loc[MODELS], [.10, .05, .20, .15])
        self.assertEqual(sorted(d[d.unit_set == WUG].model), ["m1", "m2"])
        self.assertNotIn("langloc_last", set(d.unit_set))

    def test_mean_ci_and_two_sided_paired_p(self):
        t = selcompare.tests(selcompare.deltas(FIRST, SECOND)).set_index("unit_set")
        v = np.array([.10, .05, .20, .15])
        self.assertEqual(t.loc[NPI, "n"], 4)
        self.assertAlmostEqual(t.loc[NPI, "mean"], 0.125)
        self.assertAlmostEqual(t.loc[NPI, "p"], stats.ttest_rel(FIRST.r[:4], SECOND.r[:4]).pvalue)
        self.assertAlmostEqual(t.loc[NPI, "p"], 2 * stats.t.sf(v.mean() / (v.std(ddof=1) / 2), 3))
        self.assertAlmostEqual(t.loc[NPI, "ci95"], stats.t.ppf(.975, 3) * v.std(ddof=1) / 2)
        self.assertTrue(t.loc[NPI, "star"])

    def test_a_negative_delta_is_starred_too(self):
        t = selcompare.tests(selcompare.deltas(SECOND, FIRST)).set_index("unit_set")
        self.assertAlmostEqual(t.loc[NPI, "mean"], -0.125)
        self.assertTrue(t.loc[NPI, "star"])

    def test_one_paired_model_has_no_test(self):
        first = cells({NPI: [.3, np.nan, np.nan, np.nan]})
        t = selcompare.tests(selcompare.deltas(first, cells({NPI: [.2] * 4})))
        self.assertTrue(np.isnan(t.p.iloc[0]))
        self.assertFalse(t.star.iloc[0])


class SharedSets(unittest.TestCase):
    def test_langloc_or_random_that_differ_between_sides_raise(self):
        for shared in (0.3 + 1e-3, 0.3 + 2e-6):
            with self.subTest(shared=shared), self.assertRaisesRegex(selcompare.SharedSetsDiffer, "differ by up to"):
                selcompare.deltas(FIRST, cells({NPI: [.2] * 4}, shared=shared))

    def test_encoder_rerun_drift_is_tolerated(self):
        selcompare.deltas(FIRST, cells({NPI: [.2] * 4}, shared=0.3 + 4e-10))

    def test_a_missing_shared_cell_raises(self):
        with self.assertRaisesRegex(selcompare.SharedSetsDiffer, "keys"):
            selcompare.deltas(FIRST, SECOND.iloc[:-1])


class Describe(unittest.TestCase):
    def test_counts_paired_models_and_names_unpaired_ones(self):
        d = selcompare.describe(CONFIG, [("R", "Region")], [("a",), ("b",)], FIRST, SECOND)
        self.assertEqual(d.tasks_drawn, ("npi", "wug"))
        self.assertEqual(dict(d.per_task_models), {"npi": 4, "wug": 2})
        self.assertEqual(dict(d.unpaired), {"wug": (1, 1)})
        self.assertIn("wug (1 only ttest, 1 only attribution)", str(d))
        self.assertEqual(d.n_tests, 2)


class StarSide(unittest.TestCase):
    def test_star_sits_beyond_the_bar_end_on_its_sign(self):
        d = selcompare.deltas(FIRST, SECOND)
        neg = d.assign(delta=-d.delta)
        for data, below in ((d, False), (neg, True)):
            t = selcompare.tests(data)
            fig = region_grid.draw(data.rename(columns={"delta": "r"}), t, [Item(NPI, "npi", "#000000")],
                                   [("R", "Region")], (0.0625,), region_grid.signed, "Δ r", (6, 4), (1, .4))
            star = next(x for x in fig.axes[0].texts if x.get_text() == "*")
            with self.subTest(below=below):
                self.assertEqual(star.get_position()[1] < 0, below)
                self.assertEqual(star.get_va(), "top" if below else "bottom")
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
