"""Tuckute loader equals the reference load_targets outputs exactly. Needs paths.yaml and the data on disk."""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

from residcircuits.config import Aggregation
from residcircuits.data.tuckute import load_tuckute_targets
from residcircuits.paths import load_paths

REPO = Path(__file__).resolve().parents[1]
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
PATHS = load_paths(PATHS_FILE) if PATHS_FILE.exists() else None
HAVE_DATA = PATHS is not None and PATHS.tuckute_allroi_csv.exists() and PATHS.reference_results.exists()


@unittest.skipUnless(HAVE_DATA, "needs paths.yaml with tuckute_allroi_csv and reference_results")
class Tuckute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(PATHS.reference_results.parent / "scripts"))
        import encode_tuckute
        import encode_tuckute_persubj

        cls.ref_group, cls.ref_persubj = encode_tuckute, encode_tuckute_persubj
        cls.item_ids = np.load(PATHS.reference_results / "tuckute_feats" / "item_ids.npy")

    def assert_same(self, got, Y, columns, item_ids):
        self.assertTrue(np.array_equal(got.Y, Y))
        self.assertEqual(got.columns, tuple((str(g), r) for g, r in columns))
        self.assertTrue(np.array_equal(got.item_ids, item_ids))

    def test_group_core_and_wholebrain(self):
        for aggregation, roiset in ((Aggregation.group, "core"), (Aggregation.wholebrain, "wholebrain")):
            with self.subTest(roiset=roiset):
                Y, columns = self.ref_group.load_targets(self.item_ids, self.ref_group.roiset(roiset))
                got = load_tuckute_targets(PATHS, self.item_ids, aggregation)
                self.assert_same(got, Y, columns, self.item_ids)

    def reference_persubj(self, rois, uids):
        """encode_tuckute_persubj main(): module ROIS/UIDS (as --angg sets them), then the common-item filter."""
        m = self.ref_persubj
        saved = m.ROIS, m.UIDS
        m.ROIS, m.UIDS = rois, uids
        try:
            Y, columns = m.load_targets(self.item_ids)
        finally:
            m.ROIS, m.UIDS = saved
        valid = np.isfinite(Y).all(1)
        return Y[valid], columns, self.item_ids[valid]

    def test_persubj(self):
        got = load_tuckute_targets(PATHS, self.item_ids, Aggregation.persubj)
        self.assert_same(got, *self.reference_persubj(self.ref_persubj.ROIS, self.ref_persubj.UIDS))
        self.assertEqual(len(got.item_ids), 988)

    def test_persubj_angg_drops_participant_without_angg(self):
        got = load_tuckute_targets(PATHS, self.item_ids, Aggregation.persubj, rois=("lang_LH_AngG",))
        uids = [u for u in self.ref_persubj.UIDS if int(u) != 875]
        self.assert_same(got, *self.reference_persubj(["lang_LH_AngG"], uids))
        self.assertEqual(len({g for g, _ in got.columns}), 9)


if __name__ == "__main__":
    unittest.main()
