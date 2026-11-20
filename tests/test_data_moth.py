"""Moth loaders equal the reference pipeline's targets exactly. Needs paths.yaml and the data on disk."""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

from residcircuits.data.moth import SUBJECTS, load_moth_roi_targets, load_moth_voxel_targets, voxel_labels
from residcircuits.paths import load_paths

REPO = Path(__file__).resolve().parents[1]
PATHS_FILE = Path(os.environ.get("RC_PATHS") or REPO / "paths.yaml")
PATHS = load_paths(PATHS_FILE) if PATHS_FILE.exists() else None
HAVE_DATA = PATHS is not None and (PATHS.moth_data / "mappers").exists() and PATHS.reference_results.exists()


def reference_voxel_module():
    sys.path.insert(0, str(PATHS.reference_results.parent / "scripts"))
    import moth_voxel_encode

    return moth_voxel_encode


@unittest.skipUnless(HAVE_DATA, "needs paths.yaml with moth_data and reference_results")
class MothROI(unittest.TestCase):
    def test_equals_reference_artifact(self):
        ref = np.load(PATHS.reference_results / "moth_targets.npz")
        got = load_moth_roi_targets(PATHS)
        self.assertTrue(np.array_equal(got.Y["A"], ref["Y_A"]))
        self.assertTrue(np.array_equal(got.Y["B"], ref["Y_B"]))
        self.assertEqual(got.rois, tuple(ref["rois"]))
        self.assertTrue(np.array_equal(got.story_of, ref["story_of"]))
        self.assertEqual(got.n_keep, {k[len("n_keep_"):]: int(ref[k]) for k in ref if k.startswith("n_keep_")})


@unittest.skipUnless(HAVE_DATA, "needs paths.yaml with moth_data and reference_results")
class MothVoxel(unittest.TestCase):
    def test_equals_reference_load_voxels(self):
        ref_mod = reference_voxel_module()
        for subject in ("01", "04"):  # 04 has the split lh/rh fsaverage mapper
            with self.subTest(subject=subject):
                Y, labels, n_keep = ref_mod.load_voxels(subject)
                got = load_moth_voxel_targets(PATHS, subject)
                self.assertEqual(got.Y.dtype, np.float32)
                self.assertTrue(np.array_equal(got.Y, Y))
                self.assertTrue(np.array_equal(got.labels, labels))
                self.assertEqual(got.n_keep, n_keep)

    def test_labels_equal_reference_results(self):
        ref = np.load(PATHS.reference_results / "moth_voxel_encode" / "gpt2-large.npz")
        for subject in SUBJECTS:
            with self.subTest(subject=subject):
                self.assertTrue(np.array_equal(voxel_labels(PATHS.moth_data, subject)[1], ref[f"roi_{subject}"]))


if __name__ == "__main__":
    unittest.main()
