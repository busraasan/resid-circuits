"""check_goldens.py passes on the reference results and fails, naming the key, when a number moves.

Set RC_REFERENCE_RESULTS to the reference results root. The tests never write there.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CHECK = REPO / "tools" / "check_goldens.py"
GOLDEN = REPO / "golden"
REFERENCE = os.environ.get("RC_REFERENCE_RESULTS")
ROWS = sorted(p.stem for p in GOLDEN.glob("*.json"))


def check(*args):
    return subprocess.run([sys.executable, str(CHECK), *args], capture_output=True, text=True)


@unittest.skipUnless(REFERENCE, "set RC_REFERENCE_RESULTS to the reference results root")
class CheckGoldens(unittest.TestCase):
    def test_reference_passes_every_row(self):
        res = check("--results", REFERENCE)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        status = {line.split()[1]: line.split()[0] for line in res.stdout.splitlines() if not line.startswith(" ")}
        self.assertEqual(sorted(status), ROWS)
        self.assertTrue(set(status.values()) <= {"PASS", "PENDING"}, res.stdout)

    def check_shifted_r(self, delta, *args):
        """Run the checker on C3 of the reference results with one gpt2-large r moved by delta. -> (result, cell)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "results"
            root.mkdir()
            for entry in Path(REFERENCE).iterdir():
                if entry.name != "encoding_moth_sem":
                    (root / entry.name).symlink_to(entry)
            shutil.copytree(Path(REFERENCE) / "encoding_moth_sem", root / "encoding_moth_sem")
            path = root / "encoding_moth_sem" / "gpt2-large.csv"
            with path.open(newline="") as f:
                rows = list(csv.reader(f))
            col = {name: i for i, name in enumerate(rows[0])}
            row = next(r for r in rows[1:] if r[col["selection"]] == "langloc_last" and float(r[col["pct"]]) == 0.03125)
            row[col["r"]] = repr(float(row[col["r"]]) + delta)
            with path.open("w", newline="") as f:
                csv.writer(f).writerows(rows)
            res = check("--results", str(root), "--rows", "C3", *args)
        return res, ("moth_roi_sem", "cells", "gpt2-large", "langloc_last", row[col["roi"]], 0.03125)

    def test_changed_r_fails_and_names_the_cell(self):
        res, cell = self.check_shifted_r(1e-5)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("FAIL", res.stdout.splitlines()[0])
        self.assertIn(f"mismatch {cell!r}", res.stdout)

    def test_cross_hardware_accepts_r_drift_below_1e_2_and_reports_strict(self):
        res, _ = self.check_shifted_r(5e-3, "--profile", "cross-hardware")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("strict: 1 of", res.stdout)

    def test_cross_hardware_fails_on_r_drift_above_1e_2(self):
        res, cell = self.check_shifted_r(1e-1, "--profile", "cross-hardware")  # the cell averages it with others
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn(f"mismatch {cell!r}", res.stdout)

    def edited_golden(self, edit, *args, row="C3", source="moth_roi_sem"):
        """Run the checker on the reference results against a copy of golden/<row>.json changed by edit(source)."""
        with tempfile.TemporaryDirectory() as tmp:
            doc = json.loads((GOLDEN / f"{row}.json").read_text())
            edit(doc["sources"][source])
            (Path(tmp) / f"{row}.json").write_text(json.dumps(doc))
            return check("--results", REFERENCE, "--golden", tmp, "--rows", row, *args)

    def test_changed_star_count_fails(self):
        def bump(src):
            src["stars"]["none"]["langloc_last"] += 1
        res = self.edited_golden(bump)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("mismatch ('moth_roi_sem', 'stars', 'none', 'langloc_last')", res.stdout)

    def test_cross_hardware_fails_on_a_flipped_star(self):
        def bump(src):
            src["stars"]["none"]["langloc_last"] += 1
        res = self.edited_golden(bump, "--profile", "cross-hardware")
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("mismatch ('moth_roi_sem', 'stars', 'none', 'langloc_last')", res.stdout)

    def test_cross_hardware_accepts_overlap_drift_below_0_05_but_not_a_star(self):
        def shift(src):
            src["cells"][0][-1] += 0.03
            src["unique"][0][-1] += 0.03
        res = self.edited_golden(shift, "--profile", "cross-hardware", row="C5", source="overlap_lan")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("strict: 2 of", res.stdout)

        def bump(src):
            src["stars"]["bh"]["npi"] += 1
        res = self.edited_golden(bump, "--profile", "cross-hardware", row="C5", source="overlap_lan")
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("mismatch ('overlap_lan', 'stars', 'bh', 'npi')", res.stdout)

    def test_extra_cell_fails(self):
        dropped = []

        def drop(src):
            dropped.append(src["cells"].pop(0))
        res = self.edited_golden(drop)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn(f"extra {('moth_roi_sem', 'cells', *dropped[0][:-1])!r}", res.stdout)


if __name__ == "__main__":
    unittest.main()
