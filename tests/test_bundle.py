"""The Tier A bundle holds every results file the paper figures and the golden check read, and nothing reads past it."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from residcircuits import figures, manifest
from residcircuits.paths import load_paths
from test_figures import ENV, PATHS_FILE, REPO, needs_paths

# Records every file opened under the results root while all paper figures render and every golden row is computed.
TRACE = """
import json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
opened = set()
def hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, Path)):
        p = Path(args[0] if not isinstance(args[0], bytes) else args[0].decode())
        if root in p.resolve().parents:
            opened.add(str(p.resolve().relative_to(root)))
sys.addaudithook(hook)
sys.path.insert(0, sys.argv[2])
import matplotlib.pyplot as plt
import goldens_lib
from residcircuits import figures
from residcircuits.config import load_config
for config in figures.load_registry().values():
    plt.close(figures.render(load_config(config), root).figure)
for row in goldens_lib.ROWS:
    goldens_lib.compute_row(str(root), row)
print(json.dumps(sorted(opened)))
"""


class WriteBundle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "results"
        for rel, text in {"encoding/m.csv": "a,b\n", "attribution/m/Lan__npi/baselines.json": "{}"}.items():
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text(text)

    def tearDown(self):
        self.tmp.cleanup()

    def test_copies_files_to_their_relative_paths_with_checkable_sums(self):
        dest = Path(self.tmp.name) / "bundle"
        record = manifest.write_bundle(sorted(self.root.rglob("*.*")), self.root, dest)
        self.assertEqual((dest / "encoding" / "m.csv").read_text(), "a,b\n")
        self.assertEqual(record["n_files"], 2)
        self.assertEqual(json.loads((dest / manifest.BUNDLE_MANIFEST).read_text())["files"], record["files"])
        for line in (dest / manifest.BUNDLE_SUMS).read_text().splitlines():
            digest, rel = line.split("  ")
            self.assertEqual(hashlib.sha256((dest / rel).read_bytes()).hexdigest(), digest)
            self.assertEqual(next(e["source"] for e in record["files"] if e["path"] == rel), str(self.root / rel))

    def test_refuses_a_non_empty_dir_and_a_dir_inside_the_results(self):
        files = sorted(self.root.rglob("*.*"))
        with self.assertRaisesRegex(ValueError, "inside"):
            manifest.write_bundle(files, self.root, self.root / "bundle")
        (Path(self.tmp.name) / "full").mkdir()
        (Path(self.tmp.name) / "full" / "x").write_text("")
        with self.assertRaisesRegex(ValueError, "not empty"):
            manifest.write_bundle(files, self.root, Path(self.tmp.name) / "full")

    def test_golden_only_files_skip_verification_screens(self):
        (self.root / "attribution/m/Lan__npi_verify_1").mkdir()
        (self.root / "attribution/m/Lan__npi_verify_1/baselines.json").write_text("{}")
        self.assertEqual(manifest.golden_only_files(self.root), [self.root / "attribution/m/Lan__npi/baselines.json"])


@needs_paths
class Completeness(unittest.TestCase):
    def test_every_file_a_figure_or_the_golden_check_reads_is_in_the_bundle(self):
        root = load_paths(PATHS_FILE).reference_results.resolve()
        res = subprocess.run([sys.executable, "-c", TRACE, str(root), str(REPO / "tools")], cwd=REPO, env=ENV,
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr[-2000:])
        opened = set(json.loads(res.stdout.splitlines()[-1]))
        bundled = {str(f.resolve().relative_to(root))
                   for f in figures.figure_inputs(root) + manifest.golden_only_files(root)}
        self.assertGreater(len(opened), 500)
        self.assertEqual(sorted(opened - bundled), [], "read but not bundled")
        self.assertEqual(sorted(bundled - opened), [], "bundled but never read")


if __name__ == "__main__":
    unittest.main()
