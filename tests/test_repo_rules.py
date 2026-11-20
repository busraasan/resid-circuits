"""Repo rules that CLAUDE.md lists as enforced by a test."""
import re
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ABSOLUTE = re.compile(r"""["'](/dais/|/u/|/home/|/Users/)""")


def absolute_paths(root: Path) -> list[str]:
    """Quoted machine paths in code and configs. Machine paths belong in paths.yaml only."""
    hits = []
    for f in sorted(list(root.glob("src/**/*.py")) + list(root.glob("configs/*.yaml")) + list(root.glob("paper/*.yaml"))):
        for n, line in enumerate(f.read_text().splitlines(), 1):
            if ABSOLUTE.search(line):
                hits.append(f"{f.relative_to(root)}:{n}: {line.strip()}")
    return hits


class NoAbsolutePaths(unittest.TestCase):
    def test_repo_has_none(self):
        self.assertEqual(absolute_paths(REPO), [], "move machine paths into paths.yaml (see residcircuits.paths)")

    def test_catches_the_old_repo_pattern(self):
        # The old pipeline hard-coded paths like this in every script (alk_exact/scripts/common_alk.py).
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "src").mkdir()
            (Path(d) / "src" / "old.py").write_text('RESULTS = Path("/dais/u/basan/hp_encoding_pipeline/alk_exact/results")\n')
            self.assertEqual(len(absolute_paths(Path(d))), 1)


if __name__ == "__main__":
    unittest.main()
