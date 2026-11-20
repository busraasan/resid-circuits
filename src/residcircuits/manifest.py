"""What a rendered figure records about itself: input hashes, git state, and its check against the goldens."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
GOLDEN_STAR_PCTS = (0.03125, 0.0625, 0.125)  # the sizes golden star counts cover

# results directory (the first a config reads) -> golden source name, as golden/README.md lists them
GOLDEN_SOURCE = {
    "encoding_moth": "moth_roi_lan",
    "encoding": "tuckute_roi_lan",
    "moth_voxel_encode_lan8": "moth_voxel_lan",
    "encoding_moth_sem": "moth_roi_sem",
    "encoding_sem": "tuckute_roi_sem",
    "moth_voxel_encode_sem": "moth_voxel_sem",
    "encoding_ttest": "tuckute_roi_ttest",
    "encoding_moth_ttest": "moth_roi_ttest",
    "encoding_persubj": "tuckute_persubj",
    "encoding_wholebrain": "tuckute_wholebrain",
    "encoding_phys": "tuckute_roi_phys",
    "encoding_moth_phys": "moth_roi_phys",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def is_tracked(path: Path, repo: Path = REPO) -> bool:
    return _git(repo, "ls-files", "--error-unmatch", str(path)).returncode == 0


def is_modified(path: Path, repo: Path = REPO) -> bool:
    """True when the tracked file differs from HEAD, staged or not."""
    return _git(repo, "diff", "--quiet", "HEAD", "--", str(path)).returncode != 0


def code_state(repo: Path = REPO) -> dict:
    commit = _git(repo, "rev-parse", "HEAD").stdout.strip() or None
    dirty = bool(_git(repo, "status", "--porcelain", "--untracked-files=no").stdout.strip())
    return {"git_commit": commit, "git_dirty": dirty}


def golden_row(stem: str) -> str | None:
    """Scope row of a figure from its stem prefix: c2_moth_roi -> C2. S5 cells live in C2."""
    if not (m := re.match(r"([cs])(\d+)_", stem)):
        return None
    row = f"{m[1].upper()}{m[2]}"
    return "C2" if row == "S5" else row


def compare_golden(doc: dict | None, source: str | None, cells: pd.DataFrame, stars: dict[str, int] | None,
                   fdr: str) -> dict:
    """{"status": PASS | FAIL | NO_GOLDEN, "detail"} for a figure's drawn cells and star counts.

    doc is a golden/<row>.json; cells is DataFrame[model, unit_set, region, pct, r]. PASS: every cell is in the
    golden source within its tolerance_r, and, when stars is given, the star counts per unit set equal the
    golden's for fdr. stars=None skips the star comparison.
    """
    src = (doc or {}).get("sources", {}).get(source)
    if src is None or src.get("status") != "frozen":
        return {"status": "NO_GOLDEN", "detail": f"no frozen golden source {source!r}"}
    tol = doc["tolerance_r"]
    golden = {(m, u, g, float(p)): r for m, u, g, p, r in src["cells"]}
    absent, worst = 0, 0.0
    for m, u, g, p, r in cells.itertuples(index=False):
        want = golden.get((m, u, g, float(p)))
        if want is None or np.isnan(r):  # goldens hold no NaN
            absent += 1
        else:
            worst = max(worst, abs(r - want))
    problems = []
    if absent:
        problems.append(f"{absent} drawn cells not in golden or NaN")
    if worst > tol:
        problems.append(f"max |dr| {worst:.2g} > {tol:g}")
    detail = f"{doc['row']}/{source}: {len(cells)} cells, max |dr| {worst:.2g}"
    if stars is None:
        detail += ", stars not compared"
    elif stars != src["stars"][fdr]:
        diff = {s: (n, src["stars"][fdr].get(s)) for s, n in stars.items() if src["stars"][fdr].get(s) != n}
        problems.append(f"star counts differ (figure, golden): {diff}")
    else:
        detail += f", star counts equal over {len(stars)} sets"
    if problems:
        return {"status": "FAIL", "detail": f"{doc['row']}/{source}: " + "; ".join(problems)}
    if not len(cells):
        return {"status": "FAIL", "detail": f"{doc['row']}/{source}: no cells drawn"}
    return {"status": "PASS", "detail": detail}


def load_golden(row: str | None, golden_dir: Path = REPO / "golden") -> dict | None:
    path = golden_dir / f"{row}.json"
    return json.loads(path.read_text()) if row and path.exists() else None
