"""What a rendered figure records about itself (input hashes, git state, its golden check), and the Tier A bundle."""

import hashlib
import json
import re
import shutil
import subprocess
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
GOLDEN_STAR_PCTS = (0.03125, 0.0625, 0.125)  # the sizes golden star counts cover
OVERLAP_SOURCE = "overlap_lan"  # the C5 golden source of the overlap and chord figures
OVERLAP_STAR_PCTS = (0.03125, 0.0625, 1, 5)  # the sizes, and so the 32-test family, of its star counts
# Golden check profile -> {(row kind, table): tolerance} for the continuous values it relaxes; every other value is
# held to the golden's tolerance_r. Encoding cells are r; overlap cells are overlap fractions and its unique table
# chord shares. Shared by tools/check_goldens.py and the figures' golden check (DECISIONS.md 2026-11-22).
PROFILES = {
    "strict": {},
    "cross-hardware": {("encoding", "cells"): 1e-2, ("overlap", "cells"): 0.05, ("overlap", "unique"): 0.05},
}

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


# Files tools/check_goldens.py reads that no figure reads: task accuracies and t-test selection stats.
GOLDEN_ONLY = ("attribution/*/*/baselines.json", "tasksel_ttest/*/*/meta.json")
BUNDLE_MANIFEST = "bundle.json"
BUNDLE_SUMS = "SHA256SUMS"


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


def _key(values) -> tuple:
    return tuple(float(v) if isinstance(v, (int, float, np.number)) else str(v) for v in values)


def compare_golden(doc: dict | None, source: str | None, cells: pd.DataFrame, stars: dict[str, int] | None,
                   fdr: str, table: str = "cells", profile: str = "strict") -> dict:
    """{"status": PASS | FAIL | NO_GOLDEN, "detail"} for a figure's drawn values and star counts.

    doc is a golden/<row>.json. cells holds one drawn value per row: the last column is the value, the others are
    the key, in the column order of the golden source's `table` (for an encoding source, [model, unit_set, region,
    pct, r]). PASS: every value is in the golden table within its tolerance_r, and, when stars is given, the star
    counts per unit set equal the golden's for fdr. stars=None skips the star comparison. A profile other than
    strict lets the values differ by its tolerance for this table (PROFILES); star counts stay exact.
    """
    src = (doc or {}).get("sources", {}).get(source)
    if src is None or src.get("status") != "frozen":
        return {"status": "NO_GOLDEN", "detail": f"no frozen golden source {source!r}"}
    strict_tol = doc["tolerance_r"]
    kind = "overlap" if source == OVERLAP_SOURCE else "encoding"
    tol = PROFILES[profile].get((kind, table), strict_tol)
    golden = {_key(row[:-1]): row[-1] for row in src[table]}
    absent, worst = 0, 0.0
    for *key, value in cells.itertuples(index=False):
        want = golden.get(_key(key))
        if want is None or np.isnan(value):  # goldens hold no NaN
            absent += 1
        else:
            worst = max(worst, abs(value - want))
    problems = []
    if absent:
        problems.append(f"{absent} drawn {table} not in golden or NaN")
    if worst > tol:
        problems.append(f"max |diff| {worst:.2g} > {tol:g}")
    detail = f"{doc['row']}/{source}: {len(cells)} {table}, max |diff| {worst:.2g}"
    if tol != strict_tol:
        detail += f" ({profile} tolerance {tol:g}; strict {'PASS' if worst <= strict_tol else 'FAIL'})"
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
        return {"status": "FAIL", "detail": f"{doc['row']}/{source}: no {table} drawn"}
    return {"status": "PASS", "detail": detail}


def load_golden(row: str | None, golden_dir: Path = REPO / "golden") -> dict | None:
    path = golden_dir / f"{row}.json"
    return json.loads(path.read_text()) if row and path.exists() else None


def golden_only_files(root: Path) -> list[Path]:
    """The GOLDEN_ONLY files under root, without the scratch dirs of a verification screen (`*_verify_*`)."""
    return sorted(f for g in GOLDEN_ONLY for f in Path(root).glob(g) if "_verify_" not in f.parent.name)


def write_bundle(files: Iterable[Path], root: Path, dest: Path) -> dict:
    """Copy files (each under root) to the same relative paths under dest; -> the bundle.json record written there.

    dest is then a results root that the figures and tools/check_goldens.py read in place of root. Refuses a dest
    that is not empty or lies inside root. Hashes are of the copies, so `sha256sum -c SHA256SUMS` checks a download.
    """
    root, dest = Path(root).resolve(), Path(dest).resolve()
    if dest == root or root in dest.parents:
        raise ValueError(f"bundle dir {dest} is inside the results it copies ({root})")
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"bundle dir {dest} is not empty")
    entries = []
    for src in sorted(set(map(Path, files))):
        rel = src.resolve().relative_to(root)
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        entries.append({"path": str(rel), "bytes": out.stat().st_size, "sha256": sha256(out), "source": str(src)})
    record = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_root": str(root),
        "code": code_state(),
        "n_files": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
    }
    (dest / BUNDLE_MANIFEST).write_text(json.dumps(record, indent=1) + "\n")
    (dest / BUNDLE_SUMS).write_text("".join(f"{e['sha256']}  {e['path']}\n" for e in entries))
    return record
