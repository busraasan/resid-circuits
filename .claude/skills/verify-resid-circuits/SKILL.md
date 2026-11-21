---
name: verify-resid-circuits
description: Verify resid-circuits the way a reader uses it. Render a paper figure from the reference results, build the Tier A bundle, and on a fresh clone holding only the bundle run `figures all`, `check_goldens.py` and `figures check`. All output goes to a per-run evidence dir, never to the real figures. Use before claiming that a figure change, a config change or a release of the bundle works.
---

# verify-resid-circuits

The "app" is a CLI pipeline with no server. Tier A (this skill) is CPU only:

- `python -m residcircuits.figures {describe,render,all,check,bundle}` reads results from `reference_results` in
  `paths.yaml` and writes figures to `<results>/figures/<config stem>/`.
- `tools/check_goldens.py --results <root>` recomputes every golden row from a results root.
- Tier B (GPU, sbatch) is not covered here yet. It arrives with PR-9 and PR-11.

All of it goes through one helper. Set one id per verification run.

```bash
H=<repo>/.claude/skills/verify-resid-circuits/verify.sh
export VERIFY_RUN_ID=$(date +%Y%m%d-%H%M%S)
```

## Launch

There is nothing to keep alive. The helper sources the venv (`$VENV`, default `/dais/u/basan/basan_venv`) and reads
`paths.yaml` from the repo, or from `$RC_PATHS`. Ready means `$H doctor` prints `imports : ok` and
`reference : ... (exists)`. The modules have no import side effects (a test enforces it), so nothing is sandboxed.
Isolation comes from the paths: each command writes a run-local `paths.yaml` whose `results` is the evidence dir.

## Doctor

`$H doctor` is read-only. It prints the run id and evidence dir, the repo commit and its count of modified tracked
files, python, the figure count in `paper/figures.yaml`, whether the reference results exist, and the test command.
Run it first.

## Drive

- **One figure.** `$H fig configs/c2_moth_roi.yaml` runs `describe` and then `render` against the real reference
  results and writes into `<evidence>/results/figures/<stem>/`. Proof is `exit code: 0`, the `golden PASS` line, the
  description (regions, tasks drawn and missing, models per task), and the PNG, which you Read.
- **Bundle.** `$H bundle` writes `<evidence>/bundle/` and checks it with `sha256sum -c`. For the copy readers get,
  run `figures bundle <dir>` directly. The dir must be empty.
- **Tier A on a fresh clone.** `$H tier-a <bundle dir> [git ref]` clones the repo at the ref (default `HEAD`; commit
  first, the clone sees only commits). Its `paths.yaml` points `reference_results` at the bundle and every data path
  at a dir that does not exist. It runs `figures all`, then `check_goldens.py --results <bundle>`, then
  `figures check`. It fails when any exits non-zero, when a figure manifest lists an input outside the bundle, or
  when `figures all` takes longer than 61 s. That limit is the PR-7 limit (33 s) plus the PR-8 limit (28 s).

## Evidence

Each run writes to `<paths.results>/verify/<VERIFY_RUN_ID>/`.

- `fig_<stem>.describe`, `fig_<stem>.stdout` and `results/figures/<stem>/` (png, pdf, csv, manifest.json)
- `bundle/` and `bundle.stdout`
- `tier_a.txt` (the summary), `figures_all.stdout` (one line per figure with status and seconds),
  `check_goldens.stdout`, `figures_check.stdout`

Proof standards:

- A PNG existing is not proof. Proof is the golden status in the figure's `manifest.json` and in the `figures all`
  line, plus the manifest's `description`. Read the image when the claim is about how it looks.
- Tier A passes only on a clone that has nothing but the bundle. A run against the reference results does not count.
- Never loosen a tolerance or edit `golden/` to make a run pass. Report the FAIL line instead.

## Cleanup

`$H cleanup` deletes this run's clone and keeps the evidence. Nothing else is ever written: the reference results are
only read, and the bundle is only read by `tier-a`.

## Helpers

- `verify.sh` has the subcommands `doctor`, `fig`, `bundle`, `tier-a` and `cleanup`. Run it with no arguments for
  usage.
