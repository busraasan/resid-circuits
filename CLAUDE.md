# Working in resid-circuits

This repo rebuilds the langloc-vs-task-circuit analysis as one config-driven pipeline. Read `RELEASE_SCOPE.md` for
what it must reproduce, `PLAN.md` for the build order, and `DECISIONS.md` for why things are the way they are.

## Rules and what enforces them

Each rule exists because the old repo (`hp_encoding_pipeline`) broke it more than once. Prefer the enforcement to
the text: if a check fails, fix the code, never the check.

| Rule | Enforced by |
|---|---|
| A figure is defined by one config committed under `configs/` and listed in `paper/figures.yaml`. Change a figure by editing its config, never by copying it. | `figures render` refuses a config git does not track (`--draft` renders into `figures/_draft/`). `figures check` fails on orphan folders and on entries with no config. |
| Figure outputs go only to `<results>/figures/<config stem>/`, overwritten on each render. | The folder is derived in code; there is no `--out` option. |
| A rendered figure must match its current config. | `figures check` fails on a manifest whose `config_sha256` differs from the config file. |
| Before rendering or changing a figure, run `figures describe <config>` and check the regions, the tasks drawn and missing, and the models per task. | `describe` and `render` share one function (test: describe equals render for every paper figure). The description is stored in every `manifest.json`. Reading it is your job. |
| Importing a module writes nothing. | `tests/test_figures.py` imports every module in a fresh empty home and cwd. |
| Drawn numbers equal the goldens. Never loosen a tolerance to make a check pass. | `tools/check_goldens.py`; every `manifest.json` has a golden status, and `figures all` exits 1 on a FAIL. |
| Machine paths live only in `paths.yaml`. | `tests/test_repo_rules.py` fails on a quoted absolute path in `src/`, `configs/` or `paper/`. |
| Goldens are refrozen only on purpose, in their own commit, and only by adding records. | Judgment. Audit the diff (no removed or moved value) and add a `DECISIONS.md` entry. |
| A choice that changes what the paper shows or how a number is computed gets a `DECISIONS.md` entry. | Judgment. |
| Never write under the reference repo (`paths.reference_results` and its parent). | Judgment. It is the golden source until PR-11. |

## Commands

- Tests: `RC_REFERENCE_RESULTS=<reference results> PYTHONPATH=src python -m unittest discover -s tests`
- Figures: `PYTHONPATH=src python -m residcircuits.figures {describe,render,all,check} ...`
- Goldens: `python tools/check_goldens.py --results <results root>`
- GPU work runs through `sbatch` only; the login node has no GPU.
