# resid-circuits

Do language-localizer units and task circuits in an LLM's residual stream predict brain responses in the language
network? This repository is the clean, config-driven release of that analysis: 10 LLMs, two fMRI datasets
(Moth story listening, Tuckute 2024 sentences), ROI and voxel level, and two ways of selecting units
(attribution patching and a localizer t-test).

Status: in progress. The figure layer (Tier A) reproduces every paper figure from the cached reference results; the
compute stages are being rebuilt. The scope is in [RELEASE_SCOPE.md](RELEASE_SCOPE.md), the build order in
[PLAN.md](PLAN.md), and the repo rules in [CLAUDE.md](CLAUDE.md).

To regenerate the figures from the results bundle on a CPU, follow [docs/reproduce.md](docs/reproduce.md).

## Figures

One figure is one config file under `configs/`, committed to git. `paper/figures.yaml` lists the paper's figures in
order, as figure id to config path. Figures read the cached results at `reference_results` in `paths.yaml`.

    python -m residcircuits.figures describe configs/c2_moth_roi.yaml   # what it will draw; renders nothing
    python -m residcircuits.figures render configs/c2_moth_roi.yaml     # one figure
    python -m residcircuits.figures all                                 # every figure in paper/figures.yaml
    python -m residcircuits.figures check                               # orphan and stale figure folders
    python -m residcircuits.figures bundle <empty dir>                  # copy the results `all` and the goldens read

`render` writes `<results>/figures/<config stem>/`: the PNG, the PDF, a CSV of the drawn cells and stars, and
`manifest.json`. The manifest records the config and its hash, the description, the git commit, the hash of each
results file read, and the golden check (PASS, FAIL or NO_GOLDEN). Rendering again overwrites the folder.

- `render` refuses a config that git does not track. Commit it, or pass `--draft` to render it into
  `figures/_draft/<stem>/`.
- `all` prints one line per figure with its golden status and exits 1 if any figure fails.
- `check` exits 1 on a folder whose stem is not in `paper/figures.yaml`, a manifest whose config changed since it
  was rendered, or an entry in `paper/figures.yaml` whose config does not exist.

Most configs are encoding figures: a dataset, a resolution and a task set, drawn as a region grid (or as a size
curve when they list all 8 sizes). A config with a `figure` key draws unit-set overlap from the rankings instead
(C5). `figure: overlap` draws langloc vs each Lan task, one panel per size, with stars for overlap above random
sets (`fdr: none | bh`). `figure: chord` draws every pair of sets at one size, with each set's unique share.
`figure: selection_compare` draws, on the region grid, the task units' r under one selection minus the other
(`selections: [ttest, attribution]`), paired per model, with stars for a mean difference that is not zero
(two-sided paired t across models, uncorrected). It reads the two encoding results the C2 and C4 figures read.
