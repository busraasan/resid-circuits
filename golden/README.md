# Golden numbers

These files hold the numbers that this repo's pipeline must reproduce. They were frozen on 2026-11-20 from the
reference results at `/dais/u/basan/hp_encoding_pipeline/alk_exact/results`, produced by `hp_encoding_pipeline` at
tag `pre-cleanup-2026-11-20`. Every PR is checked against them.

Check a results root:

	python tools/check_goldens.py --results <results root> [--rows C2 C3 ...]

Regenerate the goldens from the reference root:

	python tools/freeze_goldens.py --results /dais/u/basan/hp_encoding_pipeline/alk_exact/results --out golden

## Files and scope rows

Each file covers one row of [RELEASE_SCOPE.md](../RELEASE_SCOPE.md). The registry `SOURCES` in
`tools/goldens_lib.py` maps each source name to its results subdirectory.

| File | Row | Sources | Task sets |
|---|---|---|---|
| `C2.json` | C2 | `moth_roi_lan`, `tuckute_roi_lan`, `moth_voxel_lan` | `task:Lan__*` |
| `C3.json` | C3 | `moth_roi_sem`, `tuckute_roi_sem`, `moth_voxel_sem` | `task:Sem__*` |
| `C4.json` | C4 | `tuckute_roi_ttest`, `moth_roi_ttest` | `task:Lan__*` |
| `C5.json` | C5 | `overlap_lan` | the 8 Lan tasks |
| `S1.json` | S1 | `moth_roi_sem`, `tuckute_roi_sem` | `task:ToM__*` |
| `S2.json` | S2 | `tuckute_roi_phys`, `moth_roi_phys` | `task:phys__*` |
| `S3.json` | S3 | `tuckute_persubj` | `task:Lan__*` |
| `S4.json` | S4 | `tuckute_wholebrain` | `task:Lan__*` |
| `accuracies.json` | all | `attribution` | every task with a `baselines.json` |
| `ttest_selection.json` | C4 | `tasksel_ttest` | every task with a `meta.json` |

Two rows have no file of their own:

- C1 (langloc beats random) is the `langloc_last` cells and star counts inside `C2.json`, `C3.json` and `C4.json`.
- S5 (all 8 sizes) is the ROI cells in `C2.json`. Those cells keep every size in the source, from 0.03125% to 5%.

## Status

A source is `frozen` when its subdirectory holds a file for each of the 10 models. Otherwise it is `pending` and
has no cells. The checker skips a pending source and prints `PENDING` for its row. At freeze time three sources were
pending because their SLURM jobs were still running: `moth_roi_ttest` (C4), `tuckute_roi_phys` and `moth_roi_phys`
(S2). Freeze them with `--rows C4 S2` once their 10 files exist.

## Contents of an encoding source

- `cells` holds `[model, unit_set, region, pct, r]` for `langloc_last`, `rand_alk` and the row's task sets.
  - ROI sources take the mean r over the brain groups, after averaging the 10 `rand_alk` seeds within each group.
    `tuckute_persubj` treats each subject as a group and reads `lang_LH_AngG` from `encoding_persubj_angg`.
  - Voxel sources take the mean voxel r of each region, pooled over the voxels of all subjects. Region `all` pools
    every voxel. The `rand_alk` seeds are averaged per model.
- `stars` counts, per unit set, the panels at 0.03125%, 0.0625% and 0.125% where the set beats `rand_alk`.
  - `none` uses Welch's t across models with p < .05, as the figures do.
  - `bh` uses a one-sided p and Benjamini-Hochberg over every test of the figure, with q < .05.
  - Tuckute stars count only the regions that the Tuckute figures draw: the 7 `lang_LH_*` regions plus
    `wholebrain_mean`. The `md_*` regions keep their cells but no stars.

## Contents of the other files

- `C5.json` follows `make_langloc_task_overlap.py` and `make_task_overlap_chord.py`.
  - `cells` holds `[model, task, pct, fraction]`, where fraction is |langloc top-k ∩ task top-k| / k. Task
    `rand_null` is the mean fraction over 10 random size-k sets.
  - `unique` holds `[pct, set, percent]`, the mean over models of the share of a set's top-k units that no other set
    holds, at 1% and 5%.
  - `stars` counts, per task, the sizes where the overlap beats `rand_null` by a one-sided paired t: `none` at
    p < .05, `bh` at BH q < .05 over the 32 tests.
- `accuracies.json` and `ttest_selection.json` hold `[model, task, field, value]` rows read from
  `attribution/<model>/<task>/baselines.json` and `tasksel_ttest/<model>/<task>/meta.json`.

## Tolerance

Floats match within `tolerance_r` (1e-6). Two GPU runs of the same encoder differ by at most 4.1e-10 in r. Counts,
flags and statuses must match exactly. A missing or extra cell is a failure.

## Rerun records

`reruns/` holds one JSON per full rerun of the pipeline checked against these goldens. Each records the results
root, the commits the jobs ran at, every row's status under the strict and cross-hardware profiles with how many
values differ and the largest |diff|, the `figures all` status of each figure, and the GPU-hours from `sacct`.
`2026-11-22_pr11.json` is the PR-11 rerun of all 10 models: every row passes cross-hardware, and no star count,
FDR pass count, status, model count, accuracy or t-test value differs.
