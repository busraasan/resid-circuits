# Decision log

Decisions about the analysis and the release, newest last. Each entry says what was decided and why. Add an entry
when a choice changes what the paper shows or how a result is computed. Output logs and run records do not belong
here.

## 2026-11-20

- **Release scope.** The priority paper is langloc units vs task circuits in the residual stream, with both unit
  selection methods. Scope rows C1 to C5 and S1 to S5 are in `RELEASE_SCOPE.md`. It is built from the newest figures
  in `paper_draft/figures`, not from the older `.tex` draft.
- **Resolution.** ROI and voxel level. Voxel exists only for Moth, because Tuckute releases ROI-averaged data only.
- **Surface (fsaverage) results are skipped for now (S6).**
- **Old code is the archive.** `hp_encoding_pipeline` is frozen at tag `pre-cleanup-2026-11-20` and never refactored.
  Useful parts are copied into this repo. The old results stay the golden source until PR-11 passes.
- **Two reproduction tiers.** Tier A regenerates figures from cached results on CPU. Tier B reruns from model
  weights on GPU. Where the cached results are hosted is still open.
- **Multiple-comparison correction is a config option** (`fdr: none | bh`). The default waits on the supervisor.
- **Langloc units are always the AlKhamissi localizer t-test** (sentences vs nonwords, last token). They are the
  fixed baseline, so the config has no field for them.
- **Task-unit t-test contrast is well-formed vs ill-formed.** The prompt is followed by the correct word or by the
  incorrect word, measured at the last token of that word. Clean vs corrupted prompts cannot be the two conditions:
  "clean" is plural in only 35% of subject-verb items, and in wug the clean and corrupted prompt sets are identical,
  which gives t = 0 exactly.
- **BLiMP semantic tasks use LLM_Modularity's single-answer mode.** Only paradigms with a shared continuation after
  the minimal-pair difference are used: animacy, quantifiers and binding.
- **ToM and phys tasks are evaluated on raw text** (`--force-base`), like the Lan tasks, with no chat template.
- **The config accepts a t-test selection for any task set**, and voxel configs accept every size. Defaults stay at
  the three smallest sizes. A stage fails when the results it needs are missing.
- **Golden tolerance is 1e-6 on r.** Two runs of the same GPU encoder differed by at most 4.1e-10 over 52,800
  values (`plan_tools/measure_rerun_drift.py`).
- **Goldens are refrozen only on purpose,** in a commit of their own, and only by adding records. The phys
  attribution runs finished after the first freeze, so `accuracies` and the Tuckute half of S2 were refrozen.
- **Figure task columns.** Every region figure shows all 8 Lan tasks, for Moth and Tuckute alike. The old Moth rule
  ("show only tasks with a star") is dropped, because choosing columns by significance biases the figure. The Moth
  voxel results hold only 5 Lan tasks, so a voxel run for the other 3 is needed.
- **ToM figures show 3 tasks for now:** emotion inference (8 models), moral norms (5) and social appropriateness (5).
  The other 3 ToM tasks have circuits in only 1 or 2 models, which allows no error bar and no test against random.
- **The Moth voxel source is now the 8-task run** (`moth_voxel_encode_lan8`), so voxel figures can show all 8 Lan
  tasks. The rerun reproduces the old 5-task results within 7.5e-9 at the region-mean level that figures and goldens
  use. Per voxel the two runs differ by up to 1.65e-5, because the voxel encoder predicts in float32 on the GPU.
  Adding 3 tasks enlarges the BH-FDR test family of the voxel figure, so its FDR star counts drop (langloc 14 to 12,
  hypernymy 2 to 1). Uncorrected counts are unchanged.
- **All goldens are frozen.** C4 Moth (t-test) and S2 Moth (phys) finished, so no scope row is pending.
- **Figures are tracked by config, not by file.** One figure = one config committed under `configs/` and listed in
  `paper/figures.yaml`. It renders only to `<results>/figures/<config stem>/`, overwritten, with a `manifest.json`
  (config and its hash, code commit, input file hashes, golden status, the figure's description). `figures describe`
  shows regions, tasks and models per task before rendering, and `figures check` fails on orphan and stale folders.
  The old repo grew 15 variants of one figure family across 7 figure folders.
- **Repo rules live in `CLAUDE.md` with what enforces each one.** A rule that keeps being broken gets a check, not
  more text.

## 2026-11-21

- **New encoders reproduce the goldens, and GPU type does not matter at the golden level.** PR-6 encoders fed the
  reference features and rankings pass every gpt2-large cell. Reference runs on H200 (Hopper) and reruns on B200
  (Blackwell) differ by at most 1.1e-9 in r for ROI encodings and 3e-8 per voxel, all inside the 1e-6 tolerance. This holds
  for the encoder stage only; see the next entry for features and selection.

## 2026-11-22

- **Feature extraction and unit selection are pinned to the GPU type of the reference run.** On that type the new
  code reproduces the reference bit for bit; on the other type features differ by one fp16 step in 0.45-0.6% of
  values. Fed to the encoders, those features move r by a median of about 4e-7 but by up to 1e-2 in single
  small-k fits (0.03-0.25% of units), and by up to 3.5e-3 in figure-level cell means. For gpt2-large this fails the
  1e-6 golden check in C2 (453 of 1760 values), S3 (54 of 880) and S4 (134 of 640). The pins live in
  `registry.RESOURCES`: Moth features, Sem/ToM/phys attribution and t-test on B200; Tuckute features, langloc and
  Lan attribution on H200. Encoders are not pinned. A reader on other hardware will not match the goldens at 1e-6 in
  these cells. Evidence: `e2e_gpt2l/` (matching types, all rows PASS) vs `drift_gpt2l/` (other type) under the
  results root, jobs 940940-940946.
- **`residcircuits run` reproduces gpt2-large from weights.** The PR-9 chain (18 jobs, 941037-941054) passes every
  golden row for gpt2-large on its own outputs.
- **Moth features are pinned per model.** The reference Moth features ran on two GPU types (jobs 698960-698968):
  gpt2-large, gemma-2b, mistral-7b-v0.3 and llama-3.1-8b-instruct on B200, and the other six on rtx_pro_6000. New-code
  features on rtx_pro_6000 are bit-identical to the reference for those six. On B200 they differ in 0.67-2.7% of
  values and on H200 in 0.62-1.6%. The exceptions live in `registry.GPU_PINS`, keyed by (model, stage, part).
- **Cross-hardware golden profile (operator decision).** GPU-type differences in the decimals are expected and
  acceptable; there is no "right" GPU. `tools/check_goldens.py --profile cross-hardware` lets the r cells of the
  encoding rows differ by at most 1e-2 absolute (worst single-cell drift measured across GPU types is about 1e-2,
  figure-level cell means about 3.5e-3), and lets the C5 overlap fractions and chord unique shares differ by at
  most 0.05 absolute. That is a stated budget for a change of a few units in a top-k set, not a value fitted to the
  run. Every other value is held to the strict check: star counts (C5's included), BH-FDR pass counts, statuses,
  model counts, accuracies and t-test values. It also prints each row's strict result. In the PR-11 rerun, 16 of
  356 C5 values differ, all from gemma-7b, with a max |diff| of 1.9e-2 and no star changed. Cause: gemma-7b's Lan
  attribution ran on H200 here, while the reference (job 679717) ran it on B200, so its top-k sets move by up to
  3 of 4300 units. The
  default profile stays strict at 1e-6. PR-11 passes when the cross-hardware profile passes on every row for all
  10 models and `figures all` regenerates every figure. A star or status change is a finding, never absorbed. The
  existing GPU pins stay, since they give bit-exact reruns where they apply; no new pins are added.
- **C4 vs C2 comparison figures (`c4_compare_{tuckute,moth}_roi`).** Each bar is the mean over models of
  r(t-test task units) minus r(attribution task units) for one task, region and size, over the models that have the
  task under both selections (they match for every Lan task: 10, or 9/9/7/9/6 for det-noun irreg., det-noun reg.,
  det-adj-noun, NPI and wug). The star is a two-sided one-sample t of those deltas against 0, p < .05,
  uncorrected (operator: no FDR for now). Langloc and random units are not drawn; the figure refuses to render when
  their r differs between the two results by more than 1e-6 (measured: at most 1.9e-10, encoder rerun drift). No
  golden covers these figures, so their manifests record NO_GOLDEN.
