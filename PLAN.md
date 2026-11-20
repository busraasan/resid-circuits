# Plan: rebuild the langloc-vs-task-circuit analysis in resid-circuits

This plan rebuilds the analysis in `RELEASE_SCOPE.md` as one config-driven pipeline in this repository. It is a
checklist: an owner runs it box by box, and the operator audits each PR from its evidence. Nothing here is built yet.

## What changes

- **New code.** One Python package, `residcircuits`, replaces the parallel pipelines and the env-var-driven figure
  scripts. Each experimental axis is a config field, not a copied script.
- **Reference.** `/dais/u/basan/hp_encoding_pipeline` at tag `pre-cleanup-2026-11-20` is the reference implementation.
  It is never edited. Its results are the golden source until PR-11 passes.
- **Data and results.** Data and results stay on disk and are read through `paths.yaml`. They never enter git.
- **Temporary breakage.** Until PR-11, this repo is incomplete. The old repo stays the source of truth, and nothing in
  it changes. No compatibility code bridges the two repos. Each PR copies what it needs and proves equality against
  the frozen results.

## Measured facts the plan rests on

Each fact was measured on 2026-11-20 with the scripts in `plan_tools/`.

- **Critical path.** The core figures depend on 11 scripts in `alk_exact/scripts`, on the figure scripts plus 2
  shared modules in `paper_draft/figures` (`make_moth_region_bars.py`, `make_moth_resid_smallk.py`), and on 4
  external pieces. Measured with `plan_tools/trace_deps.py` plus a check of path-based imports.
  - `moth_encoding_pipeline/dproc/moth.py`, loaded by file path.
  - `circuit_brain/dproc/base.py` and `circuit_brain/utils`.
  - `tuckute_encoding_models/dproc/tuckute.py` and `tuckute_encoding_models/common.py`. The second file is imported
    only for a data path, but it pulls in `transformer_lens` and `circuit_brain.model`.
  - `LLM_Modularity/src/{data_utils,metrics,chat_template}.py` plus its task data and configs (third-party, own git).
- **GPU encoders are deterministic to 4.1e-10.** Two runs of the same encoder on different days differ by at most
  4.1e-10 in r over 52,800 recomputed rows, and 7 of 10 models are bit-identical in at least one pair. Measured with
  `plan_tools/measure_rerun_drift.py`. Golden tolerance is therefore `1e-6` on r.
- **Tier A inputs are about 0.5 GB.** The largest directory is `encoding_persubj` (86 MB). Tier B intermediates
  (`moth_feats` 8.5 GB, `tuckute_feats` 2.1 GB) are rebuilt on GPU and not shipped.
- **Perf baselines (old code).**
  - Figure regeneration on the login node takes 10.6 s to 16.3 s per figure.
  - GPU stages, mean wall time per model: attribution 11.5 min (max 24.4), t-test selection with Tuckute encoding
    3.5 min, Moth voxel encoding 8.3 min, Tuckute plus Moth ROI encoding 63.8 min (max 100.8).

## PRs in landing order

| PR | Change | Depends on | Review-gated |
|---|---|---|---|
| PR-1 | Golden numbers frozen from the reference results, plus the checker | none | no |
| PR-2 | Package skeleton, `paths.yaml`, typed config and model registry | none | **yes** (config is the user interface) |
| PR-3 | Moth and Tuckute brain-data loaders | PR-2 | no |
| PR-4 | Residual-stream activation extraction | PR-2, PR-3 | no |
| PR-5 | Unit selection: langloc localizer, attribution patching, t-test | PR-2 | no |
| PR-6 | Encoders: Tuckute ROI, Moth ROI, Moth voxel, with random controls | PR-1, PR-3, PR-4, PR-5 | no |
| PR-7 | Statistics and region figures (C1 to C4, S1 to S5) from cached results | PR-1, PR-2 | **yes** (figures) |
| PR-8 | Overlap figures (C5) | PR-1, PR-2, PR-7 | **yes** (figures) |
| PR-9 | SLURM orchestration for Tier B | PR-4, PR-5, PR-6 | no |
| PR-10 | Tier A packaging: results bundle, manifest, `figures --all`, verification skill | PR-7, PR-8 | no |
| PR-11 | End-to-end gate: Tier B rerun of all 10 models reproduces every golden | PR-9, PR-10 | **yes** (release) |

Dependency graph. PR-1 and PR-2 branch from trunk and are independent. Two tracks then run in parallel.
- **Figure track (CPU).** PR-7, then PR-8, then PR-10. It reads the frozen results, so it does not wait for any GPU
  work.
- **Compute track (GPU).** PR-3, then PR-4 and PR-5, then PR-6, then PR-9.
- **Join.** PR-11 needs both tracks.

Files each PR may touch:

| PR | Files |
|---|---|
| PR-1 | `golden/`, `tools/freeze_goldens.py`, `tools/check_goldens.py`, `tests/test_goldens.py` |
| PR-2 | `pyproject.toml`, `paths.yaml.example`, `src/residcircuits/{__init__,config,registry,paths}.py`, `configs/`, `tests/test_config.py` |
| PR-3 | `src/residcircuits/data/{moth,tuckute,parcels}.py`, `tests/test_data_*.py` |
| PR-4 | `src/residcircuits/activations.py`, `tests/test_activations.py` |
| PR-5 | `src/residcircuits/select/{langloc,attribution,ttest,tasks}.py`, `third_party/LLM_Modularity` (pinned submodule), `tests/test_select_*.py` |
| PR-6 | `src/residcircuits/{ridge,unitsets,encode}.py`, `tests/test_encode_*.py` |
| PR-7 | `src/residcircuits/{stats,figures}.py`, `src/residcircuits/plots/`, `tests/test_stats.py` |
| PR-8 | `src/residcircuits/plots/overlap.py`, `tests/test_overlap.py` |
| PR-9 | `src/residcircuits/cli.py`, `slurm/`, `tests/test_cli.py` |
| PR-10 | `src/residcircuits/manifest.py`, `docs/reproduce.md`, `.claude/skills/verify-resid-circuits/` |
| PR-11 | `golden/` (rerun records only), `docs/reproduce.md` |

---

## PR-1: Freeze golden numbers and build the checker

- [ ] **Depends on.** Nothing.
- [ ] **Files.** `golden/*.json`, `tools/freeze_goldens.py`, `tools/check_goldens.py`, `tests/test_goldens.py`.
- [ ] **Change.** `freeze_goldens.py` reads the reference results and writes one JSON per scope row (C1 to C5,
  S1 to S5). Each JSON holds the per-model r for every (dataset, resolution, selection method, task, region, size)
  cell, the star counts that each figure shows, the overlap fractions, per-model task accuracies and alignment
  counts, and the t-test max t per task. `check_goldens.py` compares any results directory to the goldens with
  tolerance `1e-6` on r and exact equality on counts.
- [ ] **Result.** `golden/` exists and is committed. It is the contract every later PR is checked against.
- [ ] **Verification.**
  - [ ] Unit. `check_goldens.py` on the reference results passes every row. A copy with one r changed by `1e-5` fails
    and names that cell.
  - [ ] Live. Run `python tools/check_goldens.py --results /dais/u/basan/hp_encoding_pipeline/alk_exact/results`.
    Pass predicate: exit code 0 and a pass line for every scope row.
  - [ ] Perf. Metric: checker wall time over all goldens. Fail above 60 s.
- [ ] **Precondition.** C4 Moth (`encoding_moth_ttest`) and S2 (`encoding_phys`, `encoding_moth_phys`) are still
  running. Freeze them in a follow-up commit when their 10 files exist, and record the freeze date per row.

## PR-2: Package skeleton, paths and typed config

- [ ] **Depends on.** Nothing.
- [ ] **Files.** See the file table.
- [ ] **Change.** A frozen dataclass config with one field per axis: `selection` (`langloc`, `attribution`,
  `ttest`), `task_set` (`lan`, `sem`, `tom`, `phys`), `dataset` (`moth`, `tuckute`), `resolution` (`roi`, `voxel`),
  `aggregation` (`group`, `persubj`, `wholebrain`), `percents`, and `fdr` (`none`, `bh`). Invalid combinations are
  rejected at parse time. One example is `tuckute` with `voxel`. A model registry holds the 10 aliases, each HF
  name, and the per-model `prepend_bos` flag. `paths.yaml` holds every absolute path, and no code holds one.
- [ ] **Result.** `python -m residcircuits.config show configs/c2_moth_roi.yaml` prints the resolved config and
  paths.
- [ ] **Verification.**
  - [ ] Unit. Every invalid combination raises. The registry's `prepend_bos` set equals the 6 models that used
    `--prepend-bos` in the reference run.
  - [ ] Live. Run `config show` for one config per scope row. Each resolves to existing paths on dais.
  - [ ] Perf. Not applicable (no runtime path).
- [ ] **Operator review.** The config schema is the interface every later PR and every reader uses.

## PR-3: Brain-data loaders

- [ ] **Depends on.** PR-2.
- [ ] **Files.** `src/residcircuits/data/{moth,tuckute,parcels}.py`.
- [ ] **Change.** Copy only the parts of `moth_encoding_pipeline/dproc/moth.py` that build responses and the LanA
  parcel masks. That includes the subject-04 split lh/rh mapper fix, the trailing-silence trim, the story list and
  LOSO folds. Copy the Tuckute pivot from `encode_tuckute.load_targets`, with the UID groups and the common-item
  filter for per-subject. Drop the `circuit_brain`, `transformer_lens` and tokenizer imports.
- [ ] **Result.** `load_moth_targets()` and `load_tuckute_targets(roiset, aggregation)` return arrays plus labels.
- [ ] **Verification.**
  - [ ] Unit. Moth ROI targets equal the reference `results/moth_targets.npz` exactly. Moth voxel labels per subject
    equal `roi_<subj>` in `moth_voxel_encode/*.npz`. Tuckute `core`, `wholebrain` and `persubj` targets equal the
    reference functions' output.
  - [ ] Live. Load all 9 Moth subjects and all 10 Tuckute participants on dais. Pass predicate: shapes and the
    988-item per-subject count match the reference.
  - [ ] Perf. Metric: wall time to load Moth voxel targets for 9 subjects. Measure the reference loader first. Fail
    above 1.5 times that baseline.

## PR-4: Activation extraction

- [ ] **Depends on.** PR-2, PR-3.
- [ ] **Files.** `src/residcircuits/activations.py`.
- [ ] **Change.** One function hooks residual block outputs and returns last-token features for Tuckute and the
  langloc stimuli, and TR-level FIR features for Moth. It replaces `extract_moth.py` and the feature half of
  `extract_langloc_tuckute.py`.
- [ ] **Result.** A features store with the same layout as the reference `moth_feats/` and `tuckute_feats/`.
- [ ] **Verification.**
  - [ ] Unit. Hook shapes per model family (gpt2, llama, gemma, phi, falcon) on a tiny random model.
  - [ ] Live. In a GPU job for gpt2-large, new features match the reference `moth_feats` and `tuckute_feats` with
    max |diff| at most `1e-5` (fp16 storage).
  - [ ] Perf. Metric: GPU wall time per model. Read the reference extraction time from its logs first. Fail above 1.5
    times that baseline.
- [ ] **Unproven.** Extraction determinism is not measured yet. This PR measures it first.

## PR-5: Unit selection

- [ ] **Depends on.** PR-2.
- [ ] **Files.** `src/residcircuits/select/*.py`, `third_party/LLM_Modularity` pinned at its current commit.
- [ ] **Change.** One `rank_units(method, model, task)` with three methods.
  - `langloc`. Welch t on |activation|, sentences vs nonwords, last token, signed t.
  - `attribution`. Grad times (clean minus corrupted) at the last prompt token, in dual-answer and single-answer
    (BLiMP) modes, with the token-alignment filter and the 60% both-correct filter.
  - `ttest`. Welch t on |activation|, well-formed vs ill-formed, at the answer's last token, signed t.

  `tasks.py` absorbs `build_sem_tasks.py`. It writes the BLiMP semantic tasks into this repo, not into
  `LLM_Modularity`.
- [ ] **Result.** Rankings in the same format as the reference `langloc/`, `attribution/` and `tasksel_ttest/`.
- [ ] **Verification.**
  - [ ] Unit. Per-task accuracies and alignment counts for gpt2-large equal PR-1 goldens exactly. The `ttest` method
    fails loudly when a contrast is degenerate (all-zero t), as the reference does.
  - [ ] Live. In a GPU job for gpt2-large and gemma-2b (one model without BOS, one with), the top-k sets at all 8
    sizes are identical to the reference for every passing task.
  - [ ] Perf. Metric: GPU wall time per model. Baselines: attribution 11.5 min mean, t-test 3.5 min. Fail above 1.5
    times.
- [ ] **Unproven.** Attribution determinism (gradients in fp32 on GPU) is not measured. If top-k sets differ at
  the boundary, report the overlap fraction and stop for an operator decision. Do not loosen the check silently.

## PR-6: Encoders

- [ ] **Depends on.** PR-1, PR-3, PR-4, PR-5.
- [ ] **Files.** `src/residcircuits/{ridge,unitsets,encode}.py`.
- [ ] **Change.** One kernel ridge with per-target GCV alpha and the intercept lift, shared by every encoder.
  Unit sets come from rankings plus `rand_alk` (seeds 42 to 51, excluding langloc) and `rand_lm`
  (layer-matched, seeds 1000 to 1009). Tuckute uses 10-fold KFold seed 42. Moth uses LOSO, at ROI and voxel level.
  This PR replaces `encode_tuckute.py`, `encode_tuckute_persubj.py`, `encode_moth.py` and `moth_voxel_encode.py`.
- [ ] **Result.** Results tables with the same columns as the reference CSVs and NPZs.
- [ ] **Verification.**
  - [ ] Unit. On a seeded synthetic problem, ridge predictions match sklearn `RidgeCV(alpha_per_target=True)`.
  - [ ] Live. In a GPU job for gpt2-large, every cell matches PR-1 goldens within `1e-6`, for Tuckute core,
    persubj and wholebrain, Moth ROI and Moth voxel, and selection `attribution` and `ttest`.
  - [ ] Perf. Metric: GPU wall time per model. Baselines: Tuckute plus Moth ROI 63.8 min mean, Moth voxel 8.3 min.
    Fail above 1.5 times.

## PR-7: Statistics and region figures

- [ ] **Depends on.** PR-1, PR-2.
- [ ] **Files.** `src/residcircuits/{stats,figures}.py`, `src/residcircuits/plots/`.
- [ ] **Change.** One stats module: Welch across LLMs, paired tests, and optional BH-FDR within a figure. One figure
  function per layout reads a config. It replaces `make_moth_resid_smallk_acl_all.py`,
  `make_tuckute_resid_smallk_acl_all{,_persubj}.py`, `make_moth_voxel_smallk_acl_all.py` and the `TASKSET`,
  `MOTH_ENC_DIR`, `TUCK_ENC_DIR`, `VOX_DIR` and `FIG_SUFFIX` variables. Modules have no import-time side
  effects. S5 (`fig_encoding_vs_random`) is rebuilt on current results here.
- [ ] **Result.** `residcircuits figure <config>` writes the PNG, the PDF and a source-data CSV for each scope row.
- [ ] **Verification.**
  - [ ] Unit. Star counts per figure equal PR-1 goldens for `fdr: none`. With `fdr: bh`, counts equal the
    reference values: Tuckute semantic langloc 10 to 1, Moth semantic 73 to 74.
  - [ ] Live. Regenerate every C and S figure from the reference results. Pass predicate: goldens pass. Operator
    review then compares each new PNG side by side with the reference PNG in `paper_draft/figures`.
  - [ ] Perf. Metric: wall time per figure on the login node. Baseline is 10.6 s to 16.3 s (old code). Fail above
    33 s.
- [ ] **Operator review.** The figures are the paper's interface.

## PR-8: Overlap figures

- [ ] **Depends on.** PR-1, PR-2, PR-7.
- [ ] **Files.** `src/residcircuits/plots/overlap.py`.
- [ ] **Change.** The langloc-vs-task overlap bars (raw and BH-FDR) and the all-pairs chord with unique wedges.
  This PR replaces `make_langloc_task_overlap{,_fdr}.py` and `make_task_overlap_chord.py`.
- [ ] **Result.** C5 figures plus source-data CSVs.
- [ ] **Verification.**
  - [ ] Unit. Overlap fractions, unique fractions and the 32-test FDR count equal PR-1 goldens.
  - [ ] Live. Regenerate C5 from reference rankings. Operator review against the reference PNGs.
  - [ ] Perf. Baseline 14.0 s (old overlap script). Fail above 28 s.

## PR-9: SLURM orchestration for Tier B

- [ ] **Depends on.** PR-4, PR-5, PR-6.
- [ ] **Files.** `src/residcircuits/cli.py`, `slurm/`.
- [ ] **Change.** `residcircuits run --stage {features,select,encode} --model <alias> --config <c>` submits jobs
  with dependency chaining. The BOS flag and resources come from the registry. Each job writes a manifest with the
  config, the git commit and the input hashes. This PR replaces the 37 scripts in `alk_exact/submit`.
- [ ] **Result.** One command chain reproduces one model from weights to results.
- [ ] **Verification.**
  - [ ] Unit. The generated sbatch scripts for a BOS model and a non-BOS model contain the right flags and
    dependencies.
  - [ ] Live. Submit the full chain for gpt2-large. Pass predicate: every job completes, manifests exist, and
    `check_goldens.py` passes on its outputs.
  - [ ] Perf. Metric: sum of stage wall times for gpt2-large. Fail above 1.5 times the sum of the reference
    stages.

## PR-10: Tier A packaging and verification skill

- [ ] **Depends on.** PR-7, PR-8.
- [ ] **Files.** `src/residcircuits/manifest.py`, `docs/reproduce.md`, `.claude/skills/verify-resid-circuits/`.
- [ ] **Change.** `residcircuits bundle` collects the about 0.5 GB of Tier A inputs plus a manifest.
  `residcircuits figures --all --bundle <dir>` regenerates every figure on CPU. A verification skill is ported from
  `verify-alk-exact`, and needs no sandbox because the new code has no side effects.
- [ ] **Result.** A reader with the bundle and a CPU can regenerate the paper's figures.
- [ ] **Verification.**
  - [ ] Live. On a fresh clone in a temp directory with only the bundle, `figures --all` exits 0 and
    `check_goldens.py` passes.
  - [ ] Perf. Metric: total `figures --all` wall time. Fail above the sum of the PR-7 and PR-8 limits.
- [ ] **Open (D3).** Where the bundle is hosted. Not needed to pass this PR.

## PR-11: End-to-end gate

- [ ] **Depends on.** PR-9, PR-10.
- [ ] **Files.** Rerun records under `golden/`, and `docs/reproduce.md`.
- [ ] **Change.** None to code. Rerun Tier B for all 10 models from weights, then Tier A on the new results.
- [ ] **Result.** Every scope row reproduced by the new code alone.
- [ ] **Verification.**
  - [ ] Live. `check_goldens.py` passes on the full rerun for every row. Every figure regenerates.
  - [ ] Perf. Total GPU time is recorded and compared with the reference sum. Estimate about 15 GPU-hours.
- [ ] **Operator review.** Release decision. The old repo stops being the source of truth only after this PR.

---

## What stays unproven

- Determinism of activation extraction (PR-4) and attribution gradients (PR-5). Only the encoders were measured.
- Third-party access to the data for Tier B. Moth and Tuckute must be obtainable by a reader. Their licences and
  sources are not checked yet.
- Redistribution terms of `LLM_Modularity` task data, which PR-5 pins as a submodule.
- C4 Moth and S2 results are still running on 2026-11-20. Their goldens freeze later (PR-1 precondition).
- The FDR default and the bundle host (D3) wait on decisions outside this plan.
