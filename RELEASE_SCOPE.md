# Release scope: langloc vs task circuits in the residual stream

Agreed 2026-11-20. This file defines what the release must reproduce. Every row below gets a provenance chain
(figure -> script -> results -> unit selection -> stimuli -> models) and golden numbers that this repo's pipeline
must reproduce before the row counts as done.

Reference code: `/dais/u/basan/hp_encoding_pipeline` at tag `pre-cleanup-2026-11-20`
(branch `snapshot/pre-cleanup-2026-11-20`). That repo is the archive and is never refactored; useful parts are copied
here deliberately. Results and data stay on disk and are read through a paths config, never committed.

## Decisions

| | Decision |
|---|---|
| Priority | Langloc units vs task circuits, residual-stream units, with BOTH unit-selection methods: attribution patching and the AlKhamissi-style localizer t-test. |
| Resolution | ROI level and voxel level. Voxel level exists only for Moth (Tuckute releases ROI-averaged data only). |
| Reproduction | Two tiers: (A) regenerate every figure from cached results on CPU; (B) rerun from model weights via SLURM. |
| Old pipelines | Not archived wholesale: harvest the useful parts (paper-critical code + hard-won correctness fixes) into the clean setup first. |
| Statistics | Multiple-comparison correction is an option (`fdr: none | bh`), not fixed. Default to be decided with the supervisor. |
| Cached-results hosting (D3) | Open. Results cannot go into git; decide later. |
| Surface (fsaverage) results | Skipped for now (S6). |

## Core claims (C)

| ID | Claim | ROI figure(s) | Voxel figure | Status 2026-11-20 |
|---|---|---|---|---|
| C1 | Langloc units beat random units at the smallest sizes (replicates AlKhamissi et al.) | in every figure below | yes | ready |
| C2 | Syntactic task circuits (8 Lan tasks, attribution patching): beat random at small k on Moth, about random on Tuckute, never beat langloc | `fig_moth_resid_smallk_acl_all`, `fig_tuckute_resid_smallk_acl_all` | `fig_moth_voxel_smallk_acl_all` | ready |
| C3 | Semantic task circuits (BLiMP animacy / quantifiers / binding): same pattern; Moth survives BH-FDR, Tuckute does not | `fig_moth_resid_smallk_acl_all_sem`, `fig_tuckute_resid_smallk_acl_all_sem` | `fig_moth_voxel_smallk_acl_all_sem` | ready |
| C4 | Selection method: localizer t-test (well- vs ill-formed contrast) vs attribution patching for the 8 Lan tasks | `fig_moth_resid_smallk_acl_all_ttest`, `fig_tuckute_resid_smallk_acl_all_ttest` | moth voxel t-test (not yet submitted) | running |
| C5 | Overlap: task units vs langloc units above chance at 1-5% but mostly unique; only the det-noun family shares units | `fig_langloc_task_overlap_resid` (+ `_fdr`), `fig_task_overlap_chord_resid_{1,5}pct` | n/a | ready |

## Supporting (S)

| ID | What | Figure | Status 2026-11-20 |
|---|---|---|---|
| S1 | Social (ToM) circuits: never significantly above random in paired tests over all sizes (0 of 168 Tuckute and 0 of 192 Moth tests), and often below random at larger sizes. The Moth figure shows one uncorrected Welch star (moral norms, IFG). | `..._acl_all_tom` (Moth + Tuckute) | ready (n = 5-8 LLMs per task) |
| S2 | Physical-reasoning circuits | `..._acl_all_phys` | running |
| S3 | Tuckute per-subject, AngG on 9 subjects | `fig_tuckute_resid_smallk_acl_all_persubj` | ready |
| S4 | Tuckute 7 language regions + pooled whole-brain mean | `fig_tuckute_resid_smallk_acl_wholebrain` | ready |
| S5 | All 8 sizes summary: advantage fades with k, circuits below random at large k | `fig_encoding_vs_random` | stale, rebuild on current results |

## Out of scope for this release (later; still to be made verifiable)

Steering / push-suppress (HP and Moth), circuit ablation, MLP-neuron results, sentence-norm regression,
subject-number decoding, `fig_moth_sva_story11`, `fig_union_circuits`, `fig_shared_syntax`, Moth surface (S6).

Superseded figures, not to be reproduced: `fig_moth_resid_smallk` (stacked), `fig_moth_resid_smallk_onepanel`,
`fig_moth_resid_smallk_acl` (5-region version).
