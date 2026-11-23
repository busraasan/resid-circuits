# Reproducing the paper figures (Tier A)

Tier A regenerates every paper figure from cached results on a CPU, then checks the drawn numbers against the
frozen goldens in `golden/`. It needs no GPU, no model weights and no fMRI data. Tier B, which reruns everything from
model weights, is at the end of this page.

## 1. Clone and install

    git clone <repository URL> resid-circuits
    cd resid-circuits
    python -m venv .venv && . .venv/bin/activate     # Python 3.11 or newer
    pip install -e .

## 2. Get the results bundle

> **Placeholder (D3).** Where the bundle is hosted is not decided yet. Until it is, ask the authors for a copy.
> This section will give the download URL and the archive's sha256.

The bundle is a plain directory of about 400 MB (580 files). It holds the per-model encoding results, rankings and
selection stats that the figures and the golden check read, and two manifests:

- `bundle.json` lists each file's path, size, sha256 and the path it was copied from.
- `SHA256SUMS` holds the same hashes in `sha256sum` format.

Check the copy after unpacking:

    cd <bundle dir> && sha256sum -c --quiet SHA256SUMS && echo ok

## 3. Point paths.yaml at the bundle

    cp paths.yaml.example paths.yaml

Set `reference_results` to the bundle directory and `results` to an empty directory for the figures. Tier A reads no
other path, but `paths.yaml` needs every key, so leave the rest as they are.

    reference_results: /abs/path/to/bundle
    results: /abs/path/to/resid-circuits-results

## 4. Render every figure

    PYTHONPATH=src python -m residcircuits.figures all

This prints one line per figure in `paper/figures.yaml` with its golden status and time. It writes
`<results>/figures/<figure>/` with the PNG, the PDF, a CSV of the drawn values and `manifest.json`. The manifest
records the sha256 of each bundle file the figure read. The command exits 1 if any figure fails its golden check.
On a login node it takes about one minute.

## 5. Check the goldens

    python tools/check_goldens.py --results /abs/path/to/bundle

This prints `PASS` for each of the 10 golden rows (C2 to C5, S1 to S4, accuracies, ttest_selection) and exits 0.

## Building a bundle

From a full results root (the `reference_results` in your `paths.yaml`):

    PYTHONPATH=src python -m residcircuits.figures bundle <empty dir>

The bundle copies exactly the files that `figures all` and `check_goldens.py` read. `tests/test_bundle.py` traces
every file both of them open and fails when one is missing from the bundle or when the bundle holds a file neither
reads.

# Tier B: rerun from model weights

Tier B rebuilds every result the figures read from the 10 models' weights and the Moth and Tuckute fMRI data, on
SLURM GPU nodes. It needs every key in `paths.yaml`, the Hugging Face weights in `hf_cache` (jobs run offline), and
the `LLM_Modularity` submodule.

## Run

One command per model submits its chain of SLURM jobs, chained with `afterok`: features, then unit selection, then
the encoders that the figures in `paper/figures.yaml` need.

    for m in gpt2-large gpt2-xl gemma-2b gemma-7b phi-3.5-mini-instruct mistral-7b-v0.3 \
             llama-2-7b llama-2-13b llama-3.1-8b-instruct falcon-7b; do
        PYTHONPATH=src python -m residcircuits.cli run --model $m --results <empty results root>
    done

That is 18 jobs per model, 180 in all. Each job writes its log to `<root>/logs/` and a manifest of what it ran on
(git commit, model revision, sha256 of every input and output) to `<root>/manifests/<model>/`. To resubmit a failed
encoder, pass `--stage encode` and the `--config` that needs it.

## GPU types

Each stage asks for one GPU of a fixed type (`registry.RESOURCES`): Moth features, Sem/ToM/phys attribution and the
t-test selection on B200, Tuckute features, langloc and Lan attribution on H200. `registry.GPU_PINS` moves the Moth
features of gpt2-xl, gemma-7b, phi-3.5-mini-instruct, llama-2-7b, llama-2-13b and falcon-7b to rtx_pro_6000, the
type their reference run used. Encoders take any GPU. Where the type matches the reference run, features reproduce it bit
for bit. On another type, fp16 features differ by one step in about 1% of values, and Lan attribution can move a
few units in or out of a top-k set (gemma-7b: up to 3 of 4300). In the PR-11 rerun the largest r change this caused
was 9.6e-3 and the largest C5 overlap change 1.9e-2.

## Check it

    python tools/check_goldens.py --results <root> --profile cross-hardware
    PYTHONPATH=src python -m residcircuits.figures all --profile cross-hardware

Set `reference_results` and `results` in `paths.yaml` to `<root>` for the second command; it writes the figures to
`<root>/figures/`. The cross-hardware profile lets r differ from the golden by at most 1e-2 and the C5 overlap
fractions and chord shares by at most 0.05. It holds every star count, BH-FDR pass count, status, model count,
accuracy and t-test value to the strict check, and it prints each row's strict result too. The default profile,
strict, holds every float to 1e-6. In the PR-11 rerun, GPU-type drift changed no star.

## Cost

A full rerun of the 10 models, measured with `sacct` on 2026-11-22, took 58.3 GPU-hours in 180 jobs, plus 0.6
GPU-hours of cancelled, superseded and GPU-type trial jobs. The reference run that produced the goldens took 53.2
GPU-hours for the same stages. The Moth ROI encoders take 47.7 of the 58.3 hours (82%). They are not pinned, and one
on rtx_pro_6000 took about 3.0 hours against 1.0 on B200, which is most of the 10% gap to the reference.

| stage | jobs | GPU-hours |
|---|---|---|
| features (Moth, Tuckute) | 20 | 0.3 |
| selection (langloc, attribution, t-test) | 40 | 4.4 |
| Moth ROI encoders (Lan, Sem/ToM, phys, Lan t-test) | 40 | 47.7 |
| Moth voxel encoders (Lan, Sem) | 20 | 3.6 |
| Tuckute encoders (ROI, per subject, whole brain) | 60 | 2.3 |
| **total** | 180 | **58.3** |

Wall time is set by the slowest Moth ROI encoder, about 4.3 hours on rtx_pro_6000, once the cluster has the GPUs
free. The per-stage hours, the golden check of each row under both profiles and the figure results of this rerun
are in `golden/reruns/2026-11-22_pr11.json`.
