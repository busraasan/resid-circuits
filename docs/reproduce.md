# Reproducing the paper figures (Tier A)

Tier A regenerates every paper figure from cached results on a CPU, then checks the drawn numbers against the
frozen goldens in `golden/`. It needs no GPU, no model weights and no fMRI data. Tier B, which reruns everything from
model weights, is documented with PR-11.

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
