#!/usr/bin/env bash
# verify.sh -- drive resid-circuits the way a reader does, writing only into this run's evidence dir.
#
#   export VERIFY_RUN_ID=$(date +%Y%m%d-%H%M%S)   # one id per verification run (default: a new timestamp)
#   verify.sh doctor                              # read-only health check: python, imports, paths.yaml, tests to run
#   verify.sh fig <config.yaml>                   # describe + render one config into the evidence dir, real reference results
#   verify.sh bundle                              # build the Tier A bundle from reference_results into the evidence dir
#   verify.sh tier-a <bundle dir> [git ref]       # fresh clone + only the bundle: figures all, check_goldens, figures check
#   verify.sh cleanup                             # delete this run's clone; evidence is kept
#
# Evidence for a run lives in <paths.results>/verify/<VERIFY_RUN_ID>/ and survives cleanup.
# Override the interpreter with VENV=<venv dir> (default /dais/u/basan/basan_venv) and the repo with REPO=<dir>.
set -uo pipefail
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
VENV=${VENV:-/dais/u/basan/basan_venv}
RUN_ID=${VERIFY_RUN_ID:-$(date +%Y%m%d-%H%M%S)}
PATHS=${RC_PATHS:-$REPO/paths.yaml}
LIMIT_S=61   # PLAN PR-10: PR-7 limit (33 s) + PR-8 limit (28 s)
# shellcheck disable=SC1091
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"

die() { echo "VERIFY FAIL: $*" >&2; exit 1; }
[ -f "$PATHS" ] || die "no paths.yaml at $PATHS (copy paths.yaml.example and fill it in, or set RC_PATHS)"
key() { python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))[sys.argv[2]])" "$PATHS" "$1"; }
REF=$(key reference_results)
EVID=$(key results)/verify/$RUN_ID
mkdir -p "$EVID"

# paths.yaml for this run: the given reference results, figures written under the evidence dir.
run_paths() {  # <reference results> <results> <out file>
  python - "$PATHS" "$1" "$2" "$3" <<'E'
import sys, yaml
raw = yaml.safe_load(open(sys.argv[1])) | {"reference_results": sys.argv[2], "results": sys.argv[3]}
open(sys.argv[4], "w").write(yaml.safe_dump(raw))
E
}

cmd_doctor() {
  echo "run id      : $RUN_ID"
  echo "evidence    : $EVID"
  echo "repo        : $REPO @ $(git -C "$REPO" rev-parse --short HEAD) ($(git -C "$REPO" status --porcelain --untracked-files=no | wc -l) modified tracked files)"
  echo "host        : $(hostname)  (Tier A is CPU only; GPU stages go through sbatch)"
  echo "python      : $(python -V 2>&1)  [$(command -v python)]"
  PYTHONPATH=$REPO/src python - "$PATHS" <<'E' || die "imports or paths failed"
import sys
from residcircuits import figures
from residcircuits.paths import load_paths
p = load_paths(sys.argv[1])
reg = figures.load_registry()
print(f"imports     : ok ({len(reg)} figures in paper/figures.yaml)")
print(f"reference   : {p.reference_results} ({'exists' if p.reference_results.exists() else 'MISSING'})")
print(f"results     : {p.results}")
E
  echo "tests       : RC_REFERENCE_RESULTS=$REF PYTHONPATH=src python -m unittest discover -s tests   (from $REPO)"
}

cmd_fig() {
  local config=${1:?usage: verify.sh fig <config.yaml>}
  config=$(realpath "$config")
  local p=$EVID/paths.yaml stem; stem=$(basename "$config" .yaml)
  run_paths "$REF" "$EVID/results" "$p"
  ( cd "$REPO" && RC_PATHS=$p PYTHONPATH=src python -m residcircuits.figures describe "$config" ) | tee "$EVID/fig_$stem.describe"
  ( cd "$REPO" && RC_PATHS=$p PYTHONPATH=src python -m residcircuits.figures render "$config" ) >"$EVID/fig_$stem.stdout" 2>&1
  local rc=$?
  echo "exit code: $rc" | tee -a "$EVID/fig_$stem.stdout"
  grep "^golden" "$EVID/fig_$stem.stdout"
  ls -l "$EVID/results/figures/$stem" 2>/dev/null
  [ $rc -eq 0 ] || die "render $stem exited $rc"
}

cmd_bundle() {
  local dest=$EVID/bundle
  ( cd "$REPO" && RC_PATHS=$PATHS PYTHONPATH=src python -m residcircuits.figures bundle "$dest" ) | tee "$EVID/bundle.stdout"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "bundle failed"
  ( cd "$dest" && sha256sum -c --quiet SHA256SUMS ) && echo "sha256sum -c: ok"
  du -sh --apparent-size "$dest"
}

cmd_tier_a() {
  local bundle ref=${2:-HEAD}
  bundle=$(realpath "${1:?usage: verify.sh tier-a <bundle dir> [git ref]}")
  [ -f "$bundle/SHA256SUMS" ] || die "$bundle has no SHA256SUMS: not a bundle"
  local clone=$EVID/clone
  rm -rf "$clone"
  git clone -q "$REPO" "$clone" && git -C "$clone" checkout -q "$(git -C "$REPO" rev-parse "$ref")" || die "clone failed"
  echo "clone       : $clone @ $(git -C "$clone" rev-parse --short HEAD)" | tee "$EVID/tier_a.txt"
  ( cd "$bundle" && sha256sum -c --quiet SHA256SUMS ) || die "bundle checksums differ"
  echo "bundle      : $bundle ($(wc -l <"$bundle/SHA256SUMS") files, sha256sum -c ok)" | tee -a "$EVID/tier_a.txt"
  # Only the bundle: every other path points at a dir that does not exist.
  cat >"$clone/paths.yaml" <<Y
reference_results: $bundle
results: $EVID/results
moth_data: $EVID/absent/moth_data
tuckute_allroi_csv: $EVID/absent/tuckute.csv
langloc_stimuli: $EVID/absent/langloc_stimuli
llm_modularity: $EVID/absent/llm_modularity
hf_cache: $EVID/absent/hf_cache
Y
  local t0 t1 rc_all rc_gold rc_check
  t0=$(date +%s.%N)
  ( cd "$clone" && RC_PATHS=$clone/paths.yaml PYTHONPATH=src python -m residcircuits.figures all ) >"$EVID/figures_all.stdout" 2>&1
  rc_all=$?
  t1=$(date +%s.%N)
  ( cd "$clone" && python tools/check_goldens.py --results "$bundle" ) >"$EVID/check_goldens.stdout" 2>&1
  rc_gold=$?
  ( cd "$clone" && RC_PATHS=$clone/paths.yaml PYTHONPATH=src python -m residcircuits.figures check ) >"$EVID/figures_check.stdout" 2>&1
  rc_check=$?
  local outside  # manifest inputs read from anywhere but the bundle
  outside=$(python - "$EVID/results/figures" "$bundle" <<'PY'
import json, sys
from pathlib import Path
paths = [i["path"] for m in Path(sys.argv[1]).glob("*/manifest.json") for i in json.loads(m.read_text())["inputs"]]
print(sum(not p.startswith(sys.argv[2] + "/") for p in paths) if paths else "no manifests")
PY
)
  local wall; wall=$(python -c "print(f'{$t1 - $t0:.1f}')")
  {
    echo "figures all : exit $rc_all, $(grep -c '^PASS' "$EVID/figures_all.stdout") PASS, $(grep -cE '^(FAIL|ERROR)' "$EVID/figures_all.stdout") FAIL/ERROR; wall ${wall}s (limit ${LIMIT_S}s)"
    echo "goldens     : exit $rc_gold, $(grep -c '^PASS' "$EVID/check_goldens.stdout") rows PASS, $(grep -cE '^(FAIL|PENDING)' "$EVID/check_goldens.stdout") FAIL/PENDING"
    echo "check       : exit $rc_check, $(tail -1 "$EVID/figures_check.stdout")"
    echo "pngs        : $(find "$EVID/results/figures" -name '*.png' -size +1k | wc -l) under $EVID/results/figures"
    echo "inputs      : $outside manifest inputs outside the bundle"
  } | tee -a "$EVID/tier_a.txt"
  [ $rc_all -eq 0 ] && [ $rc_gold -eq 0 ] && [ $rc_check -eq 0 ] && [ "$outside" = 0 ] || die "tier A failed; see $EVID"
  python -c "import sys; sys.exit($wall > $LIMIT_S)" || die "figures all took ${wall}s > ${LIMIT_S}s"
}

cmd_cleanup() {
  rm -rf "$EVID/clone"
  echo "removed the clone; evidence kept: $EVID ($(find "$EVID" -type f | wc -l) files)"
}

case "${1:-}" in
  doctor) shift; cmd_doctor "$@" ;;
  fig) shift; cmd_fig "$@" ;;
  bundle) shift; cmd_bundle "$@" ;;
  tier-a) shift; cmd_tier_a "$@" ;;
  cleanup) shift; cmd_cleanup "$@" ;;
  *) sed -n 2,13p "$0"; exit 2 ;;
esac
