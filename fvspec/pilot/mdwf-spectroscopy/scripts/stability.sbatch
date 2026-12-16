#!/bin/bash
# Plan step 5 stability diagnostics for a12m375 retained20 (see the handoff).
# Submit from the project root, one phase per job:
#   sbatch --parsable -p green scripts/stability.sbatch rotate-a PROFILE   # td8, td9, td10/tN5
#   sbatch --parsable -p green scripts/stability.sbatch rotate-b PROFILE   # td10/tN4, td12 x2
#   sbatch --parsable -p green scripts/stability.sbatch match PROFILE      # s5-matching
#   sbatch --parsable -p green scripts/stability.sbatch fits PROFILE       # candidate + tmax scans
#   sbatch --parsable -p green scripts/stability.sbatch compare PROFILE    # s5-stability + gate
#   sbatch --parsable -p green scripts/stability.sbatch gate PROFILE       # gate only (published s5-stability)
# Every failure propagates (set -e; the gate exits 1 on any failed check).
# Partition: the #SBATCH default below is green. Choose another without editing
# the script: `sbatch -p green ...` or `SBATCH_PARTITION=green sbatch ...` (both
# override #SBATCH directives; resource limits stay as written).
#SBATCH --job-name=fvspec-stability
#SBATCH --partition=green
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/jobs/%x-%j.out
set -euo pipefail
PHASE=${1:?phase}; PROFILE=${2:?profile}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
source /home/jmeneghini/miniconda3/etc/profile.d/conda.sh
set +u; conda activate lqcd-ernest; set -u
SS_SRC=${SS_SRC:?set SS_SRC}
FVSPEC_SRC=${FVSPEC_SRC:?set FVSPEC_SRC}
REF=${REF:-reference/stability-retained20}
export PYTHONPATH=$SS_SRC:$FVSPEC_SRC
echo "job $SLURM_JOB_ID phase $PHASE on $(hostname) in $PWD at $(date -Is)"
git -C "$FVSPEC_SRC" rev-parse HEAD; git -C "$FVSPEC_SRC" status --porcelain
git -C "$SS_SRC" rev-parse HEAD; git -C "$SS_SRC" status --porcelain
python -c "import slat, sigmondsamplings, fvspec, scipy, numpy; [print(m.__name__, m.__file__) for m in (slat, sigmondsamplings, fvspec, scipy, numpy)]"
fv() { /usr/bin/time -v python -m fvspec "$@" 2> >(grep -E "Maximum resident|Elapsed|fvspec: error" >&2); }
echo "choices/full.toml $(sha256sum choices/full.toml)"

rotate() {  # LABEL SPEC
  fv plan "specs/$2.toml" --through rotate --label "$1" --out "plans/$1.json"
  fv run --plan "plans/$1.json" --profile "$PROFILE"
  fv validate "$1"
}
rotate_alarm() {  # LABEL SPEC: the archive records a negative-eigenvalue alarm here
  fv plan "specs/$2.toml" --through rotate --label "$1" --out "plans/$1.json"
  if python -m fvspec run --plan "plans/$1.json" --profile "$PROFILE"; then
    echo "UNEXPECTED: $1 published; the archive failed on the alarm" >&2; exit 1
  fi
  python - "$1" <<'PY'
import sys
from fvspec import Project
run = Project(".").run(sys.argv[1])
(a,) = run.attempts()
o = a["outcome"]
print("recorded:", run.run_id, a["id"], o["status"], o.get("error"))
assert o["status"] == "failed" and "below alarm" in o.get("error", ""), o
PY
}
scan() {  # LABEL SPEC ROTATION
  fv plan "specs/$2.toml" --through scan --rotation "$3" --label "$1" --out "plans/$1.json"
  fv run --plan "plans/$1.json" --profile "$PROFILE"
  fv validate "$1"
}
comparison() {  # LABEL
  fv plan "configs/compare/$1.toml" --through compare --label "$1" --out "plans/$1.json"
  fv run --plan "plans/$1.json" --profile "$PROFILE"
  fv validate "$1"
  python -m fvspec stability "$1"
}

case "$PHASE" in
  rotate-a)
    rotate s5-td8-tn4 a12m375-retained20-td8-tn4
    rotate s5-td9-tn4 a12m375-retained20-td9-tn4
    rotate s5-td10-tn5 a12m375-retained20-td10-tn5 ;;
  rotate-b)
    rotate s5-td10-tn4 a12m375-retained20-td10-tn4
    rotate_alarm s5-td12-tn6 a12m375-retained20-td12-tn6
    rotate_alarm s5-td12-tn4 a12m375-retained20-td12-tn4 ;;
  match)
    comparison s5-matching ;;
  fits)
    python scripts/make_stability_fit_specs.py s5-matching
    for s in td8-tn4 td9-tn4 td10-tn5 td10-tn4; do
      scan "s5-fits-$s" "a12m375-retained20-fits-$s" "s5-$s"
    done
    scan s5-tmax-ext a12m375-retained20-tmax-ext retained20-r1 ;;
  compare|gate)
    [ "$PHASE" = gate ] || comparison s5-stability
    SHA=$(cat gates/s5-choices-full.sha256)
    python scripts/check_stability_gate.py s5-stability --reference "$REF" \
      --choices-sha256 "$SHA" --out gates/stability-s5.json
    if python scripts/check_stability_gate.py s5-stability --reference "$REF" --perturb \
        --out gates/stability-s5-negative-control.json > /dev/null; then
      echo "negative control passed: the gate does not detect a 1e-6 change" >&2; exit 1
    fi
    echo "negative control failed as required" ;;
  *) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
echo "finished $(date -Is)"
