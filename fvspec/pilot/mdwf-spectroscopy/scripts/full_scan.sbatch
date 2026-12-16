#!/bin/bash
# MDWF a12m375 full retained20 two-exponential scan through fvspec (gates 3-4).
# Two jobs, submitted from the project root:
#   J1=$(sbatch --parsable -p green scripts/full_scan.sbatch early ROTATION PROFILE)
#   sbatch --parsable -p green --dependency=afterok:$J1 scripts/full_scan.sbatch primary ROTATION PROFILE
# "early" publishes the early-grid scan "full-early" (the reuse source named in
# specs/a12m375-retained20.toml). "primary" publishes "full-primary", imports the
# archived selection as choices/full.toml (+ full-ambiguity.toml), exports
# exports/full-spectrum/, then runs the gate and the read-only kbfit load check.
# Partition: the #SBATCH default below is blue. Choose another without editing
# the script: `sbatch -p green ...` or `SBATCH_PARTITION=green sbatch ...` (both
# override #SBATCH directives; resource limits stay as written).
#SBATCH --job-name=fvspec-full
#SBATCH --partition=blue
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/jobs/%x-%j.out
set -euo pipefail
MODE=${1:?early|primary}; ROTATION=${2:?rotation run}; PROFILE=${3:?profile}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
source /home/jmeneghini/miniconda3/etc/profile.d/conda.sh
set +u; conda activate lqcd-ernest; set -u
SS_SRC=${SS_SRC:-/home/jmeneghini/code/lqcd/worktrees/sigmondsamplings-slat-exports}
FVSPEC_SRC=${FVSPEC_SRC:-/home/jmeneghini/code/lqcd/PyCALQ/fvspec/src}
export PYTHONPATH=$SS_SRC:$FVSPEC_SRC
echo "job $SLURM_JOB_ID mode $MODE on $(hostname) in $PWD at $(date -Is)"
git -C "$FVSPEC_SRC" rev-parse HEAD; git -C "$FVSPEC_SRC" status --porcelain
git -C "$SS_SRC" rev-parse HEAD; git -C "$SS_SRC" status --porcelain
fv() { /usr/bin/time -v python -m fvspec "$@" 2> >(grep -E "Maximum resident|Elapsed" >&2); }
py() { /usr/bin/time -v python "$@" 2> >(grep -E "Maximum resident|Elapsed" >&2); }
fv project check > /dev/null
if [ "$MODE" = early ]; then
  fv plan specs/a12m375-retained20-early-grid.toml --through scan --rotation "$ROTATION" \
    --label full-early --out plans/full-early.json > /dev/null
  fv run --plan plans/full-early.json --profile "$PROFILE"
  fv validate full-early | tail -3
  fv fits full-early | awk '{print $2}' | sort | uniq -c
else
  fv plan specs/a12m375-retained20.toml --through scan --rotation "$ROTATION" \
    --label full-primary --out plans/full-primary.json > /dev/null
  fv run --plan plans/full-primary.json --profile "$PROFILE"
  fv validate full-primary | tail -3
  fv fits full-primary | awk '{print $2}' | sort | uniq -c
  py scripts/import_archived_selection.py full-primary full
  fv choice show full > /dev/null && echo "choices/full.toml reloads"
  fv export full --label full-spectrum --profile "$PROFILE"
  py scripts/check_primary_gate.py full-early full-primary full full-spectrum \
    --out gates/primary-full.json || echo "GATE FAILED"
  py scripts/check_kbfit_load.py exports/full-spectrum --out gates/kbfit-load-full.json \
    || echo "KBFIT LOAD CHECK FAILED"
fi
echo "finished $(date -Is)"
