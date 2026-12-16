#!/bin/bash
# MDWF a12m375 retained20 rotation through fvspec, plus a repeat run and the
# section 8 Gate 2 comparison. Submit from the project root:
#   sbatch --parsable [-p green] scripts/rotate.sbatch LABEL PROFILE
# Partition: the #SBATCH default below is blue. Choose another without editing
# the script: `sbatch -p green ...` or `SBATCH_PARTITION=green sbatch ...` (both
# override #SBATCH directives; resource limits stay as written).
#SBATCH --job-name=fvspec-rotate
#SBATCH --partition=blue
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/jobs/%x-%j.out
set -euo pipefail
LABEL=${1:?label}; PROFILE=${2:?profile}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
source /home/jmeneghini/miniconda3/etc/profile.d/conda.sh
set +u; conda activate lqcd-ernest; set -u
SS_SRC=${SS_SRC:-/home/jmeneghini/code/lqcd/worktrees/sigmondsamplings-slat-exports}
FVSPEC_SRC=${FVSPEC_SRC:-/home/jmeneghini/code/lqcd/PyCALQ/fvspec/src}
export PYTHONPATH=$SS_SRC:$FVSPEC_SRC
echo "job $SLURM_JOB_ID on $(hostname) in $PWD at $(date -Is)"
git -C "$FVSPEC_SRC" rev-parse HEAD; git -C "$FVSPEC_SRC" status --porcelain
git -C "$SS_SRC" rev-parse HEAD; git -C "$SS_SRC" status --porcelain
fv() { /usr/bin/time -v python -m fvspec "$@" 2> >(grep -E "Maximum resident|Elapsed" >&2); }
fv project check
fv plan specs/a12m375-retained20.toml --through rotate --label "$LABEL" --out "plans/$LABEL.json"
fv run --plan "plans/$LABEL.json" --profile "$PROFILE"
fv validate "$LABEL"
fv plan specs/a12m375-retained20.toml --through rotate --label "$LABEL-repeat" --out "plans/$LABEL-repeat.json"
fv run --plan "plans/$LABEL-repeat.json" --profile "$PROFILE"
fv validate "$LABEL-repeat"
/usr/bin/time -v python scripts/check_rotation_gate.py "$LABEL" --repeat "$LABEL-repeat" \
  --out "gates/rotation-retained20-$LABEL.json" 2> >(grep -E "Maximum resident|Elapsed" >&2)
echo "finished $(date -Is)"
