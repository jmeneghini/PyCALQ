#!/bin/bash
# MDWF a12m375 ROT 0 forward two-exponential fits through fvspec, from the
# published rotated samplings of a rotate run, plus a reviewed choice and the
# "MDWF fit and review" gate. Submit from the project root:
#   sbatch --parsable [-p green] scripts/scan.sbatch ROTATION TAG PROFILE
# Plans scans "TAG-early3" (three seeds, [5,14]) and "TAG-primary" (five
# seeds, [3,14] and [5,14]); writes choices/TAG.toml.
# Partition: the #SBATCH default below is blue. Choose another without editing
# the script: `sbatch -p green ...` or `SBATCH_PARTITION=green sbatch ...` (both
# override #SBATCH directives; resource limits stay as written).
#SBATCH --job-name=fvspec-scan
#SBATCH --partition=blue
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/jobs/%x-%j.out
set -euo pipefail
ROTATION=${1:?rotation run}; TAG=${2:?tag}; PROFILE=${3:?profile}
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
for kind in early3 primary; do
  spec=specs/a12m375-retained20.toml
  [ "$kind" = early3 ] && spec=specs/a12m375-retained20-early3.toml
  fv plan "$spec" --through scan --rotation "$ROTATION" --label "$TAG-$kind" \
    --out "plans/$TAG-$kind.json"
  fv run --plan "plans/$TAG-$kind.json" --profile "$PROFILE"
  fv validate "$TAG-$kind"
  fv fits "$TAG-$kind"
done
fv choose "$TAG-early3" rot0-forward2-5-14 --name "$TAG" --reviewer "fvspec-pilot gate" \
  --status provisional \
  --rationale "Reproduction of the archived early_m0_forward2_5_14 fit; gate check, not a physics review"
fv choice show "$TAG"
/usr/bin/time -v python scripts/check_fit_gate.py "$TAG-early3" "$TAG-primary" "$TAG" \
  --out "gates/fit-rot0-$TAG.json" 2> >(grep -E "Maximum resident|Elapsed" >&2)
echo "finished $(date -Is)"
