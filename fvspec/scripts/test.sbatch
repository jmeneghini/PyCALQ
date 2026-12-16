#!/bin/bash
# fvspec fixture tests on Ernest. Submit from the PyCALQ checkout:
#   sbatch --parsable fvspec/scripts/test.sbatch
# SS_SRC selects the sigmondsamplings tree that provides slat (default: the
# slat-correlator-exports worktree).
#SBATCH --job-name=fvspec-tests
#SBATCH --partition=blue
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/home/jmeneghini/code/lqcd/worktrees/logs/%x-%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
source /home/jmeneghini/miniconda3/etc/profile.d/conda.sh
set +u; conda activate lqcd-ernest; set -u
SS_SRC=${SS_SRC:-/home/jmeneghini/code/lqcd/worktrees/sigmondsamplings-slat-exports}
FVSPEC=${FVSPEC:-/home/jmeneghini/code/lqcd/PyCALQ/fvspec}
export PYTHONPATH=$SS_SRC:$FVSPEC/src
cd "$FVSPEC"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
git rev-parse HEAD; git status --porcelain
git -C "$SS_SRC" rev-parse HEAD; git -C "$SS_SRC" status --porcelain
python -c "import slat.correlators, fvspec; print(slat.correlators.__file__, fvspec.__file__)"
srun python -m pytest -q -p no:cacheprovider "$@"
echo "finished $(date -Is)"
