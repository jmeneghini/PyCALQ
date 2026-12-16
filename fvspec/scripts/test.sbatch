#!/bin/bash
# fvspec fixture tests on Ernest. Submit from the PyCALQ checkout:
#   sbatch --parsable [-p green] fvspec/scripts/test.sbatch [pytest args]
# Without pytest args the full suite runs as two parallel shards (2 CPUs).
# SS_SRC selects the sigmondsamplings tree that provides slat (default: the
# slat-correlator-exports worktree).
# Partition: the #SBATCH default below is blue. Choose another without editing
# the script: `sbatch -p green ...` or `SBATCH_PARTITION=green sbatch ...` (both
# override #SBATCH directives; resource limits stay as written).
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
python -c "import slat, sigmondsamplings, fvspec; print('slat', slat.__file__); print('sigmondsamplings', sigmondsamplings.__file__); print('fvspec', fvspec.__file__)"
PYTEST=(python -m pytest -q -p no:cacheprovider)
if [ $# -gt 0 ] || [ "${SLURM_CPUS_PER_TASK:-1}" -lt 2 ]; then
  srun "${PYTEST[@]}" "$@"
else
  # Full suite: two file shards in parallel, one CPU each (pytest-xdist is not in
  # lqcd-ernest), balanced by measured time (jobs 1934280, 1934290).
  A=(tests/test_scan.py tests/test_choices.py tests/test_run.py)
  logs=$(mktemp -d)
  srun --exact -n1 -c1 --mem=1900M "${PYTEST[@]}" "${A[@]}" > "$logs/a.log" 2>&1 & pa=$!
  srun --exact -n1 -c1 --mem=1900M "${PYTEST[@]}" tests --ignore=tests/test_scan.py \
    --ignore=tests/test_choices.py --ignore=tests/test_run.py > "$logs/b.log" 2>&1 & pb=$!
  status=0
  wait $pa || status=$?
  wait $pb || status=$?
  for shard in a b; do echo "== shard $shard"; cat "$logs/$shard.log"; done
  rm -rf "$logs"
  [ "$status" -eq 0 ] || exit "$status"
fi
echo "finished $(date -Is)"
