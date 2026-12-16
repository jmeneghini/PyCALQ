#!/bin/bash
# Reopen a published run in fresh processes: identities + validation from files only.
set -euo pipefail
source /home/jmeneghini/miniconda3/etc/profile.d/conda.sh
set +u; conda activate lqcd-ernest; set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=/home/jmeneghini/code/lqcd/worktrees/sigmondsamplings-slat-exports:/home/jmeneghini/code/lqcd/PyCALQ/fvspec/src
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
python -m fvspec --json show "$1" > "gates/reopen-$1-$SLURM_JOB_ID.show.json"
python -m fvspec --json validate "$1" > "gates/reopen-$1-$SLURM_JOB_ID.validate.json"
python - "$1" "$SLURM_JOB_ID" <<'PY'
import json, sys
label, job = sys.argv[1:]
show = json.load(open(f"gates/reopen-{label}-{job}.show.json"))
val = json.load(open(f"gates/reopen-{label}-{job}.validate.json"))
gate = json.load(open(f"gates/rotation-retained20-{label}.json"))
same = all(show[k] == v for k, v in gate["identities"].items())
print(json.dumps({"validate_passed": val["passed"], "identities_equal_to_gate_job": same,
                  "attempts": show["attempts"], "pivot_id": show["pivot_id"]}, indent=1))
PY
