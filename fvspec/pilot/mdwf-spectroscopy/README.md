# mdwf-spectroscopy (fvspec project)

The fvspec pilot project for the MDWF pi-pi spectroscopy. Authored files
(`project.toml`, `inputs/`, `configs/`, `specs/`, `profiles/`, `historical/`,
`scripts/`) are versioned in the PyCALQ repo under
`fvspec/pilot/mdwf-spectroscopy/` (branch `fvspec-pilot`). `runs/`, `plans/`,
`gates/` and `logs/` are generated here.

The archived study (`projects/mdwf/analysis/a12m375`) and the data directory
(`corr_data/pi-pi-MDWF/a12m375`) are read-only inputs; nothing here writes to
them.

Runs (2026-12-15, job 1933220): `retained20-r1` and `retained20-r1-repeat`
(a12m375 retained20 rotation). Gate report:
`gates/rotation-retained20-retained20-r1.json` (passed). Full handoff:
PyCALQ `docs/fvspec-milestone1-handoff.md`.

```bash
cd /latticeQCD/raid3/jmeneghini/spectrum_analysis/projects/mdwf/fvspec-spectroscopy
sbatch --parsable -p green scripts/rotate.sbatch LABEL ernest-green   # plan, run, validate, repeat, gate
srun -p green -c 1 --mem=2G -t 00:10:00 scripts/reopen.sh LABEL         # reopen in fresh processes
```

Jobs set `PYTHONPATH` to the sigmondsamplings `slat-correlator-exports`
worktree and `PyCALQ/fvspec/src`; `lqcd-ernest` itself is unchanged.
