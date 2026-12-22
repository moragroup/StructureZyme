# FMO18 run scaffold

Full-pipeline run over 18 flavin-dependent monooxygenase sequences with an
indole substrate and FAD cofactor.

- `make_input_fmo18.py` / `structurezyme_fmo18_sequences.py` / `input_fmo18.pkl`
  — build and hold the 18-row input frame.
- `run_fmo18.yml` — all-15-modules run config (paths filled by the `default`
  host profile; `output_root` overridden to `/mnt/labs/data/mora` so the run
  lands under `/mnt/labs/data/mora/Luca/fmo-fad-01`).
- `run_fmo18.sbatch` — Slurm launch script (`--gres=gpu:rtx6000:1`; job-scoped
  scratch `TMPDIR` with cleanup trap).
- `submit_fmo18.sbatch` — resume/refresh script that re-runs only the steps
  from `fpocket` onward against existing Aug-7 checkpoints.

Submit from the repo root:

```bash
sbatch tools/fmo18/run_fmo18.sbatch
```

Prereqs are identical to `tools/gpu_run/CHECKLIST.md` (shared env
`/mnt/labs/data/mora/software/structurezyme-0.1.0/env`, model weights under
`/mnt/labs/data/mora/models/`).
