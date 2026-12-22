# AGENTS.md for StructureZyme

## What this project is

StructureZyme is an enzyme structure/function prediction pipeline: it predicts
enzyme structures (Chai / Boltz), optionally docks substrates (Vina), and
filters the resulting poses with geometric and structural criteria (RMSD,
fpocket, SASA, PLIP, PLACER, esterase/nucleophile filters) to prioritize
enzyme variants for experiments. It is a Python package driven by a YAML
config + `structurezyme` CLI backed by a modular, checkpointed, resumable
runner.

Owner: Luca Herrmann (lherrmann)

## Folder layout

- `structurezyme/` — package code (steps, step runners, CLI, registry, hosts.yml, sbatch template)
- `tests/` — pytest suite
- `tools/` — Slurm sbatch scaffolds and GPU smoke scripts (`tools/test_pipeline.py` is also collected by the command below)
- `docs/` — user, configuration, and API documentation
- `benchmarking/`, `examples/` — historical scripts and examples (see their READMEs)

## Environment

- Shared lab env on the AITHYRA cluster (use this; no local build needed):
  `conda activate /mnt/labs/data/mora/software/structurezyme-0.1.0/env`
- Building your own: `conda env create -f environment.yml`, then
  `pip install --no-deps chai_lab==0.6.1 && pip install -e .`
- Full test suite:
  `/mnt/labs/data/mora/software/structurezyme-0.1.0/env/bin/python -m pytest -q tests/ tools/test_pipeline.py`
  (in an activated env, `python -m pytest -q tests/ tools/test_pipeline.py`)

## Shared tools and models this project uses

- Boltz cache/weights: `/mnt/labs/data/mora/models/boltz/2.2.1`
- Squidly weights: `/mnt/labs/data/mora/models/squidly/0.1.0/models`
- Chai inference assets: `/mnt/labs/data/mora/models/chai/0.6.1`
  (exported as `CHAI_DOWNLOADS_DIR` by the `chai` step via
  `paths.chai_downloads_dir`, before `chai_lab` is imported).
  `structurezyme/utils/chai_compat.py` rebinds the env var for
  already-imported `chai_lab` modules and patches
  `RefConformerGenerator.generate` for `rdkit>=2024.09`
  (see `docs/known-issues.md`).
- PLACER env (subprocess, py3.10): `/mnt/labs/data/mora/software/PLACER/env`
- RosettaFastRelax env (subprocess, py3.12):
  `/mnt/labs/data/mora/software/RosettaFastRelax/env`

These are filled in automatically by the `default` host profile
(`structurezyme/hosts.yml`) when running with `--host default`; run outputs
default to `/netscratch/${USER}/structurezyme_runs` (shared NFS scratch,
visible from `login01` and all GPU nodes, so runs are resumable across
nodes). Job `TMPDIR` stays on node-local `/scratch/${USER}/tmp/<job_id>`.

## How to run and test

- Tests: `python -m pytest -q tests/ tools/test_pipeline.py`
- Full run: `structurezyme run --config run.yml --host default`
- Slurm: `structurezyme submit --config run.yml --dry-run` (prints the
  script), or submit the scaffolds under `tools/` (e.g.
  `sbatch tools/smoke/run_phase_c_smoke.sbatch`). Do not submit jobs from an
  agent session — write the `sbatch` command and let the user run it.

## Project-specific rules

- GPU jobs must name the card type: `--gres=gpu:rtx6000:1`. The AITHYRA
  `gpu`/`spot` partitions reject a bare `--gres=gpu:1`.
- Never write temp data to node-local `/tmp`. The sbatch scripts and the
  rendered submit template use a job-scoped
  `/scratch/${USER}/tmp/${SLURM_JOB_ID}` `TMPDIR` with a cleanup trap; for
  local work `export TMPDIR=/scratch/$USER/tmp`.
- Keep `runtime.num_threads: 1` in run configs. The external enzymetk
  Boltz/Chai steps `np.array_split` the frame across threads and reassign
  per-pose outputs by position; more threads either crash or corrupt cells.
- The `vina` CLI binary is separate from the `vina` Python package and must be
  on `$PATH` (already true in the shared env).
- `fastrelax` and `placer` are disabled by default and shell out to the
  external envs listed above.
- `environment.yml` pins `openmm==8.3.1` — do not let pip downgrade it (see
  `docs/known-issues.md`).
