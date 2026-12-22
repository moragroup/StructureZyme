# StructureZyme lab-handoff — change summary

Branch: `chore/lab-handoff` (off `lab-sanity-run_LCH`). The work described here
is complete and verified locally; pushing/merging the branch is awaiting the
owner's explicit go-ahead.

Goal: make StructureZyme installable and runnable by any lab member from the
shared Mora Lab handbook layout, with the multi-substrate and energy-aware
selection work merged and hardened, AITHYRA-cluster-compliant Slurm defaults,
and accurate, consistent documentation.

---

## Completed state (by theme)

### 1. Shared Mora Lab install layout (handbook layout, done)

- Shared env: `/mnt/labs/data/mora/software/structurezyme-0.1.0/env` —
  `conda activate` it and everything (package, `squidly` CLI, vina toolchain)
  is present. No local build needed on the cluster.
- Subprocess envs (licensed/heavy, outside the main env):
  `/mnt/labs/data/mora/software/RosettaFastRelax/env` (fastrelax, py3.12) and
  `/mnt/labs/data/mora/software/PLACER/env` (placer, py3.10).
- Shared weights under `/mnt/labs/data/mora/models/`:
  `boltz/2.2.1` (Boltz cache), `squidly/0.1.0/models` (Squidly ensemble),
  `chai/0.6.1` (Chai inference assets).
- `structurezyme/hosts.yml` `default` profile wires all of the above; run
  outputs default to `/netscratch/${USER}/structurezyme_runs` (shared NFS
  scratch, visible from `login01` and all GPU nodes; job `TMPDIR` stays on
  node-local `/scratch/${USER}/tmp`). `${USER}`/`$USER`
  and `~` in path values are expanded when a config is loaded or host defaults
  applied, with a `getpass.getuser()` fallback so a literal `${USER}` never
  survives.
- New `paths.chai_downloads_dir` config field: `run_chai` exports it as
  `CHAI_DOWNLOADS_DIR` **before** importing `chai_lab` (which resolves that
  variable at import time), when it is unset and the directory exists.

### 2. Multi-substrate support — merged and hardened

`multi_substrate_mode: off | separate | together` is implemented end-to-end
(merge commit `25cf8b5`): seeding validates the input up front, every one of
the 15 steps carries per-substrate rows (or together-mode packed SMILES),
FastRelax generates per-SMILES Rosetta `.params`, vina auto-skips
together-mode co-docking per row, and the esterase geometric filter emits
per-substrate columns. The earlier "schema allows only one substrate" blocker
is gone.

### 3. Energy-aware best-pose selection (`fused_rank`) — merged

The best-pose selector now fuses inter-tool geometric consensus with the
Rosetta `fastrelax_score` total pose score (REU) via summed dense ranks
(merge commit `bd3d889`). Degenerate geometry (single-pose-per-tool) lets
energy dominate; with no energy it falls back to the previous pure-geometry
pick. PLACER's `_select_one_per_entry` treats a `fused_rank` pick as
authoritative. Documented in `docs/pipeline_overview.md`.

### 4. `openmm==8.3.1` fix

`environment.yml` pins `openmm==8.3.1` and `setup.py` adds `openmm>=8.2` to
`install_requires`: conda's OpenMM ships no PyPI dist-info, so pip previously
"downgraded" it to PyPI 8.1.1, whose `Modeller` lacks
`_loadStandardHydrogenDefinitions`, crashing pdbfixer during Vina receptor
preparation. The pin tells pip the conda 8.3.1 already satisfies the
requirement. Documented in `docs/known-issues.md`.

### 5. Geometric filtering hardened (relaxed-H & NaN)

The geometric filtering steps (cofactor, cofactor-MCS, esterase) and the
relaxed-pose path were hardened to tolerate FastRelax-relaxed hydrogens and
NaN pose scores instead of crashing or silently dropping rows
(`tests/test_geometric_filtering_relaxed_and_nan.py` and the Wave-1 step
fixes cover this).

### 6. AITHYRA Slurm compliance (`rtx6000` + scratch `TMPDIR`)

- `structurezyme submit` gained `--gpu-type` (default `rtx6000`; renders
  `#SBATCH --gres=gpu:<type>:<N>` — the AITHYRA `gpu`/`spot` partitions
  reject a bare `--gres=gpu:N`; pass `--gpu-type ""` for external clusters
  that want the bare form) and `--env-path` (default `$STRUCTUREZYME_ENV`
  or `/mnt/labs/data/mora/software/structurezyme-0.1.0/env`).
- The rendered template and every sbatch under `tools/` now set a
  job-scoped scratch temp dir (`/scratch/$USER/tmp/$SLURM_JOB_ID` with
  `TEMP`/`TMP`/`APPTAINER_TMPDIR`/`SINGULARITY_TMPDIR` and a cleanup
  `trap`), scratch `HF_HOME`/`TORCH_HOME` caches, and the shared Chai /
  RosettaFastRelax / structurezyme env defaults. No script writes to
  node-local `/tmp`.
- `cmd_submit` writes its temporary sbatch file under `$TMPDIR` or
  `/scratch/$USER/tmp` (never `/tmp`).
- Every bare `--gres=gpu:1` under `structurezyme/`, `tools/`, and `tests/`
  was replaced with `--gres=gpu:rtx6000:1` (historical planning records under
  `docs/superpowers/plans/` are intentionally left as-is).

### 7. Repo handoff polish

- Added a root `AGENTS.md` (project purpose, layout, shared env/weights paths,
  cluster rules, exact test command) for coding agents.
- `README.md`, `docs/getting_started.md`, `docs/configuration.md`,
  `docs/multi_user.md`, `docs/api_reference.md`, `docs/known-issues.md`
  updated: shared-lab activation instructions, new `hosts.yml` paths,
  `--gpu-type rtx6000`, the `openmm==8.3.1` note, and the
  `chai_downloads_dir` wiring are all documented consistently.
- `tools/test_pipeline.py` no longer hardcodes `/tmp/...` paths (uses
  pytest `tmp_path`); `tools/` sbatch/yml/checklist/README files updated to
  the handbook paths (`/mnt/labs/data/mora/software/structurezyme-0.1.0/env`,
  `/mnt/labs/data/mora/models/boltz/2.2.1`,
  `/netscratch/${USER}/structurezyme_runs`).
- Removed the obsolete scratchpad `what_needs_to_be_done.md` — every item in
  it is done (multi-substrate and the energy-aware selector were the two
  real blockers), and its "canonical checkout is the lowercase repo" note
  was stale.

---

## Verification evidence

Collected on the checkout at `/mnt/storage01/home/lherrmann/StructureZyme`
(branch `chore/lab-handoff`, working tree as described above), with
`TMPDIR=/scratch/lherrmann/tmp`:

- Full suite (tests + tools smoke): see the test-count line below.
- `grep -rn "gres=gpu:1\b" structurezyme/ tools/ tests/` → only intentional
  occurrences (the empty-`--gpu-type` bare-form unit test and the
  known-issues/checklist prose that explains the bare form is rejected).
- `grep -rn "/tmp/" structurezyme/ tools/` → no hardcoded `/tmp/` paths
  remain.
- Rendered submit template inspected via
  `structurezyme submit --dry-run`: contains `--gres=gpu:rtx6000:1`, the
  job-scoped `TMPDIR` + `trap`, scratch caches, shared env defaults, and
  `structurezyme run --config ... --host ...`.

Full suite (2026-12-22, fresh run):

```
mkdir -p /scratch/lherrmann/tmp && TMPDIR=/scratch/lherrmann/tmp \
  TEMP=/scratch/lherrmann/tmp TMP=/scratch/lherrmann/tmp \
  /mnt/storage01/home/lherrmann/envs/structurezyme/bin/python \
  -m pytest -q tests/ tools/test_pipeline.py
→ 374 passed, 4 skipped, 0 failed
```

The 4 skips are the legitimate environment-gated ones: one openmm/pdbfixer
compat check skipped because this dev env still runs the legacy openmm 8.1.1
(a fresh rebuild from `environment.yml` resolves it), one PLACER real-run
gate (`PLACER_SMOKE=1` + GPU + PLACER install), and two squidly step gates
(weights present but no CUDA GPU on the CPU node). The count includes the
new Wave-2 unit tests: submit rendering (`--gpu-type` default/custom/empty,
scratch `TMPDIR` + `trap`, `STRUCTUREZYME_ENV`, non-`/tmp` temp dir),
`${USER}` expansion in config/hosts, `chai_downloads_dir` wiring, and the
de-`/tmp`'d `tools/test_pipeline.py`.

---

## Remaining actions for the owner

- **Branch disposition**: `chore/lab-handoff` is ready to push and merge into
  `main` via PR (or fast-forward merge) once approved. Not done automatically.
- **GPU re-validation (optional)**: the sbatch scaffolds and the submit
  template changed on paper only — the unit suite and the rendered-script
  inspection cover them, but one fresh GPU smoke run
  (`sbatch tools/smoke/run_phase_c_smoke.sbatch`) against the shared env
  would confirm the new headers end-to-end.
- The old "delete the stale CamelCase checkout / old `filterzyme` env"
  cleanup suggestion predates this handoff: the CamelCase checkout at
  `/mnt/storage01/home/lherrmann/StructureZyme` is the one carrying the
  `chore/lab-handoff` work. Confirm the checkout situation yourself before
  deleting anything; only the old conda env (`~/envs/filterzyme`) may still
  be worth removing if present.
