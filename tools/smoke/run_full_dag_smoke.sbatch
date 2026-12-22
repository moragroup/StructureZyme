#!/bin/bash
#SBATCH --job-name=sz_fulldag_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Full-DAG GPU smoke: all 15 steps incl. fastrelax (subprocess -> RosettaFastRelax
# venv) and placer, against the FRESH handoff env. Works from any submit dir
# (repo root, ~, absolute path):
#   mkdir -p smoke_logs
#   sbatch --output="$PWD/smoke_logs/%x_%j.out" --error="$PWD/smoke_logs/%x_%j.err" \
#          /mnt/storage01/home/lherrmann/StructureZyme/tools/smoke/run_full_dag_smoke.sbatch
# Logs MUST be on shared storage; the override above puts them under $PWD.
set -euo pipefail

export TMPDIR="/scratch/${USER}/tmp/${SLURM_JOB_ID}"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export APPTAINER_TMPDIR="${TMPDIR}"
export SINGULARITY_TMPDIR="${TMPDIR}"
mkdir -p "${TMPDIR}"
trap 'rm -rf "${TMPDIR}"' EXIT

export HF_HOME="${HF_HOME:-/scratch/${USER}/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/.cache/torch}"
mkdir -p "${HF_HOME}" "${TORCH_HOME}"
export DISABLE_PANDERA_IMPORT_WARNING=True
if [ -d "/mnt/labs/data/mora/models/chai/0.6.1" ]; then
    export CHAI_DOWNLOADS_DIR="${CHAI_DOWNLOADS_DIR:-/mnt/labs/data/mora/models/chai/0.6.1}"
fi

STRUCTUREZYME_ENV="${STRUCTUREZYME_ENV:-/mnt/labs/data/mora/software/structurezyme-0.1.0/env}"
FASTRELAX_ENV="${FASTRELAX_ENV:-/mnt/labs/data/mora/software/RosettaFastRelax/env}"
export FASTRELAX_ENV
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$STRUCTUREZYME_ENV"
elif [ -f "/mnt/nfs/vol8t/software/software/miniforge/25.9.1/etc/profile.d/conda.sh" ]; then
    source "/mnt/nfs/vol8t/software/software/miniforge/25.9.1/etc/profile.d/conda.sh"
    conda activate "$STRUCTUREZYME_ENV"
fi
export PATH="${STRUCTUREZYME_ENV}/bin:${PATH}"

if [ -n "${STRUCTUREZYME_REPO:-}" ] && [ -f "${STRUCTUREZYME_REPO}/structurezyme/__init__.py" ]; then
    REPO_ROOT="${STRUCTUREZYME_REPO}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/structurezyme/__init__.py" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
elif [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol >/dev/null 2>&1; then
    _SCRIPT_PATH="$(scontrol show job "${SLURM_JOB_ID}" | sed -n 's/.*Command=\([^ ]*\).*/\1/p' | head -n1)"
    REPO_ROOT="$(cd "$(dirname "${_SCRIPT_PATH}")/../.." && pwd)"
else
    REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
fi
cd "$REPO_ROOT"

echo "host=$(hostname) repo_root=$REPO_ROOT python=$(which python) fastrelax_env=$FASTRELAX_ENV"
nvidia-smi | head -20 || true

# Use a UNIQUE run_id per smoke so we always execute all 15 steps freshly into
# an empty run dir. Reusing a fixed run_id (e.g. gpu-allmodules-01) makes the
# runner skip every step whose checkpoint already exists (SKIPPED_CHECKPOINT) --
# that would validate STALE artifacts instead of a real run, and stale pickles
# written by a different numpy (>=2.0) can't even be read by this env's numpy
# 1.26.x. A fresh run_id avoids both. We derive it from the SLURM job id.
RUN_ID="smoke-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
OUTPUT_ROOT="/netscratch/${USER}/structurezyme_runs"
RUN_USER="${USER}"
RUN_DIR="${OUTPUT_ROOT}/${RUN_USER}/${RUN_ID}"
INPUT_PKL="${RUN_DIR}.input.pkl"
echo "run_id=$RUN_ID run_dir=$RUN_DIR"

# Materialize a config override on shared storage with the unique run_id.
# The input pickle is generated next to the run dir so the smoke job never
# writes inside the git repository.
mkdir -p "$(dirname "$RUN_DIR")"
SMOKE_CFG="${RUN_DIR}.run.yml"
python - "$RUN_ID" "$RUN_USER" "$SMOKE_CFG" "$INPUT_PKL" <<'PY'
import sys, yaml
run_id, run_user, out_cfg, input_pkl = sys.argv[1:5]
with open("tools/gpu_run/run.yml") as fh:
    cfg = yaml.safe_load(fh)
cfg.setdefault("runtime", {})["run_id"] = run_id
cfg.setdefault("runtime", {})["user"] = run_user
cfg.setdefault("paths", {})["input_csv"] = input_pkl
with open(out_cfg, "w") as fh:
    yaml.safe_dump(cfg, fh, sort_keys=False)
print(f"wrote {out_cfg} with runtime.run_id={run_id} runtime.user={run_user} paths.input_csv={input_pkl}")
PY

python tools/gpu_run/make_input.py --output "$INPUT_PKL"
structurezyme run --config "$SMOKE_CFG" --host default

echo "---- VALIDATION ----"
python - "$RUN_DIR" <<'PY'
import sys, glob
import pandas as pd
from pathlib import Path

run = Path(sys.argv[1])
rc = 0


def check(name, ok, detail=""):
    global rc
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        rc = 1


def _dict_has_scores(v):
    """fastrelax_score is {engine: {pose: score, ...}, ...}; True if any
    engine has at least one populated pose score."""
    if not isinstance(v, dict):
        return False
    for engine_scores in v.values():
        if isinstance(engine_scores, dict) and len(engine_scores) > 0:
            return True
        if engine_scores not in (None, {}, [], ""):
            return True
    return False


def _safe_read_pickle(path):
    """Read a checkpoint; on failure return (None, error-string) so a bad
    read becomes a FAIL check instead of crashing the whole validation."""
    try:
        return pd.read_pickle(path), None
    except Exception as e:  # e.g. cross-numpy-version pickle -> ModuleNotFoundError
        return None, f"{type(e).__name__}: {e}"


# chai: CIFs include HETATM ligand records (guards against silent RDKit ligand drop)
chai_cifs = sorted((run / "docking" / "chai").rglob("*.cif"))
check("chai produced CIFs", len(chai_cifs) > 0, f"{len(chai_cifs)} files")
if chai_cifs:
    has_hetatm = any("HETATM" in p.read_text() for p in chai_cifs)
    check("chai CIFs contain HETATM ligand atoms", has_hetatm, chai_cifs[0].name)

# fastrelax: checkpoint + relaxed pdbs + score column populated
fr_ckpt = run / "checkpoints" / "fastrelax.pkl"
check("fastrelax checkpoint exists", fr_ckpt.exists(), str(fr_ckpt))
relaxed = list((run / "superimposition" / "fastrelax").rglob("*_relaxed.pdb"))
check("fastrelax produced relaxed pdbs", len(relaxed) > 0, f"{len(relaxed)} files")
if fr_ckpt.exists():
    fr, err = _safe_read_pickle(fr_ckpt)
    if err is not None:
        check("fastrelax checkpoint readable", False, err)
    else:
        has = "fastrelax_score" in fr.columns and any(
            _dict_has_scores(v) for v in fr["fastrelax_score"]
        )
        check("fastrelax_score populated", has)

# placer: checkpoint + CSV + placer_* columns populated
pl_ckpt = run / "checkpoints" / "placer.pkl"
check("placer checkpoint exists", pl_ckpt.exists(), str(pl_ckpt))
csvs = glob.glob(str(run / "placer" / "*.csv"))
check("placer produced a CSV", len(csvs) > 0, f"{len(csvs)} files")
if pl_ckpt.exists():
    pl, err = _safe_read_pickle(pl_ckpt)
    if err is not None:
        check("placer checkpoint readable", False, err)
    else:
        score_cols = [
            c for c in pl.columns if c.startswith("placer_") and c != "placer_dir"
        ]
        populated = (
            any(pl[c].notna().any() for c in score_cols) if score_cols else False
        )
        check("placer_* score columns populated", populated, f"cols={score_cols}")

# end-to-end: final structural features pickle (written under geometricfiltering/)
finals = list(run.rglob("structural_features_final.pkl"))
check(
    "structural_features_final.pkl exists",
    len(finals) > 0,
    str(finals[0]) if finals else "MISSING",
)

print("SMOKE RESULT:", "PASS" if rc == 0 else "FAIL")
sys.exit(rc)
PY
