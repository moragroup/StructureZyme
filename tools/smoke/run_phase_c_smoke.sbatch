#!/bin/bash
#SBATCH --job-name=fz_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=fz_smoke_%j.out
#SBATCH --error=fz_smoke_%j.err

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

STRUCTUREZYME_ENV="${STRUCTUREZYME_ENV:-/mnt/labs/data/mora/software/structurezyme-0.1.0/env}"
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

# Boltz cache - defaults to the shared lab copy
BOLTZ_CACHE="${BOLTZ_CACHE:-/mnt/labs/data/mora/models/boltz/2.2.1}"
# Shared NFS scratch so results are visible from login01 and all GPU nodes
OUTPUT_DIR="${OUTPUT_DIR:-/netscratch/${USER}/structurezyme_runs/phaseC_vina_${SLURM_JOB_ID:-local}}"

echo "host=$(hostname)  python=$(which python)  squidly=$(which squidly)"
nvidia-smi | head -20 || true

python "$REPO_ROOT/tools/smoke/run_phase_c_smoke.py" \
    --boltz-cache "$BOLTZ_CACHE" \
    --output-dir "$OUTPUT_DIR"

echo "---- VALIDATION ----"
python - <<PY
import sys
import pandas as pd, pathlib
out = pathlib.Path("${OUTPUT_DIR}")

# The pipeline writes into a timestamped subdir (out/<user>/<run_id>/...), so
# search recursively rather than assuming a fixed path.
sq = next(iter(out.rglob("docking/squidly.pkl")), None)
print("squidly.pkl exists:", sq is not None)
if sq is not None:
    df = pd.read_pickle(sq)
    print(df[[c for c in ('Entry','catalytic_residues','Squidly_CR_Position') if c in df.columns]])

boltz = next(iter(out.rglob("docking/boltz.pkl")), None)
print("boltz.pkl exists:", boltz is not None)

vina_pdbs = list(out.rglob("docking/vina/*/*.pdb"))
print("vina docked PDBs:", len(vina_pdbs))

finals = list(out.rglob("structural_features_final.pkl"))
for p in finals:
    print("final pkl:", p)

ok = sq is not None and boltz is not None and len(vina_pdbs) > 0 and len(finals) > 0
print("SMOKE VALIDATION:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
