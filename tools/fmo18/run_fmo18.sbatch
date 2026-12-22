#!/bin/bash
#SBATCH --job-name=sz_fmo18
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=sz_fmo18_%j.out
#SBATCH --error=sz_fmo18_%j.err

# Full-pipeline run over 18 FMO-family enzymes with indole substrate + FAD
# cofactor. Squidly at mean_prob=0.05, mean_var=0.5 (defaults produce no
# residues for FMOs). Rows without predicted residues are still co-folded by
# chai/boltz and analysed downstream; only vina is skipped per-row for them.
#
# Submit from the repo root:
#   sbatch tools/fmo18/run_fmo18.sbatch
#
# Prereqs (see tools/gpu_run/CHECKLIST.md for full details):
#   - env `structurezyme` (default `/mnt/labs/data/mora/software/structurezyme-0.1.0/env`, override with `$STRUCTUREZYME_ENV`)
#   - squidly weights at /mnt/labs/data/mora/models/squidly/0.1.0/models (host profile)
#   - PLACER env at /mnt/labs/data/mora/software/PLACER/env (host profile)
#   - boltz cache at /mnt/labs/data/mora/models/boltz/2.2.1 (host profile)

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

echo "host=$(hostname)  python=$(which python)  squidly=$(which squidly || echo MISSING)"
nvidia-smi | head -20 || true

# Rebuild the 18-row input pickle (idempotent).
python tools/fmo18/make_input_fmo18.py --output tools/fmo18/input_fmo18.pkl

# Run the full pipeline. --host default fills unset paths from
# structurezyme/hosts.yml (boltz_cache_dir, squidly_weights_dir, placer_env_path);
# output_root is set explicitly in run_fmo18.yml to /mnt/labs/data/mora so the
# run lands under /mnt/labs/data/mora/Luca/fmo-fad-01/ (user=Luca, run_id=fmo-fad-01).
structurezyme run --config tools/fmo18/run_fmo18.yml --host default

RUN_DIR="/mnt/labs/data/mora/Luca/fmo-fad-01"
echo "---- MANIFEST ----"
structurezyme status --run-dir "$RUN_DIR" || true
echo "---- CHECKPOINTS ----"
ls -1 "$RUN_DIR/checkpoints" 2>/dev/null || echo "no checkpoints dir"
echo "---- LOG TAIL ----"
tail -40 "$RUN_DIR/logs/structurezyme.log" 2>/dev/null || echo "no log"
