#!/bin/bash
#SBATCH --job-name=sz_allmod
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=sz_allmod_%j.out
#SBATCH --error=sz_allmod_%j.err

# Phase F all-modules GPU verification run.
#
# Submit from the repo root:
#   sbatch tools/gpu_run/run_allmodules.sbatch
#
# Prereqs (see tools/gpu_run/CHECKLIST.md):
#   - conda env at the path below has: structurezyme (pip install -e .),
#     squidly on PATH, chai/boltz, vina toolchain (vina, obabel, meeko),
#     pyrosetta (fastrelax), and the PLACER env at the host path.
#   - default host profile paths exist (/netscratch/${USER}/structurezyme_runs
#     writable on shared NFS scratch,
#     /mnt/labs/data/mora/models/boltz/2.2.1 shared cache).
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

# Build the input pickle (idempotent; overwrites with the same content).
python tools/gpu_run/make_input.py --output tools/gpu_run/input.pkl

# Run the full pipeline. --host default fills output_root/boltz_cache_dir/etc.
# from structurezyme/hosts.yml. run_id in run.yml is gpu-allmodules-01, so the
# run dir is {output_root}/lherrmann/gpu-allmodules-01/.
structurezyme run --config tools/gpu_run/run.yml --host default

# Locate the run dir and print the manifest for verification.
RUN_DIR="/netscratch/${USER}/structurezyme_runs/lherrmann/gpu-allmodules-01"
echo "---- MANIFEST ----"
structurezyme status --run-dir "$RUN_DIR" || true
echo "---- CHECKPOINTS ----"
ls -1 "$RUN_DIR/checkpoints" 2>/dev/null || echo "no checkpoints dir"
echo "---- LOG TAIL ----"
tail -40 "$RUN_DIR/logs/structurezyme.log" 2>/dev/null || echo "no log"
