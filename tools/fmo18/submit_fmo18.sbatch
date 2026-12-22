#!/bin/bash
#SBATCH --job-name=sz-fmo18-energy
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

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
ENV_PY="$(command -v python)"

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

# Confirm the energy-aware code (not the main checkout) is what gets imported.
"$ENV_PY" -c "from structurezyme.steps.computeligandRMSD_step import pose_energy; print('energy-aware code loaded OK')"

# Run the pipeline via the module entry point (no reliance on PATH).
# --force is overridden to ONLY the steps from fpocket onward: the
# fresh Aug-7 checkpoints for fastrelax/superimpose/protein_rmsd/
# ligand_rmsd/geometric_filter (the energy-aware output) are reused,
# so the ~3 h FastRelax is NOT repeated. Drop --force to re-run the
# full forced pipeline from fastrelax.
"$ENV_PY" -m structurezyme.cli run \
    --config tools/fmo18/run_fmo18.yml \
    --host default \
    --force fpocket,ligand_sasa,plip,placer
