#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRUCTUREZYME_ENV="${STRUCTUREZYME_ENV:-/mnt/labs/data/mora/software/structurezyme-0.1.0/env}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$STRUCTUREZYME_ENV"
REPO_ROOT="${STRUCTUREZYME_REPO:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p "$HOME/boltz_cache"
echo "=== host=$(hostname)  python=$(which python)  squidly=$(which squidly) ==="
nvidia-smi | head -12 || true
python "$SCRIPT_DIR/run_phase_c_smoke.py" --boltz-cache "$HOME/boltz_cache" --output-dir pipeline_output_phaseC_vina
