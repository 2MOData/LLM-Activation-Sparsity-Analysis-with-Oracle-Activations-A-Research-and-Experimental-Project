#!/bin/bash
# Extract Qwen3-8B activations on data/concepts/all.jsonl (chat format of
# procom.dataset.chat_format) and validate the model's answers.
# Submit from the repo root, after `mkdir -p logs` (Slurm does not create the log folder, and the
# job fails silently without it). Any argument after the file name goes to
# scripts/save_dataset_activations.py:
#
#   # 1. On the login node first (download weights to HF_HOME):
#   uv run python scripts/save_dataset_activations.py --prepare
#
#   # 2. Quick pipeline test on 8 examples (2 per theme):
#   sbatch --time=01:00:00 scripts/slurm/save_dataset_activations.sbatch --limit 8
#
#   # 3. Full run on data/concepts/all.jsonl:
#   sbatch scripts/slurm/save_dataset_activations.sbatch
#
# Each example is saved atomically as soon as it finishes: if the job is preempted or fails,
# submit the exact same command again to resume where it stopped.

#SBATCH --job-name=save-activations
#SBATCH --account=brain
#SBATCH --partition=Brain_GPU
#SBATCH --qos=low
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# uv, its Python and the caches are on /Brain: a job cannot read the home folder
source scripts/slurm/cluster_env.sh
# Anything else that writes to ~ (matplotlib, torch, ...) gets a home folder on /Brain too
export HOME="$PROCOM_DIR/jobhome/$USER"
mkdir -p "$HOME"
test -x .venv/bin/python || { echo ".venv/bin/python not found"; exit 1; }

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Use .venv/bin/python directly to avoid uv trying to lock/re-sync the shared .venv on NFS.
# -u: unbuffered output, so the log file shows progress live.
.venv/bin/python -u scripts/save_dataset_activations.py "$@"

echo "Finished $(date)"
