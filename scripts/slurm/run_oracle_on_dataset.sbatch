#!/bin/bash
# Query the Activation Oracle (ceselder/qwen3-8b-ao-v3-best, bf16, never quantized) on the
# pre-saved dataset activations (dense and TEAL 25/40/50/60 %, windows 21-25, 16-20, 26-30).
#
# Submit from the repo root, after `mkdir -p logs` (Slurm does not create the log folder, and the
# job fails silently without it). Any argument after the file name goes to
# scripts/run_oracle_on_dataset.py:
#
#   # 1. On the login node first (clone AObench + download Qwen3-8B & oracle LoRA to HF_HOME):
#   .venv/bin/python scripts/run_oracle_on_dataset.py --prepare
#
#   # 2. Quick pipeline test: 8 examples (2 per theme), trained window 21-25, dense + 50 %:
#   sbatch --time=01:00:00 scripts/slurm/run_oracle_on_dataset.sbatch --limit 8 --starts 21 --targets 0 50
#
#   # 3. Full run (all 420 examples, 3 windows, 5 levels):
#   sbatch scripts/slurm/run_oracle_on_dataset.sbatch
#
#   # 4. Optional RQ3 run on delta activations (v_dense - v_sparse):
#   sbatch scripts/slurm/run_oracle_on_dataset.sbatch --mode delta --targets 25 40 50 60 --output-dir outputs/oracle_dataset_eval_delta
#
# Each example is saved atomically as soon as it finishes: if the job is preempted or fails,
# submit the exact same command again to resume where it stopped.
#
# sl-mee-br-502 is excluded: its GPUs fail ("Failed to initialize NVML: Driver/library version
# mismatch", seen on 12/12).

#SBATCH --job-name=oracle-dataset
#SBATCH --account=brain
#SBATCH --partition=Brain_GPU
#SBATCH --qos=low
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --exclude=sl-mee-br-502
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append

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
.venv/bin/python -u scripts/run_oracle_on_dataset.py "$@"

echo "Finished $(date)"
