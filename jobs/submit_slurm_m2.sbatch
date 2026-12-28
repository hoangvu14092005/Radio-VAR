#!/usr/bin/env bash
#SBATCH --job-name=radio_var_m2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

# Usage:
#   sbatch jobs/submit_slurm_m2.sbatch var512
#   sbatch jobs/submit_slurm_m2.sbatch var256
#   sbatch jobs/submit_slurm_m2.sbatch sd21
#   sbatch jobs/submit_slurm_m2.sbatch sana600m
#   sbatch jobs/submit_slurm_m2.sbatch janus1b
#   RADIO_VAR_LAUNDER_MODE=jpeg50_resize05 sbatch jobs/submit_slurm_m2.sbatch sd21

set -euo pipefail
mkdir -p logs

JOB_TARGET="${1:-var512}"
echo "[SLURM] Node=$(hostname) JobID=${SLURM_JOB_ID:-local} Target=${JOB_TARGET}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

bash run_submit_m2.sh "${JOB_TARGET}"
