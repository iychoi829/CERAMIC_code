#!/bin/bash
#SBATCH --job-name=s1_ad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x_%j.out
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p slurm_logs

${PYTHON} -u run_stage1_ad.py with task_ad \
    data_root="${CERAMIC_DATA}/multimodal_ad/assembled" \
    ckpt_dir_name="${CKPT_DIR_NAME:-stage1}"
