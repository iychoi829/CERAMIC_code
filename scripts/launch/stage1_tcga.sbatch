#!/bin/bash
#SBATCH --job-name=s1_tcga
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x_%j.out
# Submit with: sbatch [-p <partition> -A <account>] scripts/launch/stage1_tcga.sbatch
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p slurm_logs

STAGE1_LOSS="${STAGE1_LOSS:-info_nce}"
CKPT_DIR_NAME="${CKPT_DIR_NAME:-stage1}"
TEXT_ENCODER="${TEXT_ENCODER:-thomas-sounack/BioClinical-ModernBERT-base}"

${PYTHON} -u run_stage1_tcga.py with task_tcga \
    data_root="${CERAMIC_DATA}/tcga/assembled/pan_cancer" \
    text_encoder_name="${TEXT_ENCODER}" tokenizer="${TEXT_ENCODER}" \
    stage1_loss="${STAGE1_LOSS}" stage1_temp="${STAGE1_TEMP:-0.07}" \
    codebook_k="${CODEBOOK_K:-256}" ckpt_dir_name="${CKPT_DIR_NAME}"
