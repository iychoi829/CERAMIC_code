#!/bin/bash
#SBATCH --job-name=s1_mimic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x_%j.out
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p slurm_logs

export MIMIC_TEXT_EMB_PKL="${MIMIC_TEXT_EMB_PKL:-text_embeddings.pkl}"
TEXT_ENCODER="${TEXT_ENCODER:-thomas-sounack/BioClinical-ModernBERT-base}"

${PYTHON} -u run_stage1_mimic.py with task_mimic \
    data_root="${CERAMIC_DATA}/mimic/assembled" \
    text_encoder_name="${TEXT_ENCODER}" tokenizer="${TEXT_ENCODER}" \
    stage1_loss="${STAGE1_LOSS:-info_nce}" stage1_temp="${STAGE1_TEMP:-0.07}" \
    ckpt_dir_name="${CKPT_DIR_NAME:-stage1}"
