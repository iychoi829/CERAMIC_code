#!/bin/bash
#SBATCH --job-name=s2_mimic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x_%j.out
# Variables: METHOD (ceramic | shaspec | map | m3care | flexmoe | fusemoe), SEED, MR, MTYPE (both | text | omics | image)
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p slurm_logs

METHOD="${METHOD:-ceramic}"; SEED="${SEED:-0}"; MR="${MR:-0.0}"; MTYPE="${MTYPE:-both}"
METHOD_FLAG=""; [[ "${METHOD}" != "ceramic" ]] && METHOD_FLAG="--method ${METHOD}"
TEXT_ENCODER="${TEXT_ENCODER:-thomas-sounack/BioClinical-ModernBERT-base}"
export MIMIC_TEXT_EMB_PKL="${MIMIC_TEXT_EMB_PKL:-text_embeddings.pkl}"

echo "[$(date)] MIMIC-IV method=${METHOD} seed=${SEED} mr=${MR} mtype=${MTYPE}"
${PYTHON} -u run_mimic.py ${METHOD_FLAG} with task_mimic \
    data_root="${CERAMIC_DATA}/mimic/assembled" \
    seed="${SEED}" precision=32 num_gpus=1 per_gpu_batchsize="${BATCH:-16}" max_epoch="${MAX_EPOCH:-30}" \
    ckpt_dir_name="${CKPT_DIR_NAME:-stage1}" text_encoder_name="${TEXT_ENCODER}" tokenizer="${TEXT_ENCODER}" \
    fusion_type="${FUSION_TYPE:-gated_xattn}" imputation_type="${IMPUTATION_TYPE:-cosine_softmax}" \
    "missing_ratio={'train': ${MR}, 'val': ${MR}, 'test': ${MR}}" \
    "missing_type={'train': '${MTYPE}', 'val': '${MTYPE}', 'test': '${MTYPE}'}"
