#!/bin/bash
#SBATCH --job-name=s2_ad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x_%j.out
# Variables: METHOD (ceramic | shaspec | map | m3care | flexmoe | fusemoe), SEED, FOLD (0-4), MR (default 0 = natural missingness only)
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p slurm_logs

METHOD="${METHOD:-ceramic}"; SEED="${SEED:-0}"; FOLD="${FOLD:-0}"; MR="${MR:-0.0}"
METHOD_FLAG=""; [[ "${METHOD}" != "ceramic" ]] && METHOD_FLAG="--method ${METHOD}"
ASSEMBLED="${CERAMIC_DATA}/multimodal_ad/assembled"
export EXP_SUFFIX="_f${FOLD}"

echo "[$(date)] Multimodal-AD method=${METHOD} fold=${FOLD} seed=${SEED} mr=${MR}"
${PYTHON} -u run_ad.py ${METHOD_FLAG} with task_ad \
    data_root="${ASSEMBLED}/cv5/fold${FOLD}" \
    seed="${SEED}" precision=32 num_gpus=1 per_gpu_batchsize="${BATCH:-16}" max_epoch="${MAX_EPOCH:-50}" \
    ckpt_dir_name="${CKPT_DIR_NAME:-stage1}" \
    fusion_type="${FUSION_TYPE:-gated_xattn}" fusion_num_heads=8 fusion_dropout=0.1 \
    simulate_missing=True missing_table_root="${ASSEMBLED}/missing_tables" \
    "missing_ratio={'train': ${MR}, 'val': ${MR}, 'test': ${MR}}"
