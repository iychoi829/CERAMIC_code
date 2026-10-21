#!/bin/bash
#SBATCH --job-name=s2_tcga
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x_%j.out
# Variables: METHOD (ceramic | zero_impute | mean_impute | modality_dropout | shaspec | map | m3care | flexmoe | fusemoe)
#            SEED, MR (missing ratio), MTYPE (both | text | omics | image), CANCER (pan or a TCGA code)
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p slurm_logs

METHOD="${METHOD:-ceramic}"; SEED="${SEED:-0}"; MR="${MR:-0.0}"; MTYPE="${MTYPE:-both}"; CANCER="${CANCER:-pan}"
if [[ "${CANCER}" == "pan" ]]; then
    DATA_ROOT="${CERAMIC_DATA}/tcga/assembled/pan_cancer"; CANCER_FLAG=""
else
    DATA_ROOT="${CERAMIC_DATA}/tcga/assembled/per_cancer/${CANCER}"; CANCER_FLAG="cancer_type=${CANCER}"
fi
TEXT_ENCODER="${TEXT_ENCODER:-thomas-sounack/BioClinical-ModernBERT-base}"
# batch size as in the paper: 32 for CERAMIC, 16 for the comparators
if [[ -z "${BATCH:-}" ]]; then [[ "${METHOD}" == "ceramic" ]] && BATCH=32 || BATCH=16; fi
COMMON=(with task_tcga data_root="${DATA_ROOT}" ${CANCER_FLAG}
        seed="${SEED}" precision=32 num_gpus=1 per_gpu_batchsize="${BATCH}" max_epoch="${MAX_EPOCH:-10}"
        ckpt_dir_name="${CKPT_DIR_NAME:-stage1}" text_encoder_name="${TEXT_ENCODER}" tokenizer="${TEXT_ENCODER}"
        simulate_missing=True missing_table_root="${MISSING_TABLE_ROOT:-${CERAMIC_ROOT}/missing_tables/${CANCER}}/"
        "missing_ratio={'train': ${MR}, 'val': ${MR}, 'test': ${MR}}"
        "missing_type={'train': '${MTYPE}', 'val': '${MTYPE}', 'test': '${MTYPE}'}")

echo "[$(date)] TCGA method=${METHOD} cancer=${CANCER} seed=${SEED} mr=${MR} mtype=${MTYPE}"
if [[ "${METHOD}" == "ceramic" ]]; then
    ${PYTHON} -u run_tcga.py "${COMMON[@]}" \
        fusion_type="${FUSION_TYPE:-gated_xattn}" imputation_type="${IMPUTATION_TYPE:-gated}"
else
    ${PYTHON} -u run_tcga_baseline.py --method "${METHOD}" "${COMMON[@]}"
fi
