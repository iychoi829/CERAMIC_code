#!/bin/bash
# Submit the full experiment matrix of the paper (see docs/RESULTS.md).
#   bash scripts/launch/sweep_paper_matrix.sh tcga_random | tcga_dropout | tcga_percancer | mimic_random | mimic_dropout | ad_cv
# Extra sbatch options (partition, account) can be passed through SBATCH_OPTS, e.g. SBATCH_OPTS="-p gpu -A lab".
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SBATCH_OPTS="${SBATCH_OPTS:-}"
METHODS=(ceramic shaspec map m3care flexmoe fusemoe)
SEEDS=(0 1 2 3 4 5 6 7 8 9)
CANCERS=(BRCA LGG LUAD BLCA UCEC HNSC KIRC KIRP LUSC STAD COAD OV SARC)

submit() { sbatch ${SBATCH_OPTS} --export=ALL,"$1" "$2"; }

case "${1:-}" in
  tcga_random)
    for m in "${METHODS[@]}"; do for mr in 0.0 0.2 0.4 0.8; do for s in "${SEEDS[@]}"; do
      submit "METHOD=$m,MR=$mr,MTYPE=both,SEED=$s,CANCER=pan" "$HERE/stage2_tcga.sbatch"; done; done; done ;;
  tcga_dropout)
    for m in "${METHODS[@]}"; do for mt in text omics image; do for mr in 0.4 0.8; do for s in "${SEEDS[@]}"; do
      submit "METHOD=$m,MR=$mr,MTYPE=$mt,SEED=$s,CANCER=pan" "$HERE/stage2_tcga.sbatch"; done; done; done; done ;;
  tcga_percancer)
    for c in "${CANCERS[@]}"; do for m in "${METHODS[@]}"; do for mr in 0.0 0.2 0.4 0.8; do for s in 0 1 2; do
      submit "METHOD=$m,MR=$mr,MTYPE=both,SEED=$s,CANCER=$c" "$HERE/stage2_tcga.sbatch"; done; done; done; done ;;
  mimic_random)
    for m in "${METHODS[@]}"; do for mr in 0.0 0.2 0.4 0.8; do for s in "${SEEDS[@]}"; do
      submit "METHOD=$m,MR=$mr,MTYPE=both,SEED=$s" "$HERE/stage2_mimic.sbatch"; done; done; done ;;
  mimic_dropout)
    for m in "${METHODS[@]}"; do for mt in text omics image; do for mr in 0.2 0.4 0.8; do for s in "${SEEDS[@]}"; do
      submit "METHOD=$m,MR=$mr,MTYPE=$mt,SEED=$s" "$HERE/stage2_mimic.sbatch"; done; done; done; done ;;
  ad_cv)
    for m in "${METHODS[@]}"; do for f in 0 1 2 3 4; do for s in "${SEEDS[@]}"; do
      submit "METHOD=$m,FOLD=$f,SEED=$s,MR=0.0" "$HERE/stage2_ad.sbatch"; done; done; done ;;
  *) echo "usage: $0 {tcga_random|tcga_dropout|tcga_percancer|mimic_random|mimic_dropout|ad_cv}"; exit 1 ;;
esac
