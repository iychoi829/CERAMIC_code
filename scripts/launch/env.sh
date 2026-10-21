# Sourced by the SLURM templates in this directory. Adjust the three variables below.
CERAMIC_ROOT="${CERAMIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
CERAMIC_DATA="${CERAMIC_DATA:-${CERAMIC_ROOT}/data}"
PYTHON="${PYTHON:-python}"

export CERAMIC_ROOT CERAMIC_DATA
export PYTHONPATH="${CERAMIC_ROOT}:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
cd "${CERAMIC_ROOT}"
