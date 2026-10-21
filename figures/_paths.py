"""Centralized data paths.

Override these with the CERAMIC_DATA_ROOT environment variable; expected layout
underneath that root is documented in the README.
"""

import os

DATA_ROOT = os.environ.get(
    "CERAMIC_DATA_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
)

# Codebook interpretability inputs
GSEA_DIR  = os.path.join(DATA_ROOT, "gsea_results")           # contains codebook_{0..255}/gseapy.gene_set.prerank.report.csv
TEXT_DIR  = os.path.join(DATA_ROOT, "text_interp_results")    # codebook_assignments.npy
IMAGE_DIR = os.path.join(DATA_ROOT, "image_interp_results")   # image_codebook_assignments.npy
TCGA_CSV  = os.path.join(DATA_ROOT, "tcga_train.csv")         # patient-level metadata + text

# Performance / degradation inputs
PERFORMANCE_XLSX = os.path.join(DATA_ROOT, "ceramic_0507_filled.xlsx")

# Six-method results table (CERAMIC, M3Care, ShaSpec, MAP, FlexMoE, FuseMoE) in
# "Dataset:" block format. Override with CERAMIC_PERFORMANCE_CSV.
PERFORMANCE_CSV = os.environ.get(
    "CERAMIC_PERFORMANCE_CSV",
    os.path.join(DATA_ROOT, "results_published_baselines_summary_2.csv"),
)

# Output directory
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
