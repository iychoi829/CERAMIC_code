# CERAMIC figure scripts

Companion code for the CERAMIC manuscript. Each script generates one figure
(or one family of related figures) from the published per-codebook outputs
and performance results.

## Figures

| Script | Output | Description |
|---|---|---|
| `fig_codebook_omics.py` | `outputs/fig_codebook_omics.png` | 1×3 omics codebook view — archetype CB pathways, codebook landscape, prognostic scatter |
| `fig_codebook_text.py` | `outputs/fig_codebook_text.png` | 1×3 text codebook view — archetype CB TF-IDF, glioma WHO subtyping, prognostic scatter |
| `fig_codebook_image.py` | `outputs/fig_codebook_image.png` | 1×3 image codebook view — archetype patient survival distribution, cancer-type heatmap, prognostic scatter |
| `fig_degradation_per_cancer.py` | `outputs/fig_degradation_per_cancer.png` | 4×4 per-cancer C-index degradation across missing ratios for 8 baselines |
| `fig_performance_summary.py` | `outputs/fig_performance_summary.png` | 3-panel performance summary: PDR distribution, rank under modality dropout, paired-Wilcoxon comparisons |

## Setup

```bash
# Python 3.10+ recommended
pip install -r requirements.txt
```

## Data layout

Point the `CERAMIC_DATA_ROOT` environment variable at a directory with this
layout (modify the paths in `_paths.py` if you need something different):

```
$CERAMIC_DATA_ROOT/
├── tcga_train.csv                              # patient-level metadata + report text
├── ceramic_0507_filled.xlsx                    # Survival sheet with all 8 baselines × 23 datasets × MRs
├── gsea_results/
│   ├── omics_codebook_assignments.npy
│   └── codebook_{0..255}/gseapy.gene_set.prerank.report.csv
├── text_interp_results/
│   └── codebook_assignments.npy
└── image_interp_results/
    └── image_codebook_assignments.npy
```

## Running

```bash
export CERAMIC_DATA_ROOT=/path/to/data
python fig_codebook_omics.py
python fig_codebook_text.py
python fig_codebook_image.py
python fig_degradation_per_cancer.py
python fig_performance_summary.py
```

All figures land in `./outputs/`.

## Notes

- Figures use the same 8-model palette throughout: CERAMIC red `#D7263D`,
  M3Care blue, ShaSpec teal, MAP purple, FlexMoE orange, FuseMoE green,
  LiMoE rose, mmFormer grey.
- The codebook scripts share helpers in `_codebook_lib.py`; importing that
  module loads TF-IDF for the text panel which takes a few seconds.
- Statistical tests (paired Wilcoxon in `fig_performance_summary.py`) use
  `scipy.stats.wilcoxon` with one-sided alternative `CERAMIC > baseline`
  and a `|Δ| ≤ 0.005` tie tolerance.
