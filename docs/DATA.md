# Data

All three cohorts require registration or a data use agreement; nothing derived from them (CSV
files, feature caches, missing-modality masks, checkpoints trained on MIMIC-IV or ROSMAP) is
distributed with this repository. Set `CERAMIC_DATA` to a directory with the layout below.

```
$CERAMIC_DATA/
├── tcga/
│   ├── clinical/TCGA-CDR.tsv                       TCGA Clinical Data Resource (Liu et al., Cell 2018)
│   ├── rppa/TCGA_RPPA_pancan.tsv                   pan-cancer RPPA matrix (TCPA / GDC PanCanAtlas)
│   ├── pathology_reports/                          GDC pathology report text, one file per patient
│   ├── wsi_features/lab_rasool_uni/                UNI slide-level features (1,024-d) as Arrow tables
│   └── assembled/                                  written by assemble_tcga_csv.py
│       ├── pan_cancer/tcga_{train,val,test}.csv
│       ├── per_cancer/<TYPE>/tcga_{train,val,test}.csv
│       └── wsi_embedding_index.pkl
├── mimic/
│   ├── hosp/, note/                                 MIMIC-IV v2.2 modules (PhysioNet)
│   ├── cxr_embeddings/                              PhysioNet MIMIC-CXR image embeddings (unzipped TFRecords)
│   └── assembled/                                   written by assemble_mimic.py
│       ├── mimic_{train,val,test}.csv
│       ├── cxr_embeddings.pkl
│       ├── text_embeddings.pkl                      written by build_mimic_text_embeddings_pkl.py
│       └── missing_tables/
└── multimodal_ad/
    ├── snRNA_matrix.h5ad, snATAC_matrix.h5ad        Liu et al., Cell 2025 (ROSMAP, six brain regions)
    └── assembled/                                   written by assemble_ad.py
        ├── ad_{train,val,test}.csv
        ├── rna_features.pkl atac_features.pkl composition.pkl feature_stats.pkl *_pca_model.pkl
        ├── missing_tables/
        └── cv5/fold{0..4}/                          written by make_ad_cv_folds.py
```

## TCGA

Sources: TCGA-CDR clinical outcomes (overall survival), the pan-cancer RPPA protein matrix,
pathology report text from the GDC, and UNI whole-slide-image embeddings (one 1,024-d vector per
slide, mean-pooled per patient). Patients with a valid overall-survival record and at least one
modality are kept; 216 RPPA proteins with at most 5 % missing values are retained.

```bash
python scripts/data_assembly/assemble_tcga_csv.py \
    --data_root $CERAMIC_DATA/tcga --output_dir $CERAMIC_DATA/tcga/assembled \
    --split_seed 42 --train_ratio 0.70 --val_ratio 0.15 --min_cancer_size 50 --max_rppa_missing_pct 5
```

This writes the pan-cancer split (70 / 15 / 15, stratified by cancer type) and one split per cancer
type with at least 50 patients. Report text is encoded once and cached:

```bash
python scripts/data_assembly/cache_text_embeddings.py tcga bioclinical     # -> $CERAMIC_ROOT/cache/tcga_text_embeds_*.pt
```

## MIMIC-IV

Sources (PhysioNet, credentialed access): MIMIC-IV `hosp` and `note` modules and the MIMIC-CXR
image-embedding release. `assemble_mimic.py` builds one row per hospital admission with the
discharge note, 30 laboratory items summarised by five statistics (150 features), the chest
radiograph embedding of the admission (1,376-d) and the one-year post-discharge mortality label.

```bash
python scripts/data_assembly/assemble_mimic.py --mimic_root $CERAMIC_DATA/mimic --output_dir $CERAMIC_DATA/mimic/assembled
python scripts/data_assembly/build_mimic_text_embeddings_pkl.py --data-dir $CERAMIC_DATA/mimic/assembled
export MIMIC_TEXT_EMB_PKL=text_embeddings.pkl       # file name inside the assembled directory
```

Reading the TFRecord embeddings needs TensorFlow (`requirements-optional.txt`).

## Multimodal-AD

Source: the single-nucleus multi-region atlas of Liu et al. (Cell, 2025), ROSMAP participants,
six brain regions, snRNA-seq and snATAC-seq. One sample is one biospecimen (individual x region).
`assemble_ad.py` builds pseudo-bulk profiles per biospecimen, reduces snRNA-seq and snATAC-seq
with PCA fitted on the training split (256 and 232 components) and adds the 34-dimensional
cell-type composition vector. Labels (nonAD / earlyAD / lateAD) are per individual. Regions without
snATAC-seq are the natural missing modality.

```bash
python scripts/data_assembly/assemble_ad.py
python scripts/data_assembly/make_ad_cv_folds.py --assembled $CERAMIC_DATA/multimodal_ad/assembled --n_folds 5 --seed 0
```

The paper evaluates this cohort by five-fold cross-validation at the individual level
(label-stratified over individuals, validation fold = the next fold in rotation). The fold
membership depends on the seed passed to `make_ad_cv_folds.py`.

## Missing-modality masks

Simulated missingness is drawn once per (split, missing ratio, missing type) and stored as a
tensor of per-sample codes under `missing_table_root` (default `$CERAMIC_ROOT/missing_tables/`;
MIMIC-IV and Multimodal-AD keep theirs next to the assembled data). Codes: 0 = complete, 1 = text
absent, 2 = omics absent, 3 = image absent, 4 to 6 = two modalities absent (MIMIC-IV only). A table
is created on first use and reused afterwards, so all methods and seeds see the same pattern.
