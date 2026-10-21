# Reproducing the paper's experiments

All runs use `precision=32`, one GPU, and the Stage 1 checkpoints in
`$CERAMIC_ROOT/checkpoints/stage1/`. Ten seeds (0 to 9) per condition unless stated otherwise.
`scripts/launch/sweep_paper_matrix.sh` submits the matrix below through the SLURM templates in the
same directory; `scripts/analysis/aggregate_results.py result/ -o results.csv` aggregates it.

## Stage 1

| Cohort | Command |
|---|---|
| TCGA | `python run_stage1_tcga.py with task_tcga data_root=$CERAMIC_DATA/tcga/assembled/pan_cancer stage1_loss=info_nce stage1_temp=0.07` |
| MIMIC-IV | `python run_stage1_mimic.py with task_mimic data_root=$CERAMIC_DATA/mimic/assembled stage1_loss=info_nce stage1_temp=0.07` |
| Multimodal-AD | `python run_stage1_ad.py with task_ad data_root=$CERAMIC_DATA/multimodal_ad/assembled` |

Codebooks have K = 256 entries of dimension 2,048 (cosine EMA vector quantisation, commitment
weight 0.75, decay 0.99).

## Stage 2: CERAMIC settings

| Cohort | Entry point | Epochs | Batch | Fusion | Imputation |
|---|---|---|---|---|---|
| TCGA | `run_tcga.py` | 10 | 32 (comparators: 16) | `gated_xattn` | `gated` |
| MIMIC-IV | `run_mimic.py` | 30 | 16 | `gated_xattn` | `cosine_softmax` |
| Multimodal-AD | `run_ad.py` | 50 | 16 | `gated_xattn` | `cosine_softmax` |

Comparators run through the same entry points (`run_tcga_baseline.py --method`, or `--method`
on `run_mimic.py` / `run_ad.py`) with the same data, splits, Stage 1 encoders and missing tables.

## Experiment matrix

| Table / figure | Cohort | Conditions | Methods | Seeds |
|---|---|---|---|---|
| Table 1, Fig. 2 (pan-cancer) | TCGA pan-cancer | random missingness, `missing_type=both`, MR in {0, 0.2, 0.4, 0.8} | CERAMIC + 5 comparators | 10 |
| Fig. 2, Supplementary per-cancer table | TCGA, 13 cancer types | `cancer_type=<TYPE>`, per-cancer `data_root`, MR in {0, 0.2, 0.4, 0.8} | CERAMIC + 5 comparators | 3 |
| Fig. 3b, Supplementary dropout table | TCGA pan-cancer | `missing_type` in {text, omics, image}, MR in {0.4, 0.8} | CERAMIC + 5 comparators | 10 |
| Table 2 | MIMIC-IV | `missing_type=both`, MR in {0, 0.2, 0.4, 0.8} | CERAMIC + 5 comparators | 10 |
| Supplementary MIMIC dropout table | MIMIC-IV | `missing_type` in {text, omics (labs), image}, MR in {0.2, 0.4, 0.8} | CERAMIC + 5 comparators | 10 |
| Table 3 | Multimodal-AD | five folds (`data_root=.../cv5/fold{k}`, `EXP_SUFFIX=_f{k}`), natural missingness only (MR 0) | CERAMIC + 5 comparators | 10 per fold |
| Supplementary ablation table | TCGA pan-cancer, MR 0.4 | one option changed at a time around the reference (`text_encoder_name=bert-base-uncased`; `stage1_loss=mse`; `fusion_type=transformer` / `crossattn`; `codebook_k` in {128, 512}; `imputation_type=cosine_softmax` / `cross_attn`) | CERAMIC | 3 |

Per-cancer runs use the per-cancer CSV directories written by `assemble_tcga_csv.py`
(`$CERAMIC_DATA/tcga/assembled/per_cancer/<TYPE>`). The modality-specific dropout conditions on
MIMIC-IV withhold the named modality from every affected admission (`missing_type=omics` withholds
the laboratory vector).

## Aggregation

`test_metrics.json` is written to `result/<run>/version_k/` at the end of every run
(`concordance_index` for TCGA, `auc_macro` for MIMIC-IV and Multimodal-AD).
`scripts/analysis/aggregate_results.py` reports, per condition, the mean and standard deviation
across seeds and a 95 % confidence interval (1.96 s.d. / sqrt(n)); for Multimodal-AD the five folds
are averaged within a seed first. Performance degradation rate is (metric at MR 0 minus metric at
MR 0.8) / metric at MR 0.

## Interpretability and the patient-level audit

```bash
python scripts/interpretability/export_codebook_assignments.py          # nearest prototype per training patient, per modality
python scripts/interpretability/omics_interpretability.py               # protein importance and pathway enrichment per omics prototype
python scripts/analysis/analyze_codebook.py                              # codebook utilisation statistics
python scripts/case_study/case_study_tcga.py                             # fixed Stage 2 checkpoint for the audit
python scripts/case_study/batch_case_study_30.py                         # 30-patient missing-proteomics audit
python scripts/case_study/make_case_study_multicase_concordance.py       # audit figure
```

The figure scripts in `figures/` read the exported assignments and the aggregated results
(see `figures/README.md`).
