# CERAMIC

Code for "Discrete codebook retrieval for clinical prediction with missing modalities".

CERAMIC handles missing modalities in multimodal clinical prediction by retrieval over learned
discrete codebooks. Stage 1 aligns the modalities in a shared space and quantises each one into a
codebook of prototypes. Stage 2 trains the predictor and, for a missing modality, retrieves a
weighted combination of that modality's prototypes from the modalities that are present.

## Installation

```bash
conda create -n ceramic python=3.10 -y
conda activate ceramic
pip install -r requirements.txt
pip install -e .
```

Two environment variables locate everything:

```bash
export CERAMIC_ROOT=/path/to/this/repository   # checkpoints/, cache/, missing_tables/, result/
export CERAMIC_DATA=/path/to/data               # tcga/, mimic/, multimodal_ad/
```

## Data

The cohorts (TCGA, MIMIC-IV, Multimodal-AD) are not redistributed with the code. `docs/DATA.md`
describes where to obtain them, the expected directory layout and the assembly scripts in
`scripts/data_assembly/`.

## Usage

Entry points are Sacred experiments; options are passed as `key=value` after `with <task>`
(`task_tcga`, `task_mimic`, `task_ad`; see `ceramic/config.py`).

Stage 1 (alignment and codebooks):

```bash
python run_stage1_tcga.py with task_tcga data_root=$CERAMIC_DATA/tcga/assembled/pan_cancer
```

Stage 2 (prediction with missing-modality imputation):

```bash
python run_tcga.py with task_tcga data_root=$CERAMIC_DATA/tcga/assembled/pan_cancer \
    seed=0 precision=32 \
    "missing_ratio={'train': 0.4, 'val': 0.4, 'test': 0.4}" \
    "missing_type={'train': 'both', 'val': 'both', 'test': 'both'}"
```

`run_mimic.py` and `run_ad.py` work the same way; `run_tcga_baseline.py --method <name>` (or
`--method` on the other two) runs a comparator. Each run writes `test_metrics.json` under
`$CERAMIC_ROOT/result/`, and `scripts/analysis/aggregate_results.py` aggregates a result directory.
`docs/RESULTS.md` lists the settings used in the paper.

## License

MIT (see `LICENSE`).
