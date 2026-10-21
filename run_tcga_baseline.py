"""Stage 2 on TCGA for the comparator methods (same data, splits, encoders and missing tables as CERAMIC).

Usage:
    python run_tcga_baseline.py --method m3care with task_tcga data_root=$CERAMIC_DATA/tcga/assembled/pan_cancer \
        seed=0 precision=32 "missing_ratio={'train': 0.4, 'val': 0.4, 'test': 0.4}"

Methods: zero_impute, mean_impute, modality_dropout, shaspec, map, m3care, flexmoe, fusemoe
"""

import os
import sys
import copy
import argparse
import warnings

import pytorch_lightning as pl
import torch

# Parse --method before Sacred sees sys.argv
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--method", type=str, required=True,
                    help="Baseline method name")
args, remaining = parser.parse_known_args()
sys.argv = [sys.argv[0]] + remaining

from ceramic.config import ex
from ceramic.models.baselines import get_baseline_model, BASELINE_REGISTRY

warnings.filterwarnings("ignore")


@ex.automain
def main(_config, image_input_dim=1024, omics_input_dim=216, cancer_type=None):
    _config = copy.deepcopy(_config)
    method = args.method

    if method not in BASELINE_REGISTRY:
        available = ", ".join(sorted(BASELINE_REGISTRY.keys()))
        print(f"Unknown method '{method}'. Available: {available}")
        sys.exit(1)

    if _config["centercrop"]:
        _config["train_transform_keys"] = ["pixelbert_transform_centercrop"]
        _config["val_transform_keys"] = ["pixelbert_transform_centercrop"]

    pl.seed_everything(_config["seed"])

    # DataModule
    from ceramic.datamodules.multitask_datamodule import MTDataModule
    dm = MTDataModule(_config, dist=False)

    # Model
    model = get_baseline_model(method, _config)

    # Experiment name
    cancer = _config.get("cancer_type") or "pan"
    mr = _config.get("missing_ratio", {})
    train_ratio = mr.get("train", 0) if isinstance(mr, dict) else 0
    mt = _config.get("missing_type", {})
    train_type = mt.get("train", "both") if isinstance(mt, dict) else "both"
    seed = _config.get("seed", 0)
    exp_name = _config.get("exp_name", "finetune_tcga")
    if exp_name == "finetune_tcga":
        mr_str = str(train_ratio).replace(".", "")
        exp_name = f"tcga_{method}_{cancer}_mr{mr_str}_{train_type}"

    os.makedirs(_config["log_dir"], exist_ok=True)

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=0,
        verbose=True,
        monitor="val/concordance_index",
        mode="max",
        save_last=False,
    )
    early_stop_callback = pl.callbacks.EarlyStopping(
        monitor="val/concordance_index",
        patience=5,
        mode="max",
        verbose=True,
    )
    logger = pl.loggers.TensorBoardLogger(
        _config["log_dir"],
        name=f'{exp_name}_seed{seed}',
    )
    lr_callback = pl.callbacks.LearningRateMonitor(logging_interval="step")
    callbacks = [checkpoint_callback, early_stop_callback, lr_callback]

    num_gpus = (
        _config["num_gpus"]
        if isinstance(_config["num_gpus"], int)
        else len(_config["num_gpus"])
    )

    max_steps = _config["max_steps"] if _config["max_steps"] is not None else -1

    trainer = pl.Trainer(
        devices=num_gpus,
        num_nodes=_config["num_nodes"],
        precision=_config["precision"],
        accelerator="cuda" if torch.cuda.is_available() else "cpu",
        benchmark=True,
        deterministic=True,
        max_epochs=_config["max_epoch"],
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        gradient_clip_val=5.0,
        gradient_clip_algorithm="norm",
        max_steps=max_steps,
        callbacks=callbacks,
        logger=logger,
        accumulate_grad_batches=4,
        log_every_n_steps=10,
        enable_model_summary=False,
        fast_dev_run=_config["fast_dev_run"],
        val_check_interval=_config["val_check_interval"],
    )

    if not _config["test_only"]:
        trainer.fit(model, datamodule=dm)
        trainer.test(model, datamodule=dm)
    else:
        trainer.test(model, datamodule=dm)
