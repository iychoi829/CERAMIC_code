"""Stage 2 on TCGA: survival prediction with codebook-based imputation (CERAMIC).

Usage:
    python run_tcga.py with task_tcga data_root=$CERAMIC_DATA/tcga/assembled/pan_cancer \
        seed=0 precision=32 max_epoch=10 per_gpu_batchsize=32 \
        "missing_ratio={'train': 0.4, 'val': 0.4, 'test': 0.4}" \
        "missing_type={'train': 'both', 'val': 'both', 'test': 'both'}"

Per-cancer: add cancer_type=BRCA and point data_root at the per-cancer CSV directory.
Baselines: see run_tcga_baseline.py.
"""

import os
import copy
import warnings

import pytorch_lightning as pl
import torch

from ceramic.config import ex
from ceramic.models.model_tcga import CeramicTCGAModuleV2
from ceramic.datamodules.tcga_datamodule import TCGADataModule

warnings.filterwarnings("ignore")


@ex.automain
def main(_config, image_input_dim=1024, omics_input_dim=216, cancer_type=None, fusion_type="transformer"):
    _config = copy.deepcopy(_config)

    if _config["centercrop"]:
        _config["train_transform_keys"] = ["pixelbert_transform_centercrop"]
        _config["val_transform_keys"] = ["pixelbert_transform_centercrop"]

    if _config["no_missing"]:
        print("edited config", _config["missing_ratio"])

    pl.seed_everything(_config["seed"])

    # DataModule (same as v1)
    from ceramic.datamodules.multitask_datamodule import MTDataModule
    dm = MTDataModule(_config, dist=False)

    # Model — v2 modular framework
    model = CeramicTCGAModuleV2(_config)

    # Build experiment name with all conditions for output isolation
    cancer = _config.get("cancer_type") or "pan"
    mr = _config.get("missing_ratio", {})
    train_ratio = mr.get("train", 0) if isinstance(mr, dict) else 0
    mt = _config.get("missing_type", {})
    train_type = mt.get("train", "both") if isinstance(mt, dict) else "both"
    seed = _config.get("seed", 0)
    exp_name = _config.get("exp_name", "finetune_tcga")
    # Use user-provided exp_name if it already contains identifying info,
    # otherwise build a descriptive one
    if exp_name == "finetune_tcga":
        mr_str = str(train_ratio).replace(".", "")
        exp_name = f"tcga_ceramic_{cancer}_mr{mr_str}_{train_type}"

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
        patience=10,  # Iter3: was 5, give SWA room
        mode="max",
        verbose=True,
    )
    logger = pl.loggers.TensorBoardLogger(
        _config["log_dir"],
        name=f'{exp_name}_seed{seed}',
    )
    lr_callback = pl.callbacks.LearningRateMonitor(logging_interval="step")
    swa_callback = pl.callbacks.StochasticWeightAveraging(
        swa_lrs=1e-5, swa_epoch_start=0.7, annealing_epochs=3
    )
    callbacks = [checkpoint_callback, early_stop_callback, lr_callback, swa_callback]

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
