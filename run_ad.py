"""Stage 2 on Multimodal-AD: three-class AD staging (nonAD / earlyAD / lateAD, macro AUC).

Usage:
    python run_ad.py with task_ad data_root=$CERAMIC_DATA/multimodal_ad/assembled/cv5/fold0 \
        seed=0 precision=32 max_epoch=50 fusion_type=crossattn simulate_missing=True \
        missing_table_root=$CERAMIC_DATA/multimodal_ad/assembled/missing_tables \
        "missing_ratio={'train': 0.0, 'val': 0.0, 'test': 0.0}"

Baselines: add --method <shaspec|map|m3care|flexmoe|fusemoe> before "with".
EXP_SUFFIX (e.g. _f0) is appended to the result directory name so cross-validation folds do not collide.
"""

import argparse
import copy
import os
import sys
import warnings

import pytorch_lightning as pl
import torch

from ceramic.config import ex
from ceramic.models.model_ad import CeramicADModuleV2
from ceramic.datamodules.ad_datamodule import ADDataModuleV2

warnings.filterwarnings("ignore")


def parse_method_arg():
    """Extract --method from sys.argv before Sacred sees it."""
    method = None
    new_argv = [sys.argv[0]]
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--method" and i + 1 < len(sys.argv):
            method = sys.argv[i + 1]
            i += 2
        else:
            new_argv.append(sys.argv[i])
            i += 1
    sys.argv = new_argv
    return method


METHOD = parse_method_arg()


@ex.automain
def main(_config, rna_input_dim=256, atac_input_dim=256, comp_input_dim=34,
         num_classes=3, fusion_type="transformer"):
    _config = copy.deepcopy(_config)
    pl.seed_everything(_config["seed"])

    # DataModule — standalone AD v2 (no MTDataModule)
    dm = ADDataModuleV2(_config)

    # Model
    if METHOD is not None:
        # Baseline model
        from ceramic.models.baselines import get_ad_baseline_model
        _config["rna_input_dim"] = rna_input_dim
        _config["atac_input_dim"] = atac_input_dim
        _config["comp_input_dim"] = comp_input_dim
        _config["num_classes"] = num_classes
        _config["ckpt_prefix"] = "ad"
        _config["task_type"] = "classification"
        model = get_ad_baseline_model(METHOD, _config)
        method_name = METHOD
    else:
        # CERAMIC model
        model = CeramicADModuleV2(_config)
        method_name = "ceramic"

    # Build experiment name
    mr = _config.get("missing_ratio", {})
    train_ratio = mr.get("train", 0) if isinstance(mr, dict) else 0
    mt = _config.get("missing_type", {})
    train_type = mt.get("train", "both") if isinstance(mt, dict) else "both"
    seed = _config.get("seed", 0)

    mr_str = str(train_ratio).replace(".", "")
    exp_name = f"ad_{method_name}_mr{mr_str}_{train_type}"
    exp_name += __import__("os").environ.get("EXP_SUFFIX", "")

    os.makedirs(_config["log_dir"], exist_ok=True)

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=0,
        verbose=True,
        monitor="val/auc_macro",
        mode="max",
        save_last=False,
    )
    early_stop_callback = pl.callbacks.EarlyStopping(
        monitor="val/auc_macro",
        patience=int(__import__('os').environ.get('ES_PATIENCE', 15)),  # Iter3: was 10, give SWA room to converge
        mode="max",
        verbose=True,
    )
    logger = pl.loggers.TensorBoardLogger(
        _config["log_dir"],
        name=f"{exp_name}_seed{seed}",
    )
    lr_callback = pl.callbacks.LearningRateMonitor(logging_interval="step")
    swa_callback = pl.callbacks.StochasticWeightAveraging(
        swa_lrs=1e-5, swa_epoch_start=0.7, annealing_epochs=5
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
