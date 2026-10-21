"""Stage 2 on MIMIC-IV: one-year post-discharge mortality (binary classification, AUC).

Usage:
    python run_mimic.py with task_mimic data_root=$CERAMIC_DATA/mimic/assembled \
        seed=0 precision=32 max_epoch=30 fusion_type=gated_xattn \
        "missing_ratio={'train': 0.4, 'val': 0.4, 'test': 0.4}" \
        "missing_type={'train': 'both', 'val': 'both', 'test': 'both'}"

Baselines: add --method <shaspec|map|m3care|flexmoe|fusemoe> before "with".
Set MIMIC_TEXT_EMB_PKL to the cached note embeddings (scripts/data_assembly/build_mimic_text_embeddings_pkl.py).
"""

import copy
import os
import sys
import warnings

import pytorch_lightning as pl
import torch

from ceramic.config import ex
from ceramic.models.model_mimic import CeramicMIMICClassificationModuleV2
from ceramic.datamodules.mimic_datamodule import MIMICDataModuleV2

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
def main(_config, image_input_dim=1376, omics_input_dim=150, num_classes=2):
    _config = copy.deepcopy(_config)
    pl.seed_everything(_config["seed"])

    # DataModule (same as survival — dataset returns both time/event and label)
    dm = MIMICDataModuleV2(_config)

    # Model
    if METHOD is not None:
        # Baseline: reuse AD classification baselines with MIMIC dimensions
        # Mapping: text→rna, omics(labs)→atac, image(CXR)→composition
        from ceramic.models.baselines import get_ad_baseline_model
        _config["rna_input_dim"] = 768       # text (BERT embedding)
        _config["atac_input_dim"] = omics_input_dim  # labs
        _config["comp_input_dim"] = image_input_dim  # CXR
        _config["image_input_dim"] = image_input_dim
        _config["omics_input_dim"] = omics_input_dim
        _config["num_classes"] = num_classes
        _config["ckpt_prefix"] = "mimic"
        _config["task_type"] = "classification"

        # Patch AD_MISSING_PATTERNS for MIMIC codes (1=text, 2=omics, 3-6=multi)
        # rna(=text) missing: codes 1,4,5
        # atac(=omics) missing: codes 2,4,6
        import ceramic.models.baselines.simple_baselines as _sb
        _sb.AD_MISSING_PATTERNS = {"rna": [1, 4, 5], "atac": [2, 4, 6]}
        try:
            import ceramic.models.baselines.published_baselines as _pb
            _pb.AD_MISSING_PATTERNS = {"rna": [1, 4, 5], "atac": [2, 4, 6]}
        except (ImportError, AttributeError):
            pass

        model = get_ad_baseline_model(METHOD, _config)
        method_name = METHOD
    else:
        _config["num_classes"] = num_classes
        model = CeramicMIMICClassificationModuleV2(_config)
        method_name = "ceramic"

    # Experiment name
    mr = _config.get("missing_ratio", {})
    train_ratio = mr.get("train", 0) if isinstance(mr, dict) else 0
    mt = _config.get("missing_type", {})
    train_type = mt.get("train", "both") if isinstance(mt, dict) else "both"
    seed = _config.get("seed", 0)

    mr_str = str(train_ratio).replace(".", "")
    exp_name = f"mimic_{method_name}_mr{mr_str}_{train_type}"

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
        patience=10,
        mode="max",
        verbose=True,
    )
    logger = pl.loggers.TensorBoardLogger(
        _config["log_dir"],
        name=f"{exp_name}_seed{seed}",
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
