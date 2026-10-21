"""Stage 1 on TCGA: align pathology-report, RPPA and WSI embeddings and build the three codebooks.

Usage:
    python run_stage1_tcga.py with task_tcga data_root=$CERAMIC_DATA/tcga/assembled/pan_cancer \
        stage1_loss=info_nce stage1_temp=0.07 ckpt_dir_name=stage1

Checkpoints are written to $CERAMIC_ROOT/checkpoints/<ckpt_dir_name>/.
"""
import copy
import warnings
warnings.filterwarnings("ignore", message="Overwriting .* in registry")
warnings.filterwarnings('ignore')

import pytorch_lightning as pl
from ceramic.config import ex
from ceramic.stage1.get_embedding_tcga import stage1


@ex.automain
def main(_config, image_input_dim=1024, omics_input_dim=216):
    _config = copy.deepcopy(_config)

    if _config["no_missing"]:
        print('edited config', _config['missing_ratio'])
    pl.seed_everything(_config["seed"])

    stage1(_config)
