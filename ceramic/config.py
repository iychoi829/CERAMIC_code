import os

from sacred import Experiment

ex = Experiment("CERAMIC", save_git_info=False)

# Repository root (override with CERAMIC_ROOT); checkpoints/, cache/, missing_tables/ live under it.
_REPO_ROOT = os.environ.get("CERAMIC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _loss_names(d):
    ret = {
        "itm": 0,
        "mlm": 0,
        "mpp": 0,
        "mppd": 0,
        "vqa": 0,
        "nlvr2": 0,
        "irtr": 0,
        "mmimdb": 0,
        "hatememes": 0,
        "crisismmd_informative": 0,
        'mimic': 0,
        'tcga': 0
    }
    ret.update(d)
    return ret


@ex.config
def config():
    exp_name = "ceramic"
    path_prefix = _REPO_ROOT
    seed = 0
    datasets = ["tcga"]
    loss_names = _loss_names({"itm": 1, "mlm": 1})
    # this is a desired batch size; pl trainer will accumulate gradients when per step batch is smaller.
    batch_size = 1024

    # eval config (for bash execution)
    test_ratio = None
    test_type = None
    test_exp_name = 'mimic'

    # fix backbone model (ViLT) weights
    fix_model = True

    # Per-cancer type (None = pan-cancer, e.g. "BRCA", "KIRC")
    cancer_type = None

    # missing modality config
    missing_ratio = {'train': 0, 'val': 0, 'test': 0}
    # missing_ratio = {'train': 0.2, 'val': 0.2, 'test': 0.2}

    # missing_ratio = {'train': 0.8, 'val': 0.8, 'test': 0.8}

    # missing_ratio = {'train': 0.4, 'val': 0.4, 'test': 0.4}
    # ['text', 'image', 'both'] in VL taskss
    missing_type = {'train': 'both', 'val': 'both', 'test': 'both'}
    both_ratio = 0  # missing both ratio
    missing_table_root = os.path.join(_REPO_ROOT, 'missing_tables') + '/'
    simulate_missing = True

    # Imputation config
    random_imputation = True  # If True, randomly select from codebook for imputation

    # Image setting
    train_transform_keys = ["pixelbert"]
    val_transform_keys = ["pixelbert"]
    image_size = 576
    max_image_len = -1
    patch_size = 32
    draw_false_image = 1
    image_only = False
    force_resize_size = None

    # Text Setting
    vqav2_label_size = 3129
    # max_text_len = 40
    max_text_len = 1024
    # switched default to BioClinical-ModernBERT-base (150M, 768d, 8K ctx, MIT, Jun 2025).
    # Drop-in replacement for vanilla BERT (same hidden_size=768).
    tokenizer = "thomas-sounack/BioClinical-ModernBERT-base"
    # tokenizer = "bert-base-uncased" # legacy
    # tokenizer = "emilyalsentzer/Bio_ClinicalBERT" # legacy

    vocab_size = 30522
    whole_word_masking = False
    mlm_prob = 0.15
    draw_false_text = 0

    # text encoder is now any HuggingFace model. Default is
    # BioClinical-ModernBERT-base (Jun 2025, MIT, 150M, 768d, 8K ctx).
    # Drop-in for vanilla BERT (same hidden_size=768).
    text_encoder_name = "thomas-sounack/BioClinical-ModernBERT-base"

    # Transformer Setting
    # vit = "vit_base_resnet26d_224"
    vit = "vit_base_patch32_384"
    hidden_size = 768
    num_heads = 16
    num_layers = 16
    mlp_ratio = 4
    drop_rate = 0.1

    # Optimizer Setting
    optim_type = "adamw"
    learning_rate = 1e-5
    weight_decay = 0.01
    decay_power = 1
    max_epoch = 100
    max_steps = 25000
    warmup_steps = 2500
    end_lr = 0
    lr_mult = 1  # multiply lr for downstream heads

    # Downstream Setting
    get_recall_metric = False
    mmimdb_class_num = 23
    hatememes_class_num = 2
    crisismmd_informative_class_num = 2

    # PL Trainer Setting
    resume_from = None
    fast_dev_run = False
    val_check_interval =1
    test_only = False
    finetune_first = False

    # below params varies with the environment
    data_root = ""
    log_dir = "result"
    per_gpu_batchsize = 16  # you should define this manually with per_gpu_batch_size=
    num_gpus = 1
    num_nodes = 1
    # load_path = "vit_base_resnet26d_224"
    # load_path = "vit_small_patch16_224"
    load_path = ""
    num_workers =1
    precision = 16

    # missing_aware_prompts config
    prompt_type = 'input'
    prompt_length = 16
    learnt_p = True
    prompt_layers = [0, 1, 2, 3, 4, 5]
    multi_layer_prompt = False

    
    centercrop = True
    vqgan_image_encoder = False
    projector_type = "linear" # deprecated
    freeze_vqgan = True
    freeze_projector = True
    freeze_transformer = True

    no_missing = False
    vanilla = False

    learnable_modality = False # deprecated

    # fusion type ("transformer" | "crossattn"); all task_* named configs override.
    # Declared globally so Sacred's strict mode accepts it for any entry point (Stage 1 / Stage 2).
    fusion_type = "transformer"

    # Stage 1 alignment loss type.
    # "mse" — legacy pairwise MSE (default; matches - ckpts)
    # "info_nce" — symmetric InfoNCE across 3 modalities
    # "info_nce_hard_neg" — InfoNCE + hard negative mining
    # "byol" — stop-gradient (SimSiam-style) alignment
    stage1_loss = "mse"
    stage1_temp = 0.07
    stage1_hard_neg_k = 0
    stage1_align_weight = 1.0  # weighting for the chosen alignment loss

    # Imputation module type.
    # "cosine_softmax" — legacy training-free cosine+softmax (default)
    # "cross_attn" — learnable multi-head cross-attention (Q from avail, K=V=codebook)
    # "gated" — gated mixture of cosine retrieval + learnable correction
    imputation_type = "cosine_softmax"
    imputation_num_heads = 8
    imputation_dropout = 0.1
    imputation_entropy_temp = 0.5

    # GatedCrossAttention fusion hyperparams.
    fusion_num_heads = 8
    fusion_dropout = 0.1

    # Omics encoder type.
    # "mlp" — 2-layer MLP (default)
    # "ft_transformer" — FT-Transformer (token-per-feature attention)
    omics_encoder_type = "mlp"

    # Survival head type.
    # "mlp" — 4-layer MLP (default)
    # "deepsurv" — DeepSurv with residual skip + BN
    head_type = "mlp"

    # codebook type
    # "vq_ema" — NormEMAVectorQuantizer (default)
    # "fsq" — Finite Scalar Quantization
    codebook_type = "vq_ema"
    codebook_k = 256  #  sweep: 128/256/512/1024

    # Stage 1 checkpoint directory name under <CERAMIC_ROOT>/checkpoints/.
    ckpt_dir_name = "stage1"

    learnable_codebook = True
    fixed_codebook = False
    kmeans_init = True
    num_codes = 256

    l1_regularization = True
    l1_lambda = 1e-5
    l2_regularization = True
    l2_lambda = 1e-4

    codebook2mlp = False

@ex.named_config
def task_tcga():

    exp_name = 'finetune_tcga'
    datasets = ["tcga"]
    loss_names = _loss_names({"tcga": 1})
    batch_size = 1024
    max_epoch = 20
    max_steps = None
    warmup_steps = 0
    draw_false_image = 0
    learning_rate = 1e-3
    val_check_interval = 1.0
    weight_decay = 2e-2
    optim_type = "adam"
    max_text_len = 256
    # Image feature dimension: 1024 (UNI), 768 (GigaPath), 2048 (ResNet/patch), 150528 (raw pixel legacy)
    image_input_dim = 1024
    # Omics input dimension: 216 quality-filtered RPPA proteins (≤5% missing)
    omics_input_dim = 216
    fusion_type = "transformer"  
@ex.named_config
def task_mimic():

    exp_name = 'finetune_mimic'
    datasets = ["mimic"]
    loss_names = _loss_names({"mimic": 1})
    batch_size = 1024
    max_epoch = 30
    max_steps = None
    warmup_steps = 0
    draw_false_image = 0
    learning_rate = 1e-3
    val_check_interval = 1.0
    weight_decay = 2e-2
    optim_type = "adam"
    max_text_len = 256
    # CXR embedding dimension: 1376 (from mimic-cxr-image-embeddings)
    image_input_dim = 1376
    # Lab features: 30 lab items x 5 agg functions = 150 (set dynamically from data)
    omics_input_dim = 150
    fusion_type = "transformer"  
@ex.named_config
def task_ad():

    exp_name = 'finetune_ad'
    datasets = ["ad"]
    loss_names = _loss_names({"tcga": 0})  # no survival loss, using CE in model
    batch_size = 1024
    max_epoch = 50
    max_steps = None
    warmup_steps = 0
    draw_false_image = 0
    learning_rate = 1e-3
    val_check_interval = 1.0
    weight_decay = 2e-2
    optim_type = "adam"
    max_text_len = 64  # not used for AD (no text), but Sacred requires it
    # AD modality dimensions
    rna_input_dim = 256
    atac_input_dim = 232  # PCA output (min(n_train_samples-1, 256))
    comp_input_dim = 34
    num_classes = 3
    fusion_type = "transformer"
