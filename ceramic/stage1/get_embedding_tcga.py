"""Stage 1: Cross-modal codebook construction & alignment for CERAMIC.

Three-modality pipeline:
  1. Text  : BERT mean-pooling → 768d → text_projector → 2048d → text_quantizer
  2. Omics : raw → OmicsEncoder → 768d → omics_projector → 2048d → omics_quantizer
  3. Image : UNI 1024d (mean-pooled) → img_projector → 2048d → img_quantizer

All three codebooks live in the same 2048d shared space.
Alignment losses ensure cross-modal consistency for imputation in Stage 2.

Outputs (saved to checkpoints/<ckpt_dir_name>/):
  - tcga_omics_encoder.pt      (OmicsEncoder state_dict)
  - tcga_text_projector.pt     (Projector state_dict)
  - tcga_omics_projector.pt    (Projector state_dict)
  - tcga_img_projector.pt      (Projector state_dict)
  - tcga_text_codebook.pt      (tensor [256, 2048])
  - tcga_omics_codebook.pt     (tensor [256, 2048])
  - tcga_img_codebook.pt       (tensor [256, 2048])
  - tcga_train_text_embeds.pt  (cached BERT embeddings)
  - tcga_train_raw_omics_data.pt
  - tcga_train_img_features.pt (cached UNI features)
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from ceramic.datamodules.tcga_datamodule import TCGADataModule
from ceramic.stage1.modern_quantizer import NormEMAVectorQuantizer
from ceramic.naming import canonical_stage1_loss


# ---------------------------------------------------------------------------
# Shared components (architectures must match Stage 2 ceramic_v2/encoders.py)
# ---------------------------------------------------------------------------

class OmicsEncoder(nn.Module):
    """Encodes raw omics data. Architecture identical to ceramic_v2.encoders.OmicsEncoder."""
    def __init__(self, input_dim: int, output_dim: int = 768):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(output_dim, output_dim),
        )
        print(f"OmicsEncoder: {input_dim} → {output_dim}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Projector(nn.Module):
    """Iter1: LN+GELU+Dropout projector (was Linear+ReLU+Linear)."""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def compute_codebook_alignment_loss(cb_a: torch.Tensor, cb_b: torch.Tensor,
                                     temperature: float = 0.1) -> torch.Tensor:
    """Cross-codebook contrastive: entry i in cb_a should match entry i in cb_b."""
    cb_a = F.normalize(cb_a, dim=-1)
    cb_b = F.normalize(cb_b, dim=-1)
    sim = torch.matmul(cb_a, cb_b.T) / temperature
    labels = torch.arange(cb_a.size(0), device=cb_a.device)
    return F.cross_entropy(sim, labels)


def compute_diversity_loss(codebook: torch.Tensor) -> torch.Tensor:
    """Penalise codebook entries that are too similar (collapse prevention)."""
    cb_norm = F.normalize(codebook, dim=-1)
    sim = torch.matmul(cb_norm, cb_norm.T)
    mask = 1.0 - torch.eye(codebook.size(0), device=codebook.device)
    return (sim * mask).pow(2).mean()


# ---------------------------------------------------------------------------
# Stage 1 training
# ---------------------------------------------------------------------------

def train_stage1(text_embeddings: torch.Tensor,
                 raw_omics_data: torch.Tensor,
                 image_features: torch.Tensor,
                 image_mask: torch.Tensor,
                 epochs: int = 200,
                 lr: float = 1e-3,
                 device: str = 'cuda',
                 stage1_loss: str = "mse",
                 stage1_temp: float = 0.07,
                 stage1_hard_neg_k: int = 0,
                 omics_encoder_type: str = "mlp",
                 codebook_k: int = 256,
                 ckpt_dir_name: str = "stage1",
                 codebook_type: str = "vq_ema"):
    """
    Joint alignment training for text, omics, and image modalities.

    Args:
        text_embeddings: [N, 768] BERT mean-pooled embeddings
        raw_omics_data:  [N, omics_dim] raw RPPA protein values
        image_features:  [N, 1024] UNI mean-pooled WSI embeddings
        image_mask:      [N] bool — True if patient has WSI
        epochs:          number of training epochs
        lr:              peak learning rate
        device:          'cuda' or 'cpu'
    """
    # Stage 1 writes to <CERAMIC_ROOT>/checkpoints/<ckpt_dir_name>/ and Stage 2 reads from the same place.
    _root = os.environ.get("CERAMIC_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ckpt_dir = os.path.join(_root, "checkpoints", ckpt_dir_name) + "/"
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"Stage 1 checkpoints will be saved to: {ckpt_dir}")

    # --- Architecture constants (must match Stage 2) ---
    SHARED_DIM = 2048
    NUM_CODES = int(codebook_k)  #  sweep: 128/256/512/1024
    # TEXT_DIM derived from encoder output (768 base, 1024 large)
    TEXT_DIM = text_embeddings.shape[1]
    OMICS_DIM = 768
    IMAGE_DIM = image_features.shape[1]  # 1024 for UNI

    # --- Move data ---
    text_embeddings = text_embeddings.to(device)
    raw_omics_data = raw_omics_data.to(device)
    image_features = image_features.to(device)
    image_mask = image_mask.to(device)

    n_with_image = image_mask.sum().item()
    print(f"\n--- Stage 1 Training ---")
    print(f"  Patients: {len(text_embeddings)}, with WSI: {n_with_image}")
    print(f"  Omics dim: {raw_omics_data.shape[1]}, Image dim: {IMAGE_DIM}")

    # --- Trainable modules ---
    if omics_encoder_type == "ft_transformer":
        from ceramic.models.encoders_ft_transformer import FTTransformerOmicsEncoder
        omics_encoder = FTTransformerOmicsEncoder(raw_omics_data.shape[1], OMICS_DIM).to(device)
        print(f"FT-Transformer omics, params={sum(p.numel() for p in omics_encoder.parameters())/1e6:.2f}M")
    elif omics_encoder_type == "saint":
        from ceramic.models.encoders_saint import SAINTOmicsEncoder
        omics_encoder = SAINTOmicsEncoder(raw_omics_data.shape[1], OMICS_DIM).to(device)
        print(f"SAINT omics, params={sum(p.numel() for p in omics_encoder.parameters())/1e6:.2f}M")
    else:
        omics_encoder = OmicsEncoder(raw_omics_data.shape[1], OMICS_DIM).to(device)
    text_projector = Projector(TEXT_DIM, SHARED_DIM).to(device)
    omics_projector = Projector(OMICS_DIM, SHARED_DIM).to(device)
    img_projector = Projector(IMAGE_DIM, SHARED_DIM).to(device)

    # --- Quantizers (codebook updated via EMA or FSQ) ---
    if codebook_type == "fsq":
        from ceramic.stage1.fsq_codebook import FSQVectorQuantizer
        print(f"using FSQ codebook (K={NUM_CODES}, D={SHARED_DIM})")
        text_quantizer = FSQVectorQuantizer(num_embeddings=NUM_CODES, embedding_dim=SHARED_DIM).to(device)
        omics_quantizer = FSQVectorQuantizer(num_embeddings=NUM_CODES, embedding_dim=SHARED_DIM).to(device)
        img_quantizer = FSQVectorQuantizer(num_embeddings=NUM_CODES, embedding_dim=SHARED_DIM).to(device)
    else:
        text_quantizer = NormEMAVectorQuantizer(
            n_embed=NUM_CODES, embedding_dim=SHARED_DIM, beta=0.75, decay=0.99
        ).to(device)
        omics_quantizer = NormEMAVectorQuantizer(
            n_embed=NUM_CODES, embedding_dim=SHARED_DIM, beta=0.75, decay=0.99
        ).to(device)
        img_quantizer = NormEMAVectorQuantizer(
            n_embed=NUM_CODES, embedding_dim=SHARED_DIM, beta=0.75, decay=0.99
        ).to(device)

    # --- Optimizer ---
    quantizer_params = []
    if codebook_type == "fsq":
        quantizer_params = (
            list(text_quantizer.parameters())
            + list(omics_quantizer.parameters())
            + list(img_quantizer.parameters())
        )

    # BYOL: eagerly construct predictors so they go into the optimizer.
    byol_params = []
    byol_predictors = None
    if stage1_loss == "byol":
        from ceramic.stage1.byol_loss import BYOLPredictor
        byol_predictors = {
            't': BYOLPredictor(SHARED_DIM).to(device),
            'o': BYOLPredictor(SHARED_DIM).to(device),
            'i': BYOLPredictor(SHARED_DIM).to(device),
        }
        for p in byol_predictors.values():
            byol_params.extend(list(p.parameters()))
        print(f"BYOL predictors total params = {sum(p.numel() for p in byol_params)/1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        list(omics_encoder.parameters()) +
        list(text_projector.parameters()) +
        list(omics_projector.parameters()) +
        list(img_projector.parameters()) +
        quantizer_params + byol_params,
        lr=lr, weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=1,
        pct_start=20 / epochs, div_factor=25.0, final_div_factor=1000.0,
    )

    best_loss = float('inf')
    patience = 30
    patience_counter = 0

    for epoch in range(epochs):
        optimizer.zero_grad()

        # --- Forward: project all modalities to shared 2048d space ---
        text_proj = text_projector(text_embeddings)
        omics_encoded = omics_encoder(raw_omics_data)
        omics_proj = omics_projector(omics_encoded)
        img_proj = img_projector(image_features)

        # --- VQ commitment losses ---
        _, _, text_vq_loss, _ = text_quantizer(text_proj)
        _, _, omics_vq_loss, _ = omics_quantizer(omics_proj)

        # Image VQ: only on patients that have WSI
        img_vq_loss = torch.tensor(0.0, device=device)
        if n_with_image > 0:
            _, _, img_vq_loss, _ = img_quantizer(img_proj[image_mask])

        # --- Feature alignment losses ---
        # mse: pairwise MSE in the shared space.
        # info_nce / info_nce_hard_neg: symmetric InfoNCE across the three modalities.
        # byol: SimSiam-style stop-gradient alignment (no negatives).
        stage1_loss = canonical_stage1_loss(stage1_loss)
        if stage1_loss in ("info_nce", "info_nce_hard_neg"):
            from ceramic.stage1.info_nce_loss import info_nce_3modal
            hk = stage1_hard_neg_k if stage1_loss == "info_nce_hard_neg" else 0
            align_text_omics, align_text_img, align_omics_img = info_nce_3modal(
                text_proj, omics_proj, img_proj, image_mask,
                temperature=stage1_temp, hard_neg_k=hk,
            )
        elif stage1_loss == "byol":
            from ceramic.stage1.byol_loss import neg_cosine_sim
            pt, po, pi = byol_predictors['t'], byol_predictors['o'], byol_predictors['i']
            align_text_omics = neg_cosine_sim(pt(text_proj), omics_proj) + neg_cosine_sim(po(omics_proj), text_proj)
            align_text_img = torch.tensor(0.0, device=device)
            align_omics_img = torch.tensor(0.0, device=device)
            if n_with_image > 0:
                align_text_img = neg_cosine_sim(pt(text_proj[image_mask]), img_proj[image_mask]) + \
                                 neg_cosine_sim(pi(img_proj[image_mask]), text_proj[image_mask])
                align_omics_img = neg_cosine_sim(po(omics_proj[image_mask]), img_proj[image_mask]) + \
                                  neg_cosine_sim(pi(img_proj[image_mask]), omics_proj[image_mask])
        else:
            # Default: mse
            align_text_omics = F.mse_loss(text_proj, omics_proj)
            align_text_img = torch.tensor(0.0, device=device)
            align_omics_img = torch.tensor(0.0, device=device)
            if n_with_image > 0:
                align_text_img = F.mse_loss(text_proj[image_mask], img_proj[image_mask])
                align_omics_img = F.mse_loss(omics_proj[image_mask], img_proj[image_mask])

        # --- Codebook alignment losses ---
        cb_align_to = compute_codebook_alignment_loss(
            text_quantizer.embed, omics_quantizer.embed)
        cb_align_ti = compute_codebook_alignment_loss(
            text_quantizer.embed, img_quantizer.embed)
        cb_align_oi = compute_codebook_alignment_loss(
            omics_quantizer.embed, img_quantizer.embed)

        # --- Diversity losses ---
        diversity = (compute_diversity_loss(text_quantizer.embed) +
                     compute_diversity_loss(omics_quantizer.embed) +
                     compute_diversity_loss(img_quantizer.embed))

        # --- Total loss ---
        loss = (
            text_vq_loss + omics_vq_loss + img_vq_loss +
            1.0 * align_text_omics +
            0.5 * align_text_img +
            0.5 * align_omics_img +
            2.0 * (cb_align_to + cb_align_ti + cb_align_oi) / 3.0 +
            0.1 * diversity
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(omics_encoder.parameters()) +
            list(text_projector.parameters()) +
            list(omics_projector.parameters()) +
            list(img_projector.parameters()),
            max_norm=1.0,
        )
        optimizer.step()
        scheduler.step()

        # --- Checkpointing ---
        if loss.item() < best_loss:
            best_loss = loss.item()
            patience_counter = 0
            # Save all Stage 1 outputs
            torch.save(omics_encoder.state_dict(),
                       os.path.join(ckpt_dir, 'tcga_omics_encoder.pt'))
            torch.save(text_projector.state_dict(),
                       os.path.join(ckpt_dir, 'tcga_text_projector.pt'))
            torch.save(omics_projector.state_dict(),
                       os.path.join(ckpt_dir, 'tcga_omics_projector.pt'))
            torch.save(img_projector.state_dict(),
                       os.path.join(ckpt_dir, 'tcga_img_projector.pt'))
            torch.save(text_quantizer.embed.detach(),
                       os.path.join(ckpt_dir, 'tcga_text_codebook.pt'))
            torch.save(omics_quantizer.embed.detach(),
                       os.path.join(ckpt_dir, 'tcga_omics_codebook.pt'))
            torch.save(img_quantizer.embed.detach(),
                       os.path.join(ckpt_dir, 'tcga_img_codebook.pt'))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"[Epoch {epoch:3d}] loss={loss.item():.4f}  "
                  f"align_TO={align_text_omics.item():.4f}  "
                  f"align_TI={align_text_img.item():.4f}  "
                  f"align_OI={align_omics_img.item():.4f}  "
                  f"cb_align={((cb_align_to+cb_align_ti+cb_align_oi)/3).item():.4f}")

    print(f"\nBest loss: {best_loss:.4f}")
    print(f"Checkpoints saved to {ckpt_dir}")


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def stage1(config):
    """Main entry point for Stage 1.

    Steps:
      1. Load TCGA dataset via datamodule
      2. Extract BERT mean-pooled embeddings (matching Stage 2 TextEncoder)
      3. Collect raw omics data
      4. Collect UNI WSI features (mean-pooled across patches)
      5. Run joint alignment training
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Read config values (also prevents Sacred "unused config" error)
    _image_input_dim = config.get("image_input_dim", 1024)
    _omics_input_dim = config.get("omics_input_dim", 216)
    print(f"Config: image_input_dim={_image_input_dim}, omics_input_dim={_omics_input_dim}")

    # BioClinical-ModernBERT-base (default), or any HF model via text_encoder_name
    text_encoder_name = config.get(
        "text_encoder_name", "thomas-sounack/BioClinical-ModernBERT-base"
    )
    # Sanitized key for cache filename (slashes -> underscores)
    text_encoder_key = text_encoder_name.replace("/", "_")
    cache_path = os.path.join(config["path_prefix"], "cache", f"tcga_text_embeds_{text_encoder_key}.pt")
    use_cached = os.path.exists(cache_path)
    if use_cached:
        print(f"Using cached {text_encoder_key} text embeddings from {cache_path}")
        bert_model = None
    else:
        print(f"Loading text encoder '{text_encoder_name}' for embedding extraction...")
        bert_model = AutoModel.from_pretrained(text_encoder_name).to(device)
        bert_model.eval()

    # --- Load dataset ---
    tcga_datamodule = TCGADataModule(config)
    tcga_datamodule.setup("fit")
    train_dataset = tcga_datamodule.train_dataset

    dataloader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        collate_fn=train_dataset.collate,
        persistent_workers=True,
        pin_memory=True,
    )

    all_text_embeddings = []
    all_raw_omics = []
    all_image_features = []

    print("\nExtracting features from dataset...")
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx % 20 == 0:
            print(f"  batch {batch_idx}")

        # --- Omics: raw values ---
        if "omics" in batch:
            all_raw_omics.append(batch["omics"].numpy())

        # --- Image: UNI features (already [B, 1024] from dataset) ---
        if "image" in batch:
            img = batch["image"]
            if torch.is_tensor(img):
                all_image_features.append(img.numpy())
            else:
                all_image_features.append(torch.stack(img).numpy())

        # --- Text: prefer cached embeddings; fall back to live BERT ---
        if "text_embed" in batch and torch.is_tensor(batch["text_embed"]) and batch["text_embed"].shape[-1] > 0 and batch["text_embed"].abs().sum() > 0:
            all_text_embeddings.append(batch["text_embed"].float().cpu())
        elif bert_model is not None and "text_ids" in batch and "text_masks" in batch:
            input_ids = batch["text_ids"].to(device)
            attention_mask = batch["text_masks"].to(device)
            # ModernBERT supports 8K context (vs BERT 512).
            # Cap defensively at 8192 to avoid OOM on extreme outliers.
            if input_ids.shape[1] > 8192:
                input_ids = input_ids[:, :8192]
                attention_mask = attention_mask[:, :8192]
            with torch.no_grad():
                outputs = bert_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                hidden = outputs.last_hidden_state
                mask_expanded = attention_mask.unsqueeze(-1)
                pooled = (hidden * mask_expanded).sum(1) / mask_expanded.sum(1)
                all_text_embeddings.append(pooled.cpu())

    # --- Concatenate ---
    text_tensor = torch.cat(all_text_embeddings, dim=0)
    omics_tensor = torch.from_numpy(np.concatenate(all_raw_omics, axis=0))
    img_tensor = torch.from_numpy(np.concatenate(all_image_features, axis=0))

    # Image mask: True if patient has nonzero WSI embedding
    image_mask = img_tensor.abs().sum(dim=1) > 0

    print(f"\n--- Feature Extraction Summary ---")
    print(f"  Text embeddings:  {text_tensor.shape}")     # [N, 768]
    print(f"  Raw omics data:   {omics_tensor.shape}")     # [N, 216]
    print(f"  Image features:   {img_tensor.shape}")       # [N, 1024]
    print(f"  Patients with WSI: {image_mask.sum().item()}/{len(image_mask)}")

    # --- Cache extracted features ---
    ckpt_dir = os.path.join(config["path_prefix"], "checkpoints", config.get("ckpt_dir_name", "stage1")) + "/"
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(text_tensor, os.path.join(ckpt_dir, "tcga_train_text_embeds.pt"))
    torch.save(omics_tensor, os.path.join(ckpt_dir, "tcga_train_raw_omics_data.pt"))
    torch.save(img_tensor, os.path.join(ckpt_dir, "tcga_train_img_features.pt"))

    # --- Train ---
    print("\nStarting Stage 1 alignment training...")
    train_stage1(
        text_tensor, omics_tensor, img_tensor, image_mask,
        device=str(device),
        stage1_loss=config.get("stage1_loss", "mse"),
        omics_encoder_type=config.get("omics_encoder_type", "mlp"),
        codebook_k=int(config.get("codebook_k", 256)),
        ckpt_dir_name=config.get("ckpt_dir_name", "stage1"),
        codebook_type=config.get("codebook_type", "vq_ema"),
        stage1_temp=config.get("stage1_temp", 0.07),
        stage1_hard_neg_k=config.get("stage1_hard_neg_k", 0),
    )
