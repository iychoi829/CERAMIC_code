"""Stage 1 on MIMIC-IV: align notes, labs and chest radiograph embeddings and build the three codebooks.

Usage:
    python run_stage1_mimic.py with task_mimic data_root=$CERAMIC_DATA/mimic/assembled \
        stage1_loss=info_nce stage1_temp=0.07

Checkpoints are written to $CERAMIC_ROOT/checkpoints/<ckpt_dir_name>/ (default: stage1).
"""

import copy
import os
import warnings

import numpy as np
import pytorch_lightning as pl
import torch
from ceramic.naming import canonical_stage1_loss
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from ceramic.config import ex
from ceramic.datamodules.mimic_datamodule import MIMICDataModuleV2, mimic_collate_fn
from ceramic.stage1.modern_quantizer import NormEMAVectorQuantizer

warnings.filterwarnings("ignore")


# ---------- Architecture (must match ceramic_v2/encoders.py) ----------

class OmicsEncoder(nn.Module):
    def __init__(self, input_dim, output_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class Projector(nn.Module):
    """Iter1 upgrade: LN+GELU+Dropout (was Linear+ReLU+Linear)."""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x):
        return self.net(x)


# ---------- Loss functions ----------

def compute_codebook_alignment_loss(cb_a, cb_b, temperature=0.1):
    cb_a = F.normalize(cb_a, dim=-1)
    cb_b = F.normalize(cb_b, dim=-1)
    sim = torch.matmul(cb_a, cb_b.T) / temperature
    labels = torch.arange(cb_a.size(0), device=cb_a.device)
    return F.cross_entropy(sim, labels)


def compute_diversity_loss(codebook):
    cb_norm = F.normalize(codebook, dim=-1)
    sim = torch.matmul(cb_norm, cb_norm.T)
    mask = 1.0 - torch.eye(codebook.size(0), device=codebook.device)
    return (sim * mask).pow(2).mean()


# ---------- Stage 1 Training ----------

def train_stage1_mimic(text_embeddings, raw_omics_data, image_features, image_mask,
                       ckpt_dir, epochs=200, lr=1e-3, device='cuda',
                       stage1_loss="mse", stage1_temp=0.07, stage1_hard_neg_k=0):
    """Joint alignment training for MIMIC's 3 modalities."""
    os.makedirs(ckpt_dir, exist_ok=True)

    SHARED_DIM = 2048
    NUM_CODES = 256
    # TEXT_DIM derived from encoder output (768 base, 1024 large)
    TEXT_DIM = text_embeddings.shape[1]
    OMICS_DIM = 768
    IMAGE_DIM = image_features.shape[1]  # 4096 for CXR

    text_embeddings = text_embeddings.to(device)
    raw_omics_data = raw_omics_data.to(device)
    image_features = image_features.to(device)
    image_mask = image_mask.to(device)

    n_with_image = image_mask.sum().item()
    print(f"\n--- MIMIC Stage 1 Training ---")
    print(f"  Patients: {len(text_embeddings)}, with CXR: {n_with_image}")
    print(f"  Lab features dim: {raw_omics_data.shape[1]}, CXR dim: {IMAGE_DIM}")

    # Trainable modules
    omics_encoder = OmicsEncoder(raw_omics_data.shape[1], OMICS_DIM).to(device)
    text_projector = Projector(TEXT_DIM, SHARED_DIM).to(device)
    omics_projector = Projector(OMICS_DIM, SHARED_DIM).to(device)
    img_projector = Projector(IMAGE_DIM, SHARED_DIM).to(device)

    # EMA quantizers
    text_quantizer = NormEMAVectorQuantizer(
        n_embed=NUM_CODES, embedding_dim=SHARED_DIM, beta=0.75, decay=0.99
    ).to(device)
    omics_quantizer = NormEMAVectorQuantizer(
        n_embed=NUM_CODES, embedding_dim=SHARED_DIM, beta=0.75, decay=0.99
    ).to(device)
    img_quantizer = NormEMAVectorQuantizer(
        n_embed=NUM_CODES, embedding_dim=SHARED_DIM, beta=0.75, decay=0.99
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(omics_encoder.parameters()) +
        list(text_projector.parameters()) +
        list(omics_projector.parameters()) +
        list(img_projector.parameters()),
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

        text_proj = text_projector(text_embeddings)
        omics_encoded = omics_encoder(raw_omics_data)
        omics_proj = omics_projector(omics_encoded)
        img_proj = img_projector(image_features)

        _, _, text_vq_loss, _ = text_quantizer(text_proj)
        _, _, omics_vq_loss, _ = omics_quantizer(omics_proj)

        img_vq_loss = torch.tensor(0.0, device=device)
        if n_with_image > 0:
            _, _, img_vq_loss, _ = img_quantizer(img_proj[image_mask])

        # Stage 1 alignment loss (default: mse)
        stage1_loss = canonical_stage1_loss(stage1_loss)
        if stage1_loss in ("info_nce", "info_nce_hard_neg"):
            from ceramic.stage1.info_nce_loss import info_nce_3modal
            hk = stage1_hard_neg_k if stage1_loss == "info_nce_hard_neg" else 0
            align_text_omics, align_text_img, align_omics_img = info_nce_3modal(
                text_proj, omics_proj, img_proj, image_mask,
                temperature=stage1_temp, hard_neg_k=hk,
            )
        else:
            align_text_omics = F.mse_loss(text_proj, omics_proj)
            align_text_img = torch.tensor(0.0, device=device)
            align_omics_img = torch.tensor(0.0, device=device)
            if n_with_image > 0:
                align_text_img = F.mse_loss(text_proj[image_mask], img_proj[image_mask])
                align_omics_img = F.mse_loss(omics_proj[image_mask], img_proj[image_mask])

        cb_align_to = compute_codebook_alignment_loss(
            text_quantizer.embed, omics_quantizer.embed)
        cb_align_ti = compute_codebook_alignment_loss(
            text_quantizer.embed, img_quantizer.embed)
        cb_align_oi = compute_codebook_alignment_loss(
            omics_quantizer.embed, img_quantizer.embed)

        diversity = (compute_diversity_loss(text_quantizer.embed) +
                     compute_diversity_loss(omics_quantizer.embed) +
                     compute_diversity_loss(img_quantizer.embed))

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

        if loss.item() < best_loss:
            best_loss = loss.item()
            patience_counter = 0
            torch.save(omics_encoder.state_dict(),
                       os.path.join(ckpt_dir, 'mimic_omics_encoder.pt'))
            torch.save(text_projector.state_dict(),
                       os.path.join(ckpt_dir, 'mimic_text_projector.pt'))
            torch.save(omics_projector.state_dict(),
                       os.path.join(ckpt_dir, 'mimic_omics_projector.pt'))
            torch.save(img_projector.state_dict(),
                       os.path.join(ckpt_dir, 'mimic_img_projector.pt'))
            torch.save(text_quantizer.embed.detach(),
                       os.path.join(ckpt_dir, 'mimic_text_codebook.pt'))
            torch.save(omics_quantizer.embed.detach(),
                       os.path.join(ckpt_dir, 'mimic_omics_codebook.pt'))
            torch.save(img_quantizer.embed.detach(),
                       os.path.join(ckpt_dir, 'mimic_img_codebook.pt'))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"[Epoch {epoch:3d}] loss={loss.item():.4f}  "
                  f"TO={align_text_omics.item():.4f}  "
                  f"TI={align_text_img.item():.4f}  "
                  f"OI={align_omics_img.item():.4f}  "
                  f"cb={((cb_align_to+cb_align_ti+cb_align_oi)/3).item():.4f}")

    print(f"\nBest loss: {best_loss:.4f}")
    print(f"Checkpoints saved to {ckpt_dir}")


# ---------- Data Extraction ----------

def extract_features(config):
    """Extract BERT embeddings + lab features + CXR embeddings from MIMIC."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = os.path.join(config["path_prefix"], "checkpoints", config.get("ckpt_dir_name", "stage1"))
    os.makedirs(ckpt_dir, exist_ok=True)

    # Check for cached features
    text_cache = os.path.join(ckpt_dir, "mimic_train_text_embeds.pt")
    omics_cache = os.path.join(ckpt_dir, "mimic_train_raw_omics_data.pt")
    img_cache = os.path.join(ckpt_dir, "mimic_train_img_features.pt")

    if all(os.path.exists(p) for p in [text_cache, omics_cache, img_cache]):
        print("Loading cached features...")
        text_tensor = torch.load(text_cache, weights_only=True)
        omics_tensor = torch.load(omics_cache, weights_only=True)
        img_tensor = torch.load(img_cache, weights_only=True)
    else:
        print("Extracting features from MIMIC dataset...")

        # Load dataset
        dm = MIMICDataModuleV2(config)
        dm.setup("fit")
        train_dataset = dm.train_dataset

        dataloader = DataLoader(
            train_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            collate_fn=mimic_collate_fn,
            pin_memory=True,
        )

        # /6: tokenize + encode text if dataset returns raw strings;
        # if dataset already returns pre-cached tensors (pkl exists), use directly.
        text_encoder_name = config.get(
            "text_encoder_name", "thomas-sounack/BioClinical-ModernBERT-base"
        )
        # Lazy-init: only load encoder if the first batch needs it.
        bert = None
        tokenizer = None
        max_text_len = config.get("max_text_len", 256)

        all_text_embeds = []
        all_omics = []
        all_images = []

        for batch_idx, batch in enumerate(dataloader):
            if batch_idx % 50 == 0:
                print(f"  batch {batch_idx}/{len(dataloader)}")

            all_omics.append(batch["omics"].numpy())
            all_images.append(batch["image"].numpy())

            text_data = batch["text"]
            if torch.is_tensor(text_data):
                # Pre-cached embeddings (from text_embeddings.pkl) — use directly.
                all_text_embeds.append(text_data.float().cpu())
            else:
                # Raw strings — load encoder once, then tokenize + encode each batch.
                if bert is None:
                    print(f"Loading text encoder '{text_encoder_name}' for embedding extraction...")
                    bert = AutoModel.from_pretrained(text_encoder_name).to(device).eval()
                    tokenizer = AutoTokenizer.from_pretrained(text_encoder_name, use_fast=True)
                tok_out = tokenizer(
                    list(text_data), padding="max_length", max_length=max_text_len,
                    truncation=True, return_tensors="pt",
                )
                input_ids = tok_out["input_ids"].to(device)
                attention_mask = tok_out["attention_mask"].to(device)
                with torch.no_grad():
                    hidden = bert(
                        input_ids=input_ids, attention_mask=attention_mask,
                    ).last_hidden_state
                    mask_exp = attention_mask.unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask_exp).sum(1) / mask_exp.sum(1).clamp(min=1e-6)
                    all_text_embeds.append(pooled.cpu())

        text_tensor = torch.cat(all_text_embeds, dim=0)
        omics_tensor = torch.from_numpy(np.concatenate(all_omics, axis=0))
        img_tensor = torch.from_numpy(np.concatenate(all_images, axis=0))

        # Cache
        torch.save(text_tensor, text_cache)
        torch.save(omics_tensor, omics_cache)
        torch.save(img_tensor, img_cache)

    # Image mask: nonzero CXR embedding
    image_mask = img_tensor.abs().sum(dim=1) > 0

    print(f"\n--- Feature Extraction Summary ---")
    print(f"  Text embeddings:  {text_tensor.shape}")
    print(f"  Lab features:     {omics_tensor.shape}")
    print(f"  CXR features:     {img_tensor.shape}")
    print(f"  With CXR: {image_mask.sum().item()}/{len(image_mask)}")

    return text_tensor, omics_tensor, img_tensor, image_mask, ckpt_dir


@ex.automain
def main(_config, image_input_dim=4096, omics_input_dim=150):
    _config = copy.deepcopy(_config)
    pl.seed_everything(_config["seed"])

    text_tensor, omics_tensor, img_tensor, image_mask, ckpt_dir = extract_features(_config)

    print("\nStarting MIMIC Stage 1 alignment training...")
    train_stage1_mimic(
        text_tensor, omics_tensor, img_tensor, image_mask,
        ckpt_dir=ckpt_dir, device=str(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
        stage1_loss=_config.get("stage1_loss", "mse"),
        stage1_temp=_config.get("stage1_temp", 0.07),
        stage1_hard_neg_k=_config.get("stage1_hard_neg_k", 0),
    )
