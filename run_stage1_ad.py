"""Stage 1 on Multimodal-AD: align snRNA, snATAC and cell-composition features and build the three codebooks.

Usage:
    python run_stage1_ad.py with task_ad data_root=$CERAMIC_DATA/multimodal_ad/assembled

Checkpoints are written to $CERAMIC_ROOT/checkpoints/<ckpt_dir_name>/ (default: stage1).
"""

import copy
import os
import pickle
import warnings

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from ceramic.config import ex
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

def train_stage1_ad(rna_data, atac_data, comp_data, rna_mask, atac_mask,
                    ckpt_dir, epochs=200, lr=1e-3, device='cuda'):
    """Joint alignment training for AD's 3 modalities.

    Args:
        rna_data: [N, rna_dim] RNA features (raw, will be encoded)
        atac_data: [N, atac_dim] ATAC features (raw, will be encoded)
        comp_data: [N, comp_dim] Composition features (raw, will be encoded)
        rna_mask: [N] boolean, True if RNA is available for this sample
        atac_mask: [N] boolean, True if ATAC is available for this sample
        ckpt_dir: directory to save checkpoints
        epochs: number of training epochs
        lr: learning rate
        device: device string
    """
    os.makedirs(ckpt_dir, exist_ok=True)

    SHARED_DIM = 2048
    NUM_CODES = 256
    ENCODED_DIM = 768
    RNA_DIM = rna_data.shape[1]
    ATAC_DIM = atac_data.shape[1]
    COMP_DIM = comp_data.shape[1]

    rna_data = rna_data.to(device)
    atac_data = atac_data.to(device)
    comp_data = comp_data.to(device)
    rna_mask = rna_mask.to(device)
    atac_mask = atac_mask.to(device)

    n_with_rna = rna_mask.sum().item()
    n_with_atac = atac_mask.sum().item()
    n_complete = (rna_mask & atac_mask).sum().item()
    print(f"\n--- AD Stage 1 Training ---")
    print(f"  Samples: {len(rna_data)}, with RNA: {n_with_rna}, "
          f"with ATAC: {n_with_atac}, complete: {n_complete}")
    print(f"  RNA dim: {RNA_DIM}, ATAC dim: {ATAC_DIM}, Comp dim: {COMP_DIM}")

    # Trainable modules — 3 OmicsEncoders + 3 Projectors
    rna_encoder = OmicsEncoder(RNA_DIM, ENCODED_DIM).to(device)
    atac_encoder = OmicsEncoder(ATAC_DIM, ENCODED_DIM).to(device)
    comp_encoder = OmicsEncoder(COMP_DIM, ENCODED_DIM).to(device)

    rna_projector = Projector(ENCODED_DIM, SHARED_DIM).to(device)
    atac_projector = Projector(ENCODED_DIM, SHARED_DIM).to(device)
    comp_projector = Projector(ENCODED_DIM, SHARED_DIM).to(device)

    # EMA quantizers
    rna_quantizer = NormEMAVectorQuantizer(
        n_embed=NUM_CODES, embedding_dim=SHARED_DIM, beta=0.75, decay=0.99
    ).to(device)
    atac_quantizer = NormEMAVectorQuantizer(
        n_embed=NUM_CODES, embedding_dim=SHARED_DIM, beta=0.75, decay=0.99
    ).to(device)
    comp_quantizer = NormEMAVectorQuantizer(
        n_embed=NUM_CODES, embedding_dim=SHARED_DIM, beta=0.75, decay=0.99
    ).to(device)

    all_params = (
        list(rna_encoder.parameters()) +
        list(atac_encoder.parameters()) +
        list(comp_encoder.parameters()) +
        list(rna_projector.parameters()) +
        list(atac_projector.parameters()) +
        list(comp_projector.parameters())
    )

    optimizer = torch.optim.AdamW(all_params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=1,
        pct_start=20 / epochs, div_factor=25.0, final_div_factor=1000.0,
    )

    best_loss = float('inf')
    patience = 30
    patience_counter = 0

    for epoch in range(epochs):
        optimizer.zero_grad()

        # Encode all modalities
        rna_encoded = rna_encoder(rna_data)
        atac_encoded = atac_encoder(atac_data)
        comp_encoded = comp_encoder(comp_data)

        # Project to shared space
        rna_proj = rna_projector(rna_encoded)
        atac_proj = atac_projector(atac_encoded)
        comp_proj = comp_projector(comp_encoded)

        # VQ losses (composition always available, RNA/ATAC use masks)
        _, _, comp_vq_loss, _ = comp_quantizer(comp_proj)

        rna_vq_loss = torch.tensor(0.0, device=device)
        if n_with_rna > 0:
            _, _, rna_vq_loss, _ = rna_quantizer(rna_proj[rna_mask])

        atac_vq_loss = torch.tensor(0.0, device=device)
        if n_with_atac > 0:
            _, _, atac_vq_loss, _ = atac_quantizer(atac_proj[atac_mask])

        # Feature alignment losses (pairwise MSE on overlapping samples)
        # Comp is always available, so align comp with RNA and ATAC where available
        align_rna_comp = torch.tensor(0.0, device=device)
        if n_with_rna > 0:
            align_rna_comp = F.mse_loss(rna_proj[rna_mask], comp_proj[rna_mask])

        align_atac_comp = torch.tensor(0.0, device=device)
        if n_with_atac > 0:
            align_atac_comp = F.mse_loss(atac_proj[atac_mask], comp_proj[atac_mask])

        align_rna_atac = torch.tensor(0.0, device=device)
        if n_complete > 0:
            complete_mask = rna_mask & atac_mask
            align_rna_atac = F.mse_loss(rna_proj[complete_mask], atac_proj[complete_mask])

        # Codebook alignment losses
        cb_align_rc = compute_codebook_alignment_loss(
            rna_quantizer.embed, comp_quantizer.embed)
        cb_align_ac = compute_codebook_alignment_loss(
            atac_quantizer.embed, comp_quantizer.embed)
        cb_align_ra = compute_codebook_alignment_loss(
            rna_quantizer.embed, atac_quantizer.embed)

        # Diversity loss
        diversity = (compute_diversity_loss(rna_quantizer.embed) +
                     compute_diversity_loss(atac_quantizer.embed) +
                     compute_diversity_loss(comp_quantizer.embed))

        loss = (
            rna_vq_loss + atac_vq_loss + comp_vq_loss +
            1.0 * align_rna_comp +
            1.0 * align_atac_comp +
            0.5 * align_rna_atac +
            2.0 * (cb_align_rc + cb_align_ac + cb_align_ra) / 3.0 +
            0.1 * diversity
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            patience_counter = 0
            # Save all checkpoints
            torch.save(rna_encoder.state_dict(),
                       os.path.join(ckpt_dir, 'ad_rna_encoder.pt'))
            torch.save(atac_encoder.state_dict(),
                       os.path.join(ckpt_dir, 'ad_atac_encoder.pt'))
            torch.save(comp_encoder.state_dict(),
                       os.path.join(ckpt_dir, 'ad_comp_encoder.pt'))
            torch.save(rna_projector.state_dict(),
                       os.path.join(ckpt_dir, 'ad_rna_projector.pt'))
            torch.save(atac_projector.state_dict(),
                       os.path.join(ckpt_dir, 'ad_atac_projector.pt'))
            torch.save(comp_projector.state_dict(),
                       os.path.join(ckpt_dir, 'ad_comp_projector.pt'))
            torch.save(rna_quantizer.embed.detach(),
                       os.path.join(ckpt_dir, 'ad_rna_codebook.pt'))
            torch.save(atac_quantizer.embed.detach(),
                       os.path.join(ckpt_dir, 'ad_atac_codebook.pt'))
            torch.save(comp_quantizer.embed.detach(),
                       os.path.join(ckpt_dir, 'ad_comp_codebook.pt'))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"[Epoch {epoch:3d}] loss={loss.item():.4f}  "
                  f"RC={align_rna_comp.item():.4f}  "
                  f"AC={align_atac_comp.item():.4f}  "
                  f"RA={align_rna_atac.item():.4f}  "
                  f"cb={((cb_align_rc+cb_align_ac+cb_align_ra)/3).item():.4f}")

    print(f"\nBest loss: {best_loss:.4f}")
    print(f"Checkpoints saved to {ckpt_dir}")


# ---------- Data Loading ----------

def load_ad_features(config):
    """Load pre-computed AD features from assembled pickle files."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = config["data_root"]
    ckpt_dir = os.path.join(config["path_prefix"], "checkpoints", config.get("ckpt_dir_name", "stage1"))
    os.makedirs(ckpt_dir, exist_ok=True)

    # Check for cached tensors
    rna_cache = os.path.join(ckpt_dir, "ad_train_raw_rna.pt")
    atac_cache = os.path.join(ckpt_dir, "ad_train_raw_atac.pt")
    comp_cache = os.path.join(ckpt_dir, "ad_train_raw_comp.pt")

    if all(os.path.exists(p) for p in [rna_cache, atac_cache, comp_cache]):
        print("Loading cached AD features...")
        rna_tensor = torch.load(rna_cache, weights_only=True)
        atac_tensor = torch.load(atac_cache, weights_only=True)
        comp_tensor = torch.load(comp_cache, weights_only=True)
    else:
        print("Loading AD features from pickle files...")

        # Load train CSV for sample list
        csv_path = os.path.join(data_root, "ad_train.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Train CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)
        # Build sample keys as (individual, brain_region) tuples to match pickle keys
        sample_ids = list(zip(df["individual"], df["brain_region"]))
        print(f"  Train samples: {len(sample_ids)}")

        # Load pickle files
        rna_path = os.path.join(data_root, "rna_features.pkl")
        atac_path = os.path.join(data_root, "atac_features.pkl")
        comp_path = os.path.join(data_root, "composition.pkl")

        rna_dict = {}
        if os.path.exists(rna_path):
            with open(rna_path, "rb") as f:
                rna_dict = pickle.load(f)
            print(f"  RNA features: {len(rna_dict)} entries")

        atac_dict = {}
        if os.path.exists(atac_path):
            with open(atac_path, "rb") as f:
                atac_dict = pickle.load(f)
            print(f"  ATAC features: {len(atac_dict)} entries")

        comp_dict = {}
        if os.path.exists(comp_path):
            with open(comp_path, "rb") as f:
                comp_dict = pickle.load(f)
            print(f"  Composition features: {len(comp_dict)} entries")

        # Determine dimensions
        rna_dim = config.get("rna_input_dim", 256)
        atac_dim = config.get("atac_input_dim", 256)
        comp_dim = config.get("comp_input_dim", 34)

        if rna_dict:
            first_val = next(iter(rna_dict.values()))
            rna_dim = len(np.asarray(first_val).flatten())
        if atac_dict:
            first_val = next(iter(atac_dict.values()))
            atac_dim = len(np.asarray(first_val).flatten())
        if comp_dict:
            first_val = next(iter(comp_dict.values()))
            comp_dim = len(np.asarray(first_val).flatten())

        # Build arrays
        rna_array = np.zeros((len(sample_ids), rna_dim), dtype=np.float32)
        atac_array = np.zeros((len(sample_ids), atac_dim), dtype=np.float32)
        comp_array = np.zeros((len(sample_ids), comp_dim), dtype=np.float32)

        for i, sid in enumerate(sample_ids):
            if sid in rna_dict:
                feat = np.asarray(rna_dict[sid], dtype=np.float32).flatten()
                rna_array[i, :len(feat)] = feat[:rna_dim]
            if sid in atac_dict:
                feat = np.asarray(atac_dict[sid], dtype=np.float32).flatten()
                atac_array[i, :len(feat)] = feat[:atac_dim]
            if sid in comp_dict:
                feat = np.asarray(comp_dict[sid], dtype=np.float32).flatten()
                comp_array[i, :len(feat)] = feat[:comp_dim]

        rna_tensor = torch.from_numpy(rna_array)
        atac_tensor = torch.from_numpy(atac_array)
        comp_tensor = torch.from_numpy(comp_array)

        # Cache
        torch.save(rna_tensor, rna_cache)
        torch.save(atac_tensor, atac_cache)
        torch.save(comp_tensor, comp_cache)

    # Build availability masks (nonzero features)
    rna_mask = rna_tensor.abs().sum(dim=1) > 0
    atac_mask = atac_tensor.abs().sum(dim=1) > 0

    print(f"\n--- Feature Loading Summary ---")
    print(f"  RNA features:    {rna_tensor.shape}, available: {rna_mask.sum().item()}/{len(rna_mask)}")
    print(f"  ATAC features:   {atac_tensor.shape}, available: {atac_mask.sum().item()}/{len(atac_mask)}")
    print(f"  Comp features:   {comp_tensor.shape}")

    return rna_tensor, atac_tensor, comp_tensor, rna_mask, atac_mask, ckpt_dir


@ex.automain
def main(_config, rna_input_dim=256, atac_input_dim=256, comp_input_dim=34, num_classes=3):
    _config = copy.deepcopy(_config)
    pl.seed_everything(_config["seed"])

    rna_tensor, atac_tensor, comp_tensor, rna_mask, atac_mask, ckpt_dir = \
        load_ad_features(_config)

    print("\nStarting AD Stage 1 alignment training...")
    train_stage1_ad(
        rna_tensor, atac_tensor, comp_tensor, rna_mask, atac_mask,
        ckpt_dir=ckpt_dir,
        device=str(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
    )
