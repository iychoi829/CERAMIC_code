"""Iter2: One-shot script to extract and cache medical text embeddings.

Usage:
    python scripts/cache_text_embeddings.py tcga [pubmedbert|biomedbert|bioclinical]
    python scripts/cache_text_embeddings.py mimic [pubmedbert|biomedbert|bioclinical]

For TCGA: reads raw pathology reports from data/tcga/pathology_reports/.
For MIMIC: reads discharge notes from data/mimic/mimic-iv-note-2.2/.

Outputs:
    cache/tcga_text_embeds_{encoder}.pt  (Dict[patient_id -> Tensor[D]])
    cache/mimic_text_embeds_{encoder}.pt
"""

import argparse
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

# Paths
CODE_DIR = Path(os.environ.get("CERAMIC_ROOT", Path(__file__).resolve().parents[2]))
DATA_ROOT = Path(os.environ.get("CERAMIC_DATA", CODE_DIR / "data"))
CKPT_DIR = CODE_DIR / "cache"
HF_HOME = os.environ.get("HF_HOME")  # optional HuggingFace cache override

ENCODER_MAP = {
    "bert": "bert-base-uncased",
    "pubmedbert": "NeuML/pubmedbert-base-embeddings",
    "biomedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    "bioclinical": "thomas-sounack/BioClinical-ModernBERT-base",
}


def mean_pool(last_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1)


def extract_embeddings(
    texts: List[str],
    model,
    tokenizer,
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 512,
) -> torch.Tensor:
    all_embeds = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = out.last_hidden_state  # [B, L, D]
            emb = mean_pool(last_hidden, attention_mask).cpu()
            all_embeds.append(emb)
            if (i // batch_size) % 10 == 0:
                print(f"  batch {i // batch_size}: {len(all_embeds) * batch_size}/{len(texts)}")
    return torch.cat(all_embeds, dim=0)


def cache_tcga(encoder_key: str):
    """TCGA: iterate pan_cancer train/val/test CSVs, extract text by patient."""
    model_id = ENCODER_MAP[encoder_key]
    print(f"=== TCGA text caching with {encoder_key} ({model_id}) ===")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=HF_HOME)
    model = AutoModel.from_pretrained(model_id, cache_dir=HF_HOME).to(device)
    dim = model.config.hidden_size
    print(f"  embedding dim: {dim}")

    data_root = DATA_ROOT / "tcga" / "assembled" / "pan_cancer"
    output_cache: Dict[str, torch.Tensor] = {}

    for split in ["train", "val", "test"]:
        csv = data_root / f"tcga_{split}.csv"
        if not csv.exists():
            print(f"  skip {split}: {csv} not found")
            continue
        df = pd.read_csv(csv)
        # Find the text column
        text_col = None
        for col in ["text", "report", "pathology_report", "note"]:
            if col in df.columns:
                text_col = col
                break
        if text_col is None:
            print(f"  skip {split}: no text column in {df.columns.tolist()[:10]}")
            continue
        print(f"  {split}: {len(df)} samples, text col='{text_col}'")

        texts = df[text_col].fillna("").astype(str).tolist()
        pids = df["patient_id"].tolist() if "patient_id" in df.columns else [
            f"{split}_{i}" for i in range(len(df))
        ]

        embs = extract_embeddings(texts, model, tokenizer, device)
        for pid, emb in zip(pids, embs):
            output_cache[pid] = emb.to(torch.float32)

    out_path = CKPT_DIR / f"tcga_text_embeds_{encoder_key}.pt"
    torch.save(output_cache, out_path)
    print(f"  saved {len(output_cache)} embeddings to {out_path}")


def cache_mimic(encoder_key: str):
    """MIMIC: iterate assembled train/val/test CSVs, extract discharge notes.

    MIMIC already has text_embeddings.pkl from a previous pipeline. This
    creates an alternative cache with the new encoder.
    """
    model_id = ENCODER_MAP[encoder_key]
    print(f"=== MIMIC text caching with {encoder_key} ({model_id}) ===")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=HF_HOME)
    model = AutoModel.from_pretrained(model_id, cache_dir=HF_HOME).to(device)
    dim = model.config.hidden_size
    print(f"  embedding dim: {dim}")

    data_root = DATA_ROOT / "mimic" / "assembled"
    output_cache: Dict[str, torch.Tensor] = {}

    # Read raw text via text_embeddings.pkl if it has the raw text field,
    # or from a text-specific csv. For now, assume a discharge_notes_text
    # file exists. TODO: adapt to actual pipeline.
    for split in ["train", "val", "test"]:
        csv = data_root / f"mimic_{split}.csv"
        if not csv.exists():
            print(f"  skip {split}: {csv} not found")
            continue
        df = pd.read_csv(csv)
        if "discharge_text" not in df.columns and "text" not in df.columns:
            print(f"  no raw text column in {split}, skipping (re-extract from notes.csv later)")
            continue
        text_col = "discharge_text" if "discharge_text" in df.columns else "text"
        texts = df[text_col].fillna("").astype(str).tolist()
        pids = df["hadm_id"].tolist() if "hadm_id" in df.columns else [
            f"{split}_{i}" for i in range(len(df))
        ]
        print(f"  {split}: {len(df)} samples")
        embs = extract_embeddings(texts, model, tokenizer, device)
        for pid, emb in zip(pids, embs):
            output_cache[str(pid)] = emb.to(torch.float32)

    out_path = CKPT_DIR / f"mimic_text_embeds_{encoder_key}.pt"
    torch.save(output_cache, out_path)
    print(f"  saved {len(output_cache)} embeddings to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["tcga", "mimic"])
    parser.add_argument(
        "encoder", choices=list(ENCODER_MAP.keys()), default="pubmedbert", nargs="?"
    )
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    start = time.time()
    if args.dataset == "tcga":
        cache_tcga(args.encoder)
    else:
        cache_mimic(args.encoder)
    print(f"Done in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
