"""Build {hadm_id: 768d_embedding} pkl from MIMIC CSVs using a text encoder.

This enables fast MIMIC Stage 2 by avoiding live ModernBERT inference per batch.
Outputs `data/mimic/assembled/text_embeddings.pkl` which MIMICDatasetV2 reads.

Usage:
    python scripts/build_mimic_text_embeddings_pkl.py \
        --encoder thomas-sounack/BioClinical-ModernBERT-base \
        --batch-size 64 \
        --max-len 256

The output dim follows the encoder (768 for base, 1024 for large).
"""

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="thomas-sounack/BioClinical-ModernBERT-base")
    p.add_argument("--data-dir", default=os.path.join(os.environ.get("CERAMIC_DATA", "data"), "mimic", "assembled"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--out", default=None, help="Output pkl path (defaults to data_dir/text_embeddings.pkl)")
    args = p.parse_args()

    out = args.out or os.path.join(args.data_dir, "text_embeddings.pkl")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[build_mimic_text_embeddings_pkl] encoder={args.encoder}, device={device}")
    print(f"[build_mimic_text_embeddings_pkl] reading CSVs from {args.data_dir}")
    print(f"[build_mimic_text_embeddings_pkl] writing pkl to {out}")

    # Load all splits
    splits = ["train", "val", "test"]
    dfs = []
    for s in splits:
        path = os.path.join(args.data_dir, f"mimic_{s}.csv")
        if not os.path.exists(path):
            print(f"WARNING: missing {path}, skipping")
            continue
        df = pd.read_csv(path)
        df["_split"] = s
        dfs.append(df)
        print(f"  loaded {s}: {len(df)} rows")
    df = pd.concat(dfs, ignore_index=True)
    print(f"Total rows: {len(df)}")
    if "hadm_id" not in df.columns:
        print("ERROR: hadm_id column missing in CSV")
        sys.exit(1)

    # Deduplicate by hadm_id (keep first occurrence, train first)
    df["_split_pri"] = df["_split"].map({"train": 0, "val": 1, "test": 2})
    df = df.sort_values("_split_pri").drop_duplicates(subset=["hadm_id"], keep="first").reset_index(drop=True)
    print(f"After dedupe: {len(df)} unique hadm_ids")

    # Tokenizer + model
    print(f"Loading {args.encoder} ...")
    tok = AutoTokenizer.from_pretrained(args.encoder, use_fast=True)
    model = AutoModel.from_pretrained(args.encoder).to(device).eval()
    hidden = model.config.hidden_size
    print(f"  hidden_size = {hidden}")

    # Iterate batches
    text_col = "text" if "text" in df.columns else (
        "discharge_text" if "discharge_text" in df.columns else None
    )
    if text_col is None:
        print(f"ERROR: cannot find text column. cols = {list(df.columns)[:30]}")
        sys.exit(1)

    embeddings = {}
    n_batches = (len(df) + args.batch_size - 1) // args.batch_size

    with torch.no_grad():
        for bi in range(n_batches):
            lo = bi * args.batch_size
            hi = min(lo + args.batch_size, len(df))
            batch = df.iloc[lo:hi]
            texts = [str(t) if pd.notna(t) else "" for t in batch[text_col].tolist()]
            ids = batch["hadm_id"].tolist()

            tok_out = tok(
                texts, padding="max_length", max_length=args.max_len,
                truncation=True, return_tensors="pt",
            )
            input_ids = tok_out["input_ids"].to(device)
            attn = tok_out["attention_mask"].to(device)

            out_h = model(input_ids=input_ids, attention_mask=attn).last_hidden_state
            mask = attn.unsqueeze(-1).to(out_h.dtype)
            pooled = (out_h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            pooled_np = pooled.cpu().numpy().astype(np.float32)

            for hadm, vec in zip(ids, pooled_np):
                embeddings[hadm] = vec

            if bi % 25 == 0:
                print(f"  batch {bi}/{n_batches}  saved {len(embeddings)} embeddings")

    print(f"Total saved: {len(embeddings)}")
    print(f"Writing pkl → {out} ...")
    with open(out, "wb") as f:
        pickle.dump(embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("Done.")


if __name__ == "__main__":
    main()
