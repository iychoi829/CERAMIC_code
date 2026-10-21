#!/usr/bin/env python
"""Build individual-level cross-validation folds for the Multimodal-AD cohort.

Reads ad_{train,val,test}.csv from the assembled directory (one row per biospecimen with columns
individual, brain_region, pathology, has_rna, has_atac, split), assigns every individual to one of
n_folds label-stratified folds, and writes cv5/fold{k}/ad_{train,val,test}.csv where fold k is the
test set, fold (k+1) mod n_folds the validation set and the remaining folds the training set.
Feature pickles and the missing-table directory are linked into each fold directory so a fold can
be passed directly as data_root.

Usage:
    python scripts/data_assembly/make_ad_cv_folds.py --assembled $CERAMIC_DATA/multimodal_ad/assembled --n_folds 5 --seed 0
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

LINKED = ["rna_features.pkl", "atac_features.pkl", "composition.pkl", "feature_stats.pkl",
          "rna_pca_model.pkl", "atac_pca_model.pkl", "missing_tables"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assembled", required=True)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_name", default=None, help="sub-directory name (default cv<n_folds>)")
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(os.path.join(args.assembled, f"ad_{s}.csv")) for s in ("train", "val", "test")],
                   ignore_index=True)
    per_ind = df.groupby("individual").pathology.agg(lambda x: x.iloc[0])
    assert (df.groupby("individual").pathology.nunique() == 1).all(), "an individual has more than one label"
    individuals = per_ind.index.to_numpy()
    labels = per_ind.to_numpy()

    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    fold_of = {}
    for k, (_, test_idx) in enumerate(skf.split(individuals, labels)):
        for i in test_idx:
            fold_of[individuals[i]] = k
    df["fold"] = df.individual.map(fold_of)

    out_root = os.path.join(args.assembled, args.out_name or f"cv{args.n_folds}")
    for k in range(args.n_folds):
        d = os.path.join(out_root, f"fold{k}")
        os.makedirs(d, exist_ok=True)
        val_k = (k + 1) % args.n_folds
        split = np.where(df.fold == k, "test", np.where(df.fold == val_k, "val", "train"))
        fold_df = df.assign(split=split).drop(columns="fold")
        for s in ("train", "val", "test"):
            fold_df[fold_df.split == s].to_csv(os.path.join(d, f"ad_{s}.csv"), index=False)
        for name in LINKED:
            src = os.path.join(args.assembled, name)
            dst = os.path.join(d, name)
            if os.path.exists(src) and not os.path.lexists(dst):
                os.symlink(os.path.relpath(src, d), dst)
        counts = fold_df.split.value_counts().to_dict()
        print(f"fold{k}: {counts}  (test individuals: {(df.fold == k).groupby(df.individual).any().sum()})")
    print(f"written to {out_root}")


if __name__ == "__main__":
    main()
