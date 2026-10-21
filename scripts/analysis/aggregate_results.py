#!/usr/bin/env python
"""Aggregate test metrics across seeds (and cross-validation folds) from a result directory.

Every Stage 2 run writes result/<run>/version_k/test_metrics.json. Run names follow
    <dataset>_<method>[_<cancer>]_mr<ratio>_<missing type>[_f<fold>]_seed<seed>
e.g. tcga_ceramic_pan_mr04_both_seed3, mimic_m3care_mr08_text_seed0, ad_ceramic_mr0_both_f2_seed7.

Usage:
    python scripts/analysis/aggregate_results.py result/ -o results.csv
"""
import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict

import pandas as pd

PATTERN = re.compile(
    r"^(?P<dataset>tcga|mimic|ad)_(?P<method>[a-z0-9_]+?)"
    r"(?:_(?P<cancer>pan|[A-Z]+))?_mr(?P<mr>\d+)_(?P<mtype>both|text|omics|image)"
    r"(?:_f(?P<fold>\d+))?_seed(?P<seed>\d+)$"
)
METRIC = {"tcga": "concordance_index", "mimic": "auc_macro", "ad": "auc_macro"}


def parse_mr(s: str) -> float:
    return 0.0 if len(s) <= 1 else int(s) / 10 ** (len(s) - 1)


def latest_metrics(run_dir: str):
    versions = sorted(glob.glob(os.path.join(run_dir, "version_*")),
                      key=lambda p: int(p.rsplit("_", 1)[-1]))
    for v in reversed(versions):
        f = os.path.join(v, "test_metrics.json")
        if os.path.exists(f):
            with open(f) as fh:
                return json.load(fh)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("-o", "--out", default="results_aggregated.csv")
    args = ap.parse_args()

    rows = []
    for run in sorted(os.listdir(args.result_dir)):
        m = PATTERN.match(run)
        if not m:
            continue
        metrics = latest_metrics(os.path.join(args.result_dir, run))
        if not metrics:
            continue
        key = METRIC[m["dataset"]]
        if key not in metrics or metrics[key] is None:
            continue
        rows.append(dict(dataset=m["dataset"], method=m["method"], cancer=m["cancer"] or "",
                         mr=parse_mr(m["mr"]), mtype=m["mtype"], fold=m["fold"],
                         seed=int(m["seed"]), value=float(metrics[key])))
    if not rows:
        raise SystemExit("no runs with test_metrics.json found")
    df = pd.DataFrame(rows)

    # average folds within a seed first (cross-validated cohorts)
    df = (df.groupby(["dataset", "method", "cancer", "mr", "mtype", "seed"], as_index=False)
            .value.mean())
    out = []
    for keys, g in df.groupby(["dataset", "method", "cancer", "mr", "mtype"]):
        n = len(g)
        mean = g.value.mean()
        sd = g.value.std(ddof=1) if n > 1 else float("nan")
        half = 1.96 * sd / math.sqrt(n) if n > 1 else float("nan")
        out.append(dict(zip(["dataset", "method", "cancer", "mr", "mtype"], keys),
                        n_seeds=n, mean=round(mean, 4), sd=round(sd, 4),
                        ci95_lo=round(mean - half, 4), ci95_hi=round(mean + half, 4)))
    res = pd.DataFrame(out).sort_values(["dataset", "cancer", "mtype", "mr", "method"])

    # performance degradation rate: (metric at MR 0 - metric at MR 0.8) / metric at MR 0
    pdr = []
    for (ds, me, ca, mt), g in res.groupby(["dataset", "method", "cancer", "mtype"]):
        g = g.set_index("mr")
        if 0.0 in g.index and 0.8 in g.index:
            pdr.append(dict(dataset=ds, method=me, cancer=ca, mtype=mt,
                            pdr=round((g.loc[0.0, "mean"] - g.loc[0.8, "mean"]) / g.loc[0.0, "mean"], 4)))
    res.to_csv(args.out, index=False)
    print(res.to_string(index=False))
    if pdr:
        pdr_path = os.path.splitext(args.out)[0] + "_pdr.csv"
        pd.DataFrame(pdr).to_csv(pdr_path, index=False)
        print(f"\nPDR written to {pdr_path}")
    print(f"\nwritten {args.out}")


if __name__ == "__main__":
    main()
