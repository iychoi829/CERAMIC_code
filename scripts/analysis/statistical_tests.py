#!/usr/bin/env python
"""Script 1: Statistical significance tests — CERAMIC vs each baseline.

For each dataset (TCGA, MIMIC, AD):
  - Parse results from CSV or logs
  - Pair CERAMIC with each baseline on matching conditions
  - Run Wilcoxon signed-rank test
  - Output summary CSV + printed table
"""

import csv
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

BASE_DIR = os.environ.get("CERAMIC_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT_DIR = os.path.join(BASE_DIR, "analysis_results")
os.makedirs(OUT_DIR, exist_ok=True)


# ──────────────────────────────────────────────
# 1. TCGA — from experiment_results.csv
# ──────────────────────────────────────────────
def load_tcga_results():
    """Return dict: method -> {(cancer, mr, mt, seed): test_cindex}."""
    path = os.path.join(BASE_DIR, "experiment_results.csv")
    results = defaultdict(dict)
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = row["method"]
            key = (row["cancer"], row["missing_ratio"], row["missing_type"], row["seed"])
            val = row["test_cindex"]
            if val and row["status"] == "completed":
                try:
                    results[method][key] = float(val)
                except ValueError:
                    pass
    return results


# ──────────────────────────────────────────────
# 2. MIMIC — from logs_mimic/*.log
# ──────────────────────────────────────────────
def parse_log_metric(filepath, metric_pattern):
    """Extract the last occurrence of a metric from a PL test table log."""
    value = None
    with open(filepath) as f:
        for line in f:
            m = re.search(metric_pattern, line)
            if m:
                value = float(m.group(1))
    return value


def parse_log_filename(filename, prefix):
    """Parse filename like mimic_ceramic_mr02_both_s0.log -> (method, mr, mt, seed)."""
    name = os.path.basename(filename)
    name = name.replace(f"{prefix}_", "", 1)  # remove prefix
    name = name.replace(".log", "")
    # Pattern: {method}_mr{XX}_{missing_type}_s{seed}
    m = re.match(r"(.+)_mr(\d{2})_(\w+)_s(\d+)$", name)
    if not m:
        return None
    method = m.group(1)
    mr = f"0.{m.group(2)}" if m.group(2) != "00" else "0.0"
    # Normalize mr format: 0.02 -> 0.2, 0.04 -> 0.4, 0.08 -> 0.8
    mr_float = float(mr)
    if mr_float not in (0.0, 0.2, 0.4, 0.8):
        mr_float = float(m.group(2)) / 10.0  # e.g., 02 -> 0.2, 04 -> 0.4
    mr = str(mr_float)
    mt = m.group(3)
    seed = m.group(4)
    return method, mr, mt, seed


def load_mimic_results():
    """Return dict: method -> {(mr, mt, seed): test_cindex}."""
    log_dir = os.path.join(BASE_DIR, "logs_mimic")
    results = defaultdict(dict)
    for filepath in glob.glob(os.path.join(log_dir, "*.log")):
        parsed = parse_log_filename(filepath, "mimic")
        if parsed is None:
            continue
        method, mr, mt, seed = parsed
        val = parse_log_metric(filepath, r"test/concordance_index\s*.\s*([0-9.]+)")
        if val is not None:
            results[method][(mr, mt, seed)] = val
    return results


def load_ad_results():
    """Return dict: method -> {(mr, seed): test_auc}."""
    log_dir = os.path.join(BASE_DIR, "logs_ad")
    results = defaultdict(dict)
    for filepath in glob.glob(os.path.join(log_dir, "*.log")):
        parsed = parse_log_filename(filepath, "ad")
        if parsed is None:
            continue
        method, mr, mt, seed = parsed
        val = parse_log_metric(filepath, r"test/auc_macro\s*.\s*([0-9.]+)")
        if val is not None:
            results[method][(mr, seed)] = val
    return results


# ──────────────────────────────────────────────
# 3. Paired Wilcoxon signed-rank test
# ──────────────────────────────────────────────
def paired_wilcoxon(ceramic_scores, baseline_scores):
    """Return (delta_mean, p_value) or (delta_mean, NaN) if test fails."""
    ceramic_arr = np.array(ceramic_scores)
    baseline_arr = np.array(baseline_scores)
    delta = ceramic_arr - baseline_arr
    delta_mean = np.mean(delta)
    # Need at least 6 non-zero differences for Wilcoxon
    nonzero = np.sum(delta != 0)
    if len(ceramic_scores) < 6 or nonzero < 1:
        return delta_mean, float("nan")
    try:
        _, p = wilcoxon(ceramic_arr, baseline_arr, alternative="two-sided")
        return delta_mean, p
    except Exception:
        return delta_mean, float("nan")


def run_tests(dataset_name, ceramic_results, all_results, key_fn=None):
    """Run paired tests: CERAMIC vs every other method.

    Returns list of dicts for CSV output.
    """
    rows = []
    baselines = sorted([m for m in all_results if m != "ceramic"])
    ceramic = ceramic_results

    for bl_name in baselines:
        bl = all_results[bl_name]
        # Find common keys
        common_keys = sorted(set(ceramic.keys()) & set(bl.keys()))
        if not common_keys:
            continue
        cer_vals = [ceramic[k] for k in common_keys]
        bl_vals = [bl[k] for k in common_keys]
        delta, p_val = paired_wilcoxon(cer_vals, bl_vals)
        significant = "yes" if (not np.isnan(p_val) and p_val < 0.05) else "no"
        rows.append({
            "dataset": dataset_name,
            "baseline": bl_name,
            "n_pairs": len(common_keys),
            "ceramic_mean": f"{np.mean(cer_vals):.4f}",
            "baseline_mean": f"{np.mean(bl_vals):.4f}",
            "delta": f"{delta:.4f}",
            "p_value": f"{p_val:.6f}" if not np.isnan(p_val) else "NaN",
            "significant": significant,
        })
    return rows


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    all_rows = []

    # --- TCGA ---
    print("=" * 70)
    print("TCGA: Loading experiment_results.csv")
    tcga = load_tcga_results()
    methods = sorted(tcga.keys())
    print(f"  Methods found: {methods}")
    for m in methods:
        print(f"    {m}: {len(tcga[m])} entries")
    if "ceramic" in tcga:
        rows = run_tests("TCGA", tcga["ceramic"], tcga)
        all_rows.extend(rows)
    else:
        print("  WARNING: 'ceramic' not found in TCGA results!")

    # --- MIMIC ---
    print("\n" + "=" * 70)
    print("MIMIC: Loading logs_mimic/*.log")
    mimic = load_mimic_results()
    methods = sorted(mimic.keys())
    print(f"  Methods found: {methods}")
    for m in methods:
        print(f"    {m}: {len(mimic[m])} entries")
    if "ceramic" in mimic:
        rows = run_tests("MIMIC", mimic["ceramic"], mimic)
        all_rows.extend(rows)
    else:
        print("  WARNING: 'ceramic' not found in MIMIC results!")

    # --- AD ---
    print("\n" + "=" * 70)
    print("AD: Loading logs_ad/*.log")
    ad = load_ad_results()
    methods = sorted(ad.keys())
    print(f"  Methods found: {methods}")
    for m in methods:
        print(f"    {m}: {len(ad[m])} entries")
    if "ceramic" in ad:
        rows = run_tests("AD", ad["ceramic"], ad)
        all_rows.extend(rows)
    else:
        print("  WARNING: 'ceramic' not found in AD results!")

    # --- Save CSV ---
    out_path = os.path.join(OUT_DIR, "statistical_tests.csv")
    if all_rows:
        fieldnames = ["dataset", "baseline", "n_pairs", "ceramic_mean",
                       "baseline_mean", "delta", "p_value", "significant"]
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nSaved {len(all_rows)} rows to {out_path}")
    else:
        print("\nNo results to save!")

    # --- Print summary ---
    print("\n" + "=" * 70)
    print("STATISTICAL SIGNIFICANCE SUMMARY")
    print("=" * 70)
    header = f"{'Dataset':<8} {'Baseline':<20} {'N':>5} {'CERAMIC':>9} {'Baseline':>9} {'Delta':>8} {'p-value':>10} {'Sig?':>5}"
    print(header)
    print("-" * len(header))
    for row in all_rows:
        line = (f"{row['dataset']:<8} {row['baseline']:<20} {row['n_pairs']:>5} "
                f"{row['ceramic_mean']:>9} {row['baseline_mean']:>9} "
                f"{row['delta']:>8} {row['p_value']:>10} {row['significant']:>5}")
        print(line)

    # Summary counts
    print("\n--- Significance counts ---")
    for ds in ["TCGA", "MIMIC", "AD"]:
        ds_rows = [r for r in all_rows if r["dataset"] == ds]
        sig_count = sum(1 for r in ds_rows if r["significant"] == "yes")
        total = len(ds_rows)
        print(f"  {ds}: {sig_count}/{total} baselines significantly different from CERAMIC")

    # Win/loss summary
    print("\n--- CERAMIC win/loss (delta > 0 means CERAMIC better) ---")
    for ds in ["TCGA", "MIMIC", "AD"]:
        ds_rows = [r for r in all_rows if r["dataset"] == ds]
        wins = sum(1 for r in ds_rows if float(r["delta"]) > 0)
        losses = sum(1 for r in ds_rows if float(r["delta"]) < 0)
        ties = sum(1 for r in ds_rows if float(r["delta"]) == 0)
        print(f"  {ds}: wins={wins}, losses={losses}, ties={ties}")


if __name__ == "__main__":
    main()
