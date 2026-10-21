"""Per-cancer C-index degradation across missing ratios — 4×4 grid.

Panels (16 total): Pan-Cancer + 14 TCGA cancers + MIMIC-IV-Random.

All 6 models (CERAMIC, M3Care, ShaSpec, MAP, FlexMoE, FuseMoE) are read from
the six-method results table (results_published_baselines_summary_2.csv).
LiMoE and mmFormer were removed from the manuscript (advisor decision 2026-07-28)
because they could not be run; this figure matches the six-method text.
"""

from __future__ import annotations

import os
import re

import matplotlib.pyplot as plt
import numpy as np

from _paths import PERFORMANCE_CSV as CSV, OUT_DIR  # noqa: E402

OUT = os.path.join(OUT_DIR, "fig_degradation_per_cancer.png")

MRS = [0.0, 0.2, 0.4, 0.8]
MODELS = ["CERAMIC", "M3Care", "ShaSpec", "MAP", "FlexMoE", "FuseMoE"]

COLORS = {
    "CERAMIC":  "#D7263D",
    "M3Care":   "#4C78A8",
    "ShaSpec":  "#72B7B2",
    "MAP":      "#9D7CB8",
    "FlexMoE":  "#F58518",
    "FuseMoE":  "#54A24B",
}
LINEWIDTHS = {m: (2.6 if m == "CERAMIC" else 1.4) for m in MODELS}
ZORDERS = {m: (5 if m == "CERAMIC" else 3) for m in MODELS}
ALPHAS = {m: (1.0 if m == "CERAMIC" else 0.85) for m in MODELS}
MARKERSIZES = {m: (8 if m == "CERAMIC" else 5) for m in MODELS}

PANEL_ORDER = [
    "Pan-Cancer",
    "BRCA", "LGG", "LUAD", "BLCA",
    "UCEC", "HNSC", "KIRC", "KIRP",
    "LUSC", "STAD", "COAD", "OV",
    "SARC", "THCA",
    "MIMIC-IV",
]

# Map from short panel name → spreadsheet 'Dataset:' header.
PANEL_TO_BLOCK = {
    "Pan-Cancer": "Dataset: TCGA-Pan-Cancer-Random",
    "MIMIC-IV":   "Dataset: MIMIC-IV-Random",
    **{c: f"Dataset: TCGA-{c}-Random" for c in [
        "BLCA", "BRCA", "COAD", "HNSC", "KIRC", "KIRP", "LGG",
        "LUAD", "LUSC", "OV", "SARC", "STAD", "THCA", "UCEC",
    ]},
}


def parse_cell(cell):
    if not isinstance(cell, str):
        return (np.nan, np.nan)
    m = re.match(r"\s*([-\d.]+)\s*[±+/-]+\s*([-\d.]+)", cell)
    if not m:
        return (np.nan, np.nan)
    return float(m.group(1)), float(m.group(2))


def parse_csv():
    """Returns {panel_name: {model: array shape (4, 2) of (mean, std) per MR}}."""
    lines = open(CSV).read().splitlines()
    header_rows = {}
    for i, ln in enumerate(lines):
        first = ln.split(",")[0]
        if first.startswith("Dataset:"):
            header_rows[first.strip()] = i

    out = {}
    for panel, header in PANEL_TO_BLOCK.items():
        i = header_rows.get(header)
        if i is None:
            continue
        models = {}
        for j in range(i + 2, min(i + 11, len(lines))):
            cells = lines[j].split(",")
            mn = cells[0].strip()
            if mn not in MODELS:
                continue
            row = [parse_cell(cells[1 + k]) if 1 + k < len(cells) else (np.nan, np.nan)
                   for k in range(len(MRS))]
            models[mn] = np.array(row)
        if models:
            out[panel] = models
    return out


def plot_panel(ax, panel, data, panel_label):
    # Plot non-CERAMIC first so CERAMIC sits on top.
    layer_order = [m for m in MODELS if m != "CERAMIC"] + ["CERAMIC"]
    for m in layer_order:
        if m not in data:
            continue
        arr = data[m]
        mean = arr[:, 0]
        std = arr[:, 1]
        ax.plot(
            MRS, mean,
            color=COLORS[m], linewidth=LINEWIDTHS[m], zorder=ZORDERS[m],
            marker="o", markersize=MARKERSIZES[m], alpha=ALPHAS[m],
            markeredgecolor="white" if m == "CERAMIC" else None,
            markeredgewidth=0.8 if m == "CERAMIC" else 0,
            label=m,
        )
        ax.fill_between(
            MRS, mean - std, mean + std,
            color=COLORS[m], alpha=0.10 if m == "CERAMIC" else 0.05,
            linewidth=0, zorder=ZORDERS[m] - 1,
        )

    ax.set_title(panel_label, fontsize=15, fontweight="bold", pad=6)
    ax.set_xticks(MRS)
    ax.set_xticklabels([f"{int(r*100)}%" for r in MRS], fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    if "CERAMIC" in data:
        c0 = data["CERAMIC"][0, 0]
        c8 = data["CERAMIC"][-1, 0]
        delta = c0 - c8
        sign = "−" if delta >= 0 else "+"
        ax.text(
            0.97, 0.05, f"CERAMIC Δ = {sign}{abs(delta):.3f}",
            transform=ax.transAxes, fontsize=11, ha="right", va="bottom",
            color=COLORS["CERAMIC"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.88),
        )


def main():
    data = parse_csv()

    fig, axes = plt.subplots(4, 4, figsize=(18, 17), sharex=True)
    axes = axes.flatten()

    for ax_idx, panel in enumerate(PANEL_ORDER):
        ax = axes[ax_idx]
        d = data.get(panel, {})
        if not d:
            ax.axis("off")
            continue
        plot_panel(ax, panel, d, panel)

    fig.suptitle(
        "C-index degradation across missing ratios",
        fontsize=20, fontweight="bold", y=0.985,
    )
    fig.supxlabel("Missing ratio", fontsize=16, y=0.045)
    fig.supylabel("C-index", fontsize=16, x=0.005)

    handles = [plt.Line2D([0], [0], color=COLORS[m],
                          linewidth=3.0 if m == "CERAMIC" else 2.0,
                          marker="o",
                          markersize=11 if m == "CERAMIC" else 8,
                          label=m) for m in MODELS]
    fig.legend(
        handles=handles, loc="lower center",
        bbox_to_anchor=(0.5, 0.0), ncol=6, frameon=False, fontsize=14,
        handletextpad=0.6, columnspacing=1.4,
    )

    fig.tight_layout(rect=[0.018, 0.055, 1, 0.965])
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
