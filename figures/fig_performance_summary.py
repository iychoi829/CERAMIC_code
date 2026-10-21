"""3-panel performance-summary figure that complements fig_degradation_per_cancer.

Six methods (CERAMIC, M3Care, ShaSpec, MAP, FlexMoE, FuseMoE) read from the
six-method results table (results_published_baselines_summary_2.csv). LiMoE and
mmFormer were removed from the manuscript (advisor decision 2026-07-28) because
they could not be run; this figure matches the six-method text.

Layout (matches the manuscript figure):
  Panel a (top left)  — PDR grouped bars, one bar per benchmark group.
  Panel c (top right) — pairwise win / tie / loss of CERAMIC vs each baseline.
  Panel b (bottom)    — rank heatmap under deterministic modality dropout at
                        MR = 0.4 / 0.8 (TCGA + MIMIC-IV) plus Multimodal-AD
                        random missingness. Cells without a run are shown n/a
                        and ranks are computed among available methods only.
"""

from __future__ import annotations

import os
import re

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from _paths import PERFORMANCE_CSV as CSV, OUT_DIR  # noqa: E402

OUT = os.path.join(OUT_DIR, "fig_performance_summary.png")

MODELS = ["CERAMIC", "M3Care", "ShaSpec", "MAP", "FlexMoE", "FuseMoE"]
ACCENT = "#C9603B"          # CERAMIC highlight (orange, as in manuscript figure)
NAVY = "#2E4A6B"
_INK = "#222222"
_GREY = "#888888"

GROUP_COLORS = {
    "TCGA Pan-Cancer": "#2E4A6B",
    "TCGA per-cancer": "#8FAECC",
    "MIMIC-IV":        "#C97B4F",
    "Multimodal-AD":   "#9AA0AD",
}

RANDOM_DATASETS = {
    "TCGA Pan-Cancer": ["TCGA-Pan-Cancer-Random"],
    "TCGA per-cancer": [f"TCGA-{c}-Random" for c in [
        "BLCA", "BRCA", "COAD", "HNSC", "KIRC", "KIRP", "LGG",
        "LUAD", "LUSC", "OV", "SARC", "STAD", "THCA", "UCEC",
    ]],
    "MIMIC-IV":        ["MIMIC-IV-Random"],
    "Multimodal-AD":   ["Multimodal-AD-Random"],
}

ALL_MRS = [0.4, 0.8]
DETERMINISTIC_CONDS = (
    [(f"TCGA-Pan-Cancer-{m}", mr, f"{int(mr*100)}%")
     for m in ["WSI", "RPPA", "Report"] for mr in ALL_MRS]
    + [(f"MIMIC-IV-{m}", mr, f"{int(mr*100)}%")
       for m in ["CXR", "Labs", "Notes"] for mr in ALL_MRS]
    + [("Multimodal-AD-Random", mr, f"{int(mr*100)}%") for mr in ALL_MRS]
)


def _ns(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(width=0.6, length=3, colors=_INK)


def parse_cell(cell):
    if not isinstance(cell, str):
        return (np.nan, np.nan)
    m = re.match(r"\s*([-\d.]+)\s*(?:±\s*([-\d.]+))?", cell)
    if not m or not m.group(1):
        return (np.nan, np.nan)
    return float(m.group(1)), float(m.group(2)) if m.group(2) else 0.0


def parse_csv():
    """Return {dataset_name: {model: {mr: (mean, std)}}}."""
    lines = open(CSV).read().splitlines()
    blocks = {}
    i = 0
    while i < len(lines):
        first = lines[i].split(",")[0]
        if not first.startswith("Dataset:"):
            i += 1
            continue
        parts = lines[i].split(",")
        name = first.replace("Dataset:", "").strip()
        mrs = []
        for k, c in enumerate(parts[1:], 1):
            m = re.search(r"Missing Ratio\s*=\s*([\d.]+)", c)
            if m:
                mrs.append((k, float(m.group(1))))
        models = {}
        j = i + 2
        while j < len(lines) and lines[j].split(",")[0].strip() in MODELS:
            cells = lines[j].split(",")
            row = {}
            for col_k, mr_v in mrs:
                cell = cells[col_k] if col_k < len(cells) else ""
                mean, std = parse_cell(cell)
                if not np.isnan(mean):
                    row[mr_v] = (mean, std)
            models[cells[0].strip()] = row
            j += 1
        if models:
            blocks[name] = models
        i = j
    return blocks


def pdr(c0, c8):
    if np.isnan(c0) or np.isnan(c8) or c0 <= 0:
        return np.nan
    return (c0 - c8) / c0


def panel_A(ax, blocks):
    """Grouped PDR bars: 4 benchmark bars per method, 6 methods."""
    _ns(ax)
    groups = list(GROUP_COLORS.keys())
    n_groups = len(groups)
    bar_w = 0.19

    table = {}
    for m in MODELS:
        table[m] = {}
        for g in groups:
            vals = []
            for ds in RANDOM_DATASETS[g]:
                blk = blocks.get(ds, {}).get(m, {})
                c0 = blk.get(0.0, (np.nan, np.nan))[0]
                c8 = blk.get(0.8, (np.nan, np.nan))[0]
                p = pdr(c0, c8)
                if not np.isnan(p):
                    vals.append(p)
            if len(vals) == 0:
                table[m][g] = (np.nan, np.nan)
            else:
                table[m][g] = (np.mean(vals),
                               np.std(vals) if len(vals) > 1 else 0.0)

    x_positions = np.arange(len(MODELS))
    for gi, g in enumerate(groups):
        means = [table[m][g][0] for m in MODELS]
        stds = [table[m][g][1] for m in MODELS]
        offset = (gi - (n_groups - 1) / 2) * bar_w
        ax.bar(
            x_positions + offset, means, width=bar_w,
            yerr=stds, error_kw=dict(ecolor=_INK, lw=0.8, capsize=2.4),
            color=GROUP_COLORS[g], edgecolor="none", label=g,
        )

    ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=1)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(MODELS, fontsize=13, rotation=20, ha="right")
    for t in ax.get_xticklabels():
        if t.get_text() == "CERAMIC":
            t.set_color(ACCENT)
            t.set_fontweight("bold")
    ax.set_ylabel("PDR", fontsize=14, color=_INK)
    ax.tick_params(axis="y", labelsize=12)
    ax.yaxis.grid(True, alpha=0.15, lw=0.4)
    ax.set_axisbelow(True)

    handles = [Line2D([0], [0], marker="s", color="w",
                      markerfacecolor=GROUP_COLORS[g], markersize=12, label=g)
               for g in groups]
    ax.legend(handles=handles, loc="upper left", fontsize=11.5, ncol=2,
              frameon=False, handletextpad=0.4, labelspacing=0.4,
              columnspacing=1.0)


def panel_B(ax, blocks):
    """Rank heatmap with C-index / AUC annotations; n/a for missing runs."""
    n_methods = len(MODELS)
    n_conds = len(DETERMINISTIC_CONDS)
    values = np.full((n_methods, n_conds), np.nan)
    for j, (ds, mr, _label) in enumerate(DETERMINISTIC_CONDS):
        for mi, m in enumerate(MODELS):
            values[mi, j] = blocks.get(ds, {}).get(m, {}).get(
                mr, (np.nan, np.nan))[0]

    # Rank within each column among available methods (1 = highest score).
    ranks = np.full_like(values, np.nan)
    for j in range(n_conds):
        col = values[:, j]
        avail = np.where(~np.isnan(col))[0]
        order = avail[np.argsort(-col[avail])]
        for rk, mi in enumerate(order):
            ranks[mi, j] = rk + 1

    cmap = LinearSegmentedColormap.from_list(
        "rank", [(0.0, NAVY), (0.5, "#FFFFFF"), (1.0, "#C96A3B")]
    )
    masked = np.ma.masked_invalid(ranks)
    cmap.set_bad("#EDEDED")
    im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=1, vmax=n_methods,
                   interpolation="nearest")

    for i in range(n_methods):
        for j in range(n_conds):
            r = ranks[i, j]
            v = values[i, j]
            if np.isnan(r):
                ax.text(j, i, "n/a", ha="center", va="center",
                        fontsize=9, color=_GREY)
                continue
            txt_color = "white" if (r == 1 or r == n_methods) else _INK
            ax.text(j, i, f"{int(r)}\n{v:.3f}",
                    ha="center", va="center", fontsize=9.5, color=txt_color,
                    fontweight="bold" if r == 1 else "normal")

    ax.set_xticks(range(n_conds))
    ax.set_xticklabels([""] * n_conds)
    ax.set_yticks(range(n_methods))
    ax.set_yticklabels(MODELS, fontsize=13)
    for t in ax.get_yticklabels():
        if t.get_text() == "CERAMIC":
            t.set_color(ACCENT)
            t.set_fontweight("bold")
    ax.tick_params(length=0)

    minor_seps = (1.5, 3.5, 7.5, 9.5)
    major_seps = (5.5, 11.5)
    y_top = -0.5
    y_bottom = n_methods - 0.5
    for sep_x in minor_seps:
        ax.vlines(sep_x, y_top, y_bottom, color="#444444", lw=1.4,
                  alpha=0.6, zorder=6, clip_on=False)
    for sep_x in major_seps:
        ax.vlines(sep_x, y_top, y_bottom, color="#111111", lw=2.6,
                  alpha=0.95, zorder=7, clip_on=False)

    group_spans = [
        (0, 1, "WSI", NAVY),
        (2, 3, "RPPA", NAVY),
        (4, 5, "Report", NAVY),
        (6, 7, "CXR", "#B07530"),
        (8, 9, "Labs", "#B07530"),
        (10, 11, "Notes", "#B07530"),
        (12, 13, "Random", "#6E7480"),
    ]
    ax.set_ylim(n_methods + 2.6, -0.5)

    mr_y = n_methods - 0.15
    bracket_y = n_methods + 0.55
    label_y = n_methods + 1.15
    super_y = n_methods + 2.10

    for j, (_ds, mr, _) in enumerate(DETERMINISTIC_CONDS):
        ax.text(j, mr_y, f"{int(mr*100)}%",
                ha="center", va="top", fontsize=11, color=_INK, clip_on=False)

    for lo, hi, label, color in group_spans:
        ax.plot([lo - 0.45, hi + 0.45], [bracket_y, bracket_y],
                color=color, lw=5.5, solid_capstyle="butt", clip_on=False,
                zorder=8)
        ax.text((lo + hi) / 2, label_y, label,
                ha="center", va="center", fontsize=12.5,
                fontweight="bold", color=color, clip_on=False)

    ax.text(2.5, super_y, "TCGA modality dropout",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color=NAVY, clip_on=False)
    ax.text(8.5, super_y, "MIMIC-IV modality dropout",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="#B07530", clip_on=False)
    ax.text(12.5, super_y, "Multimodal-AD",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="#6E7480", clip_on=False)

    cbar = plt.colorbar(im, ax=ax, shrink=0.55, pad=0.015, aspect=22)
    cbar.set_ticks([1, 2, 3, 4, 5, 6])
    cbar.set_label("Rank (1 = best)", fontsize=11, color=_INK)
    cbar.ax.tick_params(labelsize=10)
    cbar.outline.set_visible(False)


def panel_C(ax, blocks):
    """Pairwise win / tie / loss of CERAMIC vs each baseline.

    Conditions: every (dataset, MR > 0) cell available — 17 random-missing
    datasets × MRs {0.2, 0.4, 0.8} plus the deterministic conditions — dropping
    cells where either method lacks a run.
    """
    _ns(ax)
    baselines = [m for m in MODELS if m != "CERAMIC"]
    probes = []
    for _g, ds_list in RANDOM_DATASETS.items():
        for ds in ds_list:
            for mr in [0.2, 0.4, 0.8]:
                probes.append((ds, mr))
    for ds, mr, _ in DETERMINISTIC_CONDS:
        probes.append((ds, mr))

    TIE_TOL = 0.005
    results = {}
    for b in baselines:
        wins = ties = losses = 0
        for ds, mr in probes:
            c_c = blocks.get(ds, {}).get("CERAMIC", {}).get(
                mr, (np.nan, np.nan))[0]
            c_b = blocks.get(ds, {}).get(b, {}).get(mr, (np.nan, np.nan))[0]
            if np.isnan(c_c) or np.isnan(c_b):
                continue
            d = c_c - c_b
            if abs(d) <= TIE_TOL:
                ties += 1
            elif d > 0:
                wins += 1
            else:
                losses += 1
        results[b] = dict(wins=wins, ties=ties, losses=losses)

    y = np.arange(len(baselines))
    w_win, w_tie, w_loss = [], [], []
    for b in baselines:
        r = results[b]
        tot = max(r["wins"] + r["ties"] + r["losses"], 1)
        w_win.append(r["wins"] / tot)
        w_tie.append(r["ties"] / tot)
        w_loss.append(r["losses"] / tot)
    w_win, w_tie, w_loss = map(np.array, (w_win, w_tie, w_loss))

    ax.barh(y, w_win, color="#C97B4F", edgecolor="none", height=0.62,
            label="CERAMIC wins")
    ax.barh(y, w_tie, left=w_win, color="#C9CDD4", edgecolor="none",
            height=0.62, label="tie")
    ax.barh(y, w_loss, left=w_win + w_tie, color=NAVY, edgecolor="none",
            height=0.62, label="baseline wins")

    for i, b in enumerate(baselines):
        win_pct = w_win[i] * 100
        tie_pct = w_tie[i] * 100
        loss_pct = w_loss[i] * 100
        ax.text(w_win[i] / 2, i, f"{win_pct:.0f}%",
                ha="center", va="center", fontsize=13,
                fontweight="bold", color="white")
        if tie_pct >= 5:
            ax.text(w_win[i] + w_tie[i] / 2, i, f"{tie_pct:.0f}%",
                    ha="center", va="center", fontsize=11, color=_INK)
        if loss_pct >= 5:
            ax.text(w_win[i] + w_tie[i] + w_loss[i] / 2, i,
                    f"{loss_pct:.0f}%", ha="center", va="center",
                    fontsize=11, color="white", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(baselines, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=12)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=3,
              frameon=False, fontsize=12, handletextpad=0.5)
    ax.xaxis.grid(True, alpha=0.15, lw=0.4)
    ax.set_axisbelow(True)


def main():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    blocks = parse_csv()

    fig = plt.figure(figsize=(18, 15))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[0.85, 1.15],
        width_ratios=[1.1, 1.0],
        hspace=0.32, wspace=0.28,
        left=0.075, right=0.965, top=0.94, bottom=0.06,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    panel_A(ax_a, blocks)
    ax_a.set_title("a   Performance degradation rate distribution",
                   fontsize=16, fontweight="bold", loc="left", pad=12,
                   color=_INK)

    ax_c = fig.add_subplot(gs[0, 1])
    panel_C(ax_c, blocks)
    ax_c.set_title("c   CERAMIC vs baseline",
                   fontsize=16, fontweight="bold", loc="left", pad=12,
                   color=_INK)

    ax_b = fig.add_subplot(gs[1, :])
    panel_B(ax_b, blocks)
    ax_b.set_title("b   Rank under modality dropout",
                   fontsize=16, fontweight="bold", loc="left", pad=12,
                   color=_INK)

    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
