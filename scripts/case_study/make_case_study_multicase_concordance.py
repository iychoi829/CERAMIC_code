#!/usr/bin/env python
"""Final multi-case figures: CERAMIC retrieval inference versus RPPA truth."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ceramic-mpl-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch


ROOT = Path(os.environ.get("CERAMIC_ROOT", Path(__file__).resolve().parents[2]))
CASE_DIR = ROOT / "outputs/case_study/batch_30"
WSI_DIR = CASE_DIR / "wsi"
PAPER_DIR = ROOT / "outputs/case_study/figures"
SOURCE_DIR = ROOT / "outputs/case_study"
ARCHIVE_DIR = SOURCE_DIR / "figures/cohort30"
MAIN_STEM = PAPER_DIR / "fig_case_study_multicase_concordance"
COHORT_STEM = ARCHIVE_DIR / "fig_case_study_cohort30_concordance"
MAIN_SOURCE_DATA = SOURCE_DIR / "case_study_multicase_concordance_source_data.csv"
COHORT_SOURCE_DATA = SOURCE_DIR / "case_study_cohort30_concordance_source_data.csv"

# Six evenly spaced rows from the pre-specified selection order. This rule is
# fixed without reference to molecular agreement and includes weak as well as
# strong examples.
DISPLAY_ORDERS = [1, 6, 11, 16, 21, 26]

INK = "#24292F"
MUTED = "#68727D"
GREY = "#AAB3BC"
LIGHT = "#DDE2E7"
NAVY = "#34496C"
ORANGE = "#D3805D"
TEAL = "#167C78"
BLUE = "#3979A8"


for family in ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"):
    if any(item.name == family for item in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = family
        break
plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def display_name(name: str) -> str:
    mapping = {
        "ERALPHA": "ERα",
        "PKCALPHA": "PKCα",
        "PKCALPHA_pS657": "p-PKCα",
        "X1433EPSILON": "14-3-3ε",
        "X1433BETA": "14-3-3β",
        "X1433ZETA": "14-3-3ζ",
        "X4EBP1": "4E-BP1",
        "X4EBP1_pS65": "p-4E-BP1",
        "X4EBP1_pT37T46": "p-4E-BP1",
        "X53BP1": "53BP1",
        "MYOSINIIA_pS1943": "p-Myosin IIa",
        "PCADHERIN": "P-cadherin",
        "CYCLINB1": "Cyclin B1",
        "CASPASE8": "Caspase-8",
    }
    if name in mapping:
        return mapping[name]
    value = name.replace("_p", " p").replace("_", " ")
    return value if len(value) <= 18 else value[:17] + "…"


def clean_axis(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(axis="both", labelsize=6.4, colors=INK, length=2.3)
    if grid_axis:
        ax.grid(axis=grid_axis, color=LIGHT, lw=0.5, zorder=0)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    metrics = pd.read_csv(CASE_DIR / "case_metrics.csv").sort_values("selection_order")
    proteins = pd.read_csv(CASE_DIR / "protein_profiles.csv")
    traces = pd.read_json(CASE_DIR / "case_traces.json", orient="index").to_dict("index")
    return metrics, proteins, traces


def marker_frame(patient: pd.DataFrame, trace: dict) -> pd.DataFrame:
    order = trace["displayed_proteins"]
    shown = patient[patient["protein"].isin(order)].copy()
    shown["order"] = shown["protein"].map({name: idx for idx, name in enumerate(order)})
    return shown.sort_values("order")


def make_main(metrics: pd.DataFrame, proteins: pd.DataFrame, traces: dict[str, dict]) -> None:
    selected = metrics[metrics["selection_order"].isin(DISPLAY_ORDERS)].sort_values("selection_order")
    assert len(selected) == 6
    main_source = proteins[proteins["patient_id"].isin(selected["patient_id"])].copy()
    main_source = main_source.merge(
        selected[["patient_id", "selection_order"]], on="patient_id", how="left"
    ).sort_values(["selection_order", "protein"])
    main_source.to_csv(MAIN_SOURCE_DATA, index=False)

    fig = plt.figure(figsize=(11.8, 12.6), dpi=260, facecolor="white")
    grid = fig.add_gridspec(
        6,
        3,
        width_ratios=[1.18, 1.02, 0.82],
        left=0.035,
        right=0.985,
        top=0.940,
        bottom=0.045,
        hspace=0.58,
        wspace=0.38,
    )
    fig.text(0.205, 0.990, "Patient H&E (model input)", ha="center", va="top",
             fontsize=9.5, fontweight="bold", color=NAVY)
    fig.text(0.565, 0.990, "CERAMIC imputed omics vs measured RPPA", ha="center",
             va="top", fontsize=9.5, fontweight="bold", color=NAVY)
    fig.text(0.865, 0.990, "All 216 RPPA proteins", ha="center", va="top",
             fontsize=9.5, fontweight="bold", color=NAVY)
    fig.text(0.865, 0.978, "imputed vs measured (ground truth)", ha="center", va="top",
             fontsize=7.5, color=MUTED)

    for row_idx, metric in enumerate(selected.itertuples(index=False)):
        patient_id = metric.patient_id
        patient = proteins[proteins["patient_id"].eq(patient_id)].copy()
        shown = marker_frame(patient, traces[patient_id])

        ax_img = fig.add_subplot(grid[row_idx, 0])
        image_path = WSI_DIR / f"{patient_id}.png"
        if patient_id == "TCGA-E2-A1B4" and (WSI_DIR / f"{patient_id}_highres.png").exists():
            image_path = WSI_DIR / f"{patient_id}_highres.png"
        ax_img.imshow(mpimg.imread(image_path))
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for spine in ax_img.spines.values():
            spine.set_visible(False)
        ax_img.text(0.00, 1.07, chr(ord("a") + row_idx), transform=ax_img.transAxes,
                    fontsize=12, fontweight="bold", color=INK, ha="left", va="bottom")
        ax_img.text(0.15, 1.07, f"{patient_id}  |  {metric.tumor_type}",
                    transform=ax_img.transAxes, fontsize=8.5, fontweight="bold",
                    color=INK, ha="left", va="bottom")

        ax_pair = fig.add_subplot(grid[row_idx, 1])
        yy = np.arange(len(shown))[::-1]
        inference = shown["codebook_derived_z"].to_numpy()
        truth = shown["measured_rppa_z"].to_numpy()
        for y, first, second in zip(yy, inference, truth):
            ax_pair.plot([first, second], [y, y], color=LIGHT, lw=2.0, zorder=1)
        ax_pair.scatter(inference, yy, s=36, color=ORANGE, edgecolor="white", lw=0.55,
                        label="CERAMIC imputed (RPPA withheld)", zorder=3)
        ax_pair.scatter(truth, yy, s=36, color=NAVY, edgecolor="white", lw=0.55,
                        label="Measured RPPA (ground truth)", zorder=3)
        ax_pair.axvline(0, color=GREY, lw=0.7, zorder=0)
        ax_pair.set_yticks(yy, [display_name(name) for name in shown["protein"]])
        ax_pair.set_xlabel("Standardized protein abundance (z-score)")
        ax_pair.set_ylabel("RPPA protein biomarkers", fontsize=7, color=INK)
        clean_axis(ax_pair, "x")
        if row_idx == 0:
            ax_pair.legend(frameon=False, fontsize=6.4, loc="lower right",
                           handletextpad=0.3, labelspacing=0.25)

        ax_scatter = fig.add_subplot(grid[row_idx, 2])
        x = patient["measured_rppa_z"].to_numpy()
        y = patient["codebook_derived_z"].to_numpy()
        marked = patient["protein"].isin(shown["protein"]).to_numpy()
        ax_scatter.scatter(x[~marked], y[~marked], s=9, color=GREY, alpha=0.65,
                           edgecolors="none", rasterized=True)
        ax_scatter.scatter(x[marked], y[marked], s=23, color=ORANGE, edgecolor="white",
                           lw=0.4, zorder=3)
        lo = min(x.min(), y.min()) - 0.15
        hi = max(x.max(), y.max()) + 0.15
        ax_scatter.plot([lo, hi], [lo, hi], color=LIGHT, lw=0.8, ls=(0, (4, 3)))
        slope, intercept = np.polyfit(x, y, 1)
        line = np.linspace(lo, hi, 100)
        ax_scatter.plot(line, slope * line + intercept, color=INK, lw=0.95)
        direction = (np.sign(x) == np.sign(y)).mean()
        top_direction = (np.sign(truth) == np.sign(inference)).mean()
        ax_scatter.text(
            0.04,
            0.96,
            f"agreement r = {metric.protein_pearson_r:.2f}\n"
            f"top markers: {int(round(top_direction * 6))}/6 matched",
            transform=ax_scatter.transAxes,
            ha="left",
            va="top",
            fontsize=6.5,
            color=INK,
        )
        ax_scatter.set_xlim(lo, hi)
        ax_scatter.set_ylim(lo, hi)
        ax_scatter.set_aspect("equal", adjustable="box")
        ax_scatter.set_xlabel("Measured RPPA (z-score)")
        ax_scatter.set_ylabel("CERAMIC imputed (z-score)")
        clean_axis(ax_scatter)

    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        kwargs = {"dpi": 260} if suffix == "png" else {}
        fig.savefig(f"{MAIN_STEM}.{suffix}", facecolor="white", bbox_inches="tight",
                    pad_inches=0.04, **kwargs)
    plt.close(fig)


def make_cohort(metrics: pd.DataFrame, proteins: pd.DataFrame) -> pd.DataFrame:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for metric in metrics.itertuples(index=False):
        patient = proteins[proteins["patient_id"].eq(metric.patient_id)]
        displayed = patient[patient["displayed"]]
        all_direction = float(
            (np.sign(patient["measured_rppa_z"]) == np.sign(patient["codebook_derived_z"])).mean()
        )
        top_direction = float(
            (np.sign(displayed["measured_rppa_z"]) == np.sign(displayed["codebook_derived_z"])).mean()
        )
        rows.append(
            {
                "selection_order": metric.selection_order,
                "patient_id": metric.patient_id,
                "tumor_type": metric.tumor_type,
                "pearson_r": metric.protein_pearson_r,
                "all_protein_direction_agreement": all_direction,
                "top6_direction_agreement": top_direction,
            }
        )
    summary = pd.DataFrame(rows).sort_values("selection_order")
    summary.to_csv(COHORT_SOURCE_DATA, index=False)

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 7.7), dpi=280, facecolor="white")
    fig.subplots_adjust(left=0.17, right=0.985, top=0.94, bottom=0.10, wspace=0.40)
    labels = [f"{row.patient_id}  {row.tumor_type}" for row in summary.itertuples(index=False)]
    ypos = np.arange(len(summary))[::-1]

    panels = [
        ("pearson_r", "Profile agreement (Pearson r)", (0, 1.0), TEAL),
        ("top6_direction_agreement", "Top-six marker direction agreement", (0.45, 1.02), ORANGE),
        ("all_protein_direction_agreement", "All-protein direction agreement", (0.45, 1.0), BLUE),
    ]
    for idx, (ax, (column, xlabel, xlim, color)) in enumerate(zip(axes, panels)):
        values = summary[column].to_numpy()
        ax.hlines(ypos, xlim[0] if idx else 0, values, color=LIGHT, lw=0.85, zorder=1)
        ax.scatter(values, ypos, s=24, color=color, edgecolor="white", lw=0.4, zorder=2)
        median = float(np.median(values))
        ax.axvline(median, color=INK, lw=0.9, ls=(0, (4, 2)))
        ax.set_xlim(*xlim)
        ax.set_ylim(-1, len(summary))
        ax.set_xlabel(xlabel)
        if idx == 0:
            ax.set_yticks(ypos, labels=labels)
            ax.tick_params(axis="y", labelsize=5.8)
        else:
            ax.set_yticks([])
        clean_axis(ax, "x")
        ax.text(-0.16 if idx == 0 else -0.10, 1.02, chr(ord("a") + idx),
                transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK)
        if column == "pearson_r":
            note = f"30/30 positive\nmedian r = {median:.2f}"
        elif column == "top6_direction_agreement":
            perfect = int((summary[column] == 1).sum())
            note = f"{perfect}/30 cases: 6/6 matched\nmedian = {100*median:.0f}%"
        else:
            note = f"median = {100*median:.1f}%"
        ax.text(0.03, 0.02, note, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=6.8, color=INK)

    for suffix in ("pdf", "png"):
        kwargs = {"dpi": 280} if suffix == "png" else {}
        fig.savefig(f"{COHORT_STEM}.{suffix}", facecolor="white", bbox_inches="tight",
                    pad_inches=0.04, **kwargs)
    plt.close(fig)
    return summary


def main() -> None:
    metrics, proteins, traces = load_data()
    make_main(metrics, proteins, traces)
    summary = make_cohort(metrics, proteins)
    print("SAVED", MAIN_STEM.with_suffix(".pdf"))
    print("SAVED", COHORT_STEM.with_suffix(".pdf"))
    print("SAVED", MAIN_SOURCE_DATA)
    print("SAVED", COHORT_SOURCE_DATA)
    print("30/30 positive:", bool((summary["pearson_r"] > 0).all()))
    print("top-six perfect cases:", int((summary["top6_direction_agreement"] == 1).sum()))
    print("median all-protein direction agreement:", summary["all_protein_direction_agreement"].median())


if __name__ == "__main__":
    main()
