"""Shared utilities for per-modality codebook interpretability figures.

Three figure scripts (`fig_codebook_omics.py`, `fig_codebook_text.py`,
`fig_codebook_image.py`) each render a 1×3 panel for one modality:

    Panel 1 (archetype)  — what a single codebook encodes
    Panel 2 (landscape)  — how codebooks span the modality
    Panel 3 (prognosis)  — do codebooks separate survival outcome?

Panels share styling and color scheme so the three figures read as a
matched series.
"""

from __future__ import annotations

import os
import re

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.feature_extraction.text import TfidfVectorizer

# ── Paths ──────────────────────────────────────────────────────────────
from _paths import GSEA_DIR, TEXT_DIR, IMAGE_DIR, TCGA_CSV, OUT_DIR  # noqa: E402

BASE = GSEA_DIR  # codebook_<k>/gseapy.gene_set.prerank.report.csv live here

# ── Colour palette (unified to paper color_theme.txt 6-pair scheme) ─────
# Yellow #F18C25 · Coral #DB614F · Rose #E64825 · Purple #715EA9 · Blue #6A9ACE · Green #1E803D
MOD_COLORS = {
    'omics': '#DB614F',   # coral
    'text':  '#715EA9',   # purple
    'image': '#1E803D',   # green
}
CANCER_COLORS = {
    'LGG':  '#715EA9',   # purple
    'BRCA': '#E64825',   # rose-red
    'LUAD': '#1E803D',   # green
    'COAD': '#DB614F',   # coral
    'BLCA': '#F18C25',   # yellow-deep
    'PAAD': '#6A9ACE',   # blue
    'UCEC': '#9A6A00',   # dark amber
    'READ': '#A3A3A3',   # grey
    'OV':   '#C77DB0',   # mauve
}
INK = "#222222"
GREY = "#888888"

SKIP_TOKENS = {
    'tumor', 'specimen', 'tissue', 'diagnosis', 'final', 'report',
    'pathologic', 'cm', 'mm', 'section', 'sections', 'slide', 'slides',
    'received', 'submitted', 'case', 'clinical', 'hospital', 'patient',
    'identified', 'examined', 'performed', 'left', 'right',
}

# Pathway families used by the omics landscape heatmap
PATHWAY_FAMILIES = {
    "Innate\nImmune": ["neutrophil", "innate", "inflamm", "cytokine", "toll", "interleukin", "degranulation"],
    "Adaptive\nImmune": ["t cell", "adaptive", "mhc", "antigen", "lymphocyte", "b cell"],
    "Angio-\ngenesis": ["vegf", "angiogen", "vascular"],
    "Cell\nCycle": ["cell cycle", "proliferat", "mitot", "senescen", "e2f", "dna replication"],
    "Apoptosis\n/ DNA": ["apoptos", "dna damage", "p53", "caspase", "death"],
    "Metabolic\n/ PI3K": ["metabol", "pi3k", "akt", "mtor", "insulin", "glucose"],
    "Develop.\n/ Neural": ["develop", "neural", "nervous", "axon", "guidance"],
    "Receptor\nSignal": ["receptor tyrosine", "mapk", "raf", "ras", "egfr", "erbb"],
}


# ── Helpers ────────────────────────────────────────────────────────────

def ns(ax):
    """Apply Nature-style axis cleanup: hide top/right spines, thin spines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(width=0.6, length=3, colors=INK)


def clean_pathway(p):
    """Pretty-print a pathway-set name returned by GSEApy."""
    s = str(p)
    s = re.sub(r'^[A-Za-z0-9_]+__', '', s)
    s = re.sub(r'\s*R-HSA-\d+', '', s)
    s = re.sub(r'\s*\(GO:\d+\)', '', s)
    s = s.replace('_', ' ').strip().title()
    s = re.sub(r'\s*Wp\d+', '', s)
    for old, new in [
        ('Positive Regulation Of', 'Pos. Reg.'),
        ('Negative Regulation Of', 'Neg. Reg.'),
        ('Regulation Of', 'Reg.'),
        ('Signaling Pathway', 'Signaling'),
        ('Involved In Immune Response', ''),
        ('Neutrophil Activation Involved In', 'Neutrophil'),
        ('Neutrophil Mediated Immunity', 'Neutrophil Immunity'),
    ]:
        s = s.replace(old, new)
    s = s.strip()
    if len(s) > 30:
        s = s[:30].rsplit(' ', 1)[0]
    return s


def fdr_stars(f):
    if f < 0.05:
        return "**"
    if f < 0.25:
        return "*"
    return ""


def load_gsea(cb):
    """Load GSEApy prerank report for a given codebook."""
    csv = os.path.join(BASE, f"codebook_{cb}", "gseapy.gene_set.prerank.report.csv")
    df = pd.read_csv(csv)
    df["NES"] = pd.to_numeric(df["NES"], errors="coerce")
    df["FDR q-val"] = pd.to_numeric(df["FDR q-val"], errors="coerce")
    df = df.dropna(subset=["NES", "FDR q-val"])
    df.index = df["Term"]
    return df


def classify_pathway(term):
    t = str(term).lower()
    for family, kws in PATHWAY_FAMILIES.items():
        if any(kw in t for kw in kws):
            return family
    return None


def compute_tfidf(text_assign, tfidf_mat, features, cb, top_n=6):
    """Return [(term, discriminative_score), …] for one text codebook."""
    mask = text_assign == cb
    g_idx, o_idx = np.where(mask)[0], np.where(~mask)[0]
    mean_g = np.asarray(tfidf_mat[g_idx].mean(axis=0)).flatten()
    mean_o = np.asarray(tfidf_mat[o_idx].mean(axis=0)).flatten()
    diff = mean_g - mean_o
    scored = []
    for i in np.argsort(diff)[::-1]:
        if diff[i] <= 0:
            break
        term = features[i]
        if term in SKIP_TOKENS or len(term) <= 2:
            continue
        scored.append((term.title(), diff[i]))
        if len(scored) >= top_n:
            break
    return scored


def load_data():
    """Returns (tcga_df, omics_assign, text_assign, img_v, tcga_v, surv_v,
    event_v, tfidf_mat, features)."""
    tcga = pd.read_csv(TCGA_CSV)
    omics = np.load(os.path.join(BASE, 'omics_codebook_assignments.npy'))
    text = np.load(os.path.join(TEXT_DIR, 'codebook_assignments.npy'))
    img = np.load(os.path.join(IMAGE_DIR, 'image_codebook_assignments.npy'))
    surv = pd.to_numeric(tcga['time'], errors='coerce')
    event = pd.to_numeric(tcga['event'], errors='coerce')

    all_texts = tcga['text'].fillna('').astype(str).tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                          min_df=2, max_df=0.95, stop_words='english')
    tfidf_mat = vec.fit_transform(all_texts)
    features = vec.get_feature_names_out()

    valid = img >= 0
    img_v = img[valid]
    tcga_v = tcga[valid].reset_index(drop=True)
    surv_v = surv[valid].reset_index(drop=True)
    event_v = event[valid].reset_index(drop=True)
    return dict(tcga=tcga, omics=omics, text=text,
                img_v=img_v, tcga_v=tcga_v, surv_v=surv_v, event_v=event_v,
                tfidf_mat=tfidf_mat, features=features)


# ── Archetype panels (Panel 1) ─────────────────────────────────────────

def panel_omics_archetype(ax, cb=140, label="CB 140  •  immune theme"):
    ns(ax)
    df = load_gsea(cb)
    pos = df[df["NES"] > 0].nsmallest(6, "FDR q-val")
    labels = [clean_pathway(p) for p in pos.index]
    nes = pos["NES"].values
    fdrs = pos["FDR q-val"].values
    y = np.arange(len(labels))
    ax.barh(y, nes, color=MOD_COLORS['omics'], edgecolor='none', height=0.78)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("NES", fontsize=11, color=INK)
    ax.tick_params(axis='x', labelsize=10)
    ax.xaxis.grid(True, alpha=0.12, lw=0.4)
    ax.set_axisbelow(True)
    if len(nes):
        ax.set_xlim(0, max(nes) * 1.22)
    for i, (n, f) in enumerate(zip(nes, fdrs)):
        s = fdr_stars(f)
        if s:
            ax.text(n + max(nes) * 0.02, i, s, va='center', ha='left',
                    fontsize=10, color=INK, fontweight='bold')
    ax.text(0.985, 0.05, label, transform=ax.transAxes, ha='right', va='bottom',
            fontsize=10, fontweight='bold', color=INK,
            bbox=dict(boxstyle='round,pad=0.35', fc='white',
                      ec=MOD_COLORS['omics'], lw=1.2))


def panel_text_archetype(ax, text_assign, tfidf_mat, features,
                          cb=66, label="CB 66  •  aggressive LGG"):
    ns(ax)
    scored = compute_tfidf(text_assign, tfidf_mat, features, cb, top_n=6)
    terms = [t for t, _ in scored]
    scores = [s for _, s in scored]
    y = np.arange(len(terms))
    ax.barh(y, scores, color=MOD_COLORS['text'], edgecolor='none', height=0.78)
    ax.set_yticks(y)
    ax.set_yticklabels(terms, fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("TF-IDF", fontsize=11, color=INK)
    ax.tick_params(axis='x', labelsize=10)
    ax.xaxis.grid(True, alpha=0.12, lw=0.4)
    ax.set_axisbelow(True)
    ax.text(0.985, 0.05, label, transform=ax.transAxes, ha='right', va='bottom',
            fontsize=10, fontweight='bold', color=INK,
            bbox=dict(boxstyle='round,pad=0.35', fc='white',
                      ec=MOD_COLORS['text'], lw=1.2))


def panel_image_archetype(ax, img_v, surv_v, event_v,
                           cb=191, label="CB 191  •  COAD-dominant"):
    ns(ax)
    mask = img_v == cb
    times = pd.to_numeric(surv_v[mask], errors='coerce').values
    events = pd.to_numeric(event_v[mask], errors='coerce').values
    buckets = [(0, 365, '< 1 yr'), (365, 730, '1–2 yr'),
               (730, 1095, '2–3 yr'), (1095, 1825, '3–5 yr'),
               (1825, np.inf, '> 5 yr')]
    counts = np.zeros(len(buckets), dtype=int)
    events_in = np.zeros(len(buckets), dtype=int)
    for t, e in zip(times, events):
        if np.isnan(t):
            continue
        for k, (lo, hi, _) in enumerate(buckets):
            if lo <= t < hi:
                counts[k] += 1
                if e == 1:
                    events_in[k] += 1
                break
    y = np.arange(len(buckets))
    ax.barh(y, counts, color=MOD_COLORS['image'], edgecolor='none',
            height=0.78, alpha=0.40)
    ax.barh(y, events_in, color=MOD_COLORS['image'], edgecolor='none',
            height=0.78)
    ax.set_yticks(y)
    ax.set_yticklabels([b[2] for b in buckets], fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("Patients", fontsize=11, color=INK)
    ax.tick_params(axis='x', labelsize=10)
    ax.set_xlim(0, max(counts.max() + 5, 10))
    ax.xaxis.grid(True, alpha=0.12, lw=0.4)
    ax.set_axisbelow(True)
    ax.text(0.985, 0.05, label, transform=ax.transAxes, ha='right', va='bottom',
            fontsize=10, fontweight='bold', color=INK,
            bbox=dict(boxstyle='round,pad=0.35', fc='white',
                      ec=MOD_COLORS['image'], lw=1.2))


# ── Landscape panels (Panel 2) ────────────────────────────────────────

def panel_omics_landscape(ax):
    """20 codebooks × 8 pathway-family heatmap."""
    top_cbs = [146, 74, 198, 242, 60, 211, 125, 185, 247, 183,
               217, 34, 219, 14, 83, 173, 84, 138, 77, 23]
    families = list(PATHWAY_FAMILIES.keys())
    mat = np.zeros((len(top_cbs), len(families)))
    for i, cb in enumerate(top_cbs):
        df = load_gsea(cb)
        for j, fam in enumerate(families):
            sel = df.index.map(lambda t, f=fam: classify_pathway(t) == f)
            fam_df = df[sel]
            if len(fam_df) > 0:
                mat[i, j] = fam_df["NES"].mean()
    Z = linkage(mat, method='ward')
    order = leaves_list(Z)
    mat_o = mat[order]
    cbs_o = [top_cbs[i] for i in order]
    vmax = max(abs(mat.min()), abs(mat.max()), 0.5)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    im = ax.imshow(mat_o, aspect='auto', cmap='RdBu_r', norm=norm,
                   interpolation='nearest')
    ax.set_xticks(range(len(families)))
    ax.set_xticklabels(families, fontsize=9, rotation=45, ha='right', color=INK)
    ax.set_yticks(range(len(cbs_o)))
    ax.set_yticklabels([f"CB {cb}" for cb in cbs_o], fontsize=9, color=INK)
    ax.tick_params(length=0)
    for i in range(mat_o.shape[0]):
        for j in range(mat_o.shape[1]):
            v = mat_o[i, j]
            if abs(v) > 0.4:
                color = 'white' if abs(v) > vmax * 0.6 else INK
                ax.text(j, i, f"{v:.1f}", ha='center', va='center',
                        fontsize=7, color=color)
    for i in range(len(cbs_o) - 1):
        ax.axhline(i + 0.5, color='white', lw=0.4)
    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.025, aspect=22)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Mean NES", fontsize=9, color=INK)
    cbar.outline.set_visible(False)


def panel_text_landscape(ax):
    """Five glioma WHO codebooks ordered by median survival."""
    ns(ax)
    data = [
        (66,    96, "GBM / Grade IV"),
        (73,   286, "Diffuse Astro. / II–III"),
        (74,   503, "Astrocytoma / II–III"),
        (132,  729, "Anaplastic Astro. / III"),
        (6,   1397, "Oligodendro., IDH-mut"),
    ]
    norm = Normalize(vmin=96, vmax=1397)
    cmap = mpl.colormaps['RdYlGn']
    for i, (cb, sv, who) in enumerate(data):
        ax.barh(i, sv, color=cmap(norm(sv)), edgecolor='none', height=0.7)
        ax.text(sv + 30, i, who, va='center', fontsize=9, color=INK, style='italic')
    ax.set_yticks(np.arange(len(data)))
    ax.set_yticklabels([f"CB {d[0]}" for d in data], fontsize=10,
                       fontweight='bold', color=INK)
    ax.set_xlabel("Median survival (days)", fontsize=11, color=INK)
    ax.set_xlim(0, max(d[1] for d in data) + 900)
    ax.tick_params(axis='x', labelsize=10)
    ax.xaxis.grid(True, alpha=0.12, lw=0.4)
    ax.set_axisbelow(True)


def panel_image_landscape(ax, img_v, tcga_v, top_k=12):
    counts = np.bincount(img_v, minlength=256)
    top = np.argsort(counts)[::-1][:top_k].tolist()
    cancer_types = ['LGG', 'BRCA', 'LUAD', 'COAD', 'BLCA', 'UCEC', 'PAAD', 'READ', 'OV']
    cancer_types = [c for c in cancer_types
                    if c in set(tcga_v['cancer_type_from_image'].dropna().unique())]
    mat = np.zeros((len(top), len(cancer_types)))
    cb_labels = []
    for i, cb in enumerate(top):
        mask = img_v == cb
        n = mask.sum()
        cb_labels.append(f"CB {cb}")
        if n == 0:
            continue
        ct = tcga_v.loc[mask, 'cancer_type_from_image'].value_counts()
        for j, c in enumerate(cancer_types):
            if c in ct.index:
                mat[i, j] = ct[c] / n
    im = ax.imshow(mat, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1.0,
                   interpolation='nearest')
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if v >= 0.10:
                color = 'white' if v > 0.4 else INK
                ax.text(j, i, f"{v:.0%}", ha='center', va='center',
                        fontsize=8, color=color, fontweight='bold')
    ax.set_xticks(range(len(cancer_types)))
    ax.set_xticklabels(cancer_types, fontsize=9, rotation=45, ha='right', color=INK)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(cb_labels, fontsize=9, color=INK)
    ax.tick_params(length=0)
    for i in range(len(top) - 1):
        ax.axhline(i + 0.5, color='white', lw=0.4)
    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.025, aspect=22)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Fraction", fontsize=9, color=INK)
    cbar.outline.set_visible(False)


# ── Prognosis panels (Panel 3) ────────────────────────────────────────

def panel_prognostic_scatter(ax, assignments, tcga, surv, event, *,
                              min_n, size_mul, add_legend=False):
    ns(ax)
    counts = np.bincount(assignments[assignments >= 0], minlength=256)
    active = np.where(counts >= min_n)[0]
    rng = np.random.RandomState(42)
    xs, ys, ss, cs = [], [], [], []
    for cb in active:
        mask = assignments == cb
        n = mask.sum()
        med = surv[mask].median()
        er = event[mask].mean()
        ct = tcga.loc[mask, 'cancer_type_from_image'].value_counts()
        top_ct = ct.index[0] if len(ct) > 0 else 'mixed'
        purity = ct.iloc[0] / n if len(ct) > 0 else 0
        color = (CANCER_COLORS.get(top_ct, '#D0D0D0')
                 if purity > 0.5 else '#D0D0D0')
        er_plot = er + rng.uniform(-0.015, 0.015) if er < 0.05 else er
        xs.append(med); ys.append(er_plot); ss.append(n * size_mul); cs.append(color)
    ax.scatter(xs, ys, s=ss, c=cs, edgecolor='white', linewidth=0.6,
               zorder=5, alpha=0.85)
    ax.set_xlabel("Median survival (days)", fontsize=11, color=INK)
    ax.set_ylabel("Event rate", fontsize=11, color=INK)
    ax.set_xlim(-50, 3000)
    ax.tick_params(labelsize=10)
    ax.xaxis.grid(True, alpha=0.12, lw=0.4)
    ax.yaxis.grid(True, alpha=0.12, lw=0.4)
    ax.set_axisbelow(True)
    if add_legend:
        handles = [Line2D([0], [0], marker='o', color='w',
                          markerfacecolor=CANCER_COLORS[c], markersize=8,
                          label=c)
                   for c in ['LGG', 'BRCA', 'LUAD', 'COAD', 'BLCA']]
        handles.append(Line2D([0], [0], marker='o', color='w',
                              markerfacecolor='#D0D0D0', markersize=8,
                              label='Mixed'))
        ax.legend(handles=handles, fontsize=9, loc='upper right',
                  framealpha=0.92, edgecolor='lightgray',
                  handletextpad=0.3, borderpad=0.4, labelspacing=0.3)


# ── Top-level renderers ────────────────────────────────────────────────

def _setup_rc():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        # Nature-allowed sans (Helvetica/Arial). Nimbus Sans / Liberation Sans
        # are metric-equivalent open clones available on this system.
        "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial",
                             "Liberation Sans", "DejaVu Sans"],
        "font.size": 10,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def render_modality_figure(modality, out_filename, title):
    """Render a 1×3 figure (Archetype / Landscape / Prognosis) for one modality.

    Saved into the package's downloads/ directory.
    """
    _setup_rc()
    data = load_data()

    fig = plt.figure(figsize=(16, 5.5))
    gs = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.05, 1.15, 1.05],
        wspace=0.42,
        left=0.06, right=0.98, top=0.84, bottom=0.16,
    )

    if modality == 'omics':
        ax1 = fig.add_subplot(gs[0]); panel_omics_archetype(ax1)
        ax2 = fig.add_subplot(gs[1]); panel_omics_landscape(ax2)
        ax3 = fig.add_subplot(gs[2])
        panel_prognostic_scatter(ax3, data['omics'], data['tcga'],
                                  pd.to_numeric(data['tcga']['time'], errors='coerce'),
                                  pd.to_numeric(data['tcga']['event'], errors='coerce'),
                                  min_n=5, size_mul=7, add_legend=True)
    elif modality == 'text':
        ax1 = fig.add_subplot(gs[0])
        panel_text_archetype(ax1, data['text'], data['tfidf_mat'], data['features'])
        ax2 = fig.add_subplot(gs[1]); panel_text_landscape(ax2)
        ax3 = fig.add_subplot(gs[2])
        panel_prognostic_scatter(ax3, data['text'], data['tcga'],
                                  pd.to_numeric(data['tcga']['time'], errors='coerce'),
                                  pd.to_numeric(data['tcga']['event'], errors='coerce'),
                                  min_n=5, size_mul=5, add_legend=True)
    elif modality == 'image':
        ax1 = fig.add_subplot(gs[0])
        panel_image_archetype(ax1, data['img_v'], data['surv_v'], data['event_v'])
        ax2 = fig.add_subplot(gs[1])
        panel_image_landscape(ax2, data['img_v'], data['tcga_v'])
        ax3 = fig.add_subplot(gs[2])
        panel_prognostic_scatter(ax3, data['img_v'], data['tcga_v'],
                                  data['surv_v'], data['event_v'],
                                  min_n=8, size_mul=3, add_legend=True)
    else:
        raise ValueError(modality)

    # Column titles
    titles = ["Archetype", "Landscape", "Prognosis"]
    for j, t in enumerate(titles):
        ax = [ax1, ax2, ax3][j]
        ax.set_title(t, fontsize=12, fontweight='bold',
                     color=INK, loc='left', pad=10)

    fig.suptitle(title, fontsize=15, fontweight='bold',
                 color=MOD_COLORS[modality], y=0.97)

    out_path = os.path.join(OUT_DIR, out_filename)
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return out_path


def render_combined_3x2(out_filename="fig_codebook_3x2.png",
                        text_cb=None, image_cb=None):
    """Merge TEXT + IMAGE rows into ONE 3-col × 2-row figure.

    Reuses the SAME panel functions as render_modality_figure (no new plotting
    logic). Rows = text / image; columns = archetype / landscape / prognosis.
    Omics row omitted (its archetype/landscape need GSEA results not available).

    text_cb / image_cb: which codebook to show in the archetype column. Defaults
    to the most-populated codebook present in the current assignment data (the
    hard-coded 66 / 191 belong to a different codebook space).
    """
    _setup_rc()
    data = load_data()

    # pick an existing codebook for each archetype panel (data-driven)
    if text_cb is None:
        t = data['text'][data['text'] >= 0]
        vals, cnts = np.unique(t, return_counts=True)
        text_cb = int(vals[np.argmax(cnts)])
    if image_cb is None:
        iv = data['img_v'][data['img_v'] >= 0]
        vals, cnts = np.unique(iv, return_counts=True)
        image_cb = int(vals[np.argmax(cnts)])

    time = pd.to_numeric(data['tcga']['time'], errors='coerce')
    event = pd.to_numeric(data['tcga']['event'], errors='coerce')

    fig = plt.figure(figsize=(16, 11))
    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        width_ratios=[1.05, 1.15, 1.05],
        wspace=0.42, hspace=0.40,
        left=0.085, right=0.97, top=0.90, bottom=0.07,
    )

    # ── row 0 : TEXT ───────────────────────────────────────────────
    a = fig.add_subplot(gs[0, 0])
    panel_text_archetype(a, data['text'], data['tfidf_mat'], data['features'],
                         cb=text_cb, label=f"CB {text_cb}")
    b = fig.add_subplot(gs[0, 1]); panel_text_landscape(b)
    c = fig.add_subplot(gs[0, 2])
    panel_prognostic_scatter(c, data['text'], data['tcga'], time, event,
                             min_n=5, size_mul=5, add_legend=True)

    # ── row 1 : IMAGE ──────────────────────────────────────────────
    d = fig.add_subplot(gs[1, 0])
    panel_image_archetype(d, data['img_v'], data['surv_v'], data['event_v'],
                          cb=image_cb, label=f"CB {image_cb}")
    e = fig.add_subplot(gs[1, 1])
    panel_image_landscape(e, data['img_v'], data['tcga_v'])
    f = fig.add_subplot(gs[1, 2])
    panel_prognostic_scatter(f, data['img_v'], data['tcga_v'],
                             data['surv_v'], data['event_v'],
                             min_n=8, size_mul=3, add_legend=True)

    axes = [[a, b, c], [d, e, f]]

    # column titles — top row only, centered, aligned
    for j, t in enumerate(["Archetype", "Landscape", "Prognosis"]):
        axes[0][j].set_title(t, fontsize=13, fontweight='bold',
                             color=INK, loc='center', pad=20)

    # row labels — figure-level, aligned to grid row centers
    for i, mod in enumerate(['text', 'image']):
        bb = gs[i, 0].get_position(fig)
        fig.text(0.022, (bb.y0 + bb.y1) / 2, mod.capitalize(),
                 rotation=90, ha='center', va='center',
                 fontsize=15, fontweight='bold', color=MOD_COLORS[mod])

    # panel letters a–f — figure-level at GRID cell corners → perfectly
    # aligned horizontally & vertically (independent of per-panel content)
    letters = "abcdef"
    k = 0
    for i in range(2):
        for j in range(3):
            bb = gs[i, j].get_position(fig)
            fig.text(bb.x0 - 0.015, bb.y1 + 0.012, letters[k],
                     fontsize=16, fontweight='bold', va='bottom', ha='left',
                     color=INK)
            k += 1

    fig.suptitle("Codebook interpretability  (text / image)",
                 fontsize=18, fontweight='bold', color=INK, y=0.965)

    out_path = os.path.join(OUT_DIR, out_filename)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_path.rsplit('.', 1)[0] + f".{ext}",
                    dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return out_path
