"""1×3 codebook interpretability figure for the OMICS modality.

Panel A (archetype):  CB 140 top enriched immune pathways (GSEA NES + FDR stars)
Panel B (landscape):  20 omics codebooks × 8 pathway families (mean NES)
Panel C (prognosis):  Omics codebook scatter — median survival vs event rate,
                      dot size = n patients, dot color = dominant cancer
"""

from _codebook_lib import render_modality_figure


if __name__ == "__main__":
    out = render_modality_figure(
        modality="omics",
        out_filename="fig_codebook_omics.png",
        title="Omics codebook interpretability",
    )
    print(f"Saved: {out}")
