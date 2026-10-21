"""1×3 codebook interpretability figure for the TEXT modality.

Panel A (archetype):  CB 66 top discriminative TF-IDF terms (aggressive LGG)
Panel B (landscape):  5 glioma WHO-subtype text codebooks ordered by median
                      survival, colored by survival gradient
Panel C (prognosis):  Text codebook scatter — median survival vs event rate
"""

from _codebook_lib import render_modality_figure


if __name__ == "__main__":
    out = render_modality_figure(
        modality="text",
        out_filename="fig_codebook_text.png",
        title="Text codebook interpretability",
    )
    print(f"Saved: {out}")
