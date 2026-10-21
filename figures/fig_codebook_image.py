"""1×3 codebook interpretability figure for the IMAGE modality.

Panel A (archetype):  CB 191 patient survival-bucket distribution (COAD-dom.)
Panel B (landscape):  12 image codebooks × cancer-type composition heatmap
Panel C (prognosis):  Image codebook scatter — median survival vs event rate
"""

from _codebook_lib import render_modality_figure


if __name__ == "__main__":
    out = render_modality_figure(
        modality="image",
        out_filename="fig_codebook_image.png",
        title="Image codebook interpretability",
    )
    print(f"Saved: {out}")
