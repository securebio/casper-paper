#!/usr/bin/env python3
"""Assemble Figure 1: the sampling map (a) beside the workflow schematic (b).

Panel a is drawn here in the compact layout. Panel b is clipped from
figures/final/figure_1_assembly/overview.pdf, the Google Slides export of the
schematic (icons from BioRender). pdflatex places both on a 180 mm page.
"""
import shutil
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import article_scale  # noqa: E402

FINAL = REPO_ROOT / "figures" / "final"
WORK = FINAL / "figure_1_assembly"

PAGE_MM = 180.0
MAP_MM = 108.0
GAP_MM = 2.0
# The schematic's rounded container on the 3750 x 2250 pt overview page
# (left, bottom, right, top; PDF points, origin bottom-left).
BOX = (2236, 823, 3394, 2167)
LABEL_MM = 4.4          # room above the schematic for the panel letter
PANEL_LETTER_PT = 9.0   # a and b; the composed panels are large, so one point above the 8 pt default

TEX = r"""\documentclass{article}
\usepackage[paperwidth=%(page)smm,paperheight=%(height)smm,margin=0mm]{geometry}
\usepackage{graphicx,tikz}
\pagestyle{empty}\setlength{\parindent}{0pt}
\begin{document}%%
\begin{tikzpicture}[x=1mm,y=1mm]
\useasboundingbox (0,0) rectangle (%(page)s,%(height)s);
\node[anchor=north west,inner sep=0pt] at (0,%(height)s) {\includegraphics[width=%(map)smm]{panel_a.pdf}};
\node[anchor=north west,inner sep=0pt,yshift=1.23mm] at (%(bx)s,%(height)s) {\includegraphics{label_b.pdf}};  %% shares a baseline with the map's a
\node[anchor=north west,inner sep=0pt] at (%(bx)s,%(btop)s)
  {\includegraphics[viewport=%(vp)s,clip,width=%(bw)smm]{overview.pdf}};
\end{tikzpicture}%%
\end{document}
"""


def main():
    from plot_sampling_map import (
        add_cluster_offsets, load_site_coordinates, plot_us_sampling_map,
    )
    article_scale.set_figure_mode("article")
    article_scale.ARTICLE_FONT_PANEL = PANEL_LETTER_PT
    fig, _ = plot_us_sampling_map(add_cluster_offsets(load_site_coordinates()), compact=True)
    report = article_scale.save_article_figure(fig, WORK / "panel_a.pdf",
                                               width_mm=MAP_MM, pad_pt=4.0)
    assert not report["below_minimum"], report["below_minimum"]
    plt.close("all")

    # Panel letter in the same face and size as the map's "a".
    label = plt.figure(figsize=(14 / 72, 14 / 72))
    label.text(0, 1, "b", fontsize=PANEL_LETTER_PT, fontweight="bold", ha="left", va="top")
    label.savefig(WORK / "label_b.pdf", transparent=True)
    plt.close("all")

    bw = PAGE_MM - MAP_MM - GAP_MM
    bh = bw * (BOX[3] - BOX[1]) / (BOX[2] - BOX[0])
    height = max(report["height_mm"], bh + LABEL_MM)
    (WORK / "Figure_1.tex").write_text(TEX % dict(
        page=PAGE_MM, height=round(height, 2), map=MAP_MM, bx=MAP_MM + GAP_MM,
        btop=round(height - LABEL_MM, 2), bw=bw, vp="%d %d %d %d" % BOX))
    subprocess.run(["pdflatex", "-interaction=batchmode", "Figure_1.tex"],
                   cwd=WORK, check=True, capture_output=True)
    shutil.copy(WORK / "Figure_1.pdf", FINAL / "Figure_1.pdf")
    subprocess.run(["pdftocairo", "-png", "-r", "300", "-singlefile",
                    str(FINAL / "Figure_1.pdf"), str(FINAL / "Figure_1")], check=True)
    for ext in ("aux", "log", "pdf"):
        (WORK / f"Figure_1.{ext}").unlink(missing_ok=True)
    print(f"Figure 1: {PAGE_MM:.0f} x {height:.1f} mm; map {MAP_MM:.0f} mm, "
          f"schematic {bw:.0f} x {bh:.1f} mm (scale {bw / 25.4 * 72 / (BOX[2] - BOX[0]):.3f})")


if __name__ == "__main__":
    main()
