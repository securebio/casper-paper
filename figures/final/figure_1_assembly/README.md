# Figure 1 assembly

`Figure_1.pdf` combines two panels:

- `panel_a.pdf`: the sampling map written by `code/make_final_figures.py 1`.
- `overview.pdf`: the workflow schematic, converted from the Google Slides SVG
  export. The two workflow tiles are clipped from it for panel b.

Rebuild: run `python code/make_final_figures.py 1`, copy the resulting
`figures/final/Figure_1.pdf` here as `panel_a.pdf`, run `pdflatex Figure_1.tex`
in this folder, and copy the output back to `figures/final/Figure_1.pdf`.
Running `make_final_figures.py 1` alone overwrites `Figure_1.pdf` with panel a only.

Panel b credit: Created in BioRender. Justen, L. (2026) https://BioRender.com/2dr2wd6
