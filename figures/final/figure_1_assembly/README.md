# Figure 1 assembly

`figures/final/Figure_1.pdf` is built by `code/assemble_figure_1.py`:

- **a** `panel_a.pdf`: the sampling map from `code/plot_sampling_map.py` in its
  compact layout (108 mm wide, both keys inside the map frame, frame extended
  south so the panel is as tall as the schematic).
- **b** `overview.pdf`: the workflow schematic exported from Google Slides as
  SVG and converted to a vector PDF. The script clips the "Sample processing &
  sequencing" container and places it at 70 mm width, where its smallest text
  is about 5 pt. Icons are from BioRender (https://BioRender.com/2dr2wd6).

Run `.venv/bin/python code/assemble_figure_1.py` (needs `pdflatex` and
`pdftocairo`). The page is 180 mm wide. `Figure_1.tex` is written by the script.
