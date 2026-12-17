# Figure 1 schematic

`overview.pdf` is the workflow schematic for Figure 1b, exported from Google
Slides as SVG and converted to a vector PDF. Icons are from BioRender
(https://BioRender.com/2dr2wd6).

`python code/run_all.py fig-1` draws the sampling map (panel a, 108 mm wide),
clips the "Sample processing & sequencing" container from `overview.pdf`, and
places it beside the map at 70 mm width on a 180 mm page, where its smallest
text is about 5 pt. This step needs `pdflatex` and `pdftocairo`.
