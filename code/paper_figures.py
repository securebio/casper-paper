#!/usr/bin/env python3
"""Build the paper's main and Extended Data figures and tables.

Used by run_all.py; there is no command line here. Each figure is drawn on
the plotting module's large canvas, converted by article_scale to the printed
size (180 mm wide, type 6 pt or larger), and saved as a vector PDF with
editable text plus a 300 dpi PNG. The values each panel plots are written to
source_data/ at the same time, and the size, font, and layout checks are
recorded in reports/figure_checks.json.

Figure 1 is assembled from the sampling map drawn here (panel a) and the
workflow schematic in assets/figure_1/ (panel b); it needs pdflatex and
pdftocairo.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
FIGURES_DIR = REPO_ROOT / "figures"
SOURCE = REPO_ROOT / "source_data"
TABLES = REPO_ROOT / "tables"
REPORTS = REPO_ROOT / "reports"
BENCHMARK = REPO_ROOT / "benchmark"
FIGURE_1_ASSETS = REPO_ROOT / "assets" / "figure_1"

sys.path.insert(0, str(CODE_DIR))

import plot_config  # noqa: E402,F401
import article_scale  # noqa: E402
import source_data  # noqa: E402

WIDTH_MM = 180.0
MAIN_MAX_HEIGHT_MM = 215.0
ED_MAX_HEIGHT_MM = 225.0   # an A4 page less margins and a legend
SCRIPT = "code/run_all.py"


# --- Main figures --------------------------------------------------------------------

def figure_2():
    from plot_sampling_timeline_sra_combined import plot_sampling_timeline_sra_combined
    return plot_sampling_timeline_sra_combined()


def figure_3():
    from data_loaders import (
        load_all_kraken_data, load_all_site_data, load_all_virus_host_data,
    )
    from plot_taxonomic_panel_combined import plot_taxonomic_panel_combined
    site_data = load_all_site_data()
    return plot_taxonomic_panel_combined(
        load_all_kraken_data(), load_all_virus_host_data(), site_data, site_data)


def figure_4():
    from plot_vv_pathogen_combined import plot_vv_pathogen_combined
    return plot_vv_pathogen_combined(log_scale=False, normalize_by_site_median=True)


def figure_5():
    from plot_mgs_pcr_clinical_lineage_panel import build
    return build(save=False)



MAIN_FIGURES = {
    1: (None, "Sampling sites (panel a; panel b is a schematic made outside this repository)"),
    2: (figure_2, "CASPER sequencing effort and scale"),
    3: (figure_3, "Taxonomic composition of wastewater metagenomes"),
    4: (figure_4, "Vertebrate-infecting virus family composition and pathogen dynamics"),
    5: (figure_5, "Wastewater sequencing compared with wastewater PCR, clinical testing "
                  "and genomic surveillance"),
}

# Figure 1 layout: the map (a) beside the schematic (b) on a 180 mm page.
MAP_MM = 108.0
GAP_MM = 2.0
# The schematic's rounded container on the 3750 x 2250 pt overview page
# (left, bottom, right, top; PDF points, origin bottom-left).
SCHEMATIC_BOX = (2236, 823, 3394, 2167)
LABEL_MM = 4.4          # room above the schematic for the panel letter
PANEL_LETTER_PT = 9.0   # a and b; the composed panels are large, so one point above the 8 pt default
# cartopy places the graticule labels when the file is written, and at 300 dpi
# the latitude labels land a little left of where they were measured. A wider
# margin keeps them clear of the page edge.
MAP_PAD_PT = 4.0

FIGURE_1_TEX = r"""\documentclass{article}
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


def _assemble_figure_1(pdf_path):
    """Draw the map, then place it beside the schematic with pdflatex."""
    from plot_sampling_map import (
        add_cluster_offsets, load_site_coordinates, plot_us_sampling_map,
    )
    default_panel_pt = article_scale.ARTICLE_FONT_PANEL
    article_scale.ARTICLE_FONT_PANEL = PANEL_LETTER_PT
    try:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            fig, _ = plot_us_sampling_map(add_cluster_offsets(load_site_coordinates()))
            report = article_scale.save_article_figure(
                fig, work / "panel_a.pdf", width_mm=MAP_MM, pad_pt=MAP_PAD_PT)
            plt.close("all")

            # Panel letter in the same face and size as the map's "a".
            label = plt.figure(figsize=(14 / 72, 14 / 72))
            label.text(0, 1, "b", fontsize=PANEL_LETTER_PT, fontweight="bold",
                       ha="left", va="top")
            label.savefig(work / "label_b.pdf", transparent=True)
            plt.close("all")

            shutil.copy(FIGURE_1_ASSETS / "overview.pdf", work / "overview.pdf")
            box = SCHEMATIC_BOX
            bw = WIDTH_MM - MAP_MM - GAP_MM
            bh = bw * (box[3] - box[1]) / (box[2] - box[0])
            height = max(report["height_mm"], bh + LABEL_MM)
            (work / "Figure_1.tex").write_text(FIGURE_1_TEX % dict(
                page=WIDTH_MM, height=round(height, 2), map=MAP_MM, bx=MAP_MM + GAP_MM,
                btop=round(height - LABEL_MM, 2), bw=bw, vp="%d %d %d %d" % box))
            subprocess.run(["pdflatex", "-interaction=batchmode", "Figure_1.tex"],
                           cwd=work, check=True, capture_output=True)
            shutil.copy(work / "Figure_1.pdf", pdf_path)
    finally:
        article_scale.ARTICLE_FONT_PANEL = default_panel_pt
    subprocess.run(["pdftocairo", "-png", "-r", "300", "-singlefile",
                    str(pdf_path), str(pdf_path.with_suffix(""))], check=True)
    report.update({"pdf": str(pdf_path), "png": str(pdf_path.with_suffix(".png")),
                   "map_width_mm": MAP_MM, "schematic_mm": (bw, round(bh, 2)),
                   "width_mm": WIDTH_MM, "height_mm": height})
    return report


_BOX_COUNTS = {}


def make_main_figure(n):
    """Figure n: PDF and PNG in figures/, Source Data workbook, checks."""
    build, title = MAIN_FIGURES[n]
    print(f"Figure {n}: drawing")
    FIGURES_DIR.mkdir(exist_ok=True)
    source_data.reset()
    pdf_path = FIGURES_DIR / f"Figure_{n}.pdf"
    if n == 1:
        report = _assemble_figure_1(pdf_path)
    else:
        report = article_scale.save_article_figure(build(), pdf_path)
        assert abs(report["width_mm"] - WIDTH_MM) < 0.05, report["width_mm"]
    report.update(pdf_checks(report["pdf"]))
    assert not report["below_minimum"], report["below_minimum"]
    assert report["height_mm"] <= MAIN_MAX_HEIGHT_MM, report["height_mm"]
    if source_data.sheets_for(f"Fig{n}"):
        report["source_data"] = source_data.write_workbook(
            n, SOURCE / f"Source_Data_Fig_{n}.xlsx", title, script=SCRIPT)
    if n in BOX_PANELS:
        _BOX_COUNTS[n] = boxplot_counts(n)
        if set(_BOX_COUNTS) == set(BOX_PANELS):
            _write_box_counts()
    plt.close("all")
    _record(f"figure_{n}", report)
    return report


def _write_box_counts():
    """Samples per box against Table 1, once Figures 2-4 are all drawn."""
    merged = None
    for n in sorted(_BOX_COUNTS):
        keys = ["site_name", "sequencing_lab", "n_table_1"]
        frame = _BOX_COUNTS[n]
        merged = frame if merged is None else merged.merge(frame, on=keys, how="outer")
    count_cols = [c for c in merged.columns if c.startswith("n_in_")]
    merged["all_equal_table_1"] = merged[count_cols].eq(merged["n_table_1"], axis=0).all(axis=1)
    REPORTS.mkdir(exist_ok=True)
    merged.to_csv(REPORTS / "boxplot_sample_counts.tsv", sep="\t", index=False)
    print("Samples per box plot box (site x laboratory) against Table 1:")
    print("Totals:", merged[["n_table_1"] + count_cols].sum().to_dict(),
          "| all boxes equal Table 1:", bool(merged["all_equal_table_1"].all()))


def pdf_checks(pdf_path):
    """Page size from pdfinfo and embedded fonts from pdffonts, when installed."""
    out = {}
    try:
        info = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True).stdout
        for line in info.splitlines():
            if line.startswith("Page size"):
                w, h = float(line.split()[2]), float(line.split()[4])
                out["page_mm"] = (round(w / 72 * 25.4, 2), round(h / 72 * 25.4, 2))
        out["fonts"] = subprocess.run(["pdffonts", str(pdf_path)],
                                      capture_output=True, text=True).stdout
    except FileNotFoundError:
        out["note"] = "pdfinfo/pdffonts not installed"
    return out


BOX_PANELS = {2: ("Fig2b", "total_read_pairs"), 3: ("Fig3d", "rrna_fraction"),
              4: ("Fig4b", "vv_fraction")}


def boxplot_counts(n):
    """Samples per box (site x sequencing laboratory) against Table 1."""
    import numpy as np
    import pandas as pd

    sheet, value = BOX_PANELS[n]
    frames = source_data.sheets_for(sheet)[sheet]["frames"]
    rows = pd.concat(frames, ignore_index=True)
    rows = rows[np.isfinite(rows[value].astype(float))]
    counts = (rows.groupby(["site_name", "sequencing_lab"]).size()
              .rename(f"n_in_{sheet}").reset_index())
    table1 = pd.read_csv(REPO_ROOT / "tables" / "sampling_sites.tsv", sep="\t")
    table1 = table1.rename(columns={"Sampling site": "site_name",
                                    "Sequencing partner": "sequencing_lab",
                                    "Number of samples": "n_table_1"})
    return table1[["site_name", "sequencing_lab", "n_table_1"]].merge(
        counts, on=["site_name", "sequencing_lab"], how="outer")



# --- Extended Data figures ------------------------------------------------------------

def ed_fig_1():
    from data_loaders import load_all_site_data
    from plot_read_pairs_timeseries_all import plot_read_pairs_timeseries_all
    return plot_read_pairs_timeseries_all(load_all_site_data())[0]


def ed_fig_2():
    from data_loaders import load_all_kraken_data
    from plot_taxonomic_composition_timeseries_all import (
        plot_taxonomic_composition_timeseries_all,
    )
    return plot_taxonomic_composition_timeseries_all(load_all_kraken_data())[0]


def ed_fig_3():
    sys.path.insert(0, str(BENCHMARK))
    import pandas as pd
    from assignment_evaluation.plot_composition import (
        COLLAPSE, PANEL_LABEL, POSITIVE_LABEL, POSITIVE_ORDER, POSITIVE_PANELS,
        load_resolution, percentages, plot_pipeline_benchmark,
    )
    resolution = load_resolution()
    pct = percentages(resolution)
    rows = []
    for panel in POSITIVE_PANELS:
        arm = resolution[resolution["panel"] == panel]
        for order, category in enumerate(POSITIVE_ORDER, start=1):
            part = arm[arm["category"].map(COLLAPSE) == category]
            rows.append({
                "panel": PANEL_LABEL[panel], "stack_order": order,
                "read_outcome": POSITIVE_LABEL[category],
                "n_read_pairs": int(part["n_reads"].sum()),
                "n_read_pairs_simulated": int(arm["n_allocated"].iloc[0]),
                "percent_of_simulated_read_pairs": pct[panel][category],
            })
    source_data.record(
        "ED3", pd.DataFrame(rows),
        description=("Read-level outcome of the vertebrate-infecting virus workflow on "
                     "simulated reads: stacked bars, one per panel of reference genomes "
                     "(in the reference index, or of the same species but absent from "
                     "it). Each read pair is counted at the finest rank its assignment "
                     "gets right; Incorrect pools reads assigned no finer than family, "
                     "assigned to the wrong lineage, or not recovered. stack_order runs "
                     "from the bottom of each bar."),
        source=("This study: simulated reads scored in benchmark/results/ "
                "(resolution.csv). Licence CC BY 4.0."))
    # The benchmark module sets its own rcParams. Keep the article font
    # settings, and restore the spine defaults it turns off, or the twin
    # y axes of later figures (ED Figs 5, 7 and 8) lose their right spine.
    keep = {k: matplotlib.rcParams[k] for k in (
        "pdf.fonttype", "ps.fonttype", "font.family", "font.sans-serif",
        "mathtext.fontset", "mathtext.rm", "mathtext.it", "mathtext.bf",
        "axes.spines.top", "axes.spines.right")}
    fig = plot_pipeline_benchmark(resolution, layout="wide")
    matplotlib.rcParams.update(keep)
    return fig


def ed_fig_4():
    from data_loaders import load_all_vv_family_data
    from plot_vv_family_timeseries_all import plot_vv_family_timeseries_all
    return plot_vv_family_timeseries_all(load_all_vv_family_data())[0]


def _pathogen_series(keys):
    from data_loaders import NWSS_PATHOGEN_MAP, load_mgs_pathogen_data
    out = {}
    for key in keys:
        data = load_mgs_pathogen_data(taxids=NWSS_PATHOGEN_MAP[key]["taxids"])
        if not data.empty:
            out[key] = data
    return out


def ed_fig_5():
    from data_loaders import (
        load_clinical_positives_tests_data, load_mgs_nwss_matches, load_nwss_data,
    )
    from plot_boston_protocol_comparison import (
        PATHOGEN_KEYS, SITES, plot_boston_protocol_comparison,
    )
    matches = load_mgs_nwss_matches()
    sewersheds = sorted({
        int(sid)
        for _, row in matches[matches["site_name"].isin(SITES)].iterrows()
        for sid in row["sewershed_ids"]
    })
    nwss = {key: df[df["sewershed_id"].isin(sewersheds)].copy()
            for key, df in load_nwss_data().items()}
    # Also writes tables/boston_protocol_comparison{,_raw}.tsv (Supplementary Table S5).
    return plot_boston_protocol_comparison(
        _pathogen_series(PATHOGEN_KEYS), nwss, load_clinical_positives_tests_data(),
        table_path=str(TABLES / "boston_protocol_comparison.tsv"))[0]


def ed_fig_6():
    from plot_vv_pathogen_read_counts import plot_vv_pathogen_read_counts
    return plot_vv_pathogen_read_counts()


def ed_fig_7():
    from data_loaders import load_mgs_nwss_matches, load_nwss_data
    from plot_mgs_pcr_supplementary_all import (
        _build_site_info_dict, plot_mgs_pcr_supplementary_all,
    )
    return plot_mgs_pcr_supplementary_all(
        _pathogen_series(["sars-cov-2", "influenza_a", "rsv"]), load_nwss_data(),
        _build_site_info_dict(load_mgs_nwss_matches()))[0]


def ed_fig_8():
    from data_loaders import load_clinical_positives_tests_data, load_sample_metadata
    from plot_clinical_testing_supplement import (
        PATHOGENS_TO_PLOT, load_clinical_testing_data, plot_clinical_testing_supplement,
    )
    return plot_clinical_testing_supplement(
        mgs_data_dict=_pathogen_series(PATHOGENS_TO_PLOT),
        clinical_time_series=load_clinical_positives_tests_data(filter_test_types=True),
        clinical_testing_data=load_clinical_testing_data(),
        metadata=load_sample_metadata())[0]


ED_FIGURES = {
    1: (ed_fig_1, "Read pairs per library over time, by site and sequencing laboratory"),
    2: (ed_fig_2, "Taxonomic composition over time, by site"),
    3: (ed_fig_3, "Read-level accuracy of the vertebrate-infecting virus workflow on "
                  "simulated reads"),
    4: (ed_fig_4, "Vertebrate-infecting virus family composition over time, by site"),
    5: (ed_fig_5, "Paired comparison of the University of Missouri and SecureBio protocols "
                  "at Boston Deer Island"),
    6: (ed_fig_6, "Read pairs assigned to select pathogen clades over time"),
    7: (ed_fig_7, "Wastewater sequencing compared with wastewater PCR for all paired sites"),
    8: (ed_fig_8, "Clinical respiratory virus testing at Massachusetts General Hospital"),
}


SHEET_ORDER = {8: ["ED8a", "ED8b", "ED8c", "ED8ab_spearman"]}


def make_extended_data_figure(n):
    """Extended Data Fig. n: PDF and PNG in figures/, Source Data workbook, checks."""
    build, title = ED_FIGURES[n]
    print(f"Extended Data Fig. {n}: drawing")
    FIGURES_DIR.mkdir(exist_ok=True)
    source_data.reset()
    fig = build()
    bbox = article_scale.to_article_scale(
        fig, width_mm=WIDTH_MM, max_height_mm=ED_MAX_HEIGHT_MM)
    report = article_scale.save_article_figure(
        fig, FIGURES_DIR / f"Extended_Data_Fig_{n}.pdf", bbox=bbox)
    report.update(pdf_checks(report["pdf"]))
    report.update(text_layout_checks(fig, bbox))
    check(report)
    prefix = f"ED{n}"
    for name in SHEET_ORDER.get(n, []):       # otherwise: the order recorded
        if name in source_data._SHEETS:
            source_data._SHEETS.move_to_end(name)
    if source_data.sheets_for(prefix):
        report["source_data"] = source_data.write_workbook(
            n, SOURCE / f"Source_Data_Extended_Data_Fig_{n}.xlsx", title,
            prefix=prefix, label=f"Extended Data Fig. {n}",
            script=SCRIPT, recorded_order=True)
    plt.close("all")
    _record(f"extended_data_fig_{n}", report)
    return report


# --- Tables --------------------------------------------------------------------------

TABLE_FILES = {
    1: (TABLES / "nwss_correlation_table.tsv",
        "Spearman correlations, wastewater sequencing against wastewater PCR"),
    2: (TABLES / "clinical_correlation_table.tsv",
        "Spearman correlations, wastewater sequencing against MGH clinical testing"),
}

TABLE_FONT_PT = 7.0
TABLE_ROW_PT = 11.0     # baseline to baseline
TABLE_HEAD_LINE_PT = 9.0
TABLE_PAD_PT = 4.0      # each side of a column
TABLE_RULE_PT = 0.5


def read_table(path):
    """The TSV as strings, exactly as written: no type inference, no rounding."""
    import pandas as pd
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False)


def make_extended_data_table(n):
    """Typeset tables/<name>.tsv: header and cells verbatim, three thin rules, no fills."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    path, _ = TABLE_FILES[n]
    frame = read_table(path)
    header = list(frame.columns)
    rows = frame.values.tolist()
    print(f"Extended Data Table {n}: {path.relative_to(REPO_ROOT)}, {len(rows)} rows")

    family = article_scale.article_font_family()
    regular = FontProperties(family=family, size=TABLE_FONT_PT)
    bold = FontProperties(family=family, size=TABLE_FONT_PT, weight="bold")

    def width_pt(text, prop):
        return TextPath((0, 0), text, prop=prop).get_extents().width if text else 0.0

    # A header that would widen its column breaks before its parenthesis, e.g.
    # "SARS-CoV-2" over "(Total reads)". The words themselves are unchanged.
    head_lines = []
    for j, text in enumerate(header):
        body = max(width_pt(r[j], regular) for r in rows)
        if width_pt(text, bold) > body and " (" in text:
            first, rest = text.split(" (", 1)
            head_lines.append([first, "(" + rest])
        else:
            head_lines.append([text])
    n_head = max(len(lines) for lines in head_lines)
    col_w = [max([width_pt(line, bold) for line in head_lines[j]]
                 + [width_pt(r[j], regular) for r in rows])
             + 2 * TABLE_PAD_PT for j in range(len(header))]
    total_w = sum(col_w)
    max_w = WIDTH_MM / 25.4 * 72
    if total_w > max_w:
        raise RuntimeError(f"Table {n} is {total_w / 72 * 25.4:.1f} mm wide at "
                           f"{TABLE_FONT_PT} pt; it does not fit {WIDTH_MM} mm")
    head_h = n_head * TABLE_HEAD_LINE_PT + 4.0
    total_h = head_h + len(rows) * TABLE_ROW_PT + 2 * TABLE_RULE_PT + 3.0

    fig = plt.figure(figsize=(total_w / 72, total_h / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, total_w)
    ax.set_ylim(0, total_h)
    ax.axis("off")

    top = total_h - TABLE_RULE_PT
    # First column left-aligned (site names); the rest centred under their headers.
    x_edges = [0.0]
    for w in col_w:
        x_edges.append(x_edges[-1] + w)

    def put(j, y, text, prop):
        if j == 0:
            ax.text(x_edges[j] + TABLE_PAD_PT, y, text, fontproperties=prop,
                    ha="left", va="center", color="black")
        else:
            ax.text((x_edges[j] + x_edges[j + 1]) / 2, y, text, fontproperties=prop,
                    ha="center", va="center", color="black")

    # Header lines sit on the bottom of the header band, so one-line headers
    # align with the last line of two-line ones.
    for j, lines in enumerate(head_lines):
        for k, line in enumerate(reversed(lines)):
            put(j, top - head_h + 2.0 + (k + 0.5) * TABLE_HEAD_LINE_PT, line, bold)
    rule_y = [top, top - head_h, TABLE_RULE_PT]
    y = top - head_h - 1.0 + TABLE_ROW_PT / 2
    for row in rows:
        y -= TABLE_ROW_PT
        for j, text in enumerate(row):
            put(j, y, text, regular)
    for ry in rule_y:
        ax.plot([0, total_w], [ry, ry], color="black", linewidth=TABLE_RULE_PT,
                solid_capstyle="butt", clip_on=False)

    FIGURES_DIR.mkdir(exist_ok=True)
    pdf_path = FIGURES_DIR / f"Extended_Data_Table_{n}.pdf"
    min_size, small, n_text = article_scale.text_report(fig)
    # The page is the canvas itself: no tight-bbox padding from the house style.
    from matplotlib.transforms import Bbox
    page = Bbox.from_bounds(0, 0, total_w / 72, total_h / 72)
    fig.savefig(pdf_path, bbox_inches=page, pad_inches=0)
    fig.savefig(pdf_path.with_suffix(".png"), dpi=300, bbox_inches=page, pad_inches=0)
    plt.close(fig)

    report = {
        "pdf": str(pdf_path), "png": str(pdf_path.with_suffix(".png")),
        "width_mm": total_w / 72 * 25.4, "height_mm": total_h / 72 * 25.4,
        "min_fontsize": min_size, "n_text": n_text, "below_minimum": small,
        "font": family, "tsv": str(path.relative_to(REPO_ROOT)),
        "rows": len(rows), "columns": header,
    }
    report.update(pdf_checks(pdf_path))
    assert not small, small
    assert report["width_mm"] <= WIDTH_MM + 0.05, report["width_mm"]
    assert report["height_mm"] <= ED_MAX_HEIGHT_MM, report["height_mm"]
    if "page_mm" in report:
        assert abs(report["page_mm"][0] - report["width_mm"]) < 0.1, report["page_mm"]
    check_fonts(report)
    # Every header and cell string is in the PDF, in order, unchanged.
    # The words in the PDF are exactly the words in the TSV (pdftotext, if installed).
    try:
        import subprocess
        from collections import Counter
        words = subprocess.run(["pdftotext", "-layout", str(pdf_path), "-"],
                               capture_output=True, text=True).stdout.split()
        wanted = " ".join(header + [c for r in rows for c in r]).split()
        assert Counter(words) == Counter(wanted), (
            Counter(words) - Counter(wanted), Counter(wanted) - Counter(words))
        report["text_matches_tsv"] = True
    except FileNotFoundError:
        report["text_matches_tsv"] = "pdftotext not installed"
    expected = sum(len(lines) for lines in head_lines) + sum(
        1 for r in rows for c in r if c.strip())
    assert n_text == expected, (n_text, expected)
    _record(f"extended_data_table_{n}", report)
    return report


# --- Checks --------------------------------------------------------------------------

def text_layout_checks(fig, bbox):
    """Text cut by the page edge, and pairs of text labels that overlap.

    Works on bounding boxes, so labels set at an angle (the 45-degree date
    labels) are left out of the overlap test, where a box says little.
    """
    from matplotlib.text import Text

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_inches = fig.dpi_scale_trans.inverted()
    # Tick labels beyond the axis limits exist but are not drawn.
    undrawn = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            span = (hi - lo) * 1e-9
            for which in ("major", "minor"):
                ticks = (axis.get_major_ticks() if which == "major"
                         else axis.get_minor_ticks())
                for tick in ticks:
                    if not lo - span <= tick.get_loc() <= hi + span:
                        undrawn.update((id(tick.label1), id(tick.label2)))
    boxes, seen = [], set()
    for text in fig.findobj(Text):
        if id(text) in seen:        # a legend can be reachable by two routes
            continue
        seen.add(id(text))
        if not text.get_visible() or not text.get_text().strip() or id(text) in undrawn:
            continue
        ax = text.axes
        if ax is not None and not ax.get_visible():
            continue
        extent = text.get_window_extent(renderer).transformed(to_inches)
        if extent.width <= 0 or extent.height <= 0:
            continue
        boxes.append((text, extent))
    tol = 0.2 / 72
    clipped = [t.get_text() for t, e in boxes
               if e.x0 < bbox.x0 - tol or e.x1 > bbox.x1 + tol
               or e.y0 < bbox.y0 - tol or e.y1 > bbox.y1 + tol]
    upright = [(t, e) for t, e in boxes if t.get_rotation() % 90 == 0]
    shrink = 0.6 / 72       # boxes include side bearings; ignore hairline contact
    overlaps = []
    for i, (t1, e1) in enumerate(upright):
        for t2, e2 in upright[i + 1:]:
            if (min(e1.x1, e2.x1) - max(e1.x0, e2.x0) > shrink
                    and min(e1.y1, e2.y1) - max(e1.y0, e2.y0) > shrink):
                overlaps.append((t1.get_text(), t2.get_text()))
    return {"text_cut_by_page_edge": clipped, "overlapping_text_pairs": overlaps}


def check_fonts(report):
    """Every embedded font is a subset TrueType Arial; nothing is Type 3."""
    fonts = report.get("fonts")
    if fonts is None:
        return
    lines = [line for line in fonts.splitlines()[2:] if line.strip()]
    assert lines, "no fonts embedded: text is not live"
    for line in lines:
        assert "TrueType" in line, f"non-TrueType font: {line}"
        assert "Arial" in line.split()[0], f"non-Arial font: {line}"
        assert " yes " in line, f"font not embedded: {line}"


def check(report):
    assert not report["below_minimum"], report["below_minimum"]
    assert report["min_fontsize"] >= article_scale.ARTICLE_FONT_MIN - 1e-6
    assert abs(report["width_mm"] - WIDTH_MM) < 0.05, report["width_mm"]
    assert report["height_mm"] <= ED_MAX_HEIGHT_MM, report["height_mm"]
    if "page_mm" in report:
        assert abs(report["page_mm"][0] - WIDTH_MM) < 0.1, report["page_mm"]
        assert report["page_mm"][1] <= ED_MAX_HEIGHT_MM + 0.1, report["page_mm"]
    assert not report.get("text_cut_by_page_edge"), report["text_cut_by_page_edge"]
    assert not report.get("overlapping_text_pairs"), report["overlapping_text_pairs"]
    check_fonts(report)



# --- Check report --------------------------------------------------------------------

def _record(key, report):
    """Add one figure's checks to reports/figure_checks.json and print a summary."""
    for name in ("pdf", "png"):
        report[name] = str(Path(report[name]).relative_to(REPO_ROOT))
    if "source_data" in report:
        report["source_data"]["path"] = str(
            Path(report["source_data"]["path"]).relative_to(REPO_ROOT))
    print(f"  {report['width_mm']:.2f} x {report['height_mm']:.2f} mm; PDF page "
          f"{report.get('page_mm')}; min font {report['min_fontsize']} pt; "
          f"font {report['font']}")
    print(report.get("fonts", ""))
    if "source_data" in report:
        sd = report["source_data"]
        print(f"  {Path(sd['path']).name}: {sd['bytes'] / 1e6:.2f} MB; {sd['rows']}")
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / "figure_checks.json"
    reports = json.loads(path.read_text()) if path.exists() else {}
    reports[key] = report
    path.write_text(json.dumps(dict(sorted(reports.items())), indent=1, default=str))

