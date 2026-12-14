#!/usr/bin/env python3
"""Final-submission Extended Data Figures 1-8 and Tables 1-2.

    python code/make_extended_data.py            # everything
    python code/make_extended_data.py 2 6        # selected figures
    python code/make_extended_data.py t1 t2      # the tables only

Writes figures/final/Extended_Data_Fig_N.pdf (vector, editable TrueType text,
180 mm wide, at most 225 mm tall, type 6 pt or larger) with a 300 dpi PNG
beside each, source_data/Source_Data_Extended_Data_Fig_N.xlsx, and
figures/final/Extended_Data_Table_N.pdf/.png typeset from the TSVs in
tables/. The existing figures/*.png are not touched. Each figure is drawn by
the function run_all.py uses, with article mode on, then converted to journal
size by article_scale. Checks are written to
figures/final/report_extended_data.json.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
FINAL = REPO_ROOT / "figures" / "final"
SOURCE = REPO_ROOT / "source_data"
TABLES = REPO_ROOT / "tables"
BENCHMARK = REPO_ROOT / "benchmark"

sys.path.insert(0, str(CODE_DIR))

import plot_config  # noqa: E402,F401
import article_scale  # noqa: E402
import source_data  # noqa: E402
from make_final_figures import pdf_checks  # noqa: E402

WIDTH_MM = 180.0
MAX_HEIGHT_MM = 225.0   # an A4 page less margins and a legend


# --- Figures -------------------------------------------------------------------------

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
    # No table_path: tables/boston_protocol_comparison*.tsv belong to run_all.py.
    return plot_boston_protocol_comparison(
        _pathogen_series(PATHOGEN_KEYS), nwss, load_clinical_positives_tests_data())[0]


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


FIGURES = {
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


def make_figure(n):
    build, title = FIGURES[n]
    print(f"Extended Data Fig. {n}: drawing")
    source_data.reset()
    fig = build()
    bbox = article_scale.to_article_scale(
        fig, width_mm=WIDTH_MM, max_height_mm=MAX_HEIGHT_MM)
    report = article_scale.save_article_figure(
        fig, FINAL / f"Extended_Data_Fig_{n}.pdf", bbox=bbox)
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
            script="code/make_extended_data.py", recorded_order=True)
        report["source_data"]["path"] = str(
            Path(report["source_data"]["path"]).relative_to(REPO_ROOT))
    plt.close("all")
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


def make_table(n):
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

    pdf_path = FINAL / f"Extended_Data_Table_{n}.pdf"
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
    assert report["height_mm"] <= MAX_HEIGHT_MM, report["height_mm"]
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
    assert report["height_mm"] <= MAX_HEIGHT_MM, report["height_mm"]
    if "page_mm" in report:
        assert abs(report["page_mm"][0] - WIDTH_MM) < 0.1, report["page_mm"]
        assert report["page_mm"][1] <= MAX_HEIGHT_MM + 0.1, report["page_mm"]
    assert not report.get("text_cut_by_page_edge"), report["text_cut_by_page_edge"]
    assert not report.get("overlapping_text_pairs"), report["overlapping_text_pairs"]
    check_fonts(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("items", nargs="*",
                        help="figure numbers (1-8) and/or t1, t2; default all")
    args = parser.parse_args(argv)
    items = [i.lower() for i in args.items] or (
        [str(n) for n in sorted(FIGURES)] + [f"t{n}" for n in sorted(TABLE_FILES)])

    article_scale.set_figure_mode("article")
    source_data.enable()
    FINAL.mkdir(parents=True, exist_ok=True)

    report_path = FINAL / "report_extended_data.json"
    reports = json.loads(report_path.read_text()) if report_path.exists() else {}
    for item in items:
        if item.startswith("t"):
            key, report = f"table_{int(item[1:])}", make_table(int(item[1:]))
        else:
            key, report = f"fig_{int(item)}", make_figure(int(item))
        for name in ("pdf", "png"):
            report[name] = str(Path(report[name]).relative_to(REPO_ROOT))
        reports[key] = report

        print(f"  {report['width_mm']:.2f} x {report['height_mm']:.2f} mm; PDF page "
              f"{report.get('page_mm')}; min font {report['min_fontsize']} pt; "
              f"font {report['font']}")
        print(report.get("fonts", ""))
        if "source_data" in report:
            sd = report["source_data"]
            print(f"  {Path(sd['path']).name}: {sd['bytes'] / 1e6:.2f} MB; {sd['rows']}")

    report_path.write_text(json.dumps(
        dict(sorted(reports.items())), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
