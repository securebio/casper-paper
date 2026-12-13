#!/usr/bin/env python3
"""Final-submission versions of main Figures 1-5, with Source Data.

    python code/make_final_figures.py            # all five
    python code/make_final_figures.py 2 4        # selected figures

Writes figures/final/Figure_N.pdf (vector, editable TrueType text, 180 mm
wide) with a 300 dpi PNG preview beside each, and
source_data/Source_Data_Fig_N.xlsx. The existing figures/*.png are not
touched. Each figure is drawn by the same function run_all.py uses, then
converted to journal size by article_scale.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
FINAL = REPO_ROOT / "figures" / "final"
SOURCE = REPO_ROOT / "source_data"

sys.path.insert(0, str(CODE_DIR))

import plot_config  # noqa: E402
import article_scale  # noqa: E402
import source_data  # noqa: E402


def figure_1():
    from plot_sampling_map import (
        add_cluster_offsets, load_site_coordinates, plot_us_sampling_map,
    )
    fig, _ = plot_us_sampling_map(add_cluster_offsets(load_site_coordinates()))
    return fig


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


FIGURES = {
    1: (figure_1, "Sampling sites (panel a; panel b is a schematic made outside this repository)"),
    2: (figure_2, "CASPER sequencing effort and scale"),
    3: (figure_3, "Taxonomic composition of wastewater metagenomes"),
    4: (figure_4, "Vertebrate-infecting virus family composition and pathogen dynamics"),
    5: (figure_5, "Wastewater sequencing compared with wastewater PCR, clinical testing "
                  "and genomic surveillance"),
}


# Figure 1: cartopy places the graticule labels when the file is written, and at
# 300 dpi the latitude labels land a little left of where they were measured.
# A wider margin (the content is drawn 180 mm less 2 x 4 pt wide; the page stays
# 180 mm) keeps them clear of the page edge.
CONVERT_KWARGS = {1: {"pad_pt": 4.0}}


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("figures", nargs="*", type=int, help="figure numbers; default all")
    args = parser.parse_args(argv)
    wanted = args.figures or sorted(FIGURES)

    article_scale.set_figure_mode("article")
    source_data.enable()

    reports = {}
    box_counts = {}
    for n in wanted:
        build, title = FIGURES[n]
        print(f"Figure {n}: drawing")
        source_data.reset()
        fig = build()
        report = article_scale.save_article_figure(
            fig, FINAL / f"Figure_{n}.pdf", **CONVERT_KWARGS.get(n, {}))
        report.update(pdf_checks(report["pdf"]))
        for key in ("pdf", "png"):
            report[key] = str(Path(report[key]).relative_to(REPO_ROOT))
        assert not report["below_minimum"], report["below_minimum"]
        assert abs(report["width_mm"] - 180) < 0.05, report["width_mm"]
        assert report["height_mm"] <= 215.0, report["height_mm"]
        if source_data.sheets_for(f"Fig{n}"):
            report["source_data"] = source_data.write_workbook(
                n, SOURCE / f"Source_Data_Fig_{n}.xlsx", title)
            report["source_data"]["path"] = str(
                Path(report["source_data"]["path"]).relative_to(REPO_ROOT))
        if n in BOX_PANELS:
            box_counts[n] = boxplot_counts(n)
        reports[n] = report
        plt.close("all")

    if box_counts:
        merged = None
        for n, frame in box_counts.items():
            keys = ["site_name", "sequencing_lab", "n_table_1"]
            merged = frame if merged is None else merged.merge(frame, on=keys, how="outer")
        count_cols = [c for c in merged.columns if c.startswith("n_in_")]
        merged["all_equal_table_1"] = merged[count_cols].eq(merged["n_table_1"], axis=0).all(axis=1)
        merged.to_csv(FINAL / "boxplot_sample_counts.tsv", sep="\t", index=False)
        print("\nSamples per box plot box (site x laboratory) against Table 1:")
        print(merged.to_string(index=False))
        print("Totals:", merged[["n_table_1"] + count_cols].sum().to_dict(),
              "| all boxes equal Table 1:", bool(merged["all_equal_table_1"].all()))

    for n, r in reports.items():
        print(f"\nFigure {n}: {r['width_mm']:.2f} x {r['height_mm']:.2f} mm; "
              f"PDF page {r.get('page_mm')}; min font {r['min_fontsize']} pt; font {r['font']}")
        print(r.get("fonts", ""))
        if "source_data" in r:
            sd = r["source_data"]
            print(f"  {Path(sd['path']).name}: {sd['bytes'] / 1e6:.2f} MB; {sd['rows']}")
    # Keep the entries of figures not rebuilt in this run.
    report_path = FINAL / "report.json"
    merged = json.loads(report_path.read_text()) if report_path.exists() else {}
    merged.update({str(n): r for n, r in reports.items()})
    report_path.write_text(json.dumps(
        dict(sorted(merged.items())), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
