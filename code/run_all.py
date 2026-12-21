#!/usr/bin/env python3
"""Regenerate every figure in figures/ and every table in tables/.

Run from anywhere:

    python code/run_all.py                # everything
    python code/run_all.py --list         # show the stages
    python code/run_all.py fig-4 ed-fig-7 # named stages only

Stages are named after the paper: fig-N (main figures), ed-fig-N and ed-tbl-N
(Extended Data), fig-sN and tbl-sN (Supplementary Information). Main and
Extended Data figures are written at printed size as PDF and PNG, with their
Source Data in source_data/; supplementary figures are PNG. Each stage prints
its name.
"""

import argparse
import contextlib
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
FIGURES = REPO_ROOT / "figures"
TABLES = REPO_ROOT / "tables"
BENCHMARK = REPO_ROOT / "benchmark"

sys.path.insert(0, str(CODE_DIR))

# Importing plot_config applies the shared matplotlib style. Done here so every run
# renders the same way whether or not the stages selected would have imported it.
import plot_config  # noqa: E402,F401
import article_scale  # noqa: E402
import paper_figures  # noqa: E402
import source_data  # noqa: E402

from data_loaders import (  # noqa: E402
    NWSS_PATHOGEN_MAP,
    load_all_kraken_data,
    load_all_qc_data,
    load_all_quality_data,
    load_all_site_data,
    load_all_vv_family_data,
    load_clinical_positives_tests_data,
    load_mgs_nwss_matches,
    load_mgs_pathogen_data,
    load_nwss_data,
    load_sample_age_data,
    generate_cost_table,
)


class Inputs(dict):
    """Datasets shared between stages, each read the first time it is asked for."""

    LOADERS = {
        "site_data": load_all_site_data,
        "kraken_data": load_all_kraken_data,
        "qc_data": load_all_qc_data,
        "vv_family_data": load_all_vv_family_data,
        "clinical_data": load_clinical_positives_tests_data,
    }

    def __missing__(self, key):
        self[key] = self.LOADERS[key]()
        return self[key]


def pathogen_series(keys):
    """MGS abundance per pathogen key, skipping targets with no data."""
    out = {}
    for key in keys:
        data = load_mgs_pathogen_data(taxids=NWSS_PATHOGEN_MAP[key]["taxids"])
        if not data.empty:
            out[key] = data
    return out


def ribodepletion_data(d):
    if "ribodepletion_data" not in d:
        from plot_ribodepletion_effect import prepare_ribodepletion_data

        d["ribodepletion_data"] = prepare_ribodepletion_data(
            d["kraken_data"], d["site_data"], d["vv_family_data"])
    return d["ribodepletion_data"]


# --- Main text ---------------------------------------------------------------

def sampling_sites(d):
    from plot_sample_summary import generate_sampling_sites_table

    generate_sampling_sites_table(
        d["site_data"], save_path=str(TABLES / "sampling_sites.tsv"))


def main_figure(n):
    return lambda d: paper_figures.make_main_figure(n)


# --- Extended Data -----------------------------------------------------------

def extended_data_figure(n):
    return lambda d: paper_figures.make_extended_data_figure(n)


def pcr_correlations(d):
    """Extended Data Table 1: the TSVs, then the typeset table."""
    from plot_mgs_pcr_supplementary_all import (
        _build_site_info_dict, generate_nwss_correlation_display_tables,
    )

    generate_nwss_correlation_display_tables(
        pathogen_series(["sars-cov-2", "influenza_a", "rsv"]), load_nwss_data(),
        _build_site_info_dict(load_mgs_nwss_matches()),
        save_path=str(TABLES / "nwss_correlation_table.tsv"))
    paper_figures.make_extended_data_table(1)


def clinical_correlations(d):
    """Extended Data Table 2: the TSVs, then the typeset table."""
    from plot_clinical_testing_supplement import PATHOGENS_TO_PLOT
    from plot_mgs_pcr_clinical_lineage_panel import (
        generate_clinical_correlation_display_tables,
    )

    generate_clinical_correlation_display_tables(
        pathogen_series(PATHOGENS_TO_PLOT), d["clinical_data"],
        save_path=str(TABLES / "clinical_correlation_table.tsv"))
    paper_figures.make_extended_data_table(2)


# --- Supplementary figures ---------------------------------------------------

def supplementary(n):
    return str(FIGURES / f"Supplementary_Fig_S{n}.png")


def sra_untargeted(d):
    from plot_sra_untargeted_supplement import plot_sra_untargeted_supplement

    plot_sra_untargeted_supplement(save_path=supplementary(1))


def sample_age(d):
    from plot_sample_age import plot_sample_age_histogram

    plot_sample_age_histogram(load_sample_age_data(), save_path=supplementary(2))


def ribodepletion(d):
    from plot_ribodepletion_effect import plot_ribodepletion_effect

    plot_ribodepletion_effect(ribodepletion_data(d), save_path=supplementary(3))


def profiling_depth(d):
    from plot_profiling_depth_markers import plot_profiling_depth_markers

    plot_profiling_depth_markers(d["kraken_data"], save_path=supplementary(4))


def vv_pathogen_log(d):
    from plot_vv_pathogen_log import plot_vv_pathogen_log

    plot_vv_pathogen_log(save_path=supplementary(5))


def gc_content(d):
    from plot_gc_content_timeseries_all import plot_gc_content_timeseries_all

    plot_gc_content_timeseries_all(
        d["qc_data"], d["site_data"], save_path=supplementary(6))


def quality_score(d):
    from plot_quality_score_timeseries_all import plot_quality_score_timeseries_all

    plot_quality_score_timeseries_all(
        load_all_quality_data(stage="raw"), d["site_data"], save_path=supplementary(7))


def read_length(d):
    from plot_read_length_timeseries_all import plot_read_length_timeseries_all

    plot_read_length_timeseries_all(
        load_all_qc_data(), d["site_data"], save_path=supplementary(8))


def qc_pass_rate(d):
    from plot_qc_pass_rate_timeseries_all import plot_qc_pass_rate_timeseries_all

    merged = d["kraken_data"].merge(
        d["qc_data"][["sra_accession", "raw_n_read_pairs", "cleaned_n_read_pairs"]],
        on="sra_accession", how="left")
    merged["fraction_qc_filtered"] = 1 - (
        merged["cleaned_n_read_pairs"] / merged["raw_n_read_pairs"])
    plot_qc_pass_rate_timeseries_all(
        merged, d["site_data"], save_path=supplementary(9))


# --- Supplementary tables ----------------------------------------------------

def cost_table(d):
    generate_cost_table(save_path=str(TABLES / "sequencing_cost_table_manuscript.tsv"))


def benchmark_tables(d):
    sys.path.insert(0, str(BENCHMARK))
    from export_benchmark_table import build_benchmark_table, build_family_table

    build_benchmark_table().to_csv(
        TABLES / "pipeline_benchmark.tsv", sep="\t", index=False)
    build_family_table().to_csv(
        TABLES / "pipeline_benchmark_by_family.tsv", sep="\t", index=False)


def detection_table(d):
    from export_detection_table import build_detection_table

    build_detection_table().to_csv(
        TABLES / "pathogen_detection.tsv", sep="\t", index=False)


def ribodepletion_table(d):
    from export_ribodepletion_table import build_ribodepletion_table

    build_ribodepletion_table(ribodepletion_data(d)).to_csv(
        TABLES / "ribodepletion_omitted_samples.tsv", sep="\t", index=False)


def population_served(d):
    """Not in the paper; kept for reference."""
    from plot_population_served import load_population_data, plot_population_served

    plot_population_served(load_population_data(),
                           save_path=str(FIGURES / "population_served.png"))


# (stage, function, printed size, needs benchmark/). Printed-size stages draw
# in article mode (see article_scale.py); the others on the large canvas.
STAGES = [
    ("tbl-1", sampling_sites, False, False),
    ("fig-1", main_figure(1), True, False),
    ("fig-2", main_figure(2), True, False),
    ("fig-3", main_figure(3), True, False),
    ("fig-4", main_figure(4), True, False),
    ("fig-5", main_figure(5), True, False),
    ("ed-fig-1", extended_data_figure(1), True, False),
    ("ed-fig-2", extended_data_figure(2), True, False),
    ("ed-fig-3", extended_data_figure(3), True, True),
    ("ed-fig-4", extended_data_figure(4), True, False),
    ("ed-fig-5", extended_data_figure(5), True, False),   # also Supplementary Table S5
    ("ed-fig-6", extended_data_figure(6), True, False),
    ("ed-fig-7", extended_data_figure(7), True, False),
    ("ed-fig-8", extended_data_figure(8), True, False),
    ("ed-tbl-1", pcr_correlations, True, False),
    ("ed-tbl-2", clinical_correlations, True, False),
    ("fig-s1", sra_untargeted, False, False),
    ("fig-s2", sample_age, False, False),
    ("fig-s3", ribodepletion, False, False),
    ("fig-s4", profiling_depth, False, False),
    ("fig-s5", vv_pathogen_log, False, False),
    ("fig-s6", gc_content, False, False),
    ("fig-s7", quality_score, False, False),
    ("fig-s8", read_length, False, False),
    ("fig-s9", qc_pass_rate, False, False),
    ("tbl-s2", cost_table, False, False),
    ("tbl-s3-s4", benchmark_tables, False, True),
    ("tbl-s6", detection_table, False, False),
    ("tbl-s9", ribodepletion_table, False, False),
    ("population-served", population_served, False, False),
]


def run_stage(stage, printed_size, shared):
    """Run one stage with its own matplotlib settings, so no stage's style
    changes reach the next one."""
    with matplotlib.rc_context():
        article_scale.set_figure_mode("article" if printed_size else "legacy")
        stage(shared)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stages", nargs="*", help="stage names; default is all")
    parser.add_argument("--list", action="store_true", help="list stage names")
    parser.add_argument("--verbose", action="store_true",
                        help="show the statistics each stage prints")
    args = parser.parse_args(argv)

    if args.list:
        for name, _, _, needs_benchmark in STAGES:
            mark = " (needs benchmark/)" if needs_benchmark else ""
            print(f"{name}{mark}")
        return 0

    selected = [s for s in STAGES if not args.stages or s[0] in args.stages]
    unknown = set(args.stages) - {s[0] for s in STAGES}
    if unknown:
        parser.error(f"unknown stage(s): {', '.join(sorted(unknown))}")

    FIGURES.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    source_data.enable()
    shared = Inputs()

    failures = []
    for name, stage, printed_size, needs_benchmark in selected:
        if needs_benchmark and not BENCHMARK.is_dir():
            print(f"{name}: skipped, {BENCHMARK.name}/ is not present")
            continue
        print(f"{name}: running")
        try:
            if args.verbose:
                run_stage(stage, printed_size, shared)
            else:
                with contextlib.redirect_stdout(io.StringIO()):
                    run_stage(stage, printed_size, shared)
        except Exception as exc:  # keep going so one failure does not hide others
            failures.append((name, exc))
            print(f"{name}: FAILED - {type(exc).__name__}: {exc}")
        finally:
            plt.close("all")

    if failures:
        print(f"\n{len(failures)} stage(s) failed:")
        for name, exc in failures:
            print(f"  {name}: {type(exc).__name__}: {exc}")
        return 1

    print(f"\nWrote figures to {FIGURES} and tables to {TABLES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
