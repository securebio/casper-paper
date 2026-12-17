#!/usr/bin/env python3
"""
Combined visualization: VV family composition + pathogen abundance panel.

Creates a tall 2-section figure:
- Top section (a, b): VV family composition bars and VV fraction boxplots
- Bottom section (c): 4x4 pathogen abundance time series
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# Import plotting config
sys.path.insert(0, str(Path(__file__).parent))
from plot_config import *
from plot_config import _state_from_site_name
import source_data

# Import data loading functions
from data_loaders import (
    load_all_vv_family_data,
    get_top_families,
    get_family_colors,
    load_all_site_data,
    load_all_relative_abundance,
    load_sample_metadata,
    calculate_vv_fraction_per_library,
)


# =========================================================================
# Constants and helper functions for the pathogen time series panel
# =========================================================================

# Default sites to highlight in color (same as rrna norm panel)
DEFAULT_HIGHLIGHT_SITES = [
    'Columbia WWTP, MO',
    'Boston DITP North, MA',
    'Miami-Dade CDWWTP, FL',
    'Riverside WQCP, CA',
    'Chicago (CHI-A), IL',
]

from plot_config import MULTI_LAB_SITES, filter_timeseries_data

# Pathogens to plot: (taxid, label) - organized as 4x4 grid
# Row 1: Key respiratory pathogens
# Row 2: Common cold coronaviruses
# Row 3: Parainfluenza viruses
# Row 4: Gastrointestinal viruses
PATHOGENS = [
    # Row 1 - Influenza and SARS-CoV-2
    (2697049, 'SARS-CoV-2'),
    (197911, 'Influenza A'),
    (197912, 'Influenza B'),
    (197913, 'Influenza C'),
    # Row 2 - Common cold coronaviruses
    (290028, 'HCoV-HKU1'),
    (277944, 'HCoV-NL63'),
    (11137, 'HCoV-229E'),
    (31631, 'HCoV-OC43'),
    # Row 3 - Other respiratory viruses
    (3049954, 'RSV'),
    (2560525, 'Parainfluenza 2'),
    (11216, 'Parainfluenza 3'),
    (42789, 'Enterovirus D68'),
    # Row 4 - Gastrointestinal viruses
    (11983, 'Norovirus'),
    (3432193, 'Rotavirus'),
    (249588, 'Astrovirus'),
    (3432266, 'Sapovirus'),
]

N_COLS = 4
N_ROWS = 4


def add_seasonal_shading(ax, date_min, date_max, alpha=0.3):
    """
    Add very faint blue shading for winter months (Dec, Jan, Feb)
    and faint yellow shading for summer months (Jun, Jul, Aug).
    """
    start_year = date_min.year
    end_year = date_max.year + 1

    winter_color = '#E6F2FF'
    summer_color = '#FFF3B0'

    for year in range(start_year - 1, end_year + 1):
        winter_start = pd.Timestamp(f'{year}-12-01')
        winter_end = pd.Timestamp(f'{year + 1}-03-01')

        shade_start = max(winter_start, date_min)
        shade_end = min(winter_end, date_max)

        if shade_start < shade_end:
            ax.axvspan(shade_start, shade_end, color=winter_color, alpha=alpha, zorder=0)

        summer_start = pd.Timestamp(f'{year}-06-01')
        summer_end = pd.Timestamp(f'{year}-09-01')

        shade_start = max(summer_start, date_min)
        shade_end = min(summer_end, date_max)

        if shade_start < shade_end:
            ax.axvspan(shade_start, shade_end, color=summer_color, alpha=alpha, zorder=0)


def plot_pathogen_panel_on_axis(ax, mj_data, taxid, label, locations, highlight_sites,
                                 log_scale=True,
                                 normalize_by_site_median=False,
                                 value_col=None, linthresh=1e-5, source_sheet=None,
                                 source_value_name='fold_change_from_site_median',
                                 source_description=None):
    """
    Plot Tobamovirus-normalized abundance time series for a single pathogen.

    Sites in highlight_sites are shown in color, others in gray.
    Multi-lab sites (MULTI_LAB_SITES) are split by sequencing_lab:
    MU data uses the site's highlight status, SB data is always gray.

    ``value_col`` plots that column verbatim instead of Tobamovirus-normalized
    abundance, bypassing ``normalize_by_site_median``. Used by the read-count
    supplement, where the quantity of interest is the unnormalized read count.
    ``linthresh`` sets the symlog linear-region width and must be matched to
    the plotted quantity (1e-5 for relative abundance, 1 for read counts).
    """
    taxid_data = mj_data[mj_data['taxid'] == taxid].copy()

    if len(taxid_data) == 0:
        ax.text(0.5, 0.5, f'No data for {label}', transform=ax.transAxes,
               ha='center', va='center', fontsize=FONT_SIZE_LARGE)
        ax.set_title(label, fontsize=FONT_SIZE_LARGE, weight='normal')
        return

    has_lab = 'sequencing_lab' in taxid_data.columns

    if value_col is not None:
        taxid_data['plot_value'] = taxid_data[value_col]
    elif normalize_by_site_median:
        site_medians = taxid_data[taxid_data['ra_clade_tobamovirus_norm'] > 0].groupby('site_name')['ra_clade_tobamovirus_norm'].median()

        def normalize_value(row):
            site_name = row['site_name']
            value = row['ra_clade_tobamovirus_norm']
            if site_name in site_medians and site_medians[site_name] > 0:
                return value / site_medians[site_name]
            return np.nan

        taxid_data['plot_value'] = taxid_data.apply(normalize_value, axis=1)
    else:
        taxid_data['plot_value'] = taxid_data['ra_clade_tobamovirus_norm']

    # Build list of (loc_data, is_highlighted) entries.
    # Multi-lab sites produce two entries: MU (may be highlighted) and SB (always gray).
    gray_items = []
    highlight_items = []

    for site_name in locations:
        site_data = taxid_data[taxid_data['site_name'] == site_name]
        is_multi = site_name in MULTI_LAB_SITES and has_lab

        if is_multi:
            for lab in ['MU', 'SB']:
                lab_data = site_data[site_data['sequencing_lab'] == lab].sort_values('date').reset_index(drop=True)
                if len(lab_data) == 0:
                    continue
                if lab == 'MU' and site_name in highlight_sites:
                    highlight_items.append((site_name, lab_data))
                else:
                    gray_items.append((site_name, lab_data))
        else:
            loc_data = site_data.sort_values('date').reset_index(drop=True)
            if len(loc_data) == 0:
                continue
            if site_name in highlight_sites:
                highlight_items.append((site_name, loc_data))
            else:
                gray_items.append((site_name, loc_data))

    def _record(site_name, loc_data, drawn_as, series, dates, values):
        if source_sheet is None:
            return
        lab = (loc_data['sequencing_lab'].iloc[0] if 'sequencing_lab' in loc_data.columns
               else '')
        source_data.record(
            source_sheet,
            pd.DataFrame({'pathogen': label, 'ncbi_taxid': taxid, 'site_name': site_name,
                          'sequencing_lab': lab, 'drawn_as': drawn_as, 'series': series,
                          'date': pd.to_datetime(pd.Series(list(dates))).to_numpy(),
                          source_value_name: np.asarray(values, dtype=float)}),
            description=source_description or ('Pathogen dynamics: tobamovirus-normalized abundance (pathogen '
                         'clade read pairs / tobamovirus read pairs) divided by the site\'s '
                         'median non-zero value for that pathogen. series = "sample" for '
                         'the points (highlighted sites only) or "smoothed trend" for the '
                         'lines (centred five-week moving average on MMWR weeks). drawn_as '
                         'says whether the series is coloured or a grey "other sites" line. '
                         'Each panel\'s y axis is cut at the highest highlighted smoothed '
                         'value / 0.75, so some listed values lie above the visible range.'))

    # Plot gray lines first (background)
    for site_name, loc_data in gray_items:
        if len(loc_data) >= 2:
            smoothed_df = calculate_mmwr_smoothed_trend(loc_data, 'date', 'plot_value', kernel=MGS_KERNEL)
            if not smoothed_df.empty:
                _record(site_name, loc_data, 'grey (other sites)', 'smoothed trend',
                        smoothed_df['date'], smoothed_df['smoothed_values'])
                ax.plot(smoothed_df['date'], smoothed_df['smoothed_values'],
                       color='#CCCCCC', linewidth=LINE_WIDTH,
                       alpha=0.6, zorder=1)

    # Plot highlighted lines on top (foreground)
    for site_name, loc_data in highlight_items:
        color = get_location_color(site_name)

        ax.scatter(loc_data['date'], loc_data['plot_value'],
                  color=color, s=SCATTER_SIZE_SMALL * 2.5,
                  alpha=0.4, zorder=2, edgecolors='none')
        _record(site_name, loc_data, 'highlighted', 'sample',
                loc_data['date'], loc_data['plot_value'])

        if len(loc_data) >= 2:
            smoothed_df = calculate_mmwr_smoothed_trend(loc_data, 'date', 'plot_value', kernel=MGS_KERNEL)
            if not smoothed_df.empty:
                _record(site_name, loc_data, 'highlighted', 'smoothed trend',
                        smoothed_df['date'], smoothed_df['smoothed_values'])
                ax.plot(smoothed_df['date'], smoothed_df['smoothed_values'],
                       color=color, linewidth=LINE_WIDTH * 1.5,
                       alpha=LINE_ALPHA, label=site_name, zorder=3)

    ax.set_title(label, fontsize=FONT_SIZE_LARGE, weight='normal')

    if log_scale:
        ax.set_yscale('symlog', linthresh=linthresh)
    ax.tick_params(axis='both', labelsize=FONT_SIZE_BASE)

    ax.grid(True, alpha=0.3, zorder=1)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


# =========================================================================
# Helper functions
# =========================================================================

def aggregate_vv_family_composition_for_site(merged_data, site_name, top_families):
    """
    Calculate read-count-weighted VV family composition for a site.
    """
    site_data = merged_data[merged_data['site_name'] == site_name].copy()

    if site_data.empty:
        return None

    site_data['family_group'] = site_data['name'].apply(
        lambda x: x if x in top_families else 'Other'
    )

    family_totals = site_data.groupby('family_group')['clade_counts'].sum().to_dict()

    total = sum(family_totals.values())
    proportions = {k: (v / total) if total > 0 else 0 for k, v in family_totals.items()}

    return proportions


def _plot_bars_on_axis(ax, locations, df, location_stats, title, top_families=None,
                       block=None):
    """
    Plot horizontal stacked bars on a single axis.
    """
    if top_families is None:
        top_families = []

    families_with_other = top_families + ['Other']
    family_colors = get_family_colors(families_with_other)

    compositions = []
    for site_name in locations:
        comp = aggregate_vv_family_composition_for_site(df, site_name, top_families)
        if comp is None:
            comp = {fam: 0 for fam in families_with_other}
        compositions.append(comp)

    source_data.record(
        'Fig4a',
        pd.DataFrame([
            {'panel_block': block, 'row_order': i + 1, 'site_name': site,
             'virus_family': family, 'stack_order': j + 1,
             'relative_abundance': comp.get(family, 0)}
            for i, (site, comp) in enumerate(zip(locations, compositions))
            for j, family in enumerate(families_with_other)]),
        description=('Vertebrate-infecting virus (VV) family composition per site and '
                     'sequencing laboratory: share of VV read pairs assigned to each of '
                     'the nine most abundant families and to all others, pooled over the '
                     'site\'s samples. stack_order runs left to right.'))

    y_positions = range(len(locations))
    left = np.zeros(len(locations))

    for family in families_with_other:
        widths = [comp.get(family, 0) for comp in compositions]
        ax.barh(y_positions, widths, left=left,
               color=family_colors[family], edgecolor='none',
               height=0.8)
        left += widths

    ax.set_yticks(y_positions)
    ax.set_yticklabels(locations, fontsize=FONT_SIZE_LARGE)

    y_padding = 0.5
    ax.set_ylim(len(locations) - 1 + y_padding, -y_padding)

    # Add state separators
    current_state = None
    for idx, site_name in enumerate(locations):
        loc_stats = location_stats[location_stats['site_name'] == site_name]
        if len(loc_stats) > 0:
            state = loc_stats['state'].iloc[0]
            if state != current_state:
                if current_state is not None:
                    ax.axhline(idx - 0.5, color='gray', linestyle='--',
                              linewidth=0.8, alpha=0.4, zorder=1)
                current_state = state


def _plot_boxplot_panel(ax, locations, vv_fractions, show_xlabel=True, block=None):
    """
    Plot horizontal boxplots showing VV fraction distribution.
    """
    df = vv_fractions.copy()
    if 'state' not in df.columns:
        df['state'] = df['site_name'].apply(_state_from_site_name)

    _rows = df[df['site_name'].isin(locations)].copy()
    _rows['row_order'] = _rows['site_name'].map({s: i + 1 for i, s in enumerate(locations)})
    _rows['panel_block'] = block
    source_data.record(
        'Fig4b',
        _rows.sort_values('row_order')[
            ['panel_block', 'row_order', 'site_name', 'sequencing_lab', 'sra_accession',
             'total_vv_reads', 'total_read_pairs', 'vv_fraction']].rename(
                 columns={'total_vv_reads': 'vv_read_pairs'}),
        description=('VV fraction per sample (VV read pairs / total read pairs): the '
                     'points, on a log axis. Boxes show the median and interquartile range '
                     'per site and laboratory, whiskers 1.5 x IQR.'))

    data_to_plot = []
    positions = []
    colors_list = []

    for idx, site_name in enumerate(locations):
        loc_data = df[df['site_name'] == site_name]['vv_fraction'].values
        if len(loc_data) > 0:
            data_to_plot.append(loc_data)
            positions.append(idx)
            colors_list.append(get_location_color(site_name))

    if len(data_to_plot) == 0:
        return

    bp = ax.boxplot(data_to_plot, positions=positions, widths=0.6,
                    patch_artist=True, showfliers=False, vert=False,
                    medianprops=dict(color='black', linewidth=1.5),
                    boxprops=dict(linewidth=1),
                    whiskerprops=dict(linewidth=1),
                    capprops=dict(linewidth=1))

    for idx, (patch, color) in enumerate(zip(bp['boxes'], colors_list)):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    rng = np.random.default_rng(0)
    for idx, site_name in enumerate(locations):
        loc_data = df[df['site_name'] == site_name]['vv_fraction'].values
        if len(loc_data) > 0:
            y_jitter = rng.normal(0, 0.08, size=len(loc_data))
            y_positions = idx + y_jitter

            ax.scatter(loc_data, y_positions,
                      alpha=0.4, s=SCATTER_SIZE_SMALL,
                      color=get_location_color(site_name),
                      edgecolors='black', linewidths=0.3,
                      zorder=3)

    ax.set_yticks([])
    ax.set_ylim(len(locations) - 1 + 0.5, -0.5)

    ax.set_xscale('log')

    if show_xlabel:
        ax.set_xlabel('VV fraction', fontsize=FONT_SIZE_LARGE)
    else:
        ax.set_xlabel('')
        ax.tick_params(labelbottom=False, bottom=False)

    ax.tick_params(axis='x', labelsize=FONT_SIZE_LARGE)

    ax.grid(True, axis='x', alpha=0.3)
    ax.set_axisbelow(True)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if not show_xlabel:
        ax.spines['bottom'].set_visible(False)


def print_vv_fraction_statistics(vv_fractions):
    """Print VV fraction statistics for manuscript."""
    df = vv_fractions.copy()
    df = df[df['vv_fraction'].notna()]

    if df.empty:
        print("No VV fraction data available")
        return

    vv_frac = df['vv_fraction']
    median_vv = vv_frac.median()
    min_vv = vv_frac.min()
    max_vv = vv_frac.max()
    mean_vv = vv_frac.mean()

    print("\n" + "="*70)
    print("VV FRACTION STATISTICS")
    print("="*70)

    print(f"\nOverall (all samples):")
    print(f"  Count:     {len(vv_frac)}")
    print(f"  Median:    {100*median_vv:.4f}%")
    print(f"  Mean:      {100*mean_vv:.4f}%")
    print(f"  Range:     {100*min_vv:.4f}% - {100*max_vv:.4f}%")

    # By sequencing lab
    if 'sequencing_lab' in df.columns:
        for lab in sorted(df['sequencing_lab'].unique()):
            lab_data = df[df['sequencing_lab'] == lab]['vv_fraction']
            if len(lab_data) == 0:
                continue
            print(f"\n{lab}-sequenced samples:")
            print(f"  Count:     {len(lab_data)}")
            print(f"  Median:    {100*lab_data.median():.4f}%")
            print(f"  Mean:      {100*lab_data.mean():.4f}%")
            print(f"  Range:     {100*lab_data.min():.4f}% - {100*lab_data.max():.4f}%")

    print("\n" + "-"*70)
    print("FOR MANUSCRIPT:")
    print("-"*70)
    print(f"Across all samples, VV reads constitute a median of {100*median_vv:.2f}% of total "
          f"reads (range: {100*min_vv:.2f}%-{100*max_vv:.2f}%).")
    print("="*70 + "\n")

# Manuscript font sizes (increased for publication readability)
FONT_MS = 24
FONT_MS_PANEL = 38


def plot_vv_pathogen_combined(save_path=None, log_scale=False,
                               normalize_by_site_median=True):
    """
    Create combined figure with VV composition (top) and pathogen panel (bottom).

    Args:
        save_path: Optional path to save figure
        log_scale: If True, use symlog scale for pathogen y-axis
        normalize_by_site_median: If True, normalize pathogen values by site median

    Returns:
        fig: Matplotlib figure
    """
    # Load data
    vv_data = load_all_vv_family_data()
    virus_data = load_all_site_data()
    mj_data = load_all_relative_abundance()

    # =========================================================================
    # Prepare VV data (top section)
    # =========================================================================

    n_families = 9
    top_families = get_top_families(vv_data, n=n_families)

    # Merge VV data with virus data
    vv_per_library = vv_data.groupby(['site_name', 'sra_accession', 'name']).agg({
        'clade_counts': 'sum'
    }).reset_index()

    df_vv = vv_per_library.merge(
        virus_data[['site_name', 'sra_accession', 'total_read_pairs']],
        on=['site_name', 'sra_accession'],
        how='inner'
    )

    df_vv['state'] = df_vv['site_name'].apply(_state_from_site_name)
    meta = load_sample_metadata()
    df_vv = df_vv.merge(meta[['sra_accession', 'sequencing_lab']].drop_duplicates(),
                        on='sra_accession', how='left')

    # Multi-lab sites (e.g. Boston DITP) appear in both MU and SB lists
    site_labs = df_vv.groupby(['site_name', 'sequencing_lab']).size().reset_index()[['site_name', 'sequencing_lab']]
    site_labs['state'] = site_labs['site_name'].apply(_state_from_site_name)
    site_labs = sort_locations_by_state_and_name(site_labs)

    mu_locations = site_labs[site_labs['sequencing_lab'] == 'MU']['site_name'].tolist()
    sb_locations = site_labs[site_labs['sequencing_lab'] == 'SB']['site_name'].tolist()

    n_mu = len(mu_locations)
    n_sb = len(sb_locations)

    # =========================================================================
    # Prepare pathogen data (bottom section)
    # =========================================================================

    df_pathogen = mj_data.copy()
    df_pathogen['state'] = df_pathogen['site_name'].apply(_state_from_site_name)
    if 'sequencing_lab' not in df_pathogen.columns:
        df_pathogen = df_pathogen.merge(
            meta[['sra_accession', 'sequencing_lab']].drop_duplicates(),
            on='sra_accession', how='left'
        )
    df_pathogen = filter_timeseries_data(df_pathogen)

    pathogen_location_order = df_pathogen.groupby('site_name').agg({
        'state': 'first',
        'date': 'min'
    }).reset_index()
    pathogen_location_order = sort_locations_by_state_and_name(pathogen_location_order)
    pathogen_locations = pathogen_location_order['site_name'].tolist()

    date_min = df_pathogen['date'].min()
    date_max = df_pathogen['date'].max()
    date_range_days = (date_max - date_min).days
    buffer_days = 7

    # =========================================================================
    # Create figure with complex gridspec layout
    # =========================================================================

    top_section_height = (n_mu + n_sb) * 0.42
    bottom_section_height = 18

    fig = plt.figure(figsize=(20, top_section_height + bottom_section_height + 3))

    gs_main = fig.add_gridspec(2, 1, height_ratios=[top_section_height, bottom_section_height],
                                hspace=0.25)

    gs_top = gs_main[0].subgridspec(2, 2, height_ratios=[n_mu, n_sb],
                                     width_ratios=[2, 1], hspace=0.12, wspace=0.05)

    gs_bottom = gs_main[1].subgridspec(N_ROWS, N_COLS, hspace=0.25, wspace=0.15)

    ax_bars_mu = fig.add_subplot(gs_top[0, 0])
    ax_boxplot_mu = fig.add_subplot(gs_top[0, 1])
    ax_bars_sb = fig.add_subplot(gs_top[1, 0])
    ax_boxplot_sb = fig.add_subplot(gs_top[1, 1])

    axes_pathogen = []
    for row in range(N_ROWS):
        row_axes = []
        for col in range(N_COLS):
            ax = fig.add_subplot(gs_bottom[row, col])
            row_axes.append(ax)
        axes_pathogen.append(row_axes)
    axes_pathogen = np.array(axes_pathogen)

    # =========================================================================
    # Top section (a, b): VV family composition
    # =========================================================================

    # Filter data by sequencing lab for each section
    mu_vv = df_vv[df_vv['sequencing_lab'] == 'MU']
    sb_vv = df_vv[df_vv['sequencing_lab'] == 'SB']

    _plot_bars_on_axis(ax_bars_mu, mu_locations, mu_vv, site_labs, 'VV Family Composition',
                       top_families, block='MU-sequenced')
    _plot_bars_on_axis(ax_bars_sb, sb_locations, sb_vv, site_labs, 'VV Family Composition',
                       top_families, block='SB-sequenced')

    vv_fractions = calculate_vv_fraction_per_library(vv_data, virus_data)
    # Add sequencing_lab to vv_fractions for filtering
    if 'sequencing_lab' not in vv_fractions.columns:
        vv_fractions = vv_fractions.merge(
            meta[['sra_accession', 'sequencing_lab']].drop_duplicates(),
            on='sra_accession', how='left')
    mu_vv_frac = vv_fractions[vv_fractions['sequencing_lab'] == 'MU']
    sb_vv_frac = vv_fractions[vv_fractions['sequencing_lab'] == 'SB']

    _plot_boxplot_panel(ax_boxplot_mu, mu_locations, mu_vv_frac, show_xlabel=False,
                        block='MU-sequenced')
    _plot_boxplot_panel(ax_boxplot_sb, sb_locations, sb_vv_frac, show_xlabel=True,
                        block='SB-sequenced')

    for ax in [ax_boxplot_mu, ax_boxplot_sb]:
        ax.tick_params(axis='x', labelsize=FONT_MS + 2)
    ax_boxplot_sb.set_xlabel('VV fraction', fontsize=FONT_MS + 2)

    for ax in [ax_bars_mu, ax_bars_sb]:
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: '0' if x == 0 else '1' if x == 1 else f'{x:.1f}'))
        ax.tick_params(axis='both', labelsize=FONT_MS + 2)
        if is_article_mode():
            # 29 site rows share about 85 mm at journal size; one type step
            # down (6 pt after conversion) keeps neighbouring names apart.
            ax.tick_params(axis='y', labelsize=FONT_SIZE_BASE)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    ax_bars_mu.set_xlabel('')
    ax_bars_mu.tick_params(labelbottom=False, bottom=False)
    ax_bars_mu.spines['bottom'].set_visible(False)
    ax_bars_sb.set_xlabel('Relative abundance', fontsize=FONT_MS + 2)

    # Add VV family legend above left column
    families_with_other = top_families + ['Other']
    family_colors = get_family_colors(families_with_other)

    ordered_families = top_families[:9] + ['Other', '', '']
    handles_vv = []
    legend_labels_vv = []
    for fam in ordered_families:
        if fam == '':
            handles_vv.append(plt.Rectangle((0, 0), 1, 1, fc='none', edgecolor='none'))
            legend_labels_vv.append('')
        else:
            handles_vv.append(plt.Rectangle((0, 0), 1, 1, fc=family_colors[fam]))
            legend_labels_vv.append(fam)

    fig.legend(handles_vv, legend_labels_vv, loc='upper left', ncol=4,
              fontsize=FONT_MS, frameon=False, handletextpad=0.4,
              bbox_to_anchor=(-0.05, 0.955))

    # Add title boxes for MU/SB rows
    from matplotlib.patches import Rectangle

    bbox_bars_mu = ax_bars_mu.get_position()
    bbox_boxplot_mu = ax_boxplot_mu.get_position()
    bbox_bars_sb = ax_bars_sb.get_position()
    bbox_boxplot_sb = ax_boxplot_sb.get_position()

    title_height = 0.018

    box_bottom_mu = bbox_bars_mu.y1
    rect_mu_bars = Rectangle((bbox_bars_mu.x0, box_bottom_mu), bbox_bars_mu.width, title_height,
                             transform=fig.transFigure, facecolor='#CCCCCC', edgecolor='none',
                             zorder=1, alpha=0.5)
    fig.patches.append(rect_mu_bars)
    rect_mu_boxplot = Rectangle((bbox_boxplot_mu.x0, box_bottom_mu), bbox_boxplot_mu.width, title_height,
                               transform=fig.transFigure, facecolor='#CCCCCC', edgecolor='none',
                               zorder=1, alpha=0.5)
    fig.patches.append(rect_mu_boxplot)

    title_y_mu = box_bottom_mu + title_height / 2
    fig.text(bbox_bars_mu.x0 + bbox_bars_mu.width / 2, title_y_mu, 'MU-sequenced',
            fontsize=FONT_MS + 2, weight='normal', ha='center', va='center', zorder=10)
    fig.text(bbox_boxplot_mu.x0 + bbox_boxplot_mu.width / 2, title_y_mu, 'MU-sequenced',
            fontsize=FONT_MS + 2, weight='normal', ha='center', va='center', zorder=10)

    gap_size = bbox_bars_mu.y0 - bbox_bars_sb.y1
    title_height_sb = gap_size
    box_bottom_sb = bbox_bars_sb.y1
    rect_sb_bars = Rectangle((bbox_bars_sb.x0, box_bottom_sb), bbox_bars_sb.width, title_height_sb,
                              transform=fig.transFigure, facecolor='#CCCCCC', edgecolor='none',
                              zorder=1, alpha=0.5)
    fig.patches.append(rect_sb_bars)
    rect_sb_boxplot = Rectangle((bbox_boxplot_sb.x0, box_bottom_sb), bbox_boxplot_sb.width, title_height_sb,
                                transform=fig.transFigure, facecolor='#CCCCCC', edgecolor='none',
                                zorder=1, alpha=0.5)
    fig.patches.append(rect_sb_boxplot)

    title_y_sb = box_bottom_sb + title_height_sb / 2
    fig.text(bbox_bars_sb.x0 + bbox_bars_sb.width / 2, title_y_sb, 'SB-sequenced',
            fontsize=FONT_MS + 2, weight='normal', ha='center', va='center', zorder=10)
    fig.text(bbox_boxplot_sb.x0 + bbox_boxplot_sb.width / 2, title_y_sb, 'SB-sequenced',
            fontsize=FONT_MS + 2, weight='normal', ha='center', va='center', zorder=10)

    # =========================================================================
    # Bottom section (c): Pathogen abundance panel
    # =========================================================================

    highlight_sites = DEFAULT_HIGHLIGHT_SITES

    for idx, (taxid, label) in enumerate(PATHOGENS):
        row = idx // N_COLS
        col = idx % N_COLS
        ax = axes_pathogen[row, col]

        add_seasonal_shading(ax, date_min, date_max)

        plot_pathogen_panel_on_axis(
            ax, df_pathogen, taxid, label, pathogen_locations, highlight_sites,
            log_scale=log_scale,
            normalize_by_site_median=normalize_by_site_median,
            source_sheet='Fig4c',
        )

    # Set ylim for pathogen panels
    # For multi-lab sites, split by sequencing_lab to match plot behavior
    # (MU highlighted, SB always gray)
    has_lab_col = 'sequencing_lab' in df_pathogen.columns
    if log_scale:
        for row_idx in range(N_ROWS):
            row_taxids = [PATHOGENS[row_idx * N_COLS + col][0] for col in range(N_COLS)]
            row_data = df_pathogen[df_pathogen['taxid'].isin(row_taxids)]
            if not row_data.empty:
                y_values_for_ylim = []
                for site_name in pathogen_locations:
                    site_data = row_data[row_data['site_name'] == site_name]
                    is_multi = site_name in MULTI_LAB_SITES and has_lab_col
                    if is_multi:
                        # Split by lab, matching plot_pathogen_panel_on_axis behavior
                        for lab in ['MU', 'SB']:
                            lab_data = site_data[site_data['sequencing_lab'] == lab].sort_values('date').reset_index(drop=True)
                            if len(lab_data) == 0:
                                continue
                            is_highlighted = (lab == 'MU' and site_name in highlight_sites)
                            if is_highlighted:
                                y_values_for_ylim.extend(lab_data['ra_clade_tobamovirus_norm'].tolist())
                            elif len(lab_data) >= 2:
                                smoothed_df = calculate_mmwr_smoothed_trend(lab_data, 'date', 'ra_clade_tobamovirus_norm', kernel=MGS_KERNEL)
                                if not smoothed_df.empty:
                                    y_values_for_ylim.extend(smoothed_df['smoothed_values'].tolist())
                    else:
                        loc_data = site_data.sort_values('date').reset_index(drop=True)
                        if len(loc_data) == 0:
                            continue
                        if site_name in highlight_sites:
                            y_values_for_ylim.extend(loc_data['ra_clade_tobamovirus_norm'].tolist())
                        elif len(loc_data) >= 2:
                            smoothed_df = calculate_mmwr_smoothed_trend(loc_data, 'date', 'ra_clade_tobamovirus_norm', kernel=MGS_KERNEL)
                            if not smoothed_df.empty:
                                y_values_for_ylim.extend(smoothed_df['smoothed_values'].tolist())
                if y_values_for_ylim:
                    y_min = min(y_values_for_ylim)
                    y_max = max(y_values_for_ylim)
                    y_max_padded = y_max * 2
                    for col in range(N_COLS):
                        axes_pathogen[row_idx, col].set_ylim(y_min, y_max_padded)
    elif normalize_by_site_median:
        from matplotlib.ticker import MaxNLocator
        for idx, (taxid, label) in enumerate(PATHOGENS):
            row = idx // N_COLS
            col = idx % N_COLS
            ax = axes_pathogen[row, col]

            taxid_data = df_pathogen[df_pathogen['taxid'] == taxid].copy()
            if taxid_data.empty:
                continue

            site_medians = taxid_data[taxid_data['ra_clade_tobamovirus_norm'] > 0].groupby('site_name')['ra_clade_tobamovirus_norm'].median()

            def normalize_value(row):
                sn = row['site_name']
                if sn in site_medians and site_medians[sn] > 0:
                    return row['ra_clade_tobamovirus_norm'] / site_medians[sn]
                return np.nan

            taxid_data['plot_value'] = taxid_data.apply(normalize_value, axis=1)

            highlight_smoothed_max = 0
            for site_name in pathogen_locations:
                if site_name not in highlight_sites:
                    continue
                site_data = taxid_data[taxid_data['site_name'] == site_name]
                is_multi = site_name in MULTI_LAB_SITES and has_lab_col
                # For multi-lab highlighted sites, use only MU data (matches plot behavior)
                if is_multi:
                    site_data = site_data[site_data['sequencing_lab'] == 'MU']
                loc_data = site_data.sort_values('date').reset_index(drop=True)
                if len(loc_data) == 0 or loc_data['plot_value'].isna().all():
                    continue
                if len(loc_data) >= 2:
                    smoothed_df = calculate_mmwr_smoothed_trend(loc_data, 'date', 'plot_value', kernel=MGS_KERNEL)
                    if not smoothed_df.empty:
                        peak = smoothed_df['smoothed_values'].max()
                        if peak > highlight_smoothed_max:
                            highlight_smoothed_max = peak

            if highlight_smoothed_max > 0:
                y_max = highlight_smoothed_max / 0.75
                ax.set_ylim(0, y_max)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

    # Format x-axis
    xlim_left = date_min - pd.Timedelta(days=buffer_days)
    xlim_right = date_max + pd.Timedelta(days=buffer_days)

    for row in range(N_ROWS):
        for col in range(N_COLS):
            ax = axes_pathogen[row, col]
            ax.set_xlim(xlim_left, xlim_right)

            ax.tick_params(axis='x', labelsize=FONT_MS + 2)
            ax.tick_params(axis='y', labelsize=FONT_MS + 4)
            ax.set_title(ax.get_title(), fontsize=FONT_MS + 2)

            if row == N_ROWS - 1:
                format_date_axis(ax, date_range_days=max(date_range_days, 851))
            else:
                ax.tick_params(labelbottom=False)

    # Add pathogen legend
    handles, labels = axes_pathogen[0, 0].get_legend_handles_labels()

    mu_items = []
    sb_items = []
    for h, label in zip(handles, labels):
        if 'Miami' in label or 'FL' in label:
            sb_items.append((h, label))
        elif 'Boston' in label or 'DITP' in label:
            mu_items.append((h, f'{label} (MU)'))
        else:
            mu_items.append((h, label))

    mu_items.sort(key=lambda x: x[1])

    if len(mu_items) >= 4 and len(sb_items) >= 1:
        ordered_items = [mu_items[0], mu_items[1], sb_items[0], mu_items[2], mu_items[3]]
    else:
        ordered_items = mu_items + sb_items

    ordered_handles = [item[0] for item in ordered_items]
    ordered_labels = [item[1] for item in ordered_items]

    other_sites_handle = Line2D([0], [0], color='#CCCCCC', linewidth=LINE_WIDTH * 1.5, alpha=0.6)
    ordered_handles.append(other_sites_handle)
    ordered_labels.append('Other sites')

    pathogen_top_y = axes_pathogen[0, 0].get_position().y1
    legend_top_y = pathogen_top_y + 0.05
    fig.legend(ordered_handles, ordered_labels, loc='upper left', ncol=3,
              bbox_to_anchor=(-0.08, legend_top_y), frameon=False, fontsize=FONT_MS,
              handlelength=1.5, columnspacing=1.0, handletextpad=0.5)

    winter_patch = mpatches.Patch(color='#E6F2FF', alpha=0.5, label='Winter (Dec-Feb)')
    summer_patch = mpatches.Patch(color='#FFF3B0', alpha=0.5, label='Summer (Jun-Aug)')
    fig.legend(handles=[winter_patch, summer_patch], loc='upper right', ncol=1,
              bbox_to_anchor=(0.92, legend_top_y), frameon=False, fontsize=FONT_MS)

    # =========================================================================
    # Panel labels and layout adjustments
    # =========================================================================

    plt.tight_layout(rect=[0.02, 0.02, 1, 0.99])

    bbox_bars_mu = ax_bars_mu.get_position()
    bbox_boxplot_mu = ax_boxplot_mu.get_position()

    right_edge = bbox_boxplot_mu.x1

    current_pos = axes_pathogen[0, 0].get_position()
    panel_height = current_pos.height

    effective_left = -0.07
    effective_width = right_edge - effective_left

    hspace_fraction = 0.03
    total_hspace = hspace_fraction * (N_COLS - 1)
    panel_width = (effective_width - total_hspace * effective_width) / N_COLS
    col_gap = hspace_fraction * effective_width

    row_positions = []
    for row in range(N_ROWS):
        row_positions.append(axes_pathogen[row, 0].get_position().y0)

    for row in range(N_ROWS):
        for col in range(N_COLS):
            ax = axes_pathogen[row, col]
            new_x = effective_left + col * (panel_width + col_gap)
            new_y = row_positions[row]
            ax.set_position([new_x, new_y, panel_width, panel_height])

    pathogen_center_y = (axes_pathogen[0, 0].get_position().y1 + axes_pathogen[-1, 0].get_position().y0) / 2
    leftmost_panel_x = axes_pathogen[0, 0].get_position().x0
    ylabel_x = leftmost_panel_x - 0.05
    pathogen_ylabel = ('Fold change from site median\n(pathogen / tobamovirus read pairs)'
                       if normalize_by_site_median
                       else 'Wastewater sequencing signal\n(pathogen / tobamovirus read pairs)')
    add_stacked_rotated_label(fig, ylabel_x, pathogen_center_y, pathogen_ylabel,
                              rotation=90, main_size=FONT_MS + 2)

    bbox_bars_mu = ax_bars_mu.get_position()
    bbox_boxplot_mu = ax_boxplot_mu.get_position()

    bbox_pathogen_topleft = axes_pathogen[0, 0].get_position()
    panel_c_label_x = bbox_pathogen_topleft.x0 - 0.02

    panel_label_y = bbox_bars_mu.y1 + 0.025
    fig.text(panel_c_label_x, panel_label_y, 'a',
            fontsize=FONT_MS_PANEL, fontweight='bold', ha='right', va='bottom')
    fig.text(bbox_boxplot_mu.x0 - 0.01, panel_label_y, 'b',
            fontsize=FONT_MS_PANEL, fontweight='bold', ha='right', va='bottom')

    fig.text(panel_c_label_x, bbox_pathogen_topleft.y1 + 0.025, 'c',
            fontsize=FONT_MS_PANEL, fontweight='bold', ha='right', va='bottom')

    if save_path:
        save_figure(fig, save_path)

    return fig


