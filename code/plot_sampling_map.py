#!/usr/bin/env python3
"""
Map visualization of sampling sites across the US.

Shows sampling locations on a map of the continental US. Sites are coloured
by location, labelled by city, and shaped by what is being sampled. Sites
sharing a city centroid are spread into a small cluster so each is visible.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.patches as mpatches
from matplotlib.legend_handler import HandlerTuple
from matplotlib.font_manager import FontProperties

# Import plotting config and data loaders
sys.path.insert(0, str(Path(__file__).parent))
from plot_config import *
from data_loaders import load_site_metadata


def load_site_coordinates():
    """
    Load site coordinates from site_metadata.csv.

    Returns:
        DataFrame with columns: site_name, lat, lon, map_label, state, city,
        loc_type, labs
    """
    coords = load_site_metadata()

    # Derive map_label from city column
    coords['map_label'] = coords['city']

    # Which laboratory processed each site. Boston DITP North and South were
    # split between both, so this is a list, not a scalar.
    from data_loaders import load_sample_metadata
    labs = (load_sample_metadata()
            .groupby('site_name')['sequencing_lab']
            .agg(lambda col: sorted(set(col))))
    coords['labs'] = coords['site_name'].map(labs)
    coords['labs'] = coords['labs'].apply(
        lambda v: list(v) if isinstance(v, (list, tuple)) else ['MU'])

    return coords[['site_name', 'lat', 'lon', 'map_label', 'state', 'city',
                   'loc_type', 'labs']].copy()


# Marker shape encodes what is being sampled. Coordinates are city centroids,
# so shape is the only thing distinguishing e.g. the Chicago airport site from
# the Chicago treatment plants sharing that point.
LOC_TYPE_MARKERS = {
    'WWTP': 'o',
    'Hospital': '^',
    'Airport': 's',
}
# Triangles and squares read smaller than a circle of equal area, so nudge.
MARKER_SIZE_SCALE = {'o': 1.0, '^': 1.25, 's': 0.85}
MARKER_SIZE = 170

# Cities that asked not to disclose a precise location: drawn with a diffuse
# halo instead of a crisp point.
DIFFUSE_LABELS = ['Southern California, CA', 'Central Oklahoma, OK']

# Offset radius in degrees for co-located sites. Cities holding several sites
# of differing type get a wider spread so each shape stays readable.
CLUSTER_RADIUS = 0.3
CLUSTER_RADIUS_BY_CITY = {
    'Chicago, IL': 0.42,
    'New York, NY': 0.42,
    'Boston, MA': 0.30,
    'Kansas City, MO': 0.16,
}

# Legend fonts, listed with fallbacks because Avenir ships only with macOS.
# 'Avenir Next' is registered at weight 700 and carries the bold title; plain
# 'Avenir' carries the entries.
LEGEND_FONT_FAMILY = ['Avenir', 'Nimbus Sans', 'DejaVu Sans', 'sans-serif']
LEGEND_TITLE_FONT_FAMILY = ['Avenir Next', 'Nimbus Sans', 'DejaVu Sans',
                            'sans-serif']


def loc_type_marker(loc_type):
    """Map a site's loc_type ('Hospital (manhole)', 'WWTP', ...) to a marker."""
    for prefix, marker in LOC_TYPE_MARKERS.items():
        if str(loc_type).startswith(prefix):
            return marker
    return 'o'


def draw_site_marker(ax, lon, lat, marker, labs, transform, zorder=5,
                     alpha=0.85, edgecolor='black', edgewidth=1.5):
    """Draw one site, coloured by the laboratory that processed it.

    Sites split between both laboratories get a two-tone marker, MU on the
    left and SB on the right. scatter() cannot do this -- fillstyle is a
    Line2D property -- so markers go through plot(), whose markersize is a
    diameter in points rather than scatter's area.
    """
    from matplotlib.markers import MarkerStyle

    size = np.sqrt(MARKER_SIZE * MARKER_SIZE_SCALE[marker])
    common = dict(linestyle='none', markersize=size, markeredgecolor=edgecolor,
                  markeredgewidth=edgewidth, alpha=alpha, zorder=zorder,
                  transform=transform)

    if len(labs) == 1:
        ax.plot(lon, lat, marker=marker,
                markerfacecolor=LAB_COLORS[labs[0]], **common)
        return

    for lab, fill in zip(labs, ('left', 'right')):
        ax.plot(lon, lat, marker=MarkerStyle(marker, fillstyle=fill),
                markerfacecolor=LAB_COLORS[lab], **common)


def cluster_offsets(n, lat, radius=CLUSTER_RADIUS):
    """Deterministic (dlat, dlon) offsets spreading n co-located sites.

    Sites within a city share one centroid coordinate, so these offsets are a
    legibility device, not geography: a fixed layout is used rather than random
    jitter so the figure is reproducible and reads as deliberate. Longitude is
    widened by 1/cos(lat) so the arrangement stays circular once projected.

    n=1 sits at the centroid, n=2 forms a horizontal pair, and larger groups
    form a ring starting at the top. Offsets are deliberately small: markers
    are meant to overlap, showing that a city holds several sites without
    implying they sit that far apart.
    """
    lon_scale = 1.0 / max(np.cos(np.radians(lat)), 0.1)

    if n <= 1:
        return [(0.0, 0.0)]
    if n == 2:
        return [(0.0, -radius * lon_scale), (0.0, radius * lon_scale)]

    # From five sites up, seat one in the middle: a bare ring of that many
    # points grows wide enough to collide with neighbouring city labels.
    centre = [(0.0, 0.0)] if n >= 5 else []
    n_ring = n - len(centre)
    angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, n_ring, endpoint=False)
    ring = [(radius * np.sin(a), radius * lon_scale * np.cos(a)) for a in angles]
    return centre + ring


def add_cluster_offsets(coords_df, radius=CLUSTER_RADIUS):
    """Add lat_plot/lon_plot columns spreading co-located sites within a city.

    lat/lon are left untouched so labels and location-uncertainty halos can
    still be anchored to the city centroid.
    """
    df = coords_df.copy()
    df['lat_plot'] = df['lat']
    df['lon_plot'] = df['lon']

    for label, group in df.groupby('map_label'):
        if len(group) <= 1:
            continue
        group_radius = CLUSTER_RADIUS_BY_CITY.get(label, radius)
        # Sort for a stable ring order regardless of input row order.
        idx = group.sort_values('site_name').index
        offsets = cluster_offsets(len(idx), group['lat'].mean(), radius=group_radius)
        for i, (dlat, dlon) in zip(idx, offsets):
            df.loc[i, 'lat_plot'] = df.loc[i, 'lat'] + dlat
            df.loc[i, 'lon_plot'] = df.loc[i, 'lon'] + dlon

    return df


# Compact layout: the frame's left and right edges pass through these
# (lon, lat) points, just outside the westernmost site label and the Maine
# coast, so the country fills the panel width. The frame is then extended south
# and north by these fractions of its height, which leaves room for the keys
# below the country and brings the panel to the height of the workflow
# schematic in Figure 1.
COMPACT_WEST = (-126.2, 35.0)
COMPACT_EAST = (-66.2, 45.0)
COMPACT_EXTEND = (0.18, 0.01)


def plot_us_sampling_map(coords_df, save_path=None, graticule=None, compact=False):
    """
    Plot US map with sampling sites using cartopy.

    Sites are colored by location and labeled by city name (one label per city),
    with marker shape indicating location type.
    Minimalist style: white background, black national borders, light gray state lines.

    Special handling:
    - Chicago sites: consolidated to one point per map_label
    - Southern California and Central Oklahoma: larger, diffuse marker for location uncertainty

    Args:
        coords_df: DataFrame from load_site_coordinates()
        save_path: Optional path to save figure
        graticule: Draw labelled latitude/longitude lines. Defaults to on for
            the journal-size figure (plot_config.is_article_mode()) and off
            otherwise, which leaves figures/sampling_map.png as it was.

        compact: Layout for the assembled Figure 1, where the map shares the
            page width with the workflow schematic: both keys sit inside the
            map frame (lower left and lower right), and the map extends a
            little further west so the latitude labels clear the California
            site labels.

    Returns:
        fig, ax_main: Matplotlib figure and map axes
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    # Custom label offset positions (lat_offset, lon_offset) for each location
    # Positive lat_offset = north, Positive lon_offset = east
    LABEL_OFFSETS = {
        'Boston, MA': (0.95, 0.0),
        'Chicago, IL': (1.35, 0.0),
        'Columbia, MO': (-0.9, 5.5),
        'Kansas City, MO': (-0.8, -7.1),
        'Boise, ID': (0.8, 0.0),
        'Ottumwa, IA': (0.85, -1.5),
        'Milan, MO': (-0.3, -4.35),
        'Monett, MO': (-0.9, 4.6),
        'Riverside, CA': (-2.7, -4.1),
        'Ontario, CA': (-0.4, -4.3),
        'Palo Alto, CA': (-2.7, -4.1),
        'Southern California, CA': (0.4, 9.1),
        'Sacramento, CA': (0.8, 0.0),
        'Miami, FL': (0.0, -1.6),
        'New York, NY': (-2.4, 0.0),
        'Central Oklahoma, OK': (-2.6, 0.0),
    }

    # Labels default to sitting above their marker. Entries here anchor a
    # label to a different side; Miami sits to the west so it does not run
    # into the right-hand legend.
    LABEL_ALIGNMENTS = {
        'Miami, FL': ('right', 'center'),
    }

    # Site labels and keys: one step smaller where the map is narrower.
    key_size = FONT_SIZE_BASE if compact else FONT_SIZE_LARGE

    # The compact layout draws labels larger relative to the map, so each
    # label is anchored by an edge beside its marker and cannot grow into a
    # neighbour: (lat_offset, lon_offset, ha, va).
    COMPACT_LABELS = {
        'Palo Alto, CA': (-0.9, 1.2, 'left', 'center'),
        'Ontario, CA': (0.9, -1.3, 'right', 'center'),
        'Riverside, CA': (-0.9, -0.6, 'left', 'top'),
        'Southern California, CA': (0.4, 1.9, 'left', 'center'),
        'Central Oklahoma, OK': (-1.3, 2.5, 'center', 'top'),
        'Kansas City, MO': (-0.5, -1.2, 'right', 'center'),
        'Milan, MO': (0.0, -1.2, 'right', 'center'),
        'Ottumwa, IA': (0.8, -2.6, 'center', 'bottom'),
        'Columbia, MO': (0.0, 1.2, 'left', 'center'),
        'Monett, MO': (0.0, 1.2, 'left', 'center'),
        'Chicago, IL': (0.0, 1.6, 'left', 'center'),
        'New York, NY': (-1.3, 1.0, 'center', 'top'),
        'Miami, FL': (0.0, -1.6, 'right', 'center'),
    }

    df = coords_df.copy()

    # Every site is drawn. Sites sharing a city centroid are spread into a
    # small cluster (add_cluster_offsets), which is what makes co-located
    # sites of different types -- e.g. the Chicago airport site among the
    # Chicago treatment plants -- distinguishable at all.
    df_conus = add_cluster_offsets(df)

    # Create figure
    fig = plt.figure(figsize=(12.6, 11.0) if compact else (17.5, 7))

    # Use Albers Equal Area projection for US
    projection = ccrs.AlbersEqualArea(central_longitude=-96, central_latitude=37.5,
                                      standard_parallels=(29.5, 45.5))
    ax_main = plt.axes(projection=projection)

    # Set extent for continental US
    ax_main.set_extent([-125, -66, 24, 50], crs=ccrs.PlateCarree())
    if compact:
        geo = ccrs.PlateCarree()
        ax_main.set_xlim(projection.transform_point(*COMPACT_WEST, geo)[0],
                         projection.transform_point(*COMPACT_EAST, geo)[0])
        y0, y1 = ax_main.get_ylim()
        south, north = COMPACT_EXTEND
        ax_main.set_ylim(y0 - south * (y1 - y0), y1 + north * (y1 - y0))

    # Add minimalist map features - US only
    import cartopy.io.shapereader as shpreader

    states_shp = shpreader.natural_earth(resolution='10m',
                                          category='cultural',
                                          name='admin_1_states_provinces')

    us_state_geoms = []
    for record in shpreader.Reader(states_shp).records():
        if record.attributes['admin'] == 'United States of America':
            us_state_geoms.append(record.geometry)

    ax_main.add_geometries(us_state_geoms, ccrs.PlateCarree(),
                          facecolor='white', edgecolor='lightgray',
                          linewidth=0.5, zorder=1)

    # Get US country boundary for outline
    countries_shp = shpreader.natural_earth(resolution='10m',
                                            category='cultural',
                                            name='admin_0_countries')

    us_country_geom = None
    for record in shpreader.Reader(countries_shp).records():
        if record.attributes['ADMIN'] == 'United States of America':
            us_country_geom = record.geometry
            break

    if us_country_geom:
        ax_main.add_geometries([us_country_geom], ccrs.PlateCarree(),
                              facecolor='none', edgecolor='black',
                              linewidth=1.5, zorder=2)

    # Turn off frame and ticks
    ax_main.spines['geo'].set_visible(False)
    ax_main.set_xticks([])
    ax_main.set_yticks([])

    if graticule is None:
        graticule = is_article_mode()
    if graticule:
        # Meridians every 10 degrees and parallels every 5, labelled on the
        # bottom and left edges. Drawn below the white state fill (zorder 1),
        # so the lines show only outside the country. Sizes are
        # final point sizes: cartopy builds these artists at draw time, so
        # article_scale leaves them alone.
        import matplotlib.ticker as mticker
        from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
        gl = ax_main.gridlines(
            crs=ccrs.PlateCarree(), draw_labels={'bottom': 'x', 'left': 'y'},
            linewidth=0.35, color='#d0d0d0', linestyle=(0, (4, 3)), zorder=0.5,
            x_inline=False, y_inline=False, rotate_labels=False)
        # gridlines(zorder=) reaches only the inner line collection; the
        # Gridliner artist that draws it sits at zorder 2 unless set here.
        gl.set_zorder(0.5)
        gl.xlocator = mticker.FixedLocator(range(-130, -50, 10))
        gl.ylocator = mticker.FixedLocator(range(20, 60, 5))
        gl.xformatter = LongitudeFormatter(number_format='.0f')
        gl.yformatter = LatitudeFormatter(number_format='.0f')
        label_style = {'size': ARTICLE_FONT_MIN, 'color': '#333333'}
        gl.xlabel_style = label_style
        gl.ylabel_style = label_style
        gl.xpadding = 3
        gl.ypadding = 3
        gl._article_final = True

    # Sites whose exact location is not disclosed get a diffuse halo, drawn once
    # per city at the centroid so the haze reads as location uncertainty rather
    # than as one blob per site.
    for label in DIFFUSE_LABELS:
        group = df_conus[df_conus['map_label'] == label]
        if group.empty:
            continue
        labs = sorted({lab for v in group['labs'] for lab in v})
        color = LAB_COLORS[labs[0]]
        lon, lat = group['lon'].mean(), group['lat'].mean()
        for size, alpha_val in [(1500, 0.07), (1300, 0.08), (1100, 0.1), (900, 0.12),
                                (750, 0.14), (600, 0.17), (450, 0.21), (350, 0.26), (250, 0.32)]:
            ax_main.scatter(lon, lat, color=color, s=size, alpha=alpha_val,
                            edgecolors='none', zorder=2.5,
                            transform=ccrs.PlateCarree())
        # A single soft marker regardless of how many sites the city holds:
        # resolving them would imply a precision the coordinates do not carry.
        draw_site_marker(ax_main, lon, lat, 'o', labs, ccrs.PlateCarree(),
                         alpha=0.5, edgecolor='none', edgewidth=0)

    # Plot every remaining site at its offset position, in its location-type
    # shape. Non-WWTP sites are drawn last so the marker that distinguishes a
    # cluster -- the Chicago airport square among its treatment plants -- is
    # never hidden underneath an overlapping circle.
    df_points = df_conus[~df_conus['map_label'].isin(DIFFUSE_LABELS)].copy()
    df_points['marker'] = df_points['loc_type'].map(loc_type_marker)
    df_points = df_points.sort_values('marker', key=lambda c: c.eq('o'), ascending=False)

    for idx, row in df_points.iterrows():
        draw_site_marker(ax_main, row['lon_plot'], row['lat_plot'],
                         row['marker'], row['labs'], ccrs.PlateCarree())

    # Add labels for continental US (one per unique map_label)
    labels_added = set()
    for idx, row in df_conus.iterrows():
        label = row['map_label']
        if label not in labels_added:
            label_sites = df_conus[df_conus['map_label'] == label]
            mean_lat = label_sites['lat'].mean()
            mean_lon = label_sites['lon'].mean()

            lat_offset, lon_offset = LABEL_OFFSETS.get(label, (0.8, 0.0))

            ha, va = LABEL_ALIGNMENTS.get(label, ('center', 'bottom'))
            if compact and label in COMPACT_LABELS:
                lat_offset, lon_offset, ha, va = COMPACT_LABELS[label]

            ax_main.text(mean_lon + lon_offset, mean_lat + lat_offset, label,
                        fontsize=key_size,
                        ha=ha, va=va, zorder=4,
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                 alpha=0.7, edgecolor='none'),
                        transform=ccrs.PlateCarree())
            labels_added.add(label)

    # Two keys: shape carries location type, fill carries processing
    # laboratory. Shape swatches stay neutral grey so they are not read as a
    # third laboratory colour.
    from matplotlib.lines import Line2D
    from matplotlib.markers import MarkerStyle

    def _swatch(marker, facecolor, label, fillstyle='full'):
        return Line2D([0], [0], linestyle='none', label=label,
                      marker=MarkerStyle(marker, fillstyle=fillstyle),
                      markerfacecolor=facecolor, markeredgecolor='black',
                      markeredgewidth=1.2,
                      markersize=11 * (MARKER_SIZE_SCALE[marker] ** 0.5))

    shape_handles = [
        _swatch('o', '#BBBBBB', 'Treatment plant'),
        _swatch('^', '#BBBBBB', 'Hospital'),
        _swatch('s', '#BBBBBB', 'Airport'),
    ]
    # "Both" is one marker drawn twice, each half filled, matching Boston.
    lab_handles = [
        _swatch('o', LAB_COLORS['MU'], 'University of Missouri'),
        _swatch('o', LAB_COLORS['SB'], 'SecureBio'),
        (_swatch('o', LAB_COLORS['MU'], 'Both', fillstyle='left'),
         _swatch('o', LAB_COLORS['SB'], 'Both', fillstyle='right')),
    ]

    common = dict(frameon=False, fontsize=key_size, labelspacing=0.7,
                  handletextpad=0.1, borderpad=0.0)
    # The journal wants one sans-serif face with live text, so the final
    # figure uses the figure font for the keys instead of Avenir.
    legend_family = plt.rcParams['font.sans-serif'] if is_article_mode() else LEGEND_FONT_FAMILY
    title_family = (plt.rcParams['font.sans-serif'] if is_article_mode()
                    else LEGEND_TITLE_FONT_FAMILY)
    title_font = FontProperties(family=title_family, weight='bold',
                                size=key_size)

    # Both keys stack just outside the right edge of the map, processing
    # partner above location type. The axes is shrunk to leave room: legends
    # carry clip_on=True, so anything overflowing the canvas is cut even by
    # bbox_inches='tight'. clip_on is cleared below as a second guard.
    if compact:
        ax_main.set_position([0.0, 0.0, 1.0, 1.0])
        lab_anchor, shape_anchor, key_loc = (0.035, 0.0), (1.0, 0.0), 'lower left'
        shape_loc = 'lower right'
    else:
        ax_main.set_position([0.0, 0.0, 0.74, 1.0])
        lab_anchor, shape_anchor, key_loc = (0.90, 1.0), (0.90, 0.62), 'upper left'
        shape_loc = key_loc
    lab_legend = ax_main.legend(
        handles=lab_handles, labels=['University of Missouri', 'SecureBio', 'Both'],
        title='Sample processing partner',
        loc=key_loc, bbox_to_anchor=lab_anchor,
        handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
        title_fontproperties=title_font, **common)
    ax_main.add_artist(lab_legend)

    shape_legend = ax_main.legend(handles=shape_handles, title='Location type',
                                  loc=shape_loc, bbox_to_anchor=shape_anchor,
                                  title_fontproperties=title_font, **common)

    for legend in (lab_legend, shape_legend):
        legend.set_clip_on(False)
        # Titles centre by default, which reads as misaligned above a
        # left-aligned column of swatches.
        legend._legend_box.align = 'left'
        for text in legend.get_texts():
            text.set_fontfamily(legend_family)

    if is_article_mode():
        # Panel letter for the assembled Figure 1 (panel b is a schematic
        # made outside this repository).
        fig.text(0.0, 1.0, 'a', fontsize=FONT_SIZE_LARGE + 8, fontweight='bold',
                 ha='left', va='top')

    _record_source_data(df_conus)

    if save_path:
        save_figure(fig, save_path)

    return fig, ax_main


def _record_source_data(df_conus):
    """Source Data for the map: one row per site, at the position drawn."""
    import source_data
    out = df_conus.copy()
    diffuse = out['map_label'].isin(DIFFUSE_LABELS)
    # Undisclosed locations are drawn once per city as a halo at the
    # approximate centroid; every other site is drawn at lat_plot/lon_plot.
    out['plotted_latitude_deg_N'] = np.where(diffuse, out['lat'], out['lat_plot']).round(4)
    out['plotted_longitude_deg_E'] = np.where(diffuse, out['lon'], out['lon_plot']).round(4)
    clustered = out.groupby('map_label')['site_name'].transform('size') > 1
    out['position_note'] = np.select(
        [diffuse, clustered],
        ['Approximate location only (exact site not disclosed); drawn as a diffuse halo',
         'City centroid plus a small display offset so co-located sites are all visible'],
        default='City centroid')
    out['location_type'] = out['loc_type']
    out['marker_shape'] = np.where(
        diffuse, 'halo', out['loc_type'].map(loc_type_marker).map(
            {'o': 'circle', '^': 'triangle', 's': 'square'}))
    out['processing_laboratory'] = out['labs'].map(lambda v: ' + '.join(v))
    source_data.record(
        'Fig1a',
        out[['site_name', 'map_label', 'state', 'location_type', 'marker_shape',
             'processing_laboratory', 'plotted_latitude_deg_N',
             'plotted_longitude_deg_E', 'position_note']].rename(
                 columns={'map_label': 'city_label_on_map'}),
        description=('Sampling sites on the map: one row per site with the coordinates at '
                     'which its marker is drawn (decimal degrees, WGS84; map projection '
                     'Albers equal-area conic). Coordinates are city centroids, not '
                     'facility locations; see position_note. Marker fill gives the '
                     'processing laboratory (MU = University of Missouri, SB = SecureBio).'),
        source=source_data.SOURCES['casper'] + ' Base map: Natural Earth (public domain).')


