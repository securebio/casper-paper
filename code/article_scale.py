#!/usr/bin/env python3
"""Article-scale output for journal submission.

The figure scripts lay their panels out on a large canvas (17.5-20 in wide,
12-26 pt type) and save a PNG. Journals want each figure at the size it is
printed: 180 mm wide, type no smaller than 6 pt, vector, with live text.

``to_article_scale(fig)`` converts a finished figure in place. It

* shrinks the canvas uniformly so the drawn content is exactly ``width_mm``
  wide, which keeps every figure-fraction offset the scripts tuned;
* sets each text object to a real point size (6-7 pt, 8 pt bold panel
  letters) rather than scaling type with the canvas, so nothing falls
  below the journal minimum;
* scales line widths, markers, tick lengths and point-based paddings to
  match, and rebuilds legends at the new type size;
* squeezes the canvas vertically if the result would exceed
  ``max_height_mm``.

``save_article_figure`` then writes a PDF with TrueType (Type 42) text and a
300 dpi PNG preview. Nothing here changes what the scripts draw when it is
not called, so ``run_all.py`` output is unaffected.

Adopting it for another figure takes three lines::

    import article_scale
    article_scale.set_figure_mode('article')
    fig = plot_something(save_path=None)
    article_scale.save_article_figure(fig, 'figures/final/Figure_S1.pdf')
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import Collection
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox, offset_copy

MM_PER_INCH = 25.4

ARTICLE_WIDTH_MM = 180.0
ARTICLE_MAX_HEIGHT_MM = 215.0

# Real point sizes at final size.
ARTICLE_FONT_MIN = 6.0      # ticks, legends, annotations
ARTICLE_FONT_MID = 6.5
ARTICLE_FONT_LABEL = 7.0    # axis labels, panel titles
ARTICLE_FONT_PANEL = 8.0    # bold lower-case panel letters

# Preferred faces, in order. DejaVu Sans is the last resort.
ARTICLE_FONTS = ['Arial', 'Helvetica', 'DejaVu Sans']

_MODE = 'legacy'
_LEGEND_PATCHED = False


# ---------------------------------------------------------------------------
# Mode
# ---------------------------------------------------------------------------

def article_font_family():
    """First of ARTICLE_FONTS that is installed as a TrueType file.

    Helvetica ships on macOS as a .ttc collection, which matplotlib cannot
    subset into a Type 42 font reliably, so only .ttf/.otf files count.
    """
    for name in ARTICLE_FONTS:
        try:
            path = font_manager.findfont(
                font_manager.FontProperties(family=name), fallback_to_default=False)
        except Exception:
            continue
        if path.lower().endswith(('.ttf', '.otf')):
            return name
    return 'DejaVu Sans'


def set_figure_mode(mode):
    """'legacy' (the large canvas, default) or 'article' (journal final size).

    Article mode only sets the output-related rcParams and starts recording
    how each legend was built; the figure scripts still draw on their own
    canvas, and ``to_article_scale`` converts the result.
    """
    global _MODE
    if mode not in ('legacy', 'article'):
        raise ValueError(f"mode must be 'legacy' or 'article', not {mode!r}")
    _MODE = mode
    if mode == 'article':
        family = article_font_family()
        mpl.rcParams.update({
            'pdf.fonttype': 42,       # embed TrueType; text stays editable
            'ps.fonttype': 42,
            'svg.fonttype': 'none',
            'font.family': 'sans-serif',
            'font.sans-serif': [family] + [f for f in ARTICLE_FONTS if f != family],
            # Mathtext (the 10^-2 tick labels) in the same face as the rest.
            'mathtext.fontset': 'custom',
            'mathtext.rm': family,
            'mathtext.it': f'{family}:italic',
            'mathtext.bf': f'{family}:bold',
            'mathtext.fallback': None,
            'hatch.linewidth': 0.4,
        })
        _patch_legend()
    return _MODE


def is_article_mode():
    return _MODE == 'article'


def _patch_legend():
    """Remember each legend's handles, labels and keywords so it can be
    rebuilt at the article type size. A legend's handle boxes are sized in
    points when it is created and cannot be resized afterwards."""
    global _LEGEND_PATCHED
    if _LEGEND_PATCHED:
        return
    original = Legend.__init__

    def __init__(self, parent, handles, labels, *args, **kwargs):
        original(self, parent, handles, labels, *args, **kwargs)
        if not args:
            self._article_init = (parent, list(handles), list(labels), dict(kwargs))

    Legend.__init__ = __init__
    _LEGEND_PATCHED = True


# ---------------------------------------------------------------------------
# Size maps
# ---------------------------------------------------------------------------

def article_fontsize(size, text=None):
    """Final point size for a text object drawn at ``size`` on the large canvas."""
    if text is not None:
        content = text.get_text().strip()
        bold = str(text.get_fontweight()) in ('bold', '700', 'heavy') or (
            isinstance(text.get_fontweight(), (int, float)) and text.get_fontweight() >= 600)
        if bold and len(content) == 1 and content.isalpha() and content.islower():
            return ARTICLE_FONT_PANEL
        if bold and size >= 24:
            return ARTICLE_FONT_PANEL
    if size <= 8.5:               # already a final size
        return max(float(size), ARTICLE_FONT_MIN)
    if size >= 18:
        return ARTICLE_FONT_LABEL
    if size >= 16:
        return ARTICLE_FONT_MID
    return ARTICLE_FONT_MIN


def article_linewidth(width):
    """Final stroke width: 0.4-1.2 pt, keeping thick-versus-thin distinctions."""
    if not width or width <= 0:
        return width
    return float(np.clip(width * 0.3, 0.4, 1.2))


def _edge_width(width):
    """Marker and bar outlines, which start much thinner than data lines."""
    if not width or width <= 0:
        return width
    return float(np.clip(width * 0.45, 0.15, 0.8))


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def _gridliner_texts(fig):
    """Visible graticule labels. Cartopy keeps them outside the normal artist
    tree, so neither findobj nor the tight bounding box sees them."""
    texts = []
    for gridliner in _gridliners(fig):
        for text in getattr(gridliner, 'label_artists', []):
            if text.get_visible() and text.get_text().strip():
                texts.append(text)
    return texts


def _gridliners(fig):
    found = {}
    for ax in fig.axes:
        for child in ax.get_children():
            if type(child).__name__ == 'Gridliner':
                found[id(child)] = child
    return list(found.values())


def _tight_bbox(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    extra = [t.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
             for t in _gridliner_texts(fig)]
    return Bbox.union([tight] + extra) if extra else tight


def _scale_line(line, s, done):
    if id(line) in done:
        return
    done.add(id(line))
    line.set_linewidth(article_linewidth(line.get_linewidth()))
    line.set_markersize(line.get_markersize() * s * 1.1)
    line.set_markeredgewidth(_edge_width(line.get_markeredgewidth()))


def _scale_patch(patch, done):
    if id(patch) in done:
        return
    done.add(id(patch))
    lw = patch.get_linewidth()
    if lw:
        patch.set_linewidth(_edge_width(lw) if lw < 1.2 else article_linewidth(lw))


def _scale_collection(coll, s, done):
    if id(coll) in done:
        return
    done.add(id(coll))
    lws = np.atleast_1d(coll.get_linewidths())
    if len(lws):
        coll.set_linewidths([_edge_width(w) for w in lws])
    if hasattr(coll, 'get_sizes'):
        sizes = np.atleast_1d(coll.get_sizes())
        if len(sizes):
            coll.set_sizes(np.maximum(sizes * s * s * 1.3, 0.8))


def _scale_text(text, s, done):
    if id(text) in done:
        return
    done.add(id(text))
    text.set_fontsize(article_fontsize(text.get_fontsize(), text))
    if isinstance(text, Annotation) and text.anncoords == 'offset points':
        x, y = text.xyann
        text.xyann = (x * s, y * s)


def _scale_ticks(ax, s, skip):
    """Tick length, width, padding and label size, set through tick_params so
    ticks created later (date axes re-tick on every draw) inherit them."""
    for axis in (ax.xaxis, ax.yaxis):
        for which, ticks in (('major', axis.get_major_ticks()),
                             ('minor', axis.get_minor_ticks())):
            for tick in ticks:
                for child in (tick.tick1line, tick.tick2line, tick.gridline,
                              tick.label1, tick.label2):
                    skip.add(id(child))
            if not ticks:
                continue
            t = ticks[0]
            axis.set_tick_params(
                which=which,
                length=max(t.tick1line.get_markersize() * s, 1.5 if which == 'major' else 1.0),
                width=float(np.clip(t.tick1line.get_markeredgewidth() * 0.6, 0.4, 0.8)),
                pad=max(t.get_pad() * s, 1.5),
                labelsize=article_fontsize(t.label1.get_fontsize()),
                grid_linewidth=float(np.clip(t.gridline.get_linewidth() * 0.6, 0.25, 0.6)),
            )
        skip.add(id(axis.offsetText))
        axis.offsetText.set_fontsize(article_fontsize(axis.offsetText.get_fontsize()))
        skip.add(id(axis.label))
        axis.label.set_fontsize(article_fontsize(axis.label.get_fontsize()))
        axis.labelpad = max(axis.labelpad * s, 1.0) if axis.labelpad >= 0 else axis.labelpad * s


def _scale_title_pad(ax, s):
    try:
        pad_pt = ax.titleOffsetTrans._t[1] * 72.0
    except Exception:
        return
    ax._set_title_offset_trans(max(pad_pt * s, 2.0))


def _restack_labels(fig):
    """Re-seat two-line rotated labels made by plot_config.add_stacked_rotated_label
    so the gap between their lines follows the new type sizes."""
    pairs = {}
    for text in fig.texts:
        tag = getattr(text, '_stacked_label', None)
        if tag:
            pairs.setdefault(tag['group'], {})[tag['role']] = (text, tag)
    for pair in pairs.values():
        if 'main' not in pair or 'sub' not in pair:
            continue
        (main, tag), (sub, _) = pair['main'], pair['sub']
        half_gap = tag['gap_scale'] * (main.get_fontsize() + sub.get_fontsize()) / 2
        sign = tag['sign']
        main.set_transform(offset_copy(fig.transFigure, fig=fig, x=sign * half_gap,
                                       y=0, units='points'))
        sub.set_transform(offset_copy(fig.transFigure, fig=fig, x=-sign * half_gap,
                                      y=0, units='points'))


def _legend_containers(fig):
    """Every legend in the figure with the lists and attributes that hold it."""
    found = {}

    def note(legend, kind, owner):
        found.setdefault(id(legend), (legend, []))[1].append((kind, owner))

    for legend in fig.legends:
        note(legend, 'fig.legends', fig)
    for artist in fig.artists:
        if isinstance(artist, Legend):
            note(artist, 'fig.artists', fig)
    for ax in fig.axes:
        if ax.legend_ is not None:
            note(ax.legend_, 'ax.legend_', ax)
        for child in ax._children:
            if isinstance(child, Legend):
                note(child, 'ax._children', ax)
    return list(found.values())


def _rebuild_legend(fig, legend, containers, s, done):
    init = getattr(legend, '_article_init', None)
    if init is None:
        return legend
    parent, handles, labels, kwargs = init

    # Proxy handles made only for the legend are not in the figure, so the
    # walk over the figure's artists has not reached them yet.
    for handle in handles:
        for h in (handle if isinstance(handle, tuple) else (handle,)):
            if isinstance(h, Line2D):
                _scale_line(h, s, done)
            elif isinstance(h, Collection):
                _scale_collection(h, s, done)
            elif isinstance(h, Patch):
                _scale_patch(h, done)

    texts = legend.get_texts()
    body = article_fontsize(texts[0].get_fontsize()) if texts else ARTICLE_FONT_MIN
    title = legend.get_title()
    kwargs = dict(kwargs)
    kwargs.pop('prop', None)
    kwargs.pop('title_fontproperties', None)
    kwargs['fontsize'] = body
    if title.get_text():
        kwargs['title_fontsize'] = article_fontsize(title.get_fontsize())
        kwargs.setdefault('title', title.get_text())
    kwargs.pop('bbox_transform', None)

    new = Legend(parent, handles, labels, **kwargs)
    new._article_init = (parent, handles, labels, kwargs)
    # Carry over what the scripts changed after creating the legend.
    new._loc = legend._loc
    if legend._bbox_to_anchor is not None:
        new._bbox_to_anchor = legend._bbox_to_anchor
    new._legend_box.align = legend._legend_box.align
    new.set_clip_on(legend.get_clip_on())
    new.set_zorder(legend.get_zorder())
    if title.get_text():
        new.get_title().set_fontweight(title.get_fontweight())
    for old_text, new_text in zip(texts, new.get_texts()):
        new_text.set_color(old_text.get_color())
        new_text.set_fontweight(old_text.get_fontweight())
        new_text.set_fontstyle(old_text.get_fontstyle())
    for artist in new.findobj():
        done.add(id(artist))
    # Legend copies of data artists carry the already-scaled widths; marker
    # sizes went through markerscale again, which is what the scripts asked for.

    for kind, owner in containers:
        if kind == 'fig.legends':
            owner.legends[owner.legends.index(legend)] = new
        elif kind == 'fig.artists':
            owner.artists[owner.artists.index(legend)] = new
            new.set_figure(owner)
        elif kind == 'ax.legend_':
            owner.legend_ = new
        elif kind == 'ax._children':
            owner._children[owner._children.index(legend)] = new
    return new


def to_article_scale(fig, width_mm=ARTICLE_WIDTH_MM, max_height_mm=ARTICLE_MAX_HEIGHT_MM,
                     pad_pt=1.0):
    """Convert a finished large-canvas figure to journal final size, in place.

    Returns the crop box, in inches, to pass to ``savefig(bbox_inches=...)``.
    It is exactly ``width_mm`` wide.
    """
    fig.set_dpi(100)
    target_w = width_mm / MM_PER_INCH
    max_h = max_height_mm / MM_PER_INCH
    pad = pad_pt / 72.0

    tight = _tight_bbox(fig)
    s = (target_w - 2 * pad) / tight.width

    done, skip = set(), set()
    for ax in fig.axes:
        _scale_ticks(ax, s, skip)
        _scale_title_pad(ax, s)

    legends = _legend_containers(fig)
    legend_children = set()
    for legend, _ in legends:
        for artist in legend.findobj():
            legend_children.add(id(artist))

    # Artists a script has already sized for print (and their children).
    for artist in fig.findobj(lambda a: getattr(a, '_article_final', False)):
        skip.add(id(artist))
        for child in artist.findobj():
            skip.add(id(child))
    for gridliner in _gridliners(fig):
        if getattr(gridliner, '_article_final', False):
            for name in ('label_artists', 'xline_artists', 'yline_artists'):
                for child in getattr(gridliner, name, []):
                    skip.add(id(child))

    for artist in fig.findobj():
        if id(artist) in skip or id(artist) in legend_children:
            continue
        if isinstance(artist, Text):
            _scale_text(artist, s, done)
        elif isinstance(artist, Line2D):
            _scale_line(artist, s, done)
        elif isinstance(artist, Collection):
            _scale_collection(artist, s, done)
        elif isinstance(artist, Patch):
            _scale_patch(artist, done)

    for legend, containers in legends:
        _rebuild_legend(fig, legend, containers, s, done)

    _restack_labels(fig)

    w0, h0 = fig.get_size_inches()
    fig.set_size_inches(w0 * s, h0 * s)

    # Type no longer scales with the canvas, so the drawn extent has shifted a
    # little. Re-fit the width, then cap the height.
    for _ in range(4):
        tight = _tight_bbox(fig)
        ratio = (target_w - 2 * pad) / tight.width
        if abs(ratio - 1) < 5e-4:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * ratio, h * ratio)

    for _ in range(6):
        tight = _tight_bbox(fig)
        excess = (tight.height + 2 * pad) / max_h
        if excess <= 1.0:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w, h / (excess * 1.002))
        # Shortening the canvas can change the width of rotated labels.
        tight = _tight_bbox(fig)
        ratio = (target_w - 2 * pad) / tight.width
        if abs(ratio - 1) > 5e-4:
            w, h = fig.get_size_inches()
            fig.set_size_inches(w * ratio, h)

    tight = _tight_bbox(fig)
    cx = (tight.x0 + tight.x1) / 2
    return Bbox.from_extents(cx - target_w / 2, tight.y0 - pad,
                             cx + target_w / 2, tight.y1 + pad)


def refit(fig, width_mm=ARTICLE_WIDTH_MM, pad_pt=1.0):
    """Recompute the crop box after a script adjusts an already-converted figure."""
    target_w = width_mm / MM_PER_INCH
    pad = pad_pt / 72.0
    for _ in range(4):
        tight = _tight_bbox(fig)
        ratio = (target_w - 2 * pad) / tight.width
        if abs(ratio - 1) < 5e-4:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * ratio, h)
    tight = _tight_bbox(fig)
    cx = (tight.x0 + tight.x1) / 2
    return Bbox.from_extents(cx - target_w / 2, tight.y0 - pad,
                             cx + target_w / 2, tight.y1 + pad)


def text_report(fig):
    """(minimum font size, offending texts) over every visible, non-empty Text."""
    fig.canvas.draw()
    sizes, small = [], []
    for text in list(fig.findobj(Text)) + _gridliner_texts(fig):
        if not text.get_visible() or not text.get_text().strip():
            continue
        size = text.get_fontsize()
        sizes.append(size)
        if size < ARTICLE_FONT_MIN - 1e-6:
            small.append((text.get_text(), size))
    return (min(sizes) if sizes else None), small, len(sizes)


def save_article_figure(fig, pdf_path, bbox=None, png_dpi=300, **convert_kwargs):
    """Convert (unless ``bbox`` from an earlier conversion is given), then write
    ``pdf_path`` and a PNG preview beside it. Returns a small report dict."""
    if bbox is None:
        bbox = to_article_scale(fig, **convert_kwargs)
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    min_size, small, n_text = text_report(fig)
    fig.savefig(pdf_path, bbox_inches=bbox, pad_inches=0, transparent=False)
    png_path = pdf_path.with_suffix('.png')
    fig.savefig(png_path, bbox_inches=bbox, pad_inches=0, dpi=png_dpi)
    report = {
        'pdf': str(pdf_path), 'png': str(png_path),
        'width_mm': bbox.width * MM_PER_INCH, 'height_mm': bbox.height * MM_PER_INCH,
        'min_fontsize': min_size, 'n_text': n_text, 'below_minimum': small,
        'font': mpl.rcParams['font.sans-serif'][0],
    }
    print(f"Saved {pdf_path.name}: {report['width_mm']:.1f} x {report['height_mm']:.1f} mm, "
          f"min font {min_size} pt over {n_text} text objects")
    return report
