"""Helpers shared by the plotting modules: difference pairs, vertical
lines, details and colour helpers.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

__all__ = [
]


def _nondegenerate(lo, hi, default=1.0):
    """Widen a colour range that matplotlib cannot use (``hi <= lo``)."""
    if not np.isfinite(lo) or not np.isfinite(hi):
        return -default, default
    if hi > lo:
        return lo, hi
    span = default if lo == 0 else abs(lo) * 0.5
    return lo - span, lo + span


def _details_dict(details, labels):
    """Normalise a ``details`` argument (dict, list or None) to a dict."""
    if details is None:
        return {}
    if isinstance(details, dict):
        return details
    return dict(zip(labels, details))


def _normalise_vlines(vlines):
    """Convert a ``vlines`` specification to a list of ``(label, date)``.

    ``vlines`` is ``None`` (nothing to draw), a single date, a list of dates or
    a dict ``{label: date}``. A date is anything :class:`pandas.Timestamp`
    accepts (str, datetime, ``np.datetime64``). The label is ``None`` for the
    non-dict forms; the date comes back as a ``pandas.Timestamp``.
    """
    if vlines is None:
        return []
    if isinstance(vlines, dict):
        return [(str(k), pd.Timestamp(v)) for k, v in vlines.items()]
    if isinstance(vlines, (str, np.datetime64)) or hasattr(vlines, 'year'):
        vlines = [vlines]
    return [(None, pd.Timestamp(v)) for v in vlines]


def _add_vlines(axes, vlines):
    """Draw dashed vertical date lines on every axis of ``axes``.

    ``vlines`` is as for :func:`plot_level_timeseries`. For the dict form each
    line also gets a small rotated text label at the top of the first row of
    panels. The lines carry ``gid='vline'`` (and the texts ``'vline_label'``)
    so they can be told apart from the data artists.
    """
    items = _normalise_vlines(vlines)
    if not items:
        return
    axes = np.atleast_2d(axes)
    for label, date in items:
        x = mdates.date2num(date.to_datetime64())
        for r in range(axes.shape[0]):
            for ax in axes[r]:
                line = ax.axvline(x, color='0.15', ls='--', lw=1.0, zorder=5)
                line.set_gid('vline')
                if label is not None and r == 0:
                    txt = ax.text(x, 0.99, ' %s ' % label, rotation=90,
                                  va='top', ha='right', fontsize=7,
                                  color='0.15', clip_on=True,
                                  transform=ax.get_xaxis_transform(),
                                  zorder=6)
                    txt.set_gid('vline_label')


def _diff_pairs(diff_pair, labels):
    """Normalise ``diff_pair`` to a list of ``(a, b)`` label pairs.

    ``None`` means the first two datasets; a single ``(a, b)`` gives one pair;
    a list of pairs is taken as it is. Unknown labels raise a ``KeyError``
    naming the labels that are available.
    """
    if diff_pair is None:
        if len(labels) < 2:
            raise ValueError("diff=True needs at least two datasets")
        diff_pair = (labels[0], labels[1])
    if isinstance(diff_pair[0], str):
        pairs = [tuple(diff_pair)]
    else:
        pairs = [tuple(p) for p in diff_pair]
    for p in pairs:
        if len(p) != 2:
            raise ValueError("each diff_pair must be two dataset labels, "
                             "got %r" % (p,))
        missing = [x for x in p if x not in labels]
        if missing:
            raise KeyError("diff_pair label(s) %r not among the datasets %r"
                           % (missing, list(labels)))
    return pairs


def _compute_diff(a, b, diff_abs=False, diff_pct=False, diff_pct_min_ref=None):
    """Difference ``a - b`` (or ``|a| - |b|`` with ``diff_abs``), optionally
    as a percentage of ``|b|`` with ``diff_pct``; see
    :func:`plot_level_timeseries`."""
    d = (np.abs(a) - np.abs(b)) if diff_abs else (a - b)
    if diff_pct:
        # The denominator is always |b|, so the sign of the percentage is the
        # sign of the change itself even where the reference is negative.
        ref = np.abs(b)
        if diff_pct_min_ref is not None:
            ref = ref.where(ref >= diff_pct_min_ref)
        d = 100.0 * d / ref.where(ref != 0)
    return d


def _diff_label(diff_abs=False, diff_pct=False):
    """Colorbar label of the difference panels."""
    if diff_pct:
        return ('change in abs fg_depar [%]' if diff_abs
                else 'relative difference [%]')
    return 'diff. abs fg_depar' if diff_abs else 'difference'


def _nice_ceil(x):
    """Round ``x > 0`` up to 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8 or 10 times a power of 10."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    e = 10.0 ** np.floor(np.log10(x))
    for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * e >= x * (1 - 1e-9):
            return float(m * e)
    return float(10 * e)


def _label_colors(labels):
    """One colour per experiment label (tab10 order), the same in all figures."""
    return {k: plt.get_cmap('tab10')(i % 10) for i, k in enumerate(labels)}
