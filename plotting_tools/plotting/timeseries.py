"""Timeseries figures: level-vs-time panels, region-mean lines at selected
levels and range-mean lines.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import BoundaryNorm

from ..levels import DEFAULT_L137_CSV, load_l137
from ..regions import DEFAULT_REGIONS, compute_region_means
from ..interpolation import pressure_to_ml, ml_to_pressure
from ..stats import (compute_obs_stats, _normalise_level_ranges,
                     compute_range_means)
from ._common import (_nondegenerate, _details_dict, _add_vlines, _diff_pairs,
                      _compute_diff, _diff_label)
from .axes import (add_secondary_pl, add_secondary_hl, set_primary_pl,
                   add_secondary_ml)

__all__ = [
    'plot_level_timeseries',
    'plot_region_level_timeseries',
    'plot_level_range_timeseries',
]

#: Values of the ``ytype`` argument: model-level fields or observations on
#: pressure levels.
_YTYPES = ('ml', 'pl')

#: Variable plotted when ``var`` is not given, per ``ytype``.
_DEFAULT_VAR = {'ml': 't', 'pl': 'fg_depar'}

#: Vertical dimension / variable the range means work on, per ``ytype``.
_DEFAULT_LEVEL_DIM = {'ml': 'hybrid', 'pl': 'pressure'}


def _check_ytype(ytype):
    if ytype not in _YTYPES:
        raise ValueError("ytype must be one of %s, got %r"
                         % (', '.join(repr(y) for y in _YTYPES), ytype))


def _resample_means(means, time_freq):
    """Average ``means[label][region]`` onto the pandas frequency ``time_freq``.

    Returns ``means`` itself for ``time_freq=None``, otherwise new nested dicts
    of time-sorted, resampled DataArrays. Periods with no data become NaN.
    """
    if time_freq is None:
        return means
    return {key: {rname: da.sortby('time').resample(time=time_freq).mean()
                  for rname, da in per_region.items()}
            for key, per_region in means.items()}


def _select_levels(means, ydim, level_range):
    """Keep the entries of ``means[label][region]`` whose ``ydim`` coordinate
    lies in the inclusive range ``level_range = (lo, hi)``."""
    lo, hi = level_range
    out = {}
    for key, per_region in means.items():
        out[key] = {}
        for rname, da in per_region.items():
            y = da[ydim].values
            idx = np.flatnonzero((y >= lo) & (y <= hi))
            if idx.size == 0:
                raise ValueError("level_range %r selects no model levels"
                                 % (tuple(level_range),))
            out[key][rname] = da.isel({ydim: idx})
    return out


def _plot_panels(means, labels, region_names, ydim,
                 diff=True, diff_pair=None, diff_abs=False,
                 diff_pct=False, diff_pct_min_ref=None,
                 primary='level', secondary='pressure', details=None,
                 vmin=None, vmax=None, vmin_diff=None, vmax_diff=None,
                 n_levels=None, n_levels_diff=11, ylim=None,
                 l137=None, pressure_ticks=None, level_ticks=None,
                 pressure_var='pf', xlabels_per_row=False, hspace=None,
                 xticks_max=None,
                 cmap='viridis', cmap_diff='RdBu_r',
                 vmax_frac=1.0, title=None,
                 cbar_label=None, ylabel='model level',
                 figsize_x=4, figsize_y=4, vlines=None):
    """Draw the (time x level) panel grid from pre-computed region means.

    ``means[label][region]`` are DataArrays with dims ``(time, ydim)``, where
    the ``ydim`` coordinate is the model level (integer or fractional). Used
    by :func:`plot_level_timeseries` for both ``ytype``; see it for the
    meaning of the individual arguments.
    """
    # The y data is always the model level; primary='pressure' only relabels
    # the left axis (see set_primary_pl), so the level becomes the natural
    # secondary there -- accept secondary='pressure' (the value the callers
    # pass for a level primary) rather than drawing pressure twice.
    y_is_pressure = (primary == 'pressure')
    if y_is_pressure:
        if secondary == 'pressure':
            secondary = 'level'
        ylabel = 'Pressure [hPa]'
    means = {k: dict(v) for k, v in means.items()}  # don't mutate the caller's

    # Union of all dates across datasets; every row is put on this common axis
    # below so missing dates show up as NaN gaps rather than silently vanishing.
    ref_region = region_names[0]
    full_times = np.unique(np.concatenate(
        [means[l][ref_region]['time'].values for l in labels]))

    det = _details_dict(details, labels)

    # Assemble the rows: one per dataset, plus optional difference row(s).
    row_keys = list(labels)
    row_labels = [('%s\n%s' % (l, det[l])) if det.get(l) else l
                  for l in labels]
    # Short, plain names for the same rows -- the keys of the returned data.
    row_names = list(labels)
    if diff:
        for i, (a, b) in enumerate(_diff_pairs(diff_pair, labels)):
            key = '__diff%d__' % i
            means[key] = {}
            for rname in region_names:
                means[key][rname] = _compute_diff(
                    means[a][rname], means[b][rname], diff_abs=diff_abs,
                    diff_pct=diff_pct, diff_pct_min_ref=diff_pct_min_ref)
            row_keys.append(key)
            row_names.append('%s-%s' % (a, b))
            if det.get(a) or det.get(b):
                row_labels.append('%s-%s\n%s-%s'
                                  % (a, b, det.get(a, ''), det.get(b, '')))
            else:
                row_labels.append('%s - %s' % (a, b))

    n_rows = len(row_keys)
    n_cols = len(region_names)

    # Put every row (raw and diff) on the common union time axis, filling
    # dates absent from a given dataset/difference with NaN.
    for key in means:
        for rname in means[key]:
            means[key][rname] = means[key][rname].reindex(time=full_times)

    plt.style.use('default')

    fig = plt.figure(figsize=(figsize_x * n_cols + 2, figsize_y * n_rows))
    if hspace is None:
        # Rotated date labels under every row need room the default cannot give.
        hspace = 0.45 if xlabels_per_row else 0.2
    gs = fig.add_gridspec(n_rows, n_cols + 1,
                          width_ratios=[10] * n_cols + [1],
                          hspace=hspace, wspace=0.3)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(n_cols)]
                     for r in range(n_rows)])
    cbar_axes = [fig.add_subplot(gs[r, -1]) for r in range(n_rows)]

    im_abs = None
    im_diff = None

    # Shared colour limits across ALL regions and datasets, so the single
    # colorbar per row is meaningful and columns stay comparable. Manual
    # vmin/vmax override the auto-computed limits.
    vmin_abs = vmin if vmin is not None else min(
        np.nanmin(means[k][rname]) for k in labels for rname in region_names)
    vmax_abs = vmax if vmax is not None else max(
        np.nanmax(means[k][rname])
        for k in labels for rname in region_names) * vmax_frac
    vmin_abs, vmax_abs = _nondegenerate(vmin_abs, vmax_abs)

    # Optionally discretise the colormap of the non-difference rows too, the
    # same way the difference rows are, so the panels read quantitatively.
    abs_norm = None
    cmap_a = cmap
    if n_levels:
        levels_abs = np.linspace(vmin_abs, vmax_abs, n_levels)
        # extend='both' adds two extra bins for the out-of-range caps, so the
        # colormap needs (n_interior_bins + 2) colours.
        cmap_a = plt.get_cmap(cmap, len(levels_abs) + 1)
        abs_norm = BoundaryNorm(levels_abs, cmap_a.N, extend='both')

    diff_keys = [k for k in row_keys if k.startswith('__diff')]
    diff_norm = None
    if diff_keys:
        if diff_pct:
            # A reference statistic close to zero blows up the percentage in a
            # handful of bins, which would swamp the colour scale; fall back on
            # a high percentile instead of the outright maximum.
            dmax = np.nanpercentile(np.concatenate(
                [np.abs(means[k][rname].values).ravel()
                 for k in diff_keys for rname in region_names]), 98)
        else:
            dmax = max(np.nanmax(np.abs(means[k][rname]))
                       for k in diff_keys for rname in region_names)
        d_vmax = vmax_diff if vmax_diff is not None else dmax
        d_vmin = vmin_diff if vmin_diff is not None else -d_vmax
        # Two identical fields give an all-zero difference; keep the colorbar
        # buildable instead of collapsing it to a single value.
        d_vmin, d_vmax = _nondegenerate(d_vmin, d_vmax)
        # Discretise the diff colormap into evenly-spaced levels so the
        # difference panels read quantitatively.
        if n_levels_diff:
            levels = np.linspace(d_vmin, d_vmax, n_levels_diff)
            # extend='both' adds two extra bins for the out-of-range caps, so
            # the colormap needs (n_interior_bins + 2) colours.
            n_bins = len(levels) - 1
            cmap_d = plt.get_cmap(cmap_diff, n_bins + 2)
            diff_norm = BoundaryNorm(levels, cmap_d.N, extend='both')
        else:
            cmap_d = cmap_diff

    for c, rname in enumerate(region_names):
        for r, (key, label) in enumerate(zip(row_keys, row_labels)):
            ax = axes[r, c]
            data = means[key][rname].transpose(ydim, 'time')
            times = data['time'].values
            ylevels = data[ydim].values
            z = data.values  # (level, time)

            if key.startswith('__diff'):
                if diff_norm is not None:
                    im = ax.pcolormesh(times, ylevels, z, cmap=cmap_d,
                                       norm=diff_norm, shading='nearest')
                else:
                    im = ax.pcolormesh(times, ylevels, z, cmap=cmap_d,
                                       vmin=d_vmin, vmax=d_vmax,
                                       shading='nearest')
                im_diff = im
            else:
                if abs_norm is not None:
                    im = ax.pcolormesh(times, ylevels, z, cmap=cmap_a,
                                       norm=abs_norm, shading='nearest')
                else:
                    im = ax.pcolormesh(times, ylevels, z, cmap=cmap_a,
                                       vmin=vmin_abs, vmax=vmax_abs,
                                       shading='nearest')
                im_abs = im

            if ylim is not None:
                ax.set_ylim(ylim)
            ax.invert_yaxis()

            # Relabel the primary axis in pressure, keeping the model-level
            # spacing of the panel (the y data stays the model level).
            if y_is_pressure:
                set_primary_pl(ax, l137, pressure_ticks=pressure_ticks,
                               pressure_var=pressure_var)

            # Secondary axis (pressure, level or height) on the last column.
            if c == n_cols - 1 and secondary:
                if secondary == 'pressure':
                    add_secondary_pl(ax, l137, pressure_ticks=pressure_ticks,
                                     pressure_var=pressure_var)
                elif secondary == 'level':
                    add_secondary_ml(ax, l137, level_ticks=level_ticks)
                elif secondary == 'height':
                    add_secondary_hl(ax, l137)
            if c == 0:
                ax.set_ylabel('%s\n%s' % (label, ylabel), fontsize=9)
            if r == 0:
                ax.set_title(rname, fontsize=10)
            # Thin out the date ticks; on a small figure the default
            # spacing overlaps.
            if xticks_max:
                ax.xaxis.set_major_locator(
                    mdates.AutoDateLocator(maxticks=xticks_max))

            # Date labels under the bottom row only, unless every row is asked
            # to carry its own.
            if r == n_rows - 1 or xlabels_per_row:
                ax.tick_params(axis='x', rotation=20, labelbottom=True)
            else:
                ax.tick_params(axis='x', labelbottom=False)

    label_diff = _diff_label(diff_abs, diff_pct)

    # Shared colorbars: absolute rows share one scale per row, diff its own.
    for r in range(n_rows):
        if row_keys[r].startswith('__diff'):
            fig.colorbar(im_diff, cax=cbar_axes[r], orientation='vertical',
                         label=label_diff, extend='both')
        else:
            fig.colorbar(im_abs, cax=cbar_axes[r], orientation='vertical',
                         label=cbar_label, extend='both')

    if title:
        fig.suptitle(title, fontsize=12)

    _add_vlines(axes, vlines)

    # The data actually drawn, keyed by row and region: the dataset rows plus
    # the difference row(s) under '<a>-<b>'. Same objects the panels show, on
    # the common time axis, so e.g. .mean('time') gives the vertical profile.
    panels = {}
    for key, name in zip(row_keys, row_names):
        panels[name] = {}
        for rname in region_names:
            da = means[key][rname]
            if key.startswith('__diff'):
                da = da.rename('diff')
                da.attrs['long_name'] = label_diff
                da.attrs['units'] = '%' if diff_pct else ''
            panels[name][rname] = da

    return fig, axes, panels


def plot_level_timeseries(datasets, var=None, ytype='ml', regions=None,
                          time_freq=None, stat='mean', pressure_dim='pressure',
                          lat_var='latitude', pressure_bins=None, min_count=0,
                          diff=True, diff_pair=None, diff_abs=False,
                          diff_pct=False, diff_pct_min_ref=None,
                          primary='level', secondary='pressure',
                          xlabels_per_row=False, hspace=None,
                          xticks_max=None,
                          details=None, level_range=None,
                          vmin=None, vmax=None, vmin_diff=None, vmax_diff=None,
                          n_levels=None, n_levels_diff=11,
                          l137_csv=DEFAULT_L137_CSV,
                          pressure_ticks=None, level_ticks=None,
                          pressure_var='pf',
                          cmap='viridis', cmap_diff='RdBu_r',
                          vmax_frac=1.0, title=None, cbar_label=None,
                          return_data=False, figsize_x=4, figsize_y=4,
                          vlines=None):
    """Plot (time x model-level) fields or statistics, one row per dataset.

    One figure type for two kinds of input, selected with ``ytype``:

    ``'ml'``
        Gridded model fields with dims (time, hybrid, latitude, longitude),
        e.g. T on model levels. Per dataset and latitude band the field is
        reduced to a cos(lat)-weighted area mean with
        :func:`compute_region_means`.
    ``'pl'``
        A flat observation dataset on pressure levels (e.g. the obstat GPSRO
        departures read with :func:`obstat_to_dataset`, or radiosondes read
        with :func:`odb_to_dataset`). Per dataset and latitude band the
        observations are reduced to a (time, pressure) statistic with
        :func:`compute_obs_stats`, and the pressure coordinate is then converted
        to a fractional L137 model level with :func:`pressure_to_ml`. That puts
        the model level on the primary y-axis with pressure as a reference on
        the right, directly comparable with the ``'ml'`` plots. Only the y
        positions are remapped; the statistics themselves are not
        interpolated.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}
        Datasets to plot, one row each (order preserved). For ``ytype='ml'``
        each must contain ``var`` with dims (time, hybrid, ...) plus
        ``latitude`` and a ``time`` and ``hybrid`` coordinate. For
        ``ytype='pl'`` each holds one observation per entry of an ``obs``
        dimension, with ``time``, ``latitude``, ``pressure`` [hPa] and ``var``.
    var : str, optional
        Variable to plot. Defaults per ``ytype``: ``'t'`` for ``'ml'``,
        ``'fg_depar'`` for ``'pl'``.
    ytype : {'ml', 'pl'}
        Kind of input, see above. Default ``'ml'``.
    regions : list of (name, lat_min, lat_max), optional
        Columns of the figure. Defaults to Global / NH / SH / Tropics.
    time_freq : str, optional
        Frequency the timeseries is averaged onto before plotting, e.g.
        ``'1D'`` to turn 6-hourly fields into daily means, or ``'5D'`` /
        ``'1MS'`` for longer aggregates. Any pandas offset alias works.
        ``None`` (the default) plots every time step as it is. Periods with no
        data show up as gaps. For ``'pl'`` the observation times are floored
        to this frequency before the statistic is computed.
    stat : {'mean', 'std', 'rms', 'count', 'meanabs'}
        ``ytype='pl'`` only. Statistic computed per (time, pressure) bin
        within each latitude band.
    pressure_dim : str
        ``ytype='pl'`` only. Name of the pressure variable in the datasets
        [hPa].
    lat_var : str
        ``ytype='pl'`` only. Name of the latitude variable in the datasets.
    pressure_bins : {'l137', array of edges, (edges, centres)}, optional
        ``ytype='pl'`` only. Bin the observations in the vertical before
        computing the statistic -- required for data reported at arbitrary
        pressures such as radiosondes. ``'l137'`` gives one bin per model
        level. See :func:`compute_obs_stats`.
    min_count : int
        ``ytype='pl'`` only. Blank out bins with fewer than this many
        observations.
    diff : bool
        If True, add a bottom row with the difference between two datasets.
    diff_pair : (label_a, label_b) or list of such pairs, optional
        Which datasets to difference (a - b). A single pair gives one
        difference row; a list of pairs, e.g. ``[('a', 'b'), ('a', 'c')]``,
        gives one difference row each. Defaults to the first two datasets.
    diff_abs : bool
        If True, difference the absolute values (``|a| - |b|``) instead of the
        raw values (``a - b``). Useful for comparing the magnitude of a signal.
    diff_pct : bool
        If True, show the difference rows as a percentage change relative to
        the second dataset of the pair instead of in the units of the field:
        ``100 * (|a| - |b|) / |b|`` with ``diff_abs``, ``100 * (a - b) / |b|``
        without. The denominator is always ``|b|``, so a negative value always
        means "smaller in ``a``". With no explicit ``vmax_diff`` the colour
        limit becomes the 98th percentile of the change rather than its maximum,
        since bins where the reference is near zero produce extreme values.
    diff_pct_min_ref : float, optional
        With ``diff_pct``, blank out bins where the reference ``|b|`` is below
        this value. Use it when the reference statistic crosses zero (a mean
        departure, say), where the percentage is meaningless.
    primary : {'level', 'pressure'}
        Quantity labelling the primary (left) y-axis. ``'level'`` (the default)
        labels it in model levels; ``'pressure'`` labels it in pressure [hPa]
        instead and moves the model level to the secondary axis -- handy for an
        audience that does not think in model levels. Either way the panels keep
        the model-level spacing, so the two look identical apart from the ticks;
        the pressures simply sit at the levels they correspond to.
    secondary : {'pressure', 'level', 'height', None}
        Secondary right y-axis on the last column. With
        ``primary='pressure'``, ``'pressure'`` is taken to mean ``'level'``, so
        existing calls only need ``primary`` added.
    xlabels_per_row : bool
        By default only the bottom row carries the date labels. Set True to
        label the x-axis of every row, e.g. when reading one row on its own.
    xticks_max : int, optional
        Upper bound on the number of date ticks per panel, e.g. ``4`` when the
        figure is small enough that the default spacing makes the labels
        overlap. The dates chosen stay round (matplotlib picks the nearest
        sensible interval); ``None`` leaves the automatic spacing alone.
    hspace : float, optional
        Vertical spacing between the panel rows. Defaults to 0.2, or to 0.45
        with ``xlabels_per_row`` so the rotated dates fit.
    details : dict {label: str} or list, optional
        Extra description per dataset, added on a second line of the y-axis
        label, e.g. ``'no NN'``. A list is matched to the datasets in order.
        For a difference row the two details are combined as
        ``'{label1}-{label2}\\n({detail1}-{detail2})'``.
    level_range : (min, max), optional
        Select this inclusive range of model levels, e.g. ``(1, 64)``; the
        data outside it is dropped before the colour limits are computed. For
        ``ytype='pl'`` the selection is applied to the (fractional) model
        level the pressure is converted to. Defaults to all levels.
    vmin, vmax : float, optional
        Manual colour limits for the absolute (non-diff) rows. Each defaults to
        the data min/max across all plotted regions and datasets.
    vmin_diff, vmax_diff : float, optional
        Manual colour limits for the difference rows. If neither is given the
        scale is symmetric about zero (``+/- max|diff|``). If only ``vmax_diff``
        is given the scale stays symmetric (``+/- vmax_diff``).
    n_levels : int or None
        Number of discrete colour levels (edges) for the absolute (non-diff)
        rows, the counterpart of ``n_levels_diff``: ``11`` gives 10 colour bins
        between ``vmin`` and ``vmax``. ``None`` (the default) keeps the
        continuous colormap those rows have always used.
    n_levels_diff : int or None
        Number of discrete colour levels (edges) for the difference rows, so
        the diff panels read quantitatively. ``11`` gives 10 colour bins
        between ``vmin_diff`` and ``vmax_diff``. Set to ``None`` for a
        continuous colormap.
    l137_csv : str
        Path to the L137 level definition CSV.
    pressure_ticks : list, optional
        Tick locations [hPa] for the pressure axis (secondary, or primary with
        ``primary='pressure'``). Defaults to :data:`DEFAULT_PRESSURE_TICKS`.
    level_ticks : list, optional
        Tick locations for the secondary model-level axis, i.e. with
        ``primary='pressure'``. Defaults to :data:`DEFAULT_LEVEL_TICKS`.
    pressure_var : {'pf', 'ph'}
        L137 column used for the level <-> pressure relation of both y-axes:
        full-level pressure (default, where the model variables live) or
        half-level pressure.
    cmap, cmap_diff : str
        Colormaps for the absolute fields and the difference row.
    vmax_frac : float
        Scale factor applied to the shared absolute colour limit.
    title : str, optional
        Figure suptitle.
    cbar_label : str, optional
        ``ytype='pl'`` only. Label for the colorbars of the non-difference
        rows. Defaults to ``'{stat} {var}'``. (With ``'ml'`` the label is
        ``var``.)
    return_data : bool
        If True, also return the data drawn in the panels. See Returns.
    vlines : list of dates or dict {label: date}, optional
        Dashed vertical lines drawn on every panel, e.g. the date two
        experiments are joined. Dates may be str, datetime or ``np.datetime64``.
        With a dict the lines are labelled by a small rotated text at the top
        of the first row of panels. ``None`` (default) draws nothing.

    Returns
    -------
    fig, axes : the created figure and the (n_rows, n_cols) array of axes.
    data : only with ``return_data=True``, ``data[row][region]`` -- the exact
        DataArray each panel shows. The rows are the dataset labels plus
        ``'<a>-<b>'`` for each difference row, so e.g.
        ``data['a-b']['Global'].mean('time')`` is the time-mean vertical
        profile of the change. Dims are ``(time, hybrid)`` for ``'ml'`` and
        ``(time, model_level)`` for ``'pl'``, the latter with the
        corresponding ``pressure`` [hPa] as a second coordinate.

    Raises
    ------
    ValueError
        If ``ytype`` is not ``'ml'`` or ``'pl'``; if a ``ytype='pl'``-only
        argument (``stat``, ``pressure_dim``, ``lat_var``, ``pressure_bins``,
        ``min_count``, ``cbar_label``) is given a non-default value with
        ``ytype='ml'``; if ``level_range`` selects no level; if ``diff`` is
        set with fewer than two datasets.
    """
    _check_ytype(ytype)
    if ytype == 'ml':
        pl_only = {'stat': (stat, 'mean'),
                   'pressure_dim': (pressure_dim, 'pressure'),
                   'lat_var': (lat_var, 'latitude'),
                   'pressure_bins': (pressure_bins, None),
                   'min_count': (min_count, 0),
                   'cbar_label': (cbar_label, None)}
        given = [name for name, (value, default) in pl_only.items()
                 if (value is not None if default is None
                     else value != default)]
        if given:
            raise ValueError("%s only apply to ytype='pl', but ytype='ml'"
                             % ', '.join('`%s`' % g for g in given))
    if var is None:
        var = _DEFAULT_VAR[ytype]
    if regions is None:
        regions = DEFAULT_REGIONS
    region_names = [r[0] for r in regions]
    l137 = load_l137(l137_csv)
    labels = list(datasets.keys())

    if ytype == 'ml':
        ydim = 'hybrid'
        # Averaging in time after the area mean changes nothing: the cos(lat)
        # weights do not depend on time, so space first and time afterwards
        # gives exactly the same numbers as the other way round.
        means = _resample_means(compute_region_means(datasets, var, regions),
                                time_freq)
        cbar_label = var
    else:
        ydim = 'model_level'
        means = compute_obs_stats(
            datasets, var=var, stat=stat, regions=regions,
            pressure_var=pressure_dim, lat_var=lat_var,
            pressure_bins=pressure_bins, min_count=min_count,
            time_freq=time_freq, l137=l137, l137_pressure_var=pressure_var)
        for label in means:
            for rname in means[label]:
                da = means[label][rname]
                plev = da[pressure_dim].values
                ml = pressure_to_ml(plev, l137, pressure_var=pressure_var)
                # Swap the pressure coordinate for the equivalent model level;
                # the values are untouched, only their y positions change. The
                # pressure is kept alongside as a non-dimension coordinate, so
                # it survives into the data returned by ``return_data``.
                means[label][rname] = (da.assign_coords({pressure_dim: ml})
                                         .rename({pressure_dim: 'model_level'})
                                         .assign_coords(
                                             pressure=('model_level', plev)))
        if cbar_label is None:
            cbar_label = '%s %s' % (stat, var)

    # Optionally restrict to a model-level range (inclusive).
    if level_range is not None:
        means = _select_levels(means, ydim, level_range)

    fig, axes, data = _plot_panels(
        means, labels, region_names, ydim,
        diff=diff, diff_pair=diff_pair, diff_abs=diff_abs,
        diff_pct=diff_pct, diff_pct_min_ref=diff_pct_min_ref,
        primary=primary, secondary=secondary, details=details,
        xlabels_per_row=xlabels_per_row, hspace=hspace,
        xticks_max=xticks_max,
        vmin=vmin, vmax=vmax, vmin_diff=vmin_diff, vmax_diff=vmax_diff,
        n_levels=n_levels, n_levels_diff=n_levels_diff,
        l137=l137, pressure_ticks=pressure_ticks, level_ticks=level_ticks,
        pressure_var=pressure_var,
        cmap=cmap, cmap_diff=cmap_diff, vmax_frac=vmax_frac, title=title,
        cbar_label=cbar_label, figsize_x=figsize_x, figsize_y=figsize_y,
        vlines=vlines)
    return (fig, axes, data) if return_data else (fig, axes)


def plot_region_level_timeseries(datasets, var='t', pressures=None,
                                 levels=None, regions=None, time_freq=None,
                                 diff=False, diff_pair=None, vlines=None,
                                 colors=None, l137_csv=DEFAULT_L137_CSV,
                                 pressure_var='pf', title=None,
                                 figsize_x=4, figsize_y=2.5,
                                 return_data=False):
    """Line plots of area-mean timeseries at selected levels, per region.

    One panel per (level, region): rows are the levels, columns the regions,
    one line per dataset (same colour in every panel, one legend for the
    figure). Complements the colour plots of :func:`plot_level_timeseries` when a
    few levels are to be compared quantitatively, e.g. to check whether two
    experiments join smoothly across their overlap.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}
        Each with ``var`` of dims (time, hybrid, latitude, longitude); the
        datasets may cover different, partly overlapping periods.
    var : str
        Variable name (default ``'t'``).
    pressures : list of float, optional
        Levels to show, in hPa. Each is mapped onto the nearest model level
        with :func:`pressure_to_ml` (rounded to an integer level).
    levels : list of int, optional
        Levels to show, as model levels. Exactly one of ``pressures`` and
        ``levels`` must be given.
    regions : list of (name, lat_min, lat_max), optional
        Columns. Defaults to Global / NH / SH / Tropics (cos(lat)-weighted).
    time_freq : str, optional
        Pandas frequency to average onto, as in :func:`plot_level_timeseries`.
    diff : bool
        If True, add under each level a shorter panel row with ``a - b`` and a
        zero line. Computed on the dates common to both datasets only.
    diff_pair : (label_a, label_b), optional
        Datasets to difference. Defaults to the first two.
    vlines : list of dates or dict {label: date}, optional
        Dashed vertical lines on every panel; see
        :func:`plot_level_timeseries`.
    colors : list or dict {label: colour}, optional
        Line colours; defaults to the matplotlib property cycle.
    l137_csv : str
        Path to the L137 level definition CSV.
    pressure_var : {'pf', 'ph'}
        L137 column defining the level <-> pressure relation.
    title : str, optional
        Figure suptitle.
    figsize_x, figsize_y : float
        Size of one panel (a diff panel is half as high).
    return_data : bool
        If True, also return the plotted data.

    Returns
    -------
    fig, axes : the figure and the (n_rows, n_cols) array of axes; with
        ``diff`` the rows alternate level / difference.
    data : only with ``return_data=True``. ``data[region][level]`` is a dict
        ``{label: DataArray(time)}`` with one series per dataset plus, with
        ``diff``, ``'<a>-<b>'`` holding the difference on the common dates
        only. ``level`` is the integer model level.
    """
    if (pressures is None) == (levels is None):
        raise ValueError("give exactly one of `pressures` and `levels`")
    if regions is None:
        regions = DEFAULT_REGIONS
    region_names = [r[0] for r in regions]
    l137 = load_l137(l137_csv)
    labels = list(datasets.keys())

    # Row definitions: (model level, row label).
    rows = []
    if pressures is not None:
        ml = np.rint(pressure_to_ml(np.atleast_1d(pressures), l137,
                                    pressure_var=pressure_var)).astype(int)
        for p, lev in zip(np.atleast_1d(pressures), ml):
            rows.append((int(lev), '%g hPa (ml %d)' % (p, lev)))
    else:
        for lev in np.atleast_1d(levels):
            p = float(ml_to_pressure(lev, l137, pressure_var=pressure_var))
            rows.append((int(lev), 'ml %d (%.3g hPa)' % (lev, p)))

    pair = None
    if diff:
        pairs = _diff_pairs(diff_pair, labels)
        if len(pairs) != 1:
            raise ValueError("diff_pair must be one pair of dataset labels, "
                             "got %r" % (diff_pair,))
        pair = pairs[0]
    diff_name = '%s-%s' % pair if diff else None

    if colors is None:
        cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
        colors = {l: cycle[i % len(cycle)] for i, l in enumerate(labels)}
    elif not isinstance(colors, dict):
        colors = {l: colors[i % len(colors)] for i, l in enumerate(labels)}

    means = _resample_means(compute_region_means(datasets, var, regions),
                            time_freq)

    # data[region][level] -> {label: series, '<a>-<b>': difference}
    data = {}
    for rname in region_names:
        data[rname] = {}
        for lev, _ in rows:
            series = {l: means[l][rname].sel(hybrid=lev) for l in labels}
            if diff:
                # xarray arithmetic aligns on the common dates (inner join).
                series[diff_name] = series[pair[0]] - series[pair[1]]
            data[rname][lev] = series

    n_cols = len(region_names)
    per_level = 2 if diff else 1
    ratios = ([1.0, 0.5] if diff else [1.0]) * len(rows)
    plt.style.use('default')
    fig, axes = plt.subplots(
        len(rows) * per_level, n_cols, sharex=True, squeeze=False,
        figsize=(figsize_x * n_cols, figsize_y * sum(ratios)),
        gridspec_kw={'height_ratios': ratios})

    for c, rname in enumerate(region_names):
        for i, (lev, row_label) in enumerate(rows):
            ax = axes[i * per_level, c]
            for l in labels:
                s = data[rname][lev][l]
                ax.plot(s['time'].values, s.values, color=colors[l], label=l)
            if c == 0:
                ax.set_ylabel('%s\n%s' % (row_label, var), fontsize=9)
            if diff:
                axd = axes[i * per_level + 1, c]
                s = data[rname][lev][diff_name].dropna('time')
                axd.plot(s['time'].values, s.values, color='0.2', marker='.',
                         ms=3, label=diff_name)
                axd.axhline(0, color='0.5', lw=0.8)
                if c == 0:
                    axd.set_ylabel('%s \u2212 %s' % pair, fontsize=9)
    for c, rname in enumerate(region_names):
        axes[0, c].set_title(rname, fontsize=10)
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    loc = mdates.AutoDateLocator(minticks=3, maxticks=6)
    axes[-1, 0].xaxis.set_major_locator(loc)
    axes[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))

    _add_vlines(axes, vlines)

    handles = [plt.Line2D([], [], color=colors[l], label=l) for l in labels]
    top = 0.95 if title else 1.0
    fig.legend(handles=handles, loc='lower center', ncol=len(labels),
               frameon=False)
    fig.tight_layout(rect=[0, 0.04, 1, top], h_pad=0.4)
    if title:
        fig.suptitle(title, fontsize=12)

    return (fig, axes, data) if return_data else (fig, axes)


def plot_level_range_timeseries(datasets, var=None, ranges=None, ytype='ml',
                                level_dim=None, time_dim='time',
                                lat_var=None, lat_bounds=None,
                                colors=None, markers=None, title=None,
                                figsize_x=7, figsize_y=3, zero_line=False,
                                xlabel=None, ylabel=None, ylim=None,
                                return_data=False):
    """Draw timeseries of the mean over specified vertical ranges.

    This matches the notebook style where multiple pressure or model-level bands
    are averaged vertically and then plotted as lines against time. Each range
    produces one subplot, and each dataset gets one line per subplot.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}
        Datasets to plot; each must contain ``var`` and the chosen vertical
        coordinate (``hybrid`` for ``ytype='ml'``, ``pressure`` for ``'pl'``).
    var : str, optional
        Variable to average within each selected level band. Defaults per
        ``ytype``: ``'t'`` for ``'ml'``, ``'fg_depar'`` for ``'pl'``.
    ranges : sequence of (lo, hi)
        Intervals over which to average, e.g. ``[(10, 20), (20, 40)]``. In
        model levels for ``ytype='ml'``, in hPa for ``'pl'``.
    ytype : {'ml', 'pl'}
        ``'ml'`` (default): the vertical coordinate is the model level
        (``hybrid``) of gridded data. ``'pl'``: it is the pressure [hPa] of a
        flat observation dataset.
    level_dim : str, optional
        Name of the vertical dimension / variable to average over. Defaults to
        ``'hybrid'`` for ``ytype='ml'`` and ``'pressure'`` for ``'pl'``; only
        needed for other names.
    time_dim : str
        Name of the time dimension on the x-axis.
    lat_var, lat_bounds : optional
        Restrict the selected data to a latitude band before taking the vertical
        mean for each panel.
    colors, markers : list, optional
        Per-dataset colours and marker symbols.
    zero_line : bool
        Draw a horizontal dashed line at zero on each panel.
    xlabel, ylabel : str, optional
        Axis labels.
    return_data : bool
        If True, also return the exact reduced DataArrays used for each panel.
    """
    _check_ytype(ytype)
    if not datasets:
        raise ValueError("datasets must not be empty")
    if var is None:
        var = _DEFAULT_VAR[ytype]
    if level_dim is None:
        level_dim = _DEFAULT_LEVEL_DIM[ytype]
    ranges = _normalise_level_ranges(ranges)
    labels = list(datasets.keys())
    if colors is None:
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    if markers is None:
        markers = ['-', '-', '--', ':', '-.']
    if xlabel is None:
        xlabel = time_dim
    if ylabel is None:
        ylabel = var

    means = compute_range_means(
        datasets, var=var, ranges=ranges, level_dim=level_dim,
        time_dim=time_dim, lat_var=lat_var, lat_bounds=lat_bounds)

    nrows = len(ranges)
    fig, axes = plt.subplots(nrows, 1, squeeze=False,
                             figsize=(figsize_x, figsize_y * nrows),
                             sharex=True)
    axes = axes[:, 0]

    data = {}
    for i, (lo, hi) in enumerate(ranges):
        ax = axes[i]
        data[i] = {}
        for j, label in enumerate(labels):
            da = means[label][i]
            data[i][label] = da
            x = da[time_dim].values
            y = da.values
            ax.plot(x, y, label=label, color=colors[j % len(colors)],
                    linestyle=markers[j % len(markers)] if isinstance(markers[j], str) else '-',
                    marker='o' if j == 0 and len(x) < 10 else None)
        if zero_line:
            ax.axhline(0.0, color='grey', ls='--', lw=0.8)
        ax.set_title('%s-%s %s' % (lo, hi, level_dim), fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9)
        if ylim is not None:
            ax.set_ylim(ylim)
        if i == nrows - 1:
            ax.set_xlabel(xlabel, fontsize=9)
        ax.legend(fontsize=8, loc='best')
        ax.grid(alpha=0.25)

    fig.tight_layout()
    if title:
        fig.suptitle(title, fontsize=12)
    return (fig, axes, data) if return_data else (fig, axes)
