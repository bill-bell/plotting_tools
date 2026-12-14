"""Profile figures: observation-departure profiles, spread-skill diagrams,
layer statistics and RMS increment profiles.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import (FixedLocator, FixedFormatter, NullLocator)

from ..regions import DEFAULT_REGIONS
from ..stats import (_normalise_level_ranges, compute_obs_profile,
                     compute_spread_skill, increment_summary)
from ._common import _details_dict, _label_colors
from .axes import _log_pressure_axis

__all__ = [
    'plot_obs_profile',
    'plot_spread_skill',
    'plot_layer_profiles',
    'plot_rms_profile',
    'LAYER_PROFILE_STYLES',
]


def plot_obs_profile(datasets, var='fg_depar', stat='mean', regions=None,
                     pressure_var='pressure', lat_var='latitude',
                     pressure_bins=None, min_count=0, err='ci95',
                     details=None, point_labels=None,
                     colors=None, markers=None,
                     xlim=None, ylim=None, pressure_ticks=None,
                     xlabel=None, title=None, zero_line=None,
                     figsize_x=3.6, figsize_y=5.5, capsize=2.5,
                     l137=None, l137_pressure_var='pf', profile=None):
    """Vertical profile of a departure statistic, one line per dataset.

    The classic mean-first-guess-departure figure: the statistic of ``var`` on
    the x-axis with error bars, pressure [hPa] on a log y-axis, one column per
    latitude band and one line per dataset. Everything is aggregated over the
    whole period, so this is the summary view of the timeseries panels drawn by
    :func:`plot_level_timeseries`.

    For radiances the ``pressure`` of an observation is the weighting-function
    peak of its channel, so the y-axis reads as the impact height of the
    channel; pass ``point_labels`` to name the channels on the right-hand side.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}
        Flat observation datasets, as for :func:`plot_level_timeseries`.
    stat : {'mean', 'std', 'rms', 'meanabs', 'count'}
        Statistic on the x-axis. ``'mean'`` and ``'std'`` are the two usual
        figures (bias and spread of the departures).
    err : {'ci95', 'sem', 'std', None}
        What the error bars show; see :func:`compute_obs_profile`.
    details : dict {label: str} or list, optional
        Extra description per dataset, appended to its legend entry.
    point_labels : dict {pressure: str}, optional
        Labels for individual levels, e.g. ``{100.: 'ch 176'}`` or simply
        ``{p: str(ch) for ch, p in iris_peak.items()}``. Drawn on a right-hand
        axis of the last column, at the pressures given.
    colors, markers : list, optional
        Per-dataset colours and marker symbols. Default to the matplotlib
        colour cycle and 's', 'o', '^', 'D', 'v', 'P'.
    zero_line : bool, optional
        Draw a dashed line at x=0. Defaults to True for signed statistics
        (``'mean'``) and False otherwise.
    profile : pandas.DataFrame, optional
        A previously computed :func:`compute_obs_profile` result to draw
        instead of recomputing it (handy when switching colour or axis
        settings on a large dataset).

    Returns
    -------
    fig, axes, profile : the figure, the (1, n_regions) array of axes, and the
        tidy DataFrame behind it.
    """
    if regions is None:
        regions = DEFAULT_REGIONS
    region_names = [r[0] for r in regions]
    labels = list(datasets.keys())

    if profile is None:
        profile = compute_obs_profile(
            datasets, var=var, stat=stat, regions=regions,
            pressure_var=pressure_var, lat_var=lat_var,
            pressure_bins=pressure_bins, min_count=min_count, err=err,
            l137=l137, l137_pressure_var=l137_pressure_var)

    det = _details_dict(details, labels)

    if colors is None:
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    if markers is None:
        markers = ['s', 'o', '^', 'D', 'v', 'P']
    if zero_line is None:
        zero_line = stat == 'mean'
    if xlabel is None:
        xlabel = '%s %s' % (stat, var)

    plt.style.use('default')
    n_cols = len(region_names)
    fig, axes = plt.subplots(1, n_cols, squeeze=False, sharey=True,
                             figsize=(figsize_x * n_cols + 1, figsize_y))

    for c, rname in enumerate(region_names):
        ax = axes[0, c]
        for i, label in enumerate(labels):
            sel = profile[(profile['dataset'] == label)
                          & (profile['region'] == rname)]
            if sel.empty:
                continue
            leg = '%s (%s)' % (label, det[label]) if det.get(label) else label
            ax.errorbar(sel['value'].values, sel['pressure'].values,
                        xerr=sel['err'].values,
                        color=colors[i % len(colors)],
                        marker=markers[i % len(markers)], ms=4, lw=1.2,
                        capsize=capsize, label=leg)
        if zero_line:
            ax.axvline(0, color='grey', lw=.8, ls='--')
        ax.set_yscale('log')
        ax.grid(alpha=.3)
        ax.set_title(rname, fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.invert_yaxis()
        if pressure_ticks is not None:
            ax.yaxis.set_major_locator(FixedLocator(pressure_ticks))
            ax.yaxis.set_major_formatter(
                FixedFormatter([('%g' % t) for t in pressure_ticks]))
            ax.yaxis.set_minor_locator(NullLocator())
        if c == 0:
            ax.set_ylabel('Pressure [hPa]', fontsize=9)
            ax.legend(fontsize=7)
        # Name the individual levels (radiance channels) on the right.
        if c == n_cols - 1 and point_labels:
            ax2 = ax.secondary_yaxis('right',
                                     functions=(lambda v: v, lambda v: v))
            pts = sorted(point_labels)
            ax2.yaxis.set_major_locator(FixedLocator(pts))
            ax2.yaxis.set_major_formatter(
                FixedFormatter([str(point_labels[p]) for p in pts]))
            ax2.yaxis.set_minor_locator(NullLocator())
            ax2.tick_params(labelsize=7)

    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig, axes, profile


def plot_spread_skill(datasets=None, layers=None, regions=None, n_bins=10,
                      depar_var='fg_depar', spread_var='eda_spread',
                      obserr_var='obs_error', spread_scale=1.0,
                      obs_error_mode='obs', sqrt=True, min_count=None,
                      pressure_var='pressure', lat_var='latitude',
                      table=None, details=None, legend_ratio=True,
                      colors=None, vmax=None, xlabel=None, ylabel=None,
                      title=None, figsize_x=3, figsize_y=3, add_legend=True,
                      binning='quantile', lat_bounds='closed', solid=None):
    """Reliability (spread-skill) diagram, one line per dataset.

    Grid of panels with one row per pressure layer and one column per latitude
    band. Each panel plots the binned ensemble spread (x) against the binned
    background error estimated from the departures (y), computed with
    :func:`compute_spread_skill`; the red dashed diagonal marks a perfectly
    reliable ensemble. Points above it mean too little spread.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}, optional
        Flat observation datasets with departure, spread and observation error
        (:func:`odb_to_dataset` with ``columns=RELIABILITY_ODB_COLUMNS``).
        Not needed when ``table`` is given.
    table : pandas.DataFrame, optional
        A previously computed :func:`compute_spread_skill` result to draw
        instead of recomputing it. ``layers``/``regions`` then only select and
        order what is drawn (by default everything in the table).
    details : dict {label: str} or list, optional
        Extra description per dataset, appended to its legend entry.
    legend_ratio : bool
        Add the whole-layer spread/skill ratio to each legend entry.
    vmax : float, list or dict, optional
        Upper limit of both axes: a single value, one per region (list, in
        column order) or ``{region: value}``. Defaults to the largest value in
        the panel plus a 5% margin.
    colors : list of colours, optional
        One colour per dataset, in order (cycled); default: the matplotlib cycle.
    solid : list of dataset labels, optional
        Datasets drawn like the first one (solid line with markers, full
        opacity) instead of dashed and lighter, e.g. to highlight the fair mode
        ``'control+EnsVar+ObsUnc'`` of :data:`RELIABILITY_MODES`. Default
        ``None``: only the first dataset is solid.
    xlabel, ylabel : str, optional
        Axis labels. The y label gets the layer bounds appended on a new line.

    All remaining parameters are passed to :func:`compute_spread_skill`.

    Returns
    -------
    fig, axes, table : the figure, the (n_layers, n_regions) array of axes,
        and the tidy DataFrame behind it.
    """
    if table is None:
        if datasets is None:
            raise ValueError("either datasets or table must be given")
        table = compute_spread_skill(
            datasets, layers=layers, regions=regions, n_bins=n_bins,
            depar_var=depar_var, spread_var=spread_var,
            obserr_var=obserr_var, spread_scale=spread_scale,
            obs_error_mode=obs_error_mode, sqrt=sqrt, min_count=min_count,
            pressure_var=pressure_var, lat_var=lat_var,
            binning=binning, lat_bounds=lat_bounds)

    labels = (list(datasets.keys()) if datasets is not None
              else list(dict.fromkeys(table['dataset'])))
    region_names = ([r[0] for r in regions] if regions is not None
                    else list(dict.fromkeys(table['region'])))
    if layers is not None:
        layers = _normalise_level_ranges(layers)
    else:
        layers = sorted(set(zip(table['p_lo'], table['p_hi'])))
    det = _details_dict(details, labels)
    solid_labels = set() if solid is None else set(solid)

    if colors is None:
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    if isinstance(vmax, dict):
        vmaxs = vmax
    elif np.ndim(vmax) == 1:
        vmaxs = dict(zip(region_names, vmax))
    else:
        vmaxs = {r: vmax for r in region_names}
    if xlabel is None:
        xlabel = (spread_var + ('$^*$' if spread_scale != 1.0 else '')
                  + ('' if sqrt else '$^2$'))
    if ylabel is None:
        if obs_error_mode is None or obserr_var is None:
            ylabel = 'mean(%s$^2$)%s' % (depar_var,
                                         '$^{1/2}$' if sqrt else '')
        else:
            ylabel = 'mean(%s$^2$ - %s$^2$)%s' % (
                depar_var, obserr_var, '$^{1/2}$' if sqrt else '')

    plt.style.use('default')
    n_rows, n_cols = len(layers), len(region_names)
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False,
                             figsize=(figsize_x * n_cols, figsize_y * n_rows))

    for r, (p_lo, p_hi) in enumerate(layers):
        for c, rname in enumerate(region_names):
            ax = axes[r, c]
            panel = table[(table['region'] == rname)
                          & np.isclose(table['p_lo'], p_lo)
                          & np.isclose(table['p_hi'], p_hi)]
            top = 0.
            n_samp = None
            for i, label in enumerate(labels):
                sel = panel[panel['dataset'] == label].sort_values('bin')
                if sel.empty:
                    continue
                if n_samp is None:
                    n_samp = int(sel['n_layer'].iloc[0])
                leg = ('%s (%s)' % (label, det[label]) if det.get(label)
                       else str(label))
                if legend_ratio:
                    leg += ', s/e=%.2f' % sel['ratio'].iloc[0]
                # First dataset (and those in ``solid``) solid, the others
                # dashed and lighter, so a reference experiment stands out.
                style, alpha = (('o-', 1.) if i == 0 or label in solid_labels
                                else ('.--', .7))
                ax.plot(sel['spread'], sel['skill'], style, alpha=alpha,
                        color=colors[i % len(colors)], label=leg)
                top = max(top, sel['spread'].max(), sel['skill'].max())

            # A small margin so the largest bin is not drawn on the frame.
            lim = vmaxs.get(rname) or 1.05 * top or 1.
            ax.plot([0, lim], [0, lim], 'r--', lw=1)
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ax.set_aspect('equal', adjustable='box')
            ax.grid(alpha=.3)
            if n_samp is not None:
                if add_legend:
                    ax.legend(fontsize=7)
            ax.set_title(r'%s, n$_{samp.}$: %s'
                         % (rname, n_samp if n_samp is not None else 0),
                         fontsize=10)
            if r == n_rows - 1:
                ax.set_xlabel(xlabel, fontsize=9)
            if c == 0:
                ax.set_ylabel('%s\n%g-%g hPa' % (ylabel, p_lo, p_hi),
                              fontsize=9)

    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig, axes, table


#: Default look of the columns of a :func:`layer_stats` table drawn by
#: :func:`plot_layer_profiles`: label and line style per column name.
LAYER_PROFILE_STYLES = {
    'std_ob_pct': dict(label='std(o - b)', color='tab:red', ls='-',
                       marker='o', ms=3),
    'std_oa_pct': dict(label='std(o - a)', color='tab:blue', ls='--',
                       marker='s', ms=3),
    'rms_final_obs_error_pct': dict(label='obs error (final)', color='k',
                                    ls=':', lw=1.6),
    'rms_fg_error_pct': dict(label='background error', color='grey', ls='-.',
                             lw=1.6),
}


def plot_layer_profiles(stats, columns=None, obs_name=None, xlabel=None,
                        xscale='log', layer_columns=('p_top', 'p_bottom'),
                        mid_column='p_mid', reduction='reduction',
                        reduction_label='reduction 1 - std(o - a) / std(o - b)',
                        reduction_xlabel='% of std(o - b)',
                        pressure_ticks=None, title=None):
    """Observation statistics per layer against pressure, one panel per experiment.

    Draws the output of :func:`layer_stats` (one table per experiment; layers
    of observations such as MLS, or single levels).

    Parameters
    ----------
    stats : dict {label: pandas.DataFrame}
        :func:`layer_stats` output for each experiment.
    columns : sequence of str or dict {column: dict}, optional
        The columns to draw as lines, in each experiment panel. A dict gives
        the line style per column (``label`` for the legend plus any
        :meth:`matplotlib.axes.Axes.plot` keyword). Default: those of
        :data:`LAYER_PROFILE_STYLES` that are in the tables (the MLS fit
        statistics in per cent of the mean observation: ``std_ob_pct``,
        ``std_oa_pct``, ``rms_final_obs_error_pct``, ``rms_fg_error_pct``).
        Columns without a style get the matplotlib colour cycle.
    obs_name : str, optional
        Name of the observations in the panel titles, e.g. ``'MLS PWC'``.
    xlabel : str, optional
        Default ``'value'``.
    xscale : {'log', 'linear'}
        Scale of the x axis of the experiment panels (default log; the values
        have to be positive).
    layer_columns : (str, str)
        The layer top and bottom columns; they set the range of the pressure
        axis. With a missing column the range of ``mid_column`` is used.
    mid_column : str
        Column of the layer pressure drawn on the y axis.
    reduction : str or None
        Column of an extra last panel comparing all experiments, in per cent
        (e.g. ``'reduction'`` = 1 - std(O-A)/std(O-B) from
        ``layer_stats(..., reduction=('std_oa', 'std_ob'))``); None or a missing
        column: no such panel. The legend gives the number of used observations
        (column ``n_used``) if there is one.
    reduction_label, reduction_xlabel : str
        Title and x label of that panel.
    pressure_ticks : sequence of float, optional
        Ticks [hPa] of the log pressure axis; default 1, 2, 5 x 10^k.
    title : str, optional
        Figure title.

    Returns
    -------
    fig, axes : the figure and the array of axes (experiments, then the
        reduction panel).
    """
    labels = list(stats)
    n = len(labels)
    first = stats[labels[0]]
    if columns is None:
        columns = [c for c in LAYER_PROFILE_STYLES if c in first.columns]
        if not columns:
            raise ValueError('none of the default columns '
                             f'{list(LAYER_PROFILE_STYLES)} is in the tables; '
                             'give columns=...')
    if not isinstance(columns, dict):
        columns = {c: {} for c in columns}
    cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    styles = {}
    for i, (c, style) in enumerate(columns.items()):
        merged = dict(LAYER_PROFILE_STYLES.get(c, {'color': cycle[i % len(cycle)],
                                                    'marker': 'o', 'ms': 3}))
        merged.update(style)
        merged.setdefault('label', c)
        styles[c] = merged
    with_reduction = (reduction is not None
                      and all(reduction in stats[k].columns for k in labels))
    ncols = n + int(with_reduction)
    fig, axes = plt.subplots(1, ncols, sharey=True, figsize=(4.3 * ncols, 6.2),
                             gridspec_kw={'width_ratios': [1] * n
                                          + [0.85] * int(with_reduction)},
                             layout='constrained', squeeze=False)
    axes = axes[0]
    for ax in axes[1:n]:
        ax.sharex(axes[0])
    for ax, k in zip(axes[:n], labels):
        s = stats[k]
        for c, style in styles.items():
            ax.plot(s[c], s[mid_column], **style)
        ax.set_xscale(xscale)
        ax.set_title(f'{obs_name}, {k}' if obs_name else k, fontsize=10)
        ax.set_xlabel(xlabel or 'value')
        ax.grid(True, which='both', alpha=0.3)
    axes[0].legend(loc='lower right', fontsize=8)
    axes[0].set_ylabel('layer pressure (hPa)')
    top, bottom = layer_columns
    if all(c in stats[k].columns for k in labels for c in layer_columns):
        pmin = min(float(stats[k][top].min()) for k in labels)
        pmax = max(float(stats[k][bottom].max()) for k in labels)
    else:
        pmin = min(float(stats[k][mid_column].min()) for k in labels)
        pmax = max(float(stats[k][mid_column].max()) for k in labels)
    _log_pressure_axis(axes[0], 0.9 * pmin, 1.1 * pmax, ticks=pressure_ticks)

    if with_reduction:
        ax = axes[-1]
        colors = _label_colors(labels)
        for k in labels:
            s = stats[k]
            leg = (f"{k} (n used {int(s['n_used'].sum())})" if 'n_used' in s
                   else k)
            ax.plot(100.0 * s[reduction], s[mid_column], color=colors[k],
                    marker='o', ms=3, label=leg)
        ax.axvline(0, color='k', lw=0.8)
        ax.set_title(reduction_label, fontsize=10)
        ax.set_xlabel(reduction_xlabel)
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)
    if title:
        fig.suptitle(title)
    return fig, axes


def plot_rms_profile(incs, inc_var='inc', bg_var='fg', levels=None,
                     level_dim='pressure', relative=True, pmin=None, pmax=None,
                     pressure_ticks=None, xlabel=None, xscale='log',
                     title=None):
    """Global RMS of an increment (or difference) against pressure.

    One line per experiment of the area-weighted (cos latitude) RMS of
    ``inc_var`` at every level, from :func:`increment_summary`: in per cent
    of the area-weighted mean of ``bg_var`` (``relative=True``) or in the units
    of ``inc_var``.

    Parameters
    ----------
    incs : dict {label: xarray.Dataset}
        Datasets with ``inc_var`` (and ``bg_var``) on ``(level_dim, latitude,
        longitude)``, e.g. from :func:`increment_on_pressure`. Every level
        inside ``pmin``-``pmax`` is used (or the ``levels`` given).
    inc_var, bg_var : str
        The increment or difference variable and the reference it is compared
        with. ``bg_var=None`` is allowed with ``relative=False``.
    levels : sequence of float or str, optional
        Levels (values of ``level_dim``) or the name of a level set of
        :func:`get_levels`; each must be in every dataset. Default: all levels
        of each dataset inside the range.
    level_dim : str
        Vertical coordinate of the datasets, a pressure in hPa.
    relative : bool
        RMS in per cent of the mean ``bg_var`` (default) or as it is.
    pmin, pmax : float, optional
        Pressure range [hPa]; ``pmin`` is at the top of the log axis. Default
        the range of the levels, widened by 10%.
    pressure_ticks : sequence of float, optional
        Ticks [hPa] of the pressure axis; default 1, 2, 5 x 10^k.
    xlabel : str, optional
        Default names the quantity and its units.
    xscale : {'log', 'linear'}
    title : str, optional

    Levels where the RMS is exactly zero cannot be drawn on a log x axis and
    are left out (a note gives the highest such pressure).

    Returns
    -------
    fig, ax, summary : the figure, the axes and the :func:`increment_summary`
        table of all experiments (without ``rms_pct`` and ``mean_bg`` if
        ``bg_var`` is None).
    """
    if relative and bg_var is None:
        raise ValueError('relative=True needs bg_var')
    colors = _label_colors(list(incs))
    fig, ax = plt.subplots(figsize=(5.6, 6.0), layout='constrained')
    zero_above, tables = 0.0, []
    key = 'rms_pct' if relative else 'rms_inc'
    for k, ds in incs.items():
        if levels is None:
            lev = ds[level_dim].values
            keep = np.ones(lev.shape, dtype=bool)
            if pmin is not None:
                keep &= lev >= pmin
            if pmax is not None:
                keep &= lev <= pmax
            lev = lev[keep]
        else:
            lev = levels
        s = increment_summary({k: ds}, levels=lev, inc_var=inc_var,
                              bg_var=bg_var or inc_var, level_dim=level_dim)
        if bg_var is None:
            s = s.drop(columns=['mean_bg', 'rms_pct'])
        tables.append(s)
        vals = s[key].where(s[key] > 0) if xscale == 'log' else s[key]
        zero = s['pressure'][s[key] == 0]
        if xscale == 'log' and len(zero):
            zero_above = max(zero_above, float(zero.max()))
        ax.plot(vals, s['pressure'], color=colors[k], marker='o', ms=3, label=k)
    summary = pd.concat(tables, ignore_index=True)
    summary.attrs['units'] = tables[0].attrs.get('units')
    ax.set_xscale(xscale)
    pressures = summary['pressure']
    _log_pressure_axis(ax, pmin if pmin is not None else 0.9 * pressures.min(),
                       pmax if pmax is not None else 1.1 * pressures.max(),
                       ticks=pressure_ticks)
    if xlabel is None:
        units = summary.attrs['units']
        xlabel = (f'RMS {inc_var}, % of mean {bg_var} (cos-lat weighted)' if relative
                  else f'RMS {inc_var}' + (f' [{units}]' if units else '')
                  + ' (cos-lat weighted)')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('pressure (hPa)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(loc='best', fontsize=9)
    if zero_above:
        ax.text(0.02, 0.02, f'exactly zero (not drawn)\nat {zero_above:.3g} hPa and above',
                transform=ax.transAxes, fontsize=8, va='bottom')
    ax.set_title(title or f'Global RMS {inc_var}', fontsize=10)
    return fig, ax, summary
