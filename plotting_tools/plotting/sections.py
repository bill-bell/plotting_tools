"""Section figures: latitude-time (Hovmoller) diagrams and latitude-level
sections.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import (MaxNLocator, ScalarFormatter)
from matplotlib.colors import BoundaryNorm

from ..stats import (select_member, zonal_mean, compute_obs_hovmoller,
                     common_times, zonal_time_mean, select_pressure_range,
                     stratopause as _stratopause)
from ._common import (_nondegenerate, _details_dict, _diff_pairs,
                      _compute_diff, _diff_label, _nice_ceil)
from .axes import (add_secondary_pl, add_secondary_hl, add_secondary_ml,
                   set_primary_pl, _log_pressure_axis)

__all__ = [
    'plot_hovmoller',
    'plot_hovmoller_members',
    'plot_obs_hovmoller',
    'plot_latitude_section',
]


def plot_hovmoller(fields, number=0, diff=True, cmap='viridis', diff_cmap='RdBu_r',
                   vmin=None, vmax=None, diff_lim=None, label=None,
                   figsize=None, title=None):
    """Latitude-time pcolormesh of the zonal-mean field, one row per dataset.

    ``fields`` is a dict ``{label: DataArray}`` with dims
    ``([number,] time, latitude, longitude)`` (order preserved); ensemble
    member ``number`` (default 0) is plotted. Panels share colour limits. With ``diff=True`` and
    exactly two datasets an extra row shows second minus first, with a
    symmetric colour scale (``diff_lim`` or 99th percentile of |diff|).
    Returns ``(fig, axes)``.
    """
    fields = {k: select_member(v, number) for k, v in fields.items()}
    zm = {k: zonal_mean(v) for k, v in fields.items()}
    labels = list(zm)
    do_diff = diff and len(labels) == 2
    if do_diff:
        a, b = zm[labels[0]], zm[labels[1]]
        dz = (b - a.reindex_like(b)).dropna('time', how='all')
    nrows = len(labels) + int(do_diff)
    fig, axes = plt.subplots(nrows, 1, sharex=True, squeeze=False,
                             figsize=figsize or (10, 3 * nrows))
    axes = axes[:, 0]

    allvals = np.concatenate([v.values.ravel() for v in zm.values()])
    vmin = np.nanmin(allvals) if vmin is None else vmin
    vmax = np.nanmax(allvals) if vmax is None else vmax
    units = next(iter(fields.values())).attrs.get('units', '')
    label = label or f"{next(iter(fields.values())).attrs.get('long_name', '')} [{units}]"

    for ax, lab in zip(axes, labels):
        pc = ax.pcolormesh(zm[lab]['time'], zm[lab]['latitude'], zm[lab].T,
                           cmap=cmap, vmin=vmin, vmax=vmax, shading='nearest')
        ax.set_title(lab)
        ax.set_ylabel('Latitude [deg N]')
        fig.colorbar(pc, ax=ax, label=label, pad=0.02)

    if do_diff:
        lim = diff_lim or float(np.nanpercentile(np.abs(dz.values), 99))
        ax = axes[-1]
        pc = ax.pcolormesh(dz['time'], dz['latitude'], dz.T, cmap=diff_cmap,
                           vmin=-lim, vmax=lim, shading='nearest')
        ax.set_title(f'{labels[1]} - {labels[0]}')
        ax.set_ylabel('Latitude [deg N]')
        fig.colorbar(pc, ax=ax, label=f'difference [{units}]', pad=0.02)

    for ax in axes:
        ax.set_yticks([-90, -60, -30, 0, 30, 60, 90])
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(
        axes[-1].xaxis.get_major_locator()))
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, axes


def plot_hovmoller_members(da, numbers=None, ncols=2, cmap='viridis',
                           vmin=None, vmax=None, spread=True, title=None,
                           figsize=None):
    """Latitude-time pcolormesh of the zonal-mean field for each ensemble
    member of one ``DataArray`` (dims ``number, time, latitude, longitude``),
    on a common colour scale. With ``spread=True`` an extra panel shows the
    ensemble standard deviation over the selected members (when > 1).
    Returns ``(fig, axes)``.
    """
    zm = zonal_mean(da)
    if numbers is None:
        numbers = zm['number'].values.tolist()
    zm = zm.sel(number=numbers)
    vmin = float(zm.min()) if vmin is None else vmin
    vmax = float(zm.max()) if vmax is None else vmax
    units = da.attrs.get('units', '')
    label = f'[{units}]'

    panels = [(f'member {n}', zm.sel(number=n), dict(cmap=cmap, vmin=vmin, vmax=vmax))
              for n in numbers]
    show_spread = spread and len(numbers) > 1
    if show_spread:
        sd = zm.std('number')
        panels.append(('ensemble std', sd, dict(cmap='magma', vmin=0, vmax=float(sd.quantile(0.99)))))

    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False,
                             figsize=figsize or (6 * ncols, 2.6 * nrows))
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    for ax, (lab, z, kw) in zip(axes.ravel(), panels):
        pc = ax.pcolormesh(z['time'], z['latitude'], z.T, shading='nearest', **kw)
        ax.set_title(lab)
        ax.set_yticks([-90, -60, -30, 0, 30, 60, 90])
        fig.colorbar(pc, ax=ax, pad=0.02,
                     label=label)
    for ax in axes[:, 0]:
        ax.set_ylabel('Latitude [deg N]')
    for ax in axes.ravel():
        ax.tick_params(axis='x', labelrotation=45)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, axes


def plot_obs_hovmoller(datasets, var='obsvalue', lat_bin=10., time_freq='1D',
                       stat='mean', diff=True, cmap='viridis',
                       diff_cmap='RdBu_r', symmetric=False, vlim=None,
                       label=None, figsize=None, title=None,
                       level_var='pressure', level_fmt='{:g} hPa'):
    """Latitude-time pcolormesh of binned observation values, one row per
    layer (``level_var``, formatted with ``level_fmt``) and one column per dataset (``{label: obs Dataset}``).

    Colour limits are shared per layer across datasets (symmetric about zero
    if ``symmetric=True``, e.g. for departures; ``vlim`` overrides with a
    fixed value or ``(vmin, vmax)``). With ``diff=True`` and exactly two
    datasets an extra column shows second minus first. Bins without
    observations are left blank. Returns ``(fig, axes)``.
    """
    labels = list(datasets)
    hov = {k: compute_obs_hovmoller(d, var, lat_bin, time_freq, stat,
                               level_var=level_var)
           for k, d in datasets.items()}
    layers = np.unique(np.concatenate([h[level_var].values for h in hov.values()]))
    do_diff = diff and len(labels) == 2
    ncols = len(labels) + int(do_diff)
    fig, axes = plt.subplots(len(layers), ncols, sharex=True, sharey=True,
                             squeeze=False,
                             figsize=figsize or (5 * ncols, 2.3 * len(layers)))
    label = label or var

    for i, p in enumerate(layers):
        lev = level_fmt.format(p)
        panels = {k: h.sel({level_var: p}) for k, h in hov.items()
                  if p in h[level_var]}
        vals = np.concatenate([v.values.ravel() for v in panels.values()])
        if vlim is not None:
            vmin, vmax = (-vlim, vlim) if np.isscalar(vlim) else vlim
        elif symmetric:
            vmax = float(np.nanpercentile(np.abs(vals), 99)); vmin = -vmax
        else:
            vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
        for j, k in enumerate(labels):
            ax = axes[i, j]
            if k in panels:
                pc = ax.pcolormesh(panels[k]['time'], panels[k]['latitude'],
                                   panels[k].T, cmap=cmap, vmin=vmin, vmax=vmax,
                                   shading='nearest')
                fig.colorbar(pc, ax=ax, pad=0.02)
            ax.set_title(f'{k}, {lev}', fontsize=10)
        if do_diff:
            a, b = panels[labels[0]], panels[labels[1]]
            d = b - a
            lim = float(np.nanpercentile(np.abs(d.values), 99))
            ax = axes[i, -1]
            pc = ax.pcolormesh(d['time'], d['latitude'], d.T, cmap=diff_cmap,
                               vmin=-lim, vmax=lim, shading='nearest')
            fig.colorbar(pc, ax=ax, pad=0.02)
            ax.set_title(f'{labels[1]} - {labels[0]}, {lev}', fontsize=10)
        axes[i, 0].set_ylabel('Latitude [deg N]')
    for ax in axes[-1]:
        ax.tick_params(axis='x', labelrotation=45)
    fig.suptitle(title or f'{stat} {label} ({lat_bin:g} deg lat bins, {time_freq})')
    fig.tight_layout()
    return fig, axes


#: The vertical dimension of a section per ``ytype``.
_SECTION_LEVEL_DIMS = {'ml': 'hybrid', 'pl': 'pressure'}


def _section_zonal_means(datasets, var, level_dim, date, period, level_range,
                         relative_to, contour_var):
    """Zonal means of one section variable (and optional companions) per dataset.

    With ``period`` the means are also over the times common to all datasets
    inside that period (latitude ascending); otherwise the time nearest to
    ``date`` is used.

    Returns ``(zm, contours, actual)``: the dicts of DataArrays
    ``(level, latitude)`` per label for ``var`` (already in per cent of
    ``relative_to`` if given) and for ``contour_var`` (``{}`` without), and the
    time used: a ``Timestamp``, the array of the averaged times with
    ``period``, or ``None`` without a time dimension.
    """
    first = datasets[next(iter(datasets))]
    has_time = 'time' in first[var].dims
    times = None
    if has_time and period is not None:
        times = common_times([d[var] for d in datasets.values()
                              if 'time' in d[var].dims], period)
        if not times.size:
            raise ValueError(f'no time common to all datasets in period {period}')
    elif has_time and date is None:
        date = first['time'].values[0]
    elif has_time:
        date = np.datetime64(pd.Timestamp(date))

    def zonal(d, name):
        z = d[name]
        if times is not None:
            z = zonal_time_mean(z, times=times)
        else:
            if has_time:
                z = z.sel(time=date, method='nearest')
            z = z.mean('longitude')
        if level_range is not None:
            lev = z[level_dim].values
            z = z.isel({level_dim: np.flatnonzero((lev >= min(level_range))
                                                  & (lev <= max(level_range)))})
        return z

    zm, contours = {}, {}
    for k, d in datasets.items():
        z = zonal(d, var)
        if relative_to is not None:
            ref = zonal(d, relative_to)
            z = (100.0 * z / ref.where(ref != 0)).rename(var)
            z.attrs['units'] = '%'
            z.attrs['long_name'] = f'{var} in % of zonal-mean {relative_to}'
        zm[k] = z
        if contour_var is not None:
            contours[k] = zonal(d, contour_var)
    if times is not None:
        actual = times
    else:
        actual = (pd.Timestamp(zm[next(iter(zm))]['time'].values) if has_time
                  else None)
    return zm, contours, actual


def _section_title(var, actual):
    """Default suptitle: the variable and the date or the averaged period."""
    if actual is None:
        return f'Zonal-mean {var}'
    if isinstance(actual, np.ndarray):
        t0, t1 = pd.Timestamp(actual[0]), pd.Timestamp(actual[-1])
        return (f'Zonal-mean {var}, mean over {len(actual)} times '
                f'({t0:%Y-%m-%d} to {t1:%Y-%m-%d})')
    return f'Zonal-mean {var}, {actual:%Y-%m-%d %H:%M}'


def _diff_limit(diffs, level_dim, diff_pct, diff_percentile, diff_p_range,
                diff_round, l137):
    """Symmetric limit of the difference panels.

    The values are those of all differences, inside ``diff_p_range`` [hPa] if
    given. The limit is their ``diff_percentile``-th percentile (default the
    maximum, or the 98th percentile with ``diff_pct``), rounded up to a
    multiple of ``diff_round``.
    """
    arrays = []
    for _, _, d in diffs.values():
        if diff_p_range is not None:
            d = select_pressure_range(d, diff_p_range, l137, level_dim)
        arrays.append(np.abs(d.values).ravel())
    vals = np.concatenate(arrays)
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        return float('nan')
    if diff_percentile is None:
        diff_percentile = 98 if diff_pct else 100
    lim = float(np.percentile(vals, diff_percentile))
    if diff_round:
        lim = float(np.ceil(lim / diff_round) * diff_round)
    return lim


def _section_limits(zm, vmin, vmax, symmetric, percentile, scale_range,
                    level_dim):
    """Colour limits of the dataset panels (explicit values win)."""
    if vmin is not None and vmax is not None:
        return _nondegenerate(vmin, vmax)
    vals = []
    for z in zm.values():
        if scale_range is not None:
            lev = z[level_dim]
            z = z.where((lev >= min(scale_range)) & (lev <= max(scale_range)))
        vals.append(z.values.ravel())
    vals = np.concatenate(vals)
    vals = vals[np.isfinite(vals)]
    if symmetric:
        if vmax is None:
            vmax = _nice_ceil(np.percentile(np.abs(vals), percentile)) if vals.size else 1.0
        if vmin is None:
            vmin = -vmax
    else:
        vmin = (float(vals.min()) if vals.size else 0.0) if vmin is None else vmin
        vmax = (float(vals.max()) if vals.size else 1.0) if vmax is None else vmax
    return _nondegenerate(vmin, vmax)


def _section_kwargs(cmap, vmin, vmax, n_levels, kind):
    """Colour keywords for ``pcolormesh`` or ``contourf`` and the extend mode."""
    if kind == 'contourf':
        return dict(cmap=cmap, levels=np.linspace(vmin, vmax, n_levels or 21),
                    extend='both')
    if n_levels:
        cmap_d = plt.get_cmap(cmap, n_levels + 1)
        return dict(cmap=cmap_d, norm=BoundaryNorm(
            np.linspace(vmin, vmax, n_levels), cmap_d.N, extend='both'))
    return dict(cmap=cmap, vmin=vmin, vmax=vmax)


def _draw_section(ax, z, level_dim, kind, kw):
    """Draw one latitude-level panel; ``z`` is ``(level, latitude)``."""
    if kind == 'contourf':
        return ax.contourf(z['latitude'], z[level_dim], z, **kw)
    return ax.pcolormesh(z['latitude'], z[level_dim], z, shading='nearest', **kw)


def plot_latitude_section(datasets, var='o3', ytype='ml', date=None, period=None,
                          diff=True, diff_pair=None, reference=None,
                          diff_abs=False, diff_pct=False,
                          diff_pct_min_ref=None, relative_to=None,
                          contour_var=None, contour_levels=None,
                          contour_step=None, stratopause=None,
                          kind='pcolormesh', cmap='viridis', cmap_diff='RdBu_r',
                          symmetric=False, percentile=95, scale_range=None,
                          vmin=None, vmax=None, vmin_diff=None, vmax_diff=None,
                          diff_percentile=None, diff_p_range=None,
                          diff_round=None, n_levels=None, n_levels_diff=11,
                          colorbar='panel', details=None, pressure_ticks=None,
                          height_ticks=None, left_axis='level',
                          right_axis='auto', l137=None, level_range=None,
                          label=None, figsize=None, title=None,
                          return_data=False):
    """Zonal-mean field: level (y) vs latitude (x), on a date or averaged
    over a period.

    One column per dataset, followed by one column per difference. The y axis
    is the model level (``ytype='ml'``, with a pressure or height scale on
    the right, or labelled in pressure) or the pressure on a log axis
    (``ytype='pl'``, e.g. increments from :func:`increment_on_pressure`). The
    difference options work as in :func:`plot_level_timeseries`.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}
        ``var`` with dims ``([time,] level, latitude, longitude)`` where level is
        ``hybrid`` (``ytype='ml'``, e.g. from :func:`grib_ml_to_dataset`) or
        ``pressure`` [hPa] (``ytype='pl'``). Order preserved.
    var : str
        Variable to plot.
    ytype : {'ml', 'pl'}
        Vertical axis: model level or pressure.
    date : optional
        Anything :class:`pandas.Timestamp` accepts; the nearest time step of
        each dataset is used (only for datasets with a ``time`` dimension).
        Defaults to the first time of the first dataset. Not used with
        ``period``.
    period : (start, end), optional
        Average over time instead: the times inside the half-open interval
        ``[start, end)`` that exist in every dataset (see
        :func:`common_times`), so all panels and differences use the same
        analyses. Bounds are anything :class:`pandas.Timestamp` accepts, or
        ``None`` for no bound (``(None, None)`` = all common times).
    diff : bool
        If True, add difference column(s) after the dataset columns.
    diff_pair : (label_a, label_b) or list of such pairs, optional
        Which datasets to difference (a - b). A list of pairs, e.g.
        ``[('a', 'b'), ('a', 'c')]``, gives one difference column each.
        Defaults to ``reference`` if given, else to the first two datasets
        (first minus second).
    reference : str, optional
        Label of a reference dataset: without ``diff_pair`` every other
        dataset minus the reference gets a difference column.
    diff_abs, diff_pct, diff_pct_min_ref
        As in :func:`plot_level_timeseries`.
    relative_to : str, optional
        Another variable of the datasets, e.g. ``'fg'``: the panels show the
        zonal mean of ``var`` in per cent of the zonal mean of this variable
        (an increment in % of the zonal-mean background).
    contour_var : str, optional
        Variable whose zonal mean is added as grey contours on the dataset
        panels (e.g. the background ``'fg'``).
    contour_levels : sequence of float, optional
        Levels of these contours (those outside the data range are dropped);
        default chosen by matplotlib.
    contour_step : float, optional
        Contour every multiple of this step (e.g. 10 K) instead of
        ``contour_levels``; the contoured field is ``contour_var`` or, without
        it, the plotted field itself.
    stratopause : bool or (p1, p2), optional
        Draw the level of the warmest point (:func:`stratopause`, searched in
        the pressure range, default 0.1-20 hPa when True) of each column: on
        the dataset panels, and on the difference panels for both datasets
        (``a`` solid, ``b`` dashed). Not with ``relative_to``.
    kind : {'pcolormesh', 'contourf'}
        Cells or filled contours (``n_levels`` of them, default 21).
    cmap, cmap_diff : str
        Colormaps for the dataset and the difference panels.
    symmetric : bool
        Dataset colour scale symmetric about zero (increments): ``vmax`` is
        the ``percentile`` of the absolute values rounded up to 1, 1.5, 2, 2.5,
        3, 4, 5, 6, 8 x 10^k, ``vmin = -vmax``.
    percentile : float
        See ``symmetric``.
    scale_range : (min, max), optional
        Restrict the values that set the automatic colour limits to this range
        of the level axis (``hybrid`` or ``pressure`` as plotted).
    vmin, vmax : float, optional
        Colour limits of the dataset panels (shared); default data min/max, or
        see ``symmetric``.
    vmin_diff, vmax_diff : float, optional
        Colour limits of the difference panels, shared by all of them.
        Default symmetric about zero, ``+/- max|diff|`` (98th percentile
        with ``diff_pct``); only ``vmax_diff`` keeps it symmetric.
    diff_percentile : float, optional
        Set the automatic difference limit to this percentile of the absolute
        differences instead of their maximum (e.g. 99).
    diff_p_range : (p1, p2), optional
        Use only the levels inside this pressure range [hPa] for the automatic
        difference limit, e.g. ``(1, 100)`` so that large mesospheric
        differences do not wash out the stratosphere.
    diff_round : float, optional
        Round the automatic difference limit up to a multiple of this.
    n_levels, n_levels_diff : int or None
        Number of discrete colour levels (edges) for the dataset and the
        difference panels; ``None`` gives a continuous colormap.
    colorbar : {'panel', 'shared'}
        One horizontal colour bar per panel, or one vertical colour bar for all
        dataset panels (the difference panels keep their own).
    details : dict {label: str} or list, optional
        Extra description per dataset, on a second line of the panel title.
    pressure_ticks : list, optional
        ``'ml'``: ticks [hPa] of the pressure axis (left with
        ``left_axis='pressure'``, else the right axis of the last panel).
        ``'pl'``: ticks [hPa] of the log axis (default 1, 2, 5 x 10^k
        inside the range).
    height_ticks : list, optional
        Ticks [km] of the height axis (``right_axis='height'``).
    left_axis : {'level', 'pressure'}
        ``ytype='ml'`` only: label the left axis with the model level, or with
        the pressure (the levels stay evenly spaced).
    right_axis : {'auto', 'pressure', 'height', 'level', None}
        ``ytype='ml'`` only: secondary axis on the right of the last panel.
        ``'auto'`` is pressure beside model levels and height beside pressure
        labels.
    l137 : pandas.DataFrame, optional
        L137 table (:func:`load_l137`) for the pressure of model levels;
        loaded on demand.
    level_range : (min, max), optional
        Inclusive range of the level axis to show (model levels or hPa).
    label : str, optional
        Colorbar label of the dataset panels; default ``'{var} [{units}]'``.
    figsize : tuple, optional
        Default ``(4.5 * n_columns, 4)``.
    title : str, optional
        Figure suptitle; default names the variable and date (or period).
    return_data : bool
        If True, also return ``data[name]``: the zonal-mean DataArray of each
        panel, keyed by dataset label and ``'<a>-<b>'`` for the differences,
        and with ``stratopause`` the Dataset ``'stratopause <label>'`` of
        each dataset (``level`` and ``pressure`` per latitude).

    Returns
    -------
    fig, axes (, data with ``return_data=True``)
    """
    if ytype not in _SECTION_LEVEL_DIMS:
        raise ValueError(f"ytype must be 'ml' or 'pl', got {ytype!r}")
    if kind not in ('pcolormesh', 'contourf'):
        raise ValueError(f"kind must be 'pcolormesh' or 'contourf', got {kind!r}")
    if colorbar not in ('panel', 'shared'):
        raise ValueError(f"colorbar must be 'panel' or 'shared', got {colorbar!r}")
    if left_axis not in ('level', 'pressure'):
        raise ValueError(f"left_axis must be 'level' or 'pressure', got {left_axis!r}")
    if right_axis not in ('auto', 'pressure', 'height', 'level', None):
        raise ValueError("right_axis must be 'auto', 'pressure', 'height', "
                         f"'level' or None, got {right_axis!r}")
    if contour_step is not None and contour_levels is not None:
        raise ValueError('give contour_step or contour_levels, not both')
    if stratopause and relative_to is not None:
        raise ValueError('stratopause cannot be used with relative_to')
    level_dim = _SECTION_LEVEL_DIMS[ytype]

    labels = list(datasets)
    first = datasets[labels[0]]
    if reference is not None:
        if reference not in labels:
            raise KeyError(f'reference {reference!r} not among {labels}')
        if diff_pair is None:
            diff_pair = [(k, reference) for k in labels if k != reference]
    zm, contours, actual = _section_zonal_means(
        datasets, var, level_dim, date, period, level_range, relative_to,
        contour_var)
    det = _details_dict(details, labels)
    units = '%' if relative_to is not None else first[var].attrs.get('units', '')
    if label is None:
        label = (f'{var} [% of zonal-mean {relative_to}]' if relative_to
                 else f'{var} [{units}]')

    strat = {}
    if stratopause:
        p_range = (0.1, 20) if stratopause is True else tuple(stratopause)
        strat = {k: _stratopause(z, p_range, l137, level_dim)
                 for k, z in zm.items()}

    # Difference panels, one per pair, on a shared symmetric colour scale.
    diffs = {}
    if diff:
        for a, b in _diff_pairs(diff_pair, labels):
            diffs[f'{a}-{b}'] = (a, b, _compute_diff(
                zm[a], zm[b], diff_abs=diff_abs, diff_pct=diff_pct,
                diff_pct_min_ref=diff_pct_min_ref))
    label_diff = _diff_label(diff_abs, diff_pct)
    if not diff_pct and units:
        label_diff = f'{label_diff} [{units}]'

    ncols = len(labels) + len(diffs)
    shared = colorbar == 'shared'
    fig, axes = plt.subplots(1, ncols, sharey=True, squeeze=False,
                             figsize=figsize or (4.5 * ncols, 4),
                             layout='constrained' if shared else None)
    axes = axes[0]

    vmin, vmax = _section_limits(zm, vmin, vmax, symmetric, percentile,
                                 scale_range, level_dim)
    kw_abs = _section_kwargs(cmap, vmin, vmax, n_levels, kind)

    pc = None
    for ax, k in zip(axes, labels):
        pc = _draw_section(ax, zm[k], level_dim, kind, kw_abs)
        if contour_var is not None or contour_step is not None:
            _draw_contours(ax, contours[k] if contour_var is not None else zm[k],
                           level_dim, contour_levels, contour_step)
        if stratopause:
            _draw_stratopause(ax, strat[k], ytype, 'halo', 'stratopause')
            ax.legend(loc='lower left', fontsize=8)
        ax.set_title(f'{k}\n{det[k]}' if det.get(k) else k)
        if not shared:
            cb = fig.colorbar(pc, ax=ax, label=label, orientation='horizontal',
                              pad=0.15,
                              extend='both' if n_levels or kind == 'contourf'
                              else 'neither')
            cb.formatter = ScalarFormatter(useMathText=True)
            cb.locator = MaxNLocator(4)
            cb.update_ticks()
    if shared:
        cb = fig.colorbar(pc, ax=list(axes[:len(labels)]), label=label, pad=0.02,
                          shrink=0.9)
        cb.locator = MaxNLocator(5)
        cb.update_ticks()

    if diffs:
        if vmax_diff is not None:
            d_vmax = vmax_diff
        else:
            d_vmax = _diff_limit(diffs, level_dim, diff_pct, diff_percentile,
                                 diff_p_range, diff_round, l137)
        d_vmin = vmin_diff if vmin_diff is not None else -d_vmax
        d_vmin, d_vmax = _nondegenerate(d_vmin, d_vmax)
        kw_diff = _section_kwargs(cmap_diff, d_vmin, d_vmax, n_levels_diff, kind)
        for ax, (name, (a, b, d)) in zip(axes[len(labels):], diffs.items()):
            pc = _draw_section(ax, d, level_dim, kind, kw_diff)
            if stratopause:
                _draw_stratopause(ax, strat[b], ytype, 'dashed', f'stratopause {b}')
                _draw_stratopause(ax, strat[a], ytype, 'solid', f'stratopause {a}')
                ax.legend(loc='lower left', fontsize=8, handlelength=3)
            if det.get(a) or det.get(b):
                ax.set_title(f'{a} - {b}\n{det.get(a, "")}-{det.get(b, "")}')
            else:
                ax.set_title(f'{a} - {b}')
            cb = fig.colorbar(pc, ax=ax, label=label_diff,
                              orientation='horizontal', pad=0.15,
                              extend='both')
            cb.locator = MaxNLocator(4)
            cb.update_ticks()

    for ax in axes:
        ax.set_xlabel('Latitude [deg N]')
        ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
        ax.set_xlim(-90, 90)
    _set_section_yaxis(axes, ytype, zm, level_range, pressure_ticks,
                       left_axis, right_axis, height_ticks, l137)
    fig.suptitle(title or _section_title(var, actual))
    if not shared:
        fig.tight_layout()

    if not return_data:
        return fig, axes
    data = dict(zm)
    for name, (_, _, d) in diffs.items():
        d = d.rename('diff')
        d.attrs['long_name'] = label_diff
        d.attrs['units'] = '%' if diff_pct else units
        data[name] = d
    for k, st in strat.items():
        data[f'stratopause {k}'] = st
    return fig, axes, data


def _draw_stratopause(ax, strat, ytype, style, label):
    """Stratopause line of ``strat`` (from :func:`stratopause`) on ``ax``:
    ``'halo'`` (black with a white outline), ``'solid'`` or ``'dashed'``."""
    y = strat['level' if ytype == 'ml' else 'pressure'].values
    x = strat['latitude'].values
    if style == 'halo':
        ax.plot(x, y, color='w', lw=2.2)
        ax.plot(x, y, color='k', lw=1.1, label=label)
    else:
        ax.plot(x, y, color='k', lw=1.2, ls='--' if style == 'dashed' else '-',
                label=label)


def _draw_contours(ax, z, level_dim, levels, step=None):
    """Grey labelled contours of ``z`` ``(level, latitude)`` on ``ax``, at
    ``levels`` or at every multiple of ``step``."""
    vals = z.values[np.isfinite(z.values)]
    if not vals.size:
        return
    if step is not None:
        levels = np.arange(np.ceil(vals.min() / step),
                           np.floor(vals.max() / step) + 1) * step
    if levels is not None:
        levels = np.asarray(levels, dtype=float)
        levels = levels[(levels >= vals.min()) & (levels <= vals.max())]
        if not levels.size:
            return
    cl = ax.contour(z['latitude'], z[level_dim], z, levels=levels,
                    colors='dimgrey', linewidths=0.7)
    ax.clabel(cl, fontsize=7, fmt='%g')


def _set_section_yaxis(axes, ytype, zm, level_range, pressure_ticks,
                       left_axis='level', right_axis='auto', height_ticks=None,
                       l137=None):
    """Label the vertical axis: model level (or pressure ticks at the model
    levels) with a pressure, height or level scale on the right, or log
    pressure."""
    if ytype == 'ml':
        axes[0].invert_yaxis()
        if left_axis == 'pressure':
            for ax in axes:
                ylabel = set_primary_pl(ax, l137, pressure_ticks=pressure_ticks)
            axes[0].set_ylabel(ylabel)
        else:
            axes[0].set_ylabel('model level')
        if right_axis == 'auto':
            right_axis = 'pressure' if left_axis == 'level' else 'height'
        if right_axis == 'pressure':
            add_secondary_pl(axes[-1], l137, pressure_ticks=pressure_ticks)
        elif right_axis == 'height':
            add_secondary_hl(axes[-1], l137, height_ticks=height_ticks)
        elif right_axis == 'level':
            add_secondary_ml(axes[-1])
        return
    if level_range is not None:
        pmin, pmax = min(level_range), max(level_range)
    else:
        allp = np.concatenate([z['pressure'].values for z in zm.values()])
        pmin, pmax = float(allp.min()), float(allp.max())
    for ax in axes:
        _log_pressure_axis(ax, pmin, pmax, ticks=pressure_ticks)
        ax.grid(True, axis='y', lw=0.4, ls=':')
    axes[0].set_ylabel('pressure (hPa)')
