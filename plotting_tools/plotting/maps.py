"""Map figures: any gridded field with observation tracks drawn on top."""

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from ..levels import get_levels
from ._common import _nice_ceil, _nondegenerate

__all__ = [
    'plot_track_map',
    'OBS_STYLES',
]

#: Largest number of map rows drawn when ``levels`` is not given.
_MAX_DEFAULT_ROWS = 12

#: Default styles of the observation categories (keys are boolean columns of
#: the observation frame; ``'all'`` is every selected row). The keys other than
#: ``label`` are passed to :meth:`matplotlib.axes.Axes.scatter`.
OBS_STYLES = {
    'used': dict(color='k', marker='o', s=2.5, linewidths=0, zorder=3,
                 label='used'),
    'rejected': dict(color='magenta', marker='x', s=6, linewidths=0.5,
                     zorder=4, label='rejected'),
    'all': dict(color='k', marker='o', s=3, linewidths=0, zorder=3,
                label='obs'),
}


def _coord_name(obj, candidates, what):
    for name in candidates:
        if name in obj.coords or name in obj.dims:
            return name
    raise KeyError(f'no {what} coordinate ({" / ".join(candidates)}) in the field')


def _obs_frame(obs):
    """The observations as a DataFrame (a flat ``obs`` Dataset is converted)."""
    if isinstance(obs, xr.Dataset):
        return obs.to_dataframe()
    if isinstance(obs, pd.DataFrame):
        return obs
    raise TypeError(f'observations must be a DataFrame or an xarray Dataset, '
                    f'got {type(obs).__name__}')


def _obs_lonlat(df):
    cols = {}
    for key, candidates in (('lon', ('lon', 'longitude')),
                            ('lat', ('lat', 'latitude'))):
        found = [c for c in candidates if c in df.columns]
        if not found:
            raise KeyError(f'no {key} column ({" / ".join(candidates)}) in the '
                           f'observations, which have {list(df.columns)}')
        cols[key] = found[0]
    return cols['lon'], cols['lat']


def _select_obs(df, level, rule):
    """Rows of ``df`` that belong to ``level`` according to ``rule``.

    ``rule`` is ``None`` (the layer columns ``p_top`` / ``p_bottom`` if the
    frame has them, otherwise every row), a callable ``rule(df, level)``
    returning the selected rows or a boolean mask, a pair of column names
    ``(top, bottom)`` of layer observations (``top < level <= bottom``) or a
    dict ``{'column': name, 'tol': x, 'rtol': r}`` selecting
    ``|df[name] - level| <= x + r * |level|``.
    """
    if level is None:
        return df
    if rule is None:
        if {'p_top', 'p_bottom'} <= set(df.columns):
            rule = ('p_top', 'p_bottom')
        else:
            return df
    if callable(rule):
        out = rule(df, level)
        if isinstance(out, pd.DataFrame):
            return out
        return df[np.asarray(out, dtype=bool)]
    if isinstance(rule, dict):
        if 'column' not in rule or not ({'tol', 'rtol'} & set(rule)):
            raise ValueError("an obs_select dict needs 'column' and 'tol' "
                             f"and/or 'rtol', got {rule!r}")
        tol = rule.get('tol', 0.0) + rule.get('rtol', 0.0) * abs(level)
        return df[(df[rule['column']] - level).abs() <= tol]
    top, bottom = rule
    return df[(df[top] < level) & (level <= df[bottom])]


def _obs_categories(df, obs_style):
    """``[(category, scatter style, label)]`` for the frame ``df``."""
    if obs_style is None:
        names = [c for c in ('used', 'rejected') if c in df.columns] or ['all']
        spec = {c: {} for c in names}
    else:
        spec = {c: dict(s) for c, s in obs_style.items()}
    out = []
    for cat, style in spec.items():
        if cat != 'all' and cat not in df.columns:
            raise KeyError(f'obs_style category {cat!r} is not a column of the '
                           f'observations ({list(df.columns)})')
        merged = dict(OBS_STYLES.get(cat, OBS_STYLES['all']))
        merged.update(style)
        label = merged.pop('label', cat)
        out.append((cat, merged, label))
    return out


def _field_2d(field, var, level_dim, level, time, label):
    """One 2-D ``(latitude, longitude)`` DataArray of ``field`` at ``level``."""
    da = field[var] if isinstance(field, xr.Dataset) else field
    if level is not None:
        if level_dim not in da.dims:
            raise KeyError(f'{label}: {var!r} has no {level_dim!r} dimension '
                           f'(dims {da.dims})')
        sel = da.sel({level_dim: level}, method='nearest')
        if not np.isclose(float(sel[level_dim]), level, rtol=1e-6):
            raise KeyError(f'{label}: no {level:g} level of {level_dim!r} in '
                           'the dataset')
        da = sel.drop_vars(level_dim)
    if 'time' in da.dims:
        da = (da.isel(time=0) if time is None
              else da.sel(time=time, method='nearest'))
    for dim in [d for d in da.dims if d not in ('latitude', 'longitude',
                                                'lat', 'lon')]:
        if da.sizes[dim] != 1:
            raise ValueError(f'{label}: {var!r} still has the dimension {dim!r} '
                             f'of size {da.sizes[dim]}; select it first')
        da = da.isel({dim: 0})
    return da


def _limits(arrays, symmetric, percentile):
    """Colour limits of ``arrays``: symmetric (nice) or percentile range."""
    vals = np.concatenate([a[np.isfinite(a)].ravel() for a in arrays])
    if not vals.size:
        return -1.0, 1.0
    if symmetric:
        vmax = _nice_ceil(np.percentile(np.abs(vals), percentile))
        return -vmax, vmax
    lo, hi = np.percentile(vals, [100.0 - percentile, percentile])
    return _nondegenerate(float(lo), float(hi))


def plot_track_map(fields, obs=None, levels=None, var='inc', level_dim='pressure',
                   time=None, obs_select=None, obs_style=None, obs_label=None,
                   units=None, cmap=None, scale='row', symmetric=True,
                   percentile=98, n_levels=21, level_fmt=None, extent=None,
                   projection=None, title=None, return_data=False):
    """Maps of a field with observation tracks on top, rows = levels.

    One row per level and one column per experiment. The field is drawn as
    filled contours on a global (or ``extent``) map, the observations as
    scatter points at their latitude / longitude, in one style per category
    (e.g. used and rejected).

    Parameters
    ----------
    fields : dict {label: xarray.Dataset or DataArray}, or one of them
        The fields to draw, one column each (a single Dataset or DataArray gives
        one panel). A Dataset is read at ``var`` (e.g. the output of
        :func:`increment_on_pressure`, with ``'inc'`` or ``'fg'``), a DataArray
        is used as it is. Needs latitude and longitude; ``level_dim`` (if
        levels are drawn) and an optional ``time`` dimension.
    obs : DataFrame, Dataset or dict {label: DataFrame or Dataset}, optional
        Observation tracks: one frame for all panels or one per column label.
        A frame has ``lat`` / ``lon`` (or ``latitude`` / ``longitude``)
        columns; a flat Dataset with an ``obs`` dimension (:func:`odb_to_dataset`)
        is converted. Missing labels have no tracks.
    levels : sequence of float, str or None
        Values of ``level_dim``, one row each (e.g. pressures [hPa] or model
        levels); a string names a level set of :func:`get_levels`. Default: the
        levels of the first field (at most 12), or one row for a 2-D field.
    var : str
        Variable of Dataset fields.
    level_dim : str
        Vertical dimension of the fields: ``'pressure'`` (default),
        ``'hybrid'`` ...; the nearest value is used and has to equal the level.
    time : optional
        With a ``time`` dimension: the nearest time (default the first).
    obs_select : callable, (str, str) or dict, optional
        Which observations belong to a level. ``callable(df, level)`` returns
        the rows (or a boolean mask); ``('p_top', 'p_bottom')`` takes layer
        observations whose layer contains the level (``p_top < level <=
        p_bottom``); ``{'column': 'pressure', 'tol': 25}`` (and/or ``'rtol'``)
        takes observations within a tolerance of the level. Default: the layer
        columns ``p_top`` / ``p_bottom`` if present, otherwise all rows. The
        rule works on the levels of ``level_dim`` as given: for model levels
        give a callable that converts them.
    obs_style : dict {category: dict}, optional
        One entry per category: ``category`` is a boolean column of the frame
        (``'all'``: every row) and the dict is passed to ``scatter`` (``color``,
        ``marker``, ``s``, ``linewidths`` ...) plus ``label`` for the title.
        Default: ``'used'`` (black dots) and ``'rejected'`` (magenta crosses)
        for those columns in the frame (see :data:`OBS_STYLES`), else ``'all'``.
    obs_label : str, optional
        Name of the observations in the panel titles (default ``'obs'``), as in
        ``'MLS used 12, rejected 3'``.
    units : str, optional
        Colour bar label; default the ``units`` attribute of the first field.
    cmap : str, optional
        Default ``'RdBu_r'`` (``'viridis'`` with ``symmetric=False``).
    scale : {'row', 'panel'}, float or (vmin, vmax)
        ``'row'``: one colour scale per row shared by all experiments and one
        colour bar per row; ``'panel'``: every panel has its own scale and
        colour bar; a number is the fixed symmetric limit (``symmetric=True``)
        and a pair fixed limits, one colour bar per row.
    symmetric : bool
        Colour scale symmetric about zero (increments, differences): the
        ``percentile`` of the absolute values rounded up to 1, 1.5, 2, 2.5, 3, 4,
        5, 6, 8 x 10^k. If False: the range between the ``100 - percentile`` and
        ``percentile`` percentiles.
    percentile : float
        See ``symmetric``.
    n_levels : int
        Number of contour levels (edges).
    level_fmt : str, optional
        Format of the level in the panel titles; default ``'{:g} hPa'`` for
        ``level_dim='pressure'`` and ``'level {:g}'`` otherwise.
    extent : (lon_min, lon_max, lat_min, lat_max), optional
        Map extent in degrees; default global.
    projection : cartopy projection, optional
        Default ``PlateCarree``; the data are always given in plate carree.
    title : str, optional
    return_data : bool
        If True also return a dict with ``'fields'`` ``{(label, level):
        DataArray}`` (the 2-D fields drawn), ``'obs'`` ``{(label, level):
        {category: DataFrame}}`` (the rows drawn) and ``'limits'``
        ``{(label, level): (vmin, vmax)}``.

    Returns
    -------
    fig, axes (the ``(n_levels, n_columns)`` array of map axes)
        and the data dict with ``return_data=True``.
    """
    import cartopy.crs as ccrs
    if isinstance(fields, (xr.Dataset, xr.DataArray)):
        fields = {getattr(fields, 'name', None) or var: fields}
    labels = list(fields)
    if isinstance(obs, (pd.DataFrame, xr.Dataset)):
        obs = {k: obs for k in labels}
    elif obs is not None and len(labels) == 1 and len(obs) == 1:
        obs = {labels[0]: next(iter(obs.values()))}
    obs = {k: _obs_frame(v) for k, v in (obs or {}).items()}
    if isinstance(scale, str):
        if scale not in ('row', 'panel'):
            raise ValueError(f"scale must be 'row', 'panel' or a number, got {scale!r}")
        per_panel, fixed = scale == 'panel', None
    elif np.ndim(scale) == 0:
        if not symmetric:
            raise ValueError('a single number as scale needs symmetric=True; '
                             'give (vmin, vmax)')
        per_panel, fixed = False, (-abs(float(scale)), abs(float(scale)))
    else:
        per_panel, fixed = False, tuple(float(x) for x in scale)
    if cmap is None:
        cmap = 'RdBu_r' if symmetric else 'viridis'
    if level_fmt is None:
        level_fmt = '{:g} hPa' if level_dim == 'pressure' else 'level {:g}'

    first = fields[labels[0]]
    first_da = first[var] if isinstance(first, xr.Dataset) else first
    if levels is None:
        if level_dim in first_da.dims:
            levels = [float(v) for v in first_da[level_dim].values]
            if len(levels) > _MAX_DEFAULT_ROWS:
                raise ValueError(f'{len(levels)} levels: give levels=... (at '
                                 f'most {_MAX_DEFAULT_ROWS} rows by default)')
        else:
            levels = [None]
    elif isinstance(levels, str):
        levels = get_levels(levels)
    levels = list(levels)
    if units is None:
        units = first_da.attrs.get('units', '')
    nrow, ncol = len(levels), len(labels)
    top = 0.94 if title else 0.97
    if per_panel:
        fig = plt.figure(figsize=(4.6 * ncol + 0.6, 3.3 * nrow + 0.9))
        gs = fig.add_gridspec(nrow, ncol, wspace=0.10, hspace=0.45, left=0.03,
                              right=0.97, top=top, bottom=0.03)
    else:
        fig = plt.figure(figsize=(4.6 * ncol + 1.3, 2.6 * nrow + 0.9))
        gs = fig.add_gridspec(nrow, ncol + 1, width_ratios=[1] * ncol + [0.03],
                              wspace=0.10, hspace=0.32, left=0.03, right=0.90,
                              top=top, bottom=0.03)
    data_proj = ccrs.PlateCarree()
    proj = projection or data_proj
    axes = np.empty((nrow, ncol), dtype=object)
    data = {'fields': {}, 'obs': {}, 'limits': {}}

    for i, lev in enumerate(levels):
        das = {k: _field_2d(fields[k], var, level_dim, lev, time, k)
               for k in labels}
        arrays = {}
        for k, da in das.items():
            lon_name = _coord_name(da, ('longitude', 'lon'), 'longitude')
            lat_name = _coord_name(da, ('latitude', 'lat'), 'latitude')
            da = da.transpose(lat_name, lon_name)
            # longitudes -180..180 plus a repeated first column to close the map
            lon_w = ((da[lon_name].values + 180.0) % 360.0) - 180.0
            order = np.argsort(lon_w)
            lon_plot = np.append(lon_w[order], lon_w[order][0] + 360.0)
            f = da.values[:, order]
            arrays[k] = (lon_plot, da[lat_name].values,
                         np.concatenate([f, f[:, :1]], axis=1))
            data['fields'][(k, lev)] = da
        row_lim = fixed or (None if per_panel else
                            _limits([a[2] for a in arrays.values()],
                                    symmetric, percentile))
        cs = None
        for j, k in enumerate(labels):
            vmin, vmax = row_lim or _limits([arrays[k][2]], symmetric, percentile)
            data['limits'][(k, lev)] = (vmin, vmax)
            ax = fig.add_subplot(gs[i, j], projection=proj)
            axes[i, j] = ax
            if extent is None:
                ax.set_global()
            else:
                ax.set_extent(extent, crs=data_proj)
            lon_plot, lat, f = arrays[k]
            cs = ax.contourf(lon_plot, lat, f, levels=np.linspace(vmin, vmax, n_levels),
                             cmap=cmap, extend='both', transform=data_proj)
            ax.coastlines(linewidth=0.4)
            head = k if lev is None else f'{k}, {level_fmt.format(lev)}'
            if k in obs:
                frame = _select_obs(obs[k], lev, obs_select)
                lon_col, lat_col = _obs_lonlat(frame)
                counts, drawn = [], {}
                for cat, style, cat_label in _obs_categories(frame, obs_style):
                    rows = frame if cat == 'all' else frame[frame[cat].astype(bool)]
                    ax.scatter(rows[lon_col], rows[lat_col], transform=data_proj,
                               **style)
                    counts.append(f'{cat_label} {len(rows)}')
                    drawn[cat] = rows
                data['obs'][(k, lev)] = drawn
                head += f'  ({obs_label or "obs"} {", ".join(counts)})'
            ax.set_title(head, fontsize=8)
            if per_panel:
                cb = fig.colorbar(cs, ax=ax, orientation='horizontal',
                                  fraction=0.06, pad=0.05, shrink=0.85)
                cb.set_label(units, fontsize=8)
                cb.ax.tick_params(labelsize=7)
                cb.set_ticks(np.linspace(vmin, vmax, 5))
        if not per_panel:
            cb = fig.colorbar(cs, cax=fig.add_subplot(gs[i, ncol]))
            cb.set_label(units, fontsize=8)
            cb.ax.tick_params(labelsize=7)
            cb.set_ticks(np.linspace(*row_lim, 5))
    if title:
        fig.suptitle(title)
    return (fig, axes, data) if return_data else (fig, axes)
