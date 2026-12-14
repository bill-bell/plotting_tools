"""Statistics: observation-space binning, profiles, range means, spread-
skill, reliability modes, zonal means, layer statistics and increment
summaries.
"""

import numpy as np
import pandas as pd
import xarray as xr

from .levels import DEFAULT_RELIABILITY_LAYERS, get_levels
from .regions import DEFAULT_REGIONS, DEFAULT_RELIABILITY_REGIONS
from .interpolation import _resolve_bins, bin_pressure

__all__ = [
    'OBS_STATS',
    'compute_obs_stats',
    'compute_range_means',
    'OBS_PROFILE_ERRORS',
    'compute_obs_profile',
    'OBS_ERROR_MODES',
    'SPREAD_BINNINGS',
    'LAT_BOUNDS',
    'compute_spread_skill',
    'spread_skill_summary',
    'RELIABILITY_MODES',
    'eda_mode_dataset',
    'eda_reliability_datasets',
    'select_member',
    'zonal_mean',
    'common_times',
    'zonal_time_mean',
    'section_differences',
    'select_pressure_range',
    'stratopause',
    'compute_obs_hovmoller',
    'LAYER_STATS',
    'layer_stats',
    'increment_summary',
]


#: Statistics :func:`compute_obs_stats` can reduce a group of departures with.
OBS_STATS = ('mean', 'std', 'rms', 'count', 'meanabs')


def _reduce_stat(grouped, stat):
    """Apply ``stat`` to a pandas GroupBy of departure values."""
    if stat == 'mean':
        return grouped['value'].mean()
    if stat == 'std':
        return grouped['value'].std()          # ddof=1
    if stat == 'count':
        return grouped['value'].count().astype(float)
    if stat == 'rms':
        return np.sqrt(grouped['value_sq'].mean())
    if stat == 'meanabs':
        return grouped['value_abs'].mean()
    raise ValueError("unknown stat %r, expected one of %s"
                     % (stat, ', '.join(OBS_STATS)))


def compute_obs_stats(datasets, var='fg_depar', stat='mean', regions=None,
                      pressure_var='pressure', lat_var='latitude',
                      pressure_bins=None, min_count=0, time_freq=None,
                      l137=None, l137_pressure_var='pf'):
    """Statistics of an observation-space variable per (time, pressure level).

    ``datasets`` is a dict ``{label: xr.Dataset}`` of flat observation datasets
    as produced by :func:`obstat_to_dataset` or :func:`odb_to_dataset`. For
    every dataset and latitude band the observations are grouped by
    (time, pressure level) and reduced with ``stat`` (see :data:`OBS_STATS`).
    Missing values are dropped first, so the sample size varies per bin -- use
    ``stat='count'`` to inspect it.

    Unlike :func:`area_mean` for gridded fields, no cos(lat) weighting is
    applied: the observations already sample the sphere, so this is the plain
    per-band statistic that obstat itself reports.

    Parameters
    ----------
    pressure_bins : {'l137', array of edges, (edges, centres)}, optional
        By default the observations are grouped by their exact reported
        pressure, which is what you want for data on a fixed set of levels
        (obstat). Data reported at arbitrary pressures (radiosondes in ODB)
        must be binned first: ``'l137'`` uses the model layers (one bin per
        model level), or pass your own edges [hPa], e.g.
        ``np.logspace(np.log10(1), np.log10(1000), 30)``.
    min_count : int
        Blank out (NaN) bins holding fewer than this many observations, so
        sparsely sampled levels do not show up as noise.
    time_freq : str, optional
        Pandas frequency the observation times are floored to before grouping,
        e.g. ``'1D'`` to average the analysis cycles into daily columns.
    l137, l137_pressure_var
        Level table and column used by ``pressure_bins='l137'``; loaded on
        demand. Keep ``l137_pressure_var`` equal to the ``pressure_var`` of
        :func:`plot_level_timeseries` so bin centres land on whole model levels.

    Returns
    -------
    ``stats[label][region_name]`` -- DataArrays with dims ``(time, pressure)``,
    all sharing the union of pressure levels found across the inputs so that
    differences between datasets align.
    """
    if regions is None:
        regions = DEFAULT_REGIONS

    bins = None
    if pressure_bins is not None:
        bins = _resolve_bins(pressure_bins, l137,
                             pressure_var=l137_pressure_var)

    out = {}
    for label, ds in datasets.items():
        plev = ds[pressure_var].values
        if bins is not None:
            plev = bin_pressure(plev, *bins)
        times = ds['time'].values
        if time_freq is not None:
            times = pd.DatetimeIndex(times).floor(time_freq)
        df = pd.DataFrame({
            'time': times,
            'lat': ds[lat_var].values,
            'plev': plev,
            'value': ds[var].values,
        }).dropna(subset=['value', 'plev', 'lat'])
        if stat == 'rms':
            df['value_sq'] = df['value'] ** 2
        elif stat == 'meanabs':
            df['value_abs'] = df['value'].abs()

        out[label] = {}
        for rname, lat_min, lat_max in regions:
            sub = df[(df['lat'] >= lat_min) & (df['lat'] <= lat_max)]
            grouped = sub.groupby(['time', 'plev'])
            series = _reduce_stat(grouped, stat)
            if min_count:
                series = series.where(grouped['value'].count() >= min_count)
            da = series.to_xarray().rename({'plev': pressure_var})
            out[label][rname] = da.rename(var)

    # Put every region/dataset on the union of pressure levels, so rows line up
    # and differences between datasets don't silently drop levels.
    all_p = np.unique(np.concatenate(
        [out[l][r][pressure_var].values for l in out for r in out[l]]))
    for label in out:
        for rname in out[label]:
            out[label][rname] = out[label][rname].reindex(
                {pressure_var: all_p})
    return out


def _normalise_level_ranges(ranges):
    """Convert a range specification to a list of ``(lo, hi)`` tuples."""
    if ranges is None:
        raise ValueError("ranges must be provided")
    if isinstance(ranges, tuple) and len(ranges) == 2 and not isinstance(ranges[0], (tuple, list, np.ndarray)):
        ranges = [ranges]
    out = []
    for r in ranges:
        if len(r) != 2:
            raise ValueError("each range must have exactly two entries: (lo, hi)")
        lo, hi = r
        out.append((float(lo), float(hi)))
    return out


def compute_range_means(datasets, var, ranges, level_dim='hybrid',
                       time_dim='time', lat_var=None, lat_bounds=None):
    """Mean of ``var`` over each specified vertical range.

    Supports both gridded 2D data with a real vertical dimension (e.g.
    ``(time, hybrid)``) and flat observation data with one record per
    observation (e.g. ``(obs,)`` plus a ``time`` and ``pressure`` coordinate),
    where the mean is computed per analysis time over all observations in the
    pressure band.
    """
    ranges = _normalise_level_ranges(ranges)
    means = {}
    for label, ds in datasets.items():
        da = ds[var]

        if level_dim in da.dims:
            # Gridded field: average over the selected vertical coordinate.
            if lat_var is not None and lat_bounds is not None:
                lat_min, lat_max = lat_bounds
                da = da.where((ds[lat_var] >= lat_min) & (ds[lat_var] <= lat_max), drop=True)
            means[label] = []
            for lo, hi in ranges:
                sel = da.where((ds[level_dim] >= lo) & (ds[level_dim] <= hi), drop=True)
                if sel.size == 0:
                    reduced = da.isel({level_dim: slice(0, 0)}).mean(dim=level_dim, skipna=True)
                else:
                    reduced = sel.mean(dim=level_dim, skipna=True)
                means[label].append(reduced)
            continue

        if level_dim not in ds:
            raise KeyError("dataset %r does not contain vertical coordinate %r" % (label, level_dim))

        # Flat observation dataset: select by the vertical value and then reduce
        # per analysis time. This is the ODB/radiosonde usage pattern.
        lat_mask = True
        if lat_var is not None and lat_bounds is not None:
            lat_min, lat_max = lat_bounds
            lat_mask = (ds[lat_var] >= lat_min) & (ds[lat_var] <= lat_max)

        means[label] = []
        for lo, hi in ranges:
            sel_mask = ((ds[level_dim] >= lo) & (ds[level_dim] <= hi)) & lat_mask
            sub = da.where(sel_mask, drop=True)
            if sub.size == 0:
                # Keep the time axis populated but empty; plotting can skip NaNs.
                reduced = xr.DataArray(
                    np.full_like(np.asarray(ds[time_dim].values), np.nan, dtype=float),
                    coords={time_dim: ds[time_dim].values},
                    dims=(time_dim,),
                    name=var,
                )
            else:
                reduced = sub.groupby(time_dim).mean(dim=sub.dims[0] if sub.dims else [])
                if reduced.dims == ():
                    reduced = xr.DataArray(
                        reduced.values,
                        coords={time_dim: ds[time_dim].values[:1]},
                        dims=(time_dim,),
                        name=var,
                    )
            means[label].append(reduced)
    return means


#: Uncertainty measures :func:`compute_obs_profile` can put on the error bars.
OBS_PROFILE_ERRORS = ('ci95', 'sem', 'std', None)


def _profile_stat(group, stat):
    """Value and standard error of ``stat`` for one group of departures.

    ``group`` is a DataFrame with a 'value' column. Returns
    ``(n, value, sem)``, the standard error following from the usual
    large-sample expressions: sigma/sqrt(n) for a mean, sigma/sqrt(2(n-1)) for
    a standard deviation, and first-order propagation for the rms.
    """
    v = group['value'].values
    n = v.size
    mean = v.mean()
    sd = v.std(ddof=1) if n > 1 else np.nan

    if stat == 'mean':
        return n, mean, sd / np.sqrt(n)
    if stat == 'meanabs':
        a = np.abs(v)
        return n, a.mean(), a.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    if stat == 'std':
        return n, sd, sd / np.sqrt(2. * (n - 1)) if n > 2 else np.nan
    if stat == 'rms':
        sq = v ** 2
        rms = np.sqrt(sq.mean())
        # d(rms) = d(<v^2>) / (2 rms)
        sem = (sq.std(ddof=1) / np.sqrt(n)) / (2. * rms) if n > 1 and rms else np.nan
        return n, rms, sem
    if stat == 'count':
        return n, float(n), 0.
    raise ValueError("unknown stat %r, expected one of %s"
                     % (stat, ', '.join(OBS_STATS)))


def compute_obs_profile(datasets, var='fg_depar', stat='mean', regions=None,
                        pressure_var='pressure', lat_var='latitude',
                        pressure_bins=None, min_count=0, err='ci95',
                        l137=None, l137_pressure_var='pf'):
    """Statistic of an observation-space variable per (dataset, region, level).

    The profile counterpart of :func:`compute_obs_stats`: instead of one value
    per (time, level) it aggregates the whole period into a single value per
    level, which is what a mean-departure profile plot shows.

    Parameters are as in :func:`compute_obs_stats`, plus

    err : {'ci95', 'sem', 'std', None}
        What the ``err`` column holds: the 95% confidence interval of the
        statistic (1.96 x its standard error, the default), its standard error,
        the standard deviation of the observations themselves (their spread,
        not the uncertainty of the statistic), or nothing.

    Returns
    -------
    pandas.DataFrame, tidy, with the columns ``dataset``, ``region``,
    ``pressure`` [hPa], ``n``, ``value``, ``err``, sorted from the top of the
    atmosphere down. Ready to quote, and what :func:`plot_obs_profile` draws.
    """
    if regions is None:
        regions = DEFAULT_REGIONS
    if err not in OBS_PROFILE_ERRORS:
        raise ValueError("unknown err %r, expected one of %s"
                         % (err, ', '.join(map(str, OBS_PROFILE_ERRORS))))

    bins = None
    if pressure_bins is not None:
        bins = _resolve_bins(pressure_bins, l137,
                             pressure_var=l137_pressure_var)

    rows = []
    for label, ds in datasets.items():
        plev = ds[pressure_var].values
        if bins is not None:
            plev = bin_pressure(plev, *bins)
        df = pd.DataFrame({
            'lat': ds[lat_var].values,
            'plev': plev,
            'value': ds[var].values,
        }).dropna(subset=['value', 'plev', 'lat'])

        for rname, lat_min, lat_max in regions:
            sub = df[(df['lat'] >= lat_min) & (df['lat'] <= lat_max)]
            for plevel, grp in sub.groupby('plev'):
                n, value, sem = _profile_stat(grp, stat)
                if min_count and n < min_count:
                    continue
                if err is None:
                    e = 0.
                elif err == 'std':
                    e = grp['value'].std(ddof=1)
                else:
                    e = sem * (1.96 if err == 'ci95' else 1.)
                rows.append({'dataset': label, 'region': rname,
                             'pressure': plevel, 'n': n,
                             'value': value, 'err': e})

    return pd.DataFrame(rows).sort_values(['dataset', 'region', 'pressure'])


#: How :func:`compute_spread_skill` accounts for the observation error.
OBS_ERROR_MODES = ('obs', 'bin', None)


def _skill_sq(se, oe, obs_error_mode):
    """Mean squared background error of a group of observations.

    ``se`` are squared first-guess departures and ``oe`` squared observation
    errors. ``'obs'`` subtracts the observation error per observation and
    clips negative values to zero before averaging (the original notebook);
    ``'bin'`` subtracts the mean observation error variance from the mean
    squared departure, which is unbiased but can go negative for small bins
    (clipped to zero); ``None`` leaves the departures as they are.
    """
    if obs_error_mode == 'obs':
        return np.mean(np.clip(se - oe, 0., None))
    if obs_error_mode == 'bin':
        return max(np.mean(se) - np.mean(oe), 0.)
    if obs_error_mode is None:
        return np.mean(se)
    raise ValueError("unknown obs_error_mode %r, expected one of %s"
                     % (obs_error_mode, ', '.join(map(str, OBS_ERROR_MODES))))


#: How :func:`compute_spread_skill` forms the spread bins: ``'quantile'`` (the
#: default) makes ``n_bins`` equally populated bins; ``'notebook'`` reproduces
#: ``calculate_stats_odb`` of the example notebooks (see :func:`_spread_bins`).
SPREAD_BINNINGS = ('quantile', 'notebook')

#: Inclusivity of the latitude bands of :func:`compute_spread_skill`:
#: ``'closed'`` (the default) is ``lat_min <= lat <= lat_max``; ``'notebook'`` is
#: ``lat_min < lat <= lat_max`` as in the example notebooks, so a datum exactly on a
#: boundary belongs to one band only.
LAT_BOUNDS = ('closed', 'notebook')


def _spread_bins(ss, n_bins, binning):
    """Bin index of every squared spread value in ``ss`` and the bin numbers.

    Returns ``(idx, bins)``: ``idx`` has the bin number of each value and ``bins``
    lists the numbers of the bins to report (empty ones are skipped by the caller).

    ``'quantile'``: edges at the ``n_bins + 1`` quantiles; the ``n_bins - 1``
    interior ones separate ``n_bins`` bins numbered ``0..n_bins-1``.

    ``'notebook'``: ``edges = np.quantile(ss, np.linspace(0, 1, n_bins))``
    (``n_bins`` edges, the first and last being the minimum and maximum) and
    ``np.digitize(ss, edges, right=True)`` against *all* of them; the notebook
    then uses indices ``1..n_bins-1`` and discards index 0, which holds only the
    values equal to the minimum. This gives ``n_bins - 1`` bins, each
    ``1 / (n_bins - 1)`` wide in quantile, bin ``i`` covering ``edges[i-1] < x <=
    edges[i]``; they are numbered ``0..n_bins-2`` here (notebook index minus 1).
    """
    if binning == 'quantile':
        edges = np.quantile(ss, np.linspace(0, 1, n_bins + 1))
        return np.digitize(ss, edges[1:-1], right=True), range(n_bins)
    if binning == 'notebook':
        if n_bins < 2:
            raise ValueError("binning='notebook' needs n_bins >= 2")
        edges = np.quantile(ss, np.linspace(0, 1, n_bins))
        return np.digitize(ss, edges, right=True) - 1, range(0, n_bins - 1)
    raise ValueError("unknown binning %r, expected one of %s"
                     % (binning, ', '.join(SPREAD_BINNINGS)))


def compute_spread_skill(datasets, layers=None, regions=None, n_bins=10,
                         depar_var='fg_depar', spread_var='eda_spread',
                         obserr_var='obs_error', spread_scale=1.0,
                         obs_error_mode='obs', sqrt=True, min_count=None,
                         pressure_var='pressure', lat_var='latitude',
                         binning='quantile', lat_bounds='closed'):
    """Binned spread vs. skill of an ensemble in observation space.

    For every dataset, latitude band and pressure layer the observations are
    sorted into ``n_bins`` equally populated bins of ensemble variance
    (``(spread_scale * spread)**2``). Per bin the mean ensemble variance is
    compared with the mean squared first-guess departure, corrected for the
    observation error (see ``obs_error_mode``): for a reliable ensemble the
    two agree and the points fall on the diagonal.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}
        Flat observation datasets as returned by :func:`odb_to_dataset` with
        ``columns=RELIABILITY_ODB_COLUMNS``.
    layers : sequence of (p_lo, p_hi) [hPa], optional
        Pressure layers, one row of the diagram each. An observation belongs to
        a layer if ``p_lo < p <= p_hi``. Defaults to
        :data:`DEFAULT_RELIABILITY_LAYERS`; a single ``(p_lo, p_hi)`` tuple is
        accepted too.
    regions : list of (name, lat_min, lat_max), optional
        Latitude bands, one column each. Defaults to
        :data:`DEFAULT_RELIABILITY_REGIONS`.
    n_bins : int
        Number of spread bins (quantiles of the ensemble variance).
    depar_var, spread_var, obserr_var : str
        Variables holding the first-guess departure, the ensemble spread and
        the observation error. ``obserr_var=None`` ignores the observation
        error altogether.
    spread_scale : float
        Factor applied to the spread before squaring, e.g. to undo a scaling
        of the EDA perturbations: ``rednmc / 0.707``.
    obs_error_mode : {'obs', 'bin', None}
        How the observation error variance is removed; see :func:`_skill_sq`.
    sqrt : bool
        If True (the default), report standard deviations (square roots of the
        binned variances) rather than variances.
    min_count : int, optional
        Skip layers/regions with fewer observations than this. Defaults to
        ``n_bins + 1`` (the notebooks skip a panel with ``n <= n_bins``, the
        same rule).
    binning : {'quantile', 'notebook'}
        ``'quantile'`` (default): ``n_bins`` equally populated bins.
        ``'notebook'``: the binning of ``calculate_stats_odb`` in the example
        notebooks, which has ``n_bins - 1`` bins (the observations equal to the
        minimum are left out); see :func:`_spread_bins`. Bins are numbered from
        0 in both cases.
    lat_bounds : {'closed', 'notebook'}
        ``'closed'`` (default): ``lat_min <= lat <= lat_max``, so an observation
        exactly on a boundary falls in both neighbouring bands. ``'notebook'``:
        ``lat_min < lat <= lat_max`` as in the notebooks.

    The layers are ``p_lo < p <= p_hi`` in both the notebooks and here, so they
    need no option. The notebooks remove the observation error per observation
    and clip at zero, which is ``obs_error_mode='obs'`` (the default).

    Returns
    -------
    pandas.DataFrame, tidy, one row per (dataset, region, layer, bin), with
    columns ``dataset``, ``region``, ``p_lo``, ``p_hi``, ``bin``, ``n``,
    ``spread``, ``skill``, and the whole-layer values ``n_layer``,
    ``spread_layer``, ``skill_layer`` and ``ratio`` (spread / skill, < 1 means
    under-dispersive). See :func:`spread_skill_summary` for one row per layer.
    """
    if layers is None:
        layers = DEFAULT_RELIABILITY_LAYERS
    if regions is None:
        regions = DEFAULT_RELIABILITY_REGIONS
    layers = _normalise_level_ranges(layers)
    if min_count is None:
        min_count = n_bins + 1
    if obs_error_mode not in OBS_ERROR_MODES:
        raise ValueError("unknown obs_error_mode %r, expected one of %s"
                         % (obs_error_mode,
                            ', '.join(map(str, OBS_ERROR_MODES))))
    if lat_bounds not in LAT_BOUNDS:
        raise ValueError("unknown lat_bounds %r, expected one of %s"
                         % (lat_bounds, ', '.join(LAT_BOUNDS)))
    if binning not in SPREAD_BINNINGS:
        raise ValueError("unknown binning %r, expected one of %s"
                         % (binning, ', '.join(SPREAD_BINNINGS)))
    fn = np.sqrt if sqrt else (lambda v: v)

    rows = []
    for label, ds in datasets.items():
        df = pd.DataFrame({
            'lat': ds[lat_var].values,
            'plev': ds[pressure_var].values,
            'se': ds[depar_var].values.astype(float) ** 2,
            'ss': (ds[spread_var].values.astype(float) * spread_scale) ** 2,
            'oe': (ds[obserr_var].values.astype(float) ** 2
                   if obserr_var else 0.),
        }).dropna()

        for rname, lat_min, lat_max in regions:
            if lat_bounds == 'notebook':
                in_region = (df['lat'] > lat_min) & (df['lat'] <= lat_max)
            else:
                in_region = (df['lat'] >= lat_min) & (df['lat'] <= lat_max)
            for p_lo, p_hi in layers:
                sub = df[in_region & (df['plev'] > p_lo)
                         & (df['plev'] <= p_hi)]
                if len(sub) < min_count:
                    continue
                ss, se, oe = (sub['ss'].values, sub['se'].values,
                              sub['oe'].values)
                spread_layer = fn(np.mean(ss))
                skill_layer = fn(_skill_sq(se, oe, obs_error_mode))

                # Equally populated bins of ensemble variance. Tied values can
                # merge quantile edges, leaving some bins empty; those are
                # simply skipped.
                idx, bins = _spread_bins(ss, n_bins, binning)
                for b in bins:
                    m = idx == b
                    if not m.any():
                        continue
                    rows.append({
                        'dataset': label, 'region': rname,
                        'p_lo': p_lo, 'p_hi': p_hi, 'bin': b,
                        'n': int(m.sum()),
                        'spread': fn(np.mean(ss[m])),
                        'skill': fn(_skill_sq(se[m], oe[m], obs_error_mode)),
                        'n_layer': len(sub),
                        'spread_layer': spread_layer,
                        'skill_layer': skill_layer,
                        'ratio': (spread_layer / skill_layer
                                  if skill_layer > 0 else np.nan),
                    })

    columns = ['dataset', 'region', 'p_lo', 'p_hi', 'bin', 'n', 'spread',
               'skill', 'n_layer', 'spread_layer', 'skill_layer', 'ratio']
    return pd.DataFrame(rows, columns=columns)


def spread_skill_summary(table):
    """One row per (dataset, region, layer) of a :func:`compute_spread_skill`
    table: sample size, whole-layer spread and skill, and their ratio."""
    cols = ['dataset', 'region', 'p_lo', 'p_hi', 'n_layer',
            'spread_layer', 'skill_layer', 'ratio']
    return (table[cols].drop_duplicates(['dataset', 'region', 'p_lo', 'p_hi'])
            .rename(columns={'n_layer': 'n', 'spread_layer': 'spread',
                             'skill_layer': 'skill'})
            .reset_index(drop=True))


#: The curves of the reliability figures of the example notebooks, as
#: ``{label: (depar, spread, obserr)}``. Each entry says whether the squared
#: departure, the ensemble spread and the observation error come from the
#: ``'control'`` (``fg_depar``, ``eda_spread``, ``obs_error`` of the control ODB)
#: or from the ``'eda'`` members (see :func:`eda_mode_dataset`).
#:
#: The last mode, ``'control+EnsVar+ObsUnc'``, is the fair test for an EDA whose
#: members are recentred on the control and warm-started from the control's
#: first-outer-loop increment (ERA6): the member first guess then contains part
#: of the control's fit to the observations, so the departures from the member
#: or ensemble-mean first guess (``'control+Depar'``, ``'Rodwell (2015)'``)
#: underestimate the background error. The control departure is the genuine
#: observation-minus-background; the spread is not affected by the common
#: increment, and the members' observation perturbations give the observation
#: error.
RELIABILITY_MODES = {
    'control': ('control', 'control', 'control'),
    'control+EnsVar': ('control', 'eda', 'control'),
    'control+Depar': ('eda', 'control', 'control'),
    'control+ObsUnc': ('control', 'control', 'eda'),
    'Rodwell (2015)': ('eda', 'eda', 'eda'),
    'control+EnsVar+ObsUnc': ('control', 'eda', 'eda'),
}

#: Number of observations handled at a time when reducing the member arrays
#: (keeps the float64 temporaries small).
_MODE_CHUNK = 500_000

_MODE_SOURCES = ('control', 'eda')


def _ensemble_quantities(ds, need):
    """Per-observation statistics of the members of a combined Dataset.

    ``ds`` is the Dataset of :func:`match_eda_control` (``obsvalue_ens`` and
    ``fg_depar_ens`` over ``(obs, number)``, ``obsvalue`` of the control). With
    ``bg_i = obsvalue_ens_i - fg_depar_ens_i``, ``bg_mean = mean_i bg_i`` and
    ``obsunc_i = obsvalue_ens_i - obsvalue``, as in the notebooks (means over the
    members, ``ddof=0``), returns a dict with the requested (``need``) entries of

    * ``'depar'``: ``obsvalue - bg_mean`` (the ensemble-mean departure; the sign
      follows ``fg_depar = obsvalue - background``, the notebooks only use its square),
    * ``'spread'``: ``sqrt(mean_i (bg_i - bg_mean)**2)``,
    * ``'obserr'``: ``sqrt(mean_i obsunc_i**2)``,

    as float64 arrays over ``obs``. Nothing is scaled.
    """
    out = {}
    if not need:
        return out
    for name in ('obsvalue_ens', 'fg_depar_ens', 'obsvalue'):
        if name not in ds:
            raise KeyError("the Dataset has no %r, needed for the 'eda' modes; "
                           "use the output of match_eda_control / "
                           "read_eda_with_control" % name)
    n = ds.sizes['obs']
    for key in need:
        out[key] = np.empty(n)
    for lo in range(0, n, _MODE_CHUNK):
        sl = slice(lo, min(lo + _MODE_CHUNK, n))
        obs_ens = ds['obsvalue_ens'].isel(obs=sl).transpose('obs', 'number') \
            .values.astype(np.float64)
        ctrl = ds['obsvalue'].isel(obs=sl).values.astype(np.float64)
        if 'obserr' in need:
            out['obserr'][sl] = np.sqrt(np.mean((obs_ens - ctrl[:, None]) ** 2,
                                                axis=1))
        if 'depar' in need or 'spread' in need:
            bg = obs_ens - ds['fg_depar_ens'].isel(obs=sl) \
                .transpose('obs', 'number').values.astype(np.float64)
            bg_mean = np.mean(bg, axis=1)
            if 'depar' in need:
                out['depar'][sl] = ctrl - bg_mean
            if 'spread' in need:
                out['spread'][sl] = np.sqrt(
                    np.mean((bg - bg_mean[:, None]) ** 2, axis=1))
    return out


def _mode_dataset(ds, modes, ens):
    """:func:`eda_mode_dataset` with the member statistics ``ens`` given."""
    for what, mode in zip(('depar', 'spread', 'obserr'), modes):
        if mode not in _MODE_SOURCES:
            raise ValueError("unknown mode %r for %s, expected one of %s"
                             % (mode, what, ', '.join(_MODE_SOURCES)))
    control = {'depar': 'fg_depar', 'spread': 'eda_spread',
               'obserr': 'obs_error'}
    out = ds.drop_vars([v for v in ds.data_vars if 'number' in ds[v].dims])
    out = out.drop_vars([c for c in ('number',) if c in out.coords])
    new = {}
    for (what, name), mode in zip(control.items(), modes):
        if mode == 'eda':
            new[name] = ('obs', ens[what])
        elif name not in ds:
            raise KeyError("the Dataset has no control %r" % name)
        else:
            new[name] = ds[name]
    out = out.assign(new)
    for name, mode in zip(control.values(), modes):
        out[name].attrs = dict(ds[name].attrs) if mode == 'control' else {}
    out.attrs['reliability_mode'] = 'depar=%s, spread=%s, obserr=%s' % modes
    return out


def eda_mode_dataset(ds, depar='control', spread='control', obserr='control'):
    """Single-mode Dataset of a combined control + members Dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        The output of :func:`match_eda_control` / :func:`read_eda_with_control`:
        per-observation control variables (``fg_depar``, ``obsvalue``,
        ``eda_spread``, ``obs_error``, ``latitude``, ``pressure``, ...) and the
        member arrays ``obsvalue_ens``, ``fg_depar_ens`` over ``(obs, number)``.
    depar, spread, obserr : {'control', 'eda'}
        Where each quantity comes from:

        * ``depar``: ``'control'`` -> ``fg_depar`` of the control; ``'eda'`` ->
          ``obsvalue - bg_mean``, the departure of the ensemble-mean first guess;
        * ``spread``: ``'control'`` -> ``eda_spread``; ``'eda'`` ->
          ``sqrt(EnsVar)``, the standard deviation of the members' first guesses
          (``ddof=0``);
        * ``obserr``: ``'control'`` -> ``obs_error``; ``'eda'`` ->
          ``sqrt(mean_i (obsvalue_ens_i - obsvalue)**2)``, the rms observation
          perturbation of the members.

        See :func:`_ensemble_quantities` for the formulas. With members that are
        recentred on the control and warm-started from its first-loop increment
        (ERA6), ``depar='eda'`` is too optimistic (the members have partly seen
        the observations); ``('control', 'eda', 'eda')`` is the fair combination.

    Returns
    -------
    xarray.Dataset over ``obs`` holding ``fg_depar``, ``eda_spread`` and
    ``obs_error`` with the chosen quantities (so :func:`compute_spread_skill` and
    :func:`plot_spread_skill` work on it with their default variable names),
    plus all other per-observation variables and coordinates of ``ds``
    (``latitude``, ``pressure``, ``obsvalue``, ...; shared, not copied). The
    variables over ``(obs, number)`` are dropped. **Nothing is scaled**: apply the
    EDA scaling once, with ``spread_scale=scale_rnmc / 0.707`` of
    :func:`compute_spread_skill` / :func:`plot_spread_skill`.
    """
    modes = (depar, spread, obserr)
    need = [what for what, mode in zip(('depar', 'spread', 'obserr'), modes)
            if mode == 'eda']
    return _mode_dataset(ds, modes, _ensemble_quantities(ds, need))


def eda_reliability_datasets(ds, modes=None):
    """``{label: Dataset}`` of the reliability modes, for ``plot_spread_skill``.

    ``modes`` defaults to :data:`RELIABILITY_MODES` (the six curves of the
    notebooks, the last one, ``'control+EnsVar+ObsUnc'``, being the fair test for
    a recentred EDA with a first-guess warm start, see there); any
    ``{label: (depar, spread, obserr)}`` works. The member
    statistics are computed once and shared. Use as ``plot_spread_skill(
    datasets=eda_reliability_datasets(ds), spread_scale=0.95 / 0.707)``.
    """
    if modes is None:
        modes = RELIABILITY_MODES
    wanted = {what for m in modes.values()
              for what, mode in zip(('depar', 'spread', 'obserr'), m)
              if mode == 'eda'}
    ens = _ensemble_quantities(ds, sorted(wanted))
    return {label: _mode_dataset(ds, tuple(m), ens)
            for label, m in modes.items()}


def select_member(da, number=0):
    """Select ensemble member ``number`` (drops the ``number`` dim)."""
    if 'number' not in da.dims:
        return da
    if number not in da['number'].values:
        raise KeyError(f'member {number} not in {da["number"].values.tolist()}')
    return da.sel(number=number, drop=True)


def zonal_mean(da):
    """Mean over longitude -> ``(time, latitude)``."""
    return da.mean(dim='longitude')


def _time_mask(times, period=None, selected=None):
    """Boolean mask of ``times`` inside the half-open ``period`` and in ``selected``."""
    times = np.asarray(times, dtype='datetime64[ns]')
    mask = np.ones(times.shape, dtype=bool)
    if period is not None:
        start, end = period
        if start is not None:
            mask &= times >= np.datetime64(pd.Timestamp(start), 'ns')
        if end is not None:
            mask &= times < np.datetime64(pd.Timestamp(end), 'ns')
    if selected is not None:
        sel = np.asarray(selected, dtype='datetime64[ns]')
        mask &= np.isin(times, sel)
    return mask


def common_times(datasets, period=None):
    """Times present in every dataset, optionally inside a period.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset or xr.DataArray} or list of them
        Each with a ``time`` coordinate.
    period : (start, end), optional
        Half-open interval ``[start, end)``; each bound is anything
        :class:`pandas.Timestamp` accepts, or ``None`` for no bound.

    Returns
    -------
    numpy.ndarray of datetime64[ns]
        The sorted times in all datasets (and in ``period``); empty if none.
    """
    items = list(datasets.values()) if isinstance(datasets, dict) else list(datasets)
    if not items:
        raise ValueError('common_times needs at least one dataset')
    common = None
    for d in items:
        t = np.unique(d['time'].values.astype('datetime64[ns]'))
        common = t if common is None else np.intersect1d(common, t)
    return common[_time_mask(common, period)]


def zonal_time_mean(ds_or_da, var=None, times=None, period=None):
    """Zonal mean and mean over time, sorted by latitude.

    Parameters
    ----------
    ds_or_da : xr.Dataset or xr.DataArray
        Field with dims ``([time,] [level,] latitude, longitude)``. A Dataset
        needs ``var`` unless it has a single data variable.
    var : str, optional
        Variable of a Dataset.
    times : array-like of datetime64, optional
        Times to average (all must exist in the data); default all.
    period : (start, end), optional
        Half-open interval ``[start, end)`` restricting the times (bounds as in
        :func:`common_times`); combined with ``times`` if both are given.

    Returns
    -------
    xr.DataArray
        The mean over ``longitude`` and ``time`` (just ``longitude`` if there
        is no ``time`` dimension), latitude ascending.

    Raises
    ------
    ValueError
        If the time selection is empty.
    """
    if isinstance(ds_or_da, xr.Dataset):
        if var is None:
            names = list(ds_or_da.data_vars)
            if len(names) != 1:
                raise ValueError(f'var is needed, the Dataset has {names}')
            var = names[0]
        da = ds_or_da[var]
    else:
        da = ds_or_da
    dims = ['longitude']
    if 'time' in da.dims:
        if times is not None or period is not None:
            if times is not None:
                missing = set(np.asarray(times, dtype='datetime64[ns]')) - set(
                    da['time'].values.astype('datetime64[ns]'))
                if missing:
                    raise KeyError(f'{len(missing)} time(s) not in the data, '
                                   f'e.g. {sorted(missing)[0]}')
            mask = _time_mask(da['time'].values, period, times)
            if not mask.any():
                raise ValueError('no times left after the time selection')
            da = da.isel(time=mask)
        dims = ['time', 'longitude']
    return da.mean(dims, keep_attrs=True).sortby('latitude')


def section_differences(sections, ref, pairs=None):
    """Differences of zonal-mean sections to a reference.

    Parameters
    ----------
    sections : dict {label: xr.DataArray}
        Sections on the same grid, e.g. from :func:`zonal_time_mean` over
        :func:`common_times`.
    ref : str
        Label of the reference.
    pairs : list of (a, b), optional
        Differences ``a - b`` wanted; default every other section minus the
        reference, ``(label, ref)``.

    Returns
    -------
    dict {'a-b': xr.DataArray}
        One difference per pair, named after it.
    """
    if ref not in sections:
        raise KeyError(f'reference {ref!r} not among {list(sections)}')
    if pairs is None:
        pairs = [(k, ref) for k in sections if k != ref]
    out = {}
    for a, b in pairs:
        for k in (a, b):
            if k not in sections:
                raise KeyError(f'{k!r} not among {list(sections)}')
        out[f'{a}-{b}'] = sections[a] - sections[b]
    return out


def _level_dim(da, level_dim):
    """The vertical dimension of ``da``: ``level_dim`` or ``hybrid``/``pressure``."""
    if level_dim is not None:
        return level_dim
    for name in ('hybrid', 'pressure'):
        if name in da.dims:
            return name
    raise ValueError(f'no hybrid or pressure dimension in {da.dims}')


def _nominal_pressure(da, level_dim, l137):
    """Nominal pressure [hPa] of the levels of ``da`` along ``level_dim``."""
    lev = da[level_dim].values
    if level_dim == 'pressure':
        return lev.astype(float)
    if l137 is None:
        from .levels import load_l137
        l137 = load_l137()
    return l137.set_index('ml')['pf'].reindex(lev.astype(int)).values


def select_pressure_range(da, p_range, l137=None, level_dim=None):
    """Select the levels whose nominal pressure lies in a range.

    Parameters
    ----------
    da : xr.DataArray
        With a ``hybrid`` (model level, 1..137) or ``pressure`` [hPa] dimension.
    p_range : (p1, p2)
        Pressure range [hPa], bounds included, in either order.
    l137 : pandas.DataFrame, optional
        L137 table (:func:`load_l137`) giving the full-level pressure ``pf``
        of each model level; loaded on demand.
    level_dim : str, optional
        ``'hybrid'`` or ``'pressure'``; default whichever ``da`` has.

    Returns
    -------
    xr.DataArray
        ``da`` restricted to those levels.
    """
    level_dim = _level_dim(da, level_dim)
    p = _nominal_pressure(da, level_dim, l137)
    lo, hi = min(p_range), max(p_range)
    return da.isel({level_dim: (p >= lo) & (p <= hi)})


def stratopause(section, p_range=(0.1, 20), l137=None, level_dim=None):
    """Level and pressure of the warmest point of each column of a section.

    The maximum of each latitude column is searched among the levels whose
    nominal pressure lies in ``p_range`` and refined with a parabola through
    the maximum and its two neighbours (a maximum on the edge of the range is
    moved to the nearest inner level first, so the vertex can then lie outside
    the range). The refined position is a
    fractional index along the level axis, converted to the level value
    linearly and to pressure in log(pressure).

    Parameters
    ----------
    section : xr.DataArray
        Temperature (or any field) with dims ``(level, latitude)``, level being
        ``hybrid`` (model level) or ``pressure`` [hPa].
    p_range : (p1, p2)
        Pressure range [hPa] searched, bounds included; at least 3 levels.
    l137 : pandas.DataFrame, optional
        L137 table (:func:`load_l137`), for ``hybrid`` sections.
    level_dim : str, optional
        ``'hybrid'`` or ``'pressure'``; default whichever ``section`` has.

    Returns
    -------
    xr.Dataset
        On ``latitude``: ``level`` (fractional value of the level coordinate,
        e.g. the model level) and ``pressure`` [hPa]; NaN for all-NaN columns.
    """
    level_dim = _level_dim(section, level_dim)
    section = section.transpose(level_dim, ...)
    lev = section[level_dim].values.astype(float)
    p = _nominal_pressure(section, level_dim, l137)
    inside = (p >= min(p_range)) & (p <= max(p_range))
    if inside.sum() < 3:
        raise ValueError(f'fewer than 3 levels with pressure in {tuple(p_range)}')
    T = section.values[inside]
    lv, lp = lev[inside], np.log(p[inside])
    valid = np.isfinite(T).any(axis=0)
    T = np.where(np.isfinite(T), T, -np.inf)
    k = np.clip(np.argmax(T, axis=0), 1, len(lv) - 2)
    cols = np.arange(T.shape[1])
    tm, t0, tp = T[k - 1, cols], T[k, cols], T[k + 1, cols]
    with np.errstate(invalid='ignore', divide='ignore'):
        denom = tm - 2 * t0 + tp
        ok = np.isfinite(tm) & np.isfinite(t0) & np.isfinite(tp) & (denom < 0)
        off = np.where(ok, 0.5 * (tm - tp) / np.where(ok, denom, 1.0), 0.0)
    nb = np.where(off >= 0, k + 1, k - 1)
    level = lv[k] + np.abs(off) * (lv[nb] - lv[k])
    pressure = np.exp(lp[k] + np.abs(off) * (lp[nb] - lp[k]))
    level = np.where(valid, level, np.nan)
    pressure = np.where(valid, pressure, np.nan)
    lat = section['latitude'].values
    return xr.Dataset({'level': ('latitude', level),
                       'pressure': ('latitude', pressure)},
                      coords={'latitude': lat})


def compute_obs_hovmoller(ds, var='obsvalue', lat_bin=10., time_freq='1D',
                          stat='mean', decimals=3, level_var='pressure'):
    """Bin a flat observation Dataset (see :func:`odb_to_dataset`) in
    (pressure, time, latitude) and reduce each bin with ``stat``.

    The ``level_var`` values (default ``pressure``; use e.g. ``channel`` for
    satellite radiances) are taken as they are (rounded to ``decimals``), so
    each distinct value becomes its own layer. Returns a DataArray with dims
    ``(level_var, time, latitude)``
    where ``latitude`` is the bin centre.
    """
    lat = ds['latitude'].values
    edges = np.arange(-90, 90 + lat_bin, lat_bin)
    df = pd.DataFrame({
        level_var: np.round(ds[level_var].values.astype(float), decimals),
        'time': pd.DatetimeIndex(ds['time'].values).floor(time_freq),
        'latitude': pd.cut(lat, edges, labels=edges[:-1] + lat_bin / 2,
                           include_lowest=True).astype(float),
        'val': ds[var].values,
    }).dropna(subset=['latitude', 'val'])
    out = df.groupby([level_var, 'time', 'latitude'])['val'].agg(stat)
    return out.to_xarray().rename(var)


#: Statistics :func:`layer_stats` can reduce a column with.
LAYER_STATS = ('mean', 'std', 'rms', 'meanabs', 'count')


def _layer_stat(grouped, column, stat):
    """``stat`` of ``column`` for a pandas GroupBy (std with ddof 0)."""
    if stat == 'mean':
        return grouped[column].mean()
    if stat == 'std':
        return grouped[column].std(ddof=0)
    if stat == 'count':
        return grouped[column].count()
    if stat == 'rms':
        return np.sqrt(grouped['_sq_' + column].mean())
    return grouped['_abs_' + column].mean()                    # meanabs


def layer_stats(df, value_columns, layer_columns=('p_top', 'p_bottom'),
                stats=('mean', 'std'), used='used', rejected='rejected',
                relative_to=None, reduction=None, mid_column='p_mid',
                decimals=4):
    """Statistics of observations per layer (or per level).

    Rows with the same ``layer_columns`` values form a layer, e.g. the
    ``p_top``/``p_bottom`` pressures of layer observations (MLS), or a single
    ``pressure`` column (levels). The statistics use the ``used`` rows only.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per observation, e.g. from :func:`read_odb` with
        ``status_flags=True`` (which makes ``used`` and ``rejected``).
    value_columns : dict {name: column} or sequence of str
        The columns to reduce; ``name`` is used in the output column names
        (a sequence reduces each column under its own name).
    layer_columns : sequence of str
        Columns that define a layer (values rounded to ``decimals`` first).
        They are in the output under the same names, which is sorted by them.
    stats : sequence of str, or dict {name: sequence of str}
        Statistics out of :data:`LAYER_STATS` for every value, or per ``name``;
        ``std`` is the population standard deviation (ddof 0), ``rms`` the root
        mean square, ``meanabs`` the mean of the absolute values. The output
        columns are ``<stat>_<name>``, e.g. ``std_ob``.
    used, rejected : str or None
        Boolean columns marking the rows that are used for the statistics and
        the rejected rows (only counted). ``used=None`` uses every row,
        ``rejected=None`` leaves ``n_rejected`` out.
    relative_to : str, optional
        Name of an output column (e.g. ``'mean_obs'``): every other statistic
        column is also given in per cent of it, as ``<column>_pct``.
    reduction : (str, str), optional
        Names of two output columns ``(after, before)``, e.g. ``('std_oa',
        'std_ob')``: adds ``reduction`` = 1 - after / before.
    mid_column : str or None
        With two ``layer_columns``, the name of the output column with their
        geometric mean (the layer centre); None to leave it out.
    decimals : int
        Rounding of the layer columns when grouping.

    Returns
    -------
    pandas.DataFrame, one row per layer, sorted by ``layer_columns``: the layer
    columns, the layer centre, ``n_used`` and ``n_rejected`` (each counted from
    its own rows), then the statistics columns, the ``_pct`` columns and
    ``reduction``. Layers without used rows have NaN statistics.
    """
    layer_columns = list(layer_columns)
    if not isinstance(value_columns, dict):
        value_columns = {c: c for c in value_columns}
    per_name = (stats if isinstance(stats, dict)
                else {name: stats for name in value_columns})
    for name, wanted in per_name.items():
        if name not in value_columns:
            raise KeyError(f'stats given for {name!r}, not a value column')
        bad = [s for s in wanted if s not in LAYER_STATS]
        if bad:
            raise ValueError(f'unknown statistics {bad}, expected {LAYER_STATS}')

    keys = ['_key_' + c for c in layer_columns]
    d = df.copy()
    for c, k in zip(layer_columns, keys):
        d[k] = d[c].round(decimals)
    is_used = d[used].astype(bool) if used is not None else pd.Series(True, index=d.index)
    sel = d[is_used]
    for name, wanted in per_name.items():
        column = value_columns[name]
        if 'rms' in wanted:
            sel = sel.assign(**{'_sq_' + column: sel[column] ** 2})
        if 'meanabs' in wanted:
            sel = sel.assign(**{'_abs_' + column: sel[column].abs()})
    g = sel.groupby(keys)
    columns = {'n_used': g.size()}
    for name, wanted in per_name.items():
        for stat in wanted:
            columns[f'{stat}_{name}'] = _layer_stat(g, value_columns[name], stat)
    out = pd.DataFrame(columns).reindex(d.groupby(keys).size().index)
    out['n_used'] = out['n_used'].fillna(0).astype(int)
    if rejected is not None:
        n_rej = d[d[rejected].astype(bool)].groupby(keys).size()
        out['n_rejected'] = n_rej.reindex(out.index).fillna(0).astype(int)
    stat_columns = [c for c in out.columns if c not in ('n_used', 'n_rejected')]
    if relative_to is not None:
        if relative_to not in out.columns:
            raise KeyError(f'relative_to {relative_to!r} is not an output column '
                           f'({stat_columns})')
        for c in stat_columns:
            if c != relative_to:
                out[f'{c}_pct'] = 100.0 * out[c] / out[relative_to]
    if reduction is not None:
        after, before = reduction
        out['reduction'] = 1.0 - out[after] / out[before]
    out = out.reset_index().rename(columns=dict(zip(keys, layer_columns)))
    first = layer_columns + ['n_used'] + (['n_rejected'] if rejected is not None else [])
    if mid_column is not None and len(layer_columns) == 2:
        out.insert(2, mid_column, np.sqrt(out[layer_columns[0]] * out[layer_columns[1]]))
        first.insert(2, mid_column)
    rest = [c for c in out.columns if c not in first]
    return out.sort_values(layer_columns)[first + rest].reset_index(drop=True)


def increment_summary(incs, levels=None, inc_var='inc', bg_var='fg',
                      level_dim='pressure'):
    """Area-weighted size of an increment per level and experiment.

    Parameters
    ----------
    incs : dict {label: xarray.Dataset}
        Datasets from :func:`increment_on_pressure` (``inc``, ``fg``).
    levels : sequence of float or str, optional
        Levels to summarise (values of ``level_dim``); each must be a level of
        every dataset. A string names a level set of :func:`get_levels`.
        Default the set ``'q_increment'`` (200, 100, 70, 50, 30, 10 hPa).
    inc_var, bg_var : str
        The increment and the background (first guess) variables.
    level_dim : str
        The level coordinate of the datasets.

    Returns
    -------
    pandas.DataFrame, one row per (label, level), with columns ``label``,
    ``pressure`` (the ``level_dim`` value), ``rms_inc`` = sqrt(sum(w inc^2) /
    sum(w)), ``mean_bg`` = sum(w bg) / sum(w), ``rms_pct`` = 100 rms_inc /
    mean_bg and ``valid_fraction`` (share of the area weight with data). The
    weight is w = cos(latitude); points where the increment or the background
    is NaN (below the surface, outside the levels read) are left out. The
    units of the increment are in ``df.attrs['units']``.
    """
    if levels is None:
        levels = 'q_increment'
    if isinstance(levels, str):
        levels = get_levels(levels)
    rows, units = [], None
    for label, ds in incs.items():
        units = ds[inc_var].attrs.get('units', units)
        w2d = np.cos(np.deg2rad(ds['latitude'].values))[:, None] * np.ones(ds['longitude'].size)
        for lev in levels:
            sel = ds.sel({level_dim: lev}, method='nearest')
            if not np.isclose(float(sel[level_dim]), lev, rtol=1e-6):
                raise KeyError(f'{label}: no {lev} {level_dim} level in the dataset')
            inc, bg = sel[inc_var].values, sel[bg_var].values
            ok = np.isfinite(inc) & np.isfinite(bg)
            w = np.where(ok, w2d, 0.0)
            sw = w.sum()
            if sw == 0:
                rms = mean_bg = np.nan
            else:
                rms = np.sqrt(np.sum(w * np.where(ok, inc, 0.0) ** 2) / sw)
                mean_bg = np.sum(w * np.where(ok, bg, 0.0)) / sw
            rows.append({'label': label, 'pressure': float(lev),
                         'rms_inc': rms, 'mean_bg': mean_bg,
                         'rms_pct': 100.0 * rms / mean_bg,
                         'valid_fraction': sw / w2d.sum()})
    out = pd.DataFrame(rows)
    out.attrs['units'] = units
    return out
