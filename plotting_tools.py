"""Plotting tools for model-level timeseries (hybrid level vs time).

Reusable helpers extracted from the SES-spread plotting notebook so they can
later be turned into a proper module.

Two main entry points, both drawing a grid of (time x model-level) pcolormesh
panels -- one row per dataset, one column per latitude region, with optional
difference row(s) at the bottom:

    plot_ml_timeseries(...)  -> gridded fields on hybrid model levels
    plot_pl_timeseries(...)  -> observation-space departures on pressure levels
                                (obstat files); the statistic is computed here
                                and the pressure coordinate is mapped onto
                                (fractional) model levels, so the panels can be
                                compared directly with the ones produced by
                                :func:`plot_ml_timeseries`

Both accept ``vlines=`` (dates, or ``{label: date}``) to mark e.g. the date two
experiments are joined with dashed vertical lines on every panel.

Line plots of area-mean timeseries at a few selected levels (one panel per
level and region, one line per dataset, optional difference rows):

    plot_region_level_timeseries(...)  -> levels given in hPa or model levels

Reading observation departures -- two file formats, one common output:

    obstat_to_dataset(files)  -> from gzipped obstat USER.<obstype>.* files
    odb_to_dataset(files)     -> from ODB/MARS .mfb files (via earthkit.data)
    compute_obs_stats(...)    -> mean/std/rms/count per (time, pressure, region)

Both readers return the same flat observation Dataset (one row per obs, with
``time``/``latitude``/``pressure`` [hPa]/``fg_depar``/...), so they feed
:func:`plot_pl_timeseries` interchangeably. ODB data (e.g. radiosondes) is
reported at arbitrary pressures rather than on a fixed set of levels, so pass
``pressure_bins='l137'`` to bin it onto the L137 layers.

Ensemble reliability in observation space (spread vs. first-guess error,
binned by spread, one panel per pressure layer and latitude band):

    compute_spread_skill(...)  -> tidy table of binned spread / skill
    plot_spread_skill(...)     -> the reliability diagram itself

Read the departures with ``odb_to_dataset(files,
columns=RELIABILITY_ODB_COLUMNS, varno=2, datum_status=1)`` so the EDA spread
and observation error come along.

The secondary-axis helpers can also be used on their own:

    add_secondary_pl(ax)   -> pressure [hPa] on the right y-axis
    add_secondary_hl(ax)   -> geometric height [km] on the right y-axis
"""

import os
import re

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import (FixedLocator, FixedFormatter, NullLocator,
                               MaxNLocator, ScalarFormatter)
from matplotlib.colors import BoundaryNorm
from scipy.interpolate import interp1d

# ---------------------------------------------------------------------------
# L137 level definition (hybrid level <-> pressure / height)
# ---------------------------------------------------------------------------

DEFAULT_L137_CSV = '/home/ecm3692/Jupyter/L137_def.csv'

# Default tick locations for the secondary axes (in their own units).
DEFAULT_PRESSURE_TICKS = [0.01, 0.1, 1, 10, 100, 1000]     # hPa
DEFAULT_HEIGHT_TICKS = [0, 1, 2, 5, 10, 20, 30, 50, 70]    # km
DEFAULT_LEVEL_TICKS = [1, 20, 40, 60, 80, 100, 120, 137]   # model level

_L137_CACHE = {}


def load_l137(csv_path=DEFAULT_L137_CSV):
    """Load the L137 level definition table.

    Returns a :class:`pandas.DataFrame` with (at least) the columns
    ``ml`` (model/hybrid level, 1..137), ``ph`` (half-level pressure [hPa]),
    ``pf`` (full-level pressure [hPa]) and ``geom_alt_km`` (geometric altitude
    [km]). The result is cached per ``csv_path`` so repeated calls are cheap.
    """
    if csv_path in _L137_CACHE:
        return _L137_CACHE[csv_path]

    df = pd.read_csv(csv_path, sep=';', skipinitialspace=True)
    df.columns = df.columns.str.strip()

    # Drop the ml=0 half level (contains '-' placeholders) and coerce to float.
    df = df[df['ml'] >= 1].copy()
    df['ph'] = df['ph [hPa]'].astype(float)
    df['pf'] = df['pf [hPa]'].astype(float)
    df['geom_alt_km'] = df['geom. alt. [m]'].astype(float) / 1000.0
    df['geop_alt_km'] = df['geop. alt. [m]'].astype(float) / 1000.0

    _L137_CACHE[csv_path] = df
    return df


def _interp_funcs(x, y, log_y=False):
    """Build monotonic forward/inverse interpolators between ``x`` and ``y``.

    ``x`` is the primary-axis coordinate (model level, ascending). ``y`` is the
    secondary quantity (which may increase or decrease with ``x``). Returns
    ``(forward, inverse)`` callables suitable for ``ax.secondary_yaxis``.

    With ``log_y=True`` the interpolation is done in ``log10(y)`` rather than in
    ``y`` itself. That is what you want for pressure, which spans five orders of
    magnitude over the 137 levels and is close to log-linear in level.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if not log_y:
        forward = interp1d(x, y, fill_value='extrapolate')
        order = np.argsort(y)
        inverse = interp1d(y[order], x[order], fill_value='extrapolate')
        return forward, inverse

    ly = np.log10(y)
    _fwd = interp1d(x, ly, fill_value='extrapolate')
    order = np.argsort(ly)
    _inv = interp1d(ly[order], x[order], fill_value='extrapolate')

    def forward(v):
        return 10.0 ** _fwd(v)

    def inverse(v):
        # Guard against the non-positive values matplotlib probes the axis with.
        v = np.asarray(v, dtype=float)
        return _inv(np.log10(np.where(v > 0, v, np.nan)))

    return forward, inverse


def _add_secondary(ax, primary, secondary, ticks, label, fontsize,
                   ticklabelsize, log=False):
    """Attach a secondary right y-axis mapping model level -> ``secondary``."""
    forward, inverse = _interp_funcs(primary, secondary, log_y=log)
    ax2 = ax.secondary_yaxis('right', functions=(forward, inverse))
    ax2.set_ylabel(label, fontsize=fontsize)
    ax2.yaxis.set_major_locator(FixedLocator(ticks))
    ax2.yaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    # The functional scale would otherwise add its own minor ticks, which land
    # between the fixed labels and read as noise (e.g. a stray '3x10^1').
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.tick_params(labelsize=ticklabelsize)
    return ax2


def add_secondary_pl(ax, l137=None, pressure_ticks=None,
                     fontsize=8, ticklabelsize=7, pressure_var='pf'):
    """Add a pressure [hPa] scale on the right y-axis of ``ax``.

    Assumes the primary y-axis is the model/hybrid level (1..137). ``l137`` is
    the level table from :func:`load_l137` (loaded on demand if ``None``).

    ``pressure_var`` selects the column of the L137 table defining the
    level <-> pressure relation: ``'pf'`` (full-level pressure, where the model
    variables actually live -- the default) or ``'ph'`` (half-level pressure).
    The mapping is interpolated in log(pressure).
    """
    if l137 is None:
        l137 = load_l137()
    if pressure_ticks is None:
        pressure_ticks = DEFAULT_PRESSURE_TICKS
    return _add_secondary(ax, l137['ml'].values, l137[pressure_var].values,
                          pressure_ticks, 'Pressure [hPa]',
                          fontsize, ticklabelsize, log=True)


def add_secondary_hl(ax, l137=None, height_ticks=None,
                     fontsize=8, ticklabelsize=7, primary_var='ml'):
    """Add a geometric height [km] scale on the right y-axis of ``ax``.

    ``l137`` is the level table from :func:`load_l137` (loaded on demand if
    ``None``). ``primary_var`` is the L137 column the primary y-axis holds:
    ``'ml'`` (the model/hybrid level, 1..137 -- the default) or ``'pf'``/``'ph'``
    when the primary axis is pressure [hPa] instead.
    """
    if l137 is None:
        l137 = load_l137()
    if height_ticks is None:
        height_ticks = DEFAULT_HEIGHT_TICKS
    return _add_secondary(ax, l137[primary_var].values,
                          l137['geom_alt_km'].values,
                          height_ticks, 'Height [km]',
                          fontsize, ticklabelsize)


def set_primary_pl(ax, l137=None, pressure_ticks=None, pressure_var='pf',
                   fontsize=9, ticklabelsize=None, ylabel='Pressure [hPa]'):
    """Label the primary y-axis of ``ax`` in pressure [hPa].

    Assumes the y data is the model/hybrid level, and *keeps* that spacing --
    only the ticks change, placed at the levels the pressures correspond to.
    Pressure therefore reads as the main axis without stretching the panel the
    way a log-pressure axis would, and the levels stay evenly spaced.

    Pair it with :func:`add_secondary_ml` to keep the model level available on
    the right-hand side.
    """
    if pressure_ticks is None:
        pressure_ticks = DEFAULT_PRESSURE_TICKS
    pos = pressure_to_ml(pressure_ticks, l137, pressure_var=pressure_var)
    ax.yaxis.set_major_locator(FixedLocator(pos))
    ax.yaxis.set_major_formatter(
        FixedFormatter([('%g' % t) for t in pressure_ticks]))
    ax.yaxis.set_minor_locator(NullLocator())
    if ticklabelsize is not None:
        ax.tick_params(axis='y', labelsize=ticklabelsize)
    return ylabel


def add_secondary_ml(ax, l137=None, level_ticks=None,
                     fontsize=8, ticklabelsize=7):
    """Add a model-level scale on the right y-axis of ``ax``.

    The companion of :func:`set_primary_pl`: the y data is already the model
    level, so this is an identity mapping -- it just puts a labelled level
    scale back on the right once the left axis has been relabelled in pressure.
    ``l137`` is accepted for symmetry with the other helpers and not needed.
    """
    if level_ticks is None:
        level_ticks = DEFAULT_LEVEL_TICKS
    ax2 = ax.secondary_yaxis('right', functions=(lambda v: v, lambda v: v))
    ax2.set_ylabel('model level', fontsize=fontsize)
    ax2.yaxis.set_major_locator(FixedLocator(level_ticks))
    ax2.yaxis.set_major_formatter(
        FixedFormatter([str(t) for t in level_ticks]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.tick_params(labelsize=ticklabelsize)
    return ax2


def pressure_to_ml(pressure_hpa, l137=None, pressure_var='pf'):
    """Convert pressure [hPa] to a (fractional) L137 model level.

    Interpolates in log(pressure) using the standard-atmosphere L137 table, so
    e.g. 100 hPa maps onto a non-integer level in the low 70s. Values outside
    the table are extrapolated.

    ``pressure_var`` is the L137 column defining the relation: ``'pf'``
    (full-level, default) or ``'ph'`` (half-level). Use the same value here and
    in :func:`add_secondary_pl` so both y-axes of a panel stay consistent.
    """
    if l137 is None:
        l137 = load_l137()
    _, inverse = _interp_funcs(l137['ml'].values, l137[pressure_var].values,
                               log_y=True)
    return inverse(np.asarray(pressure_hpa, dtype=float))


def ml_to_pressure(ml, l137=None, pressure_var='pf'):
    """Convert a (fractional) L137 model level to pressure [hPa].

    The inverse of :func:`pressure_to_ml`, interpolating in log(pressure) with
    the same table and ``pressure_var``, so a level -> pressure -> level round
    trip is a no-op. Used to put pressure on the primary y-axis of the panel
    plots.
    """
    if l137 is None:
        l137 = load_l137()
    forward, _ = _interp_funcs(l137['ml'].values, l137[pressure_var].values,
                               log_y=True)
    return forward(np.asarray(ml, dtype=float))


# ---------------------------------------------------------------------------
# Region area means
# ---------------------------------------------------------------------------

DEFAULT_REGIONS = [
    ('Global', -90, 90),
    ('NH', 23.5, 90),
    ('SH', -90, -23.5),
    ('Tropics', -23.5, 23.5),
]


def area_mean(ds, var, lat_min, lat_max):
    """cos(lat)-weighted area mean over a latitude band.

    Handles both regular grids with separate ``latitude``/``longitude``
    dimensions and flattened grids with a single ``values`` dimension along
    which ``latitude`` varies. Returns an :class:`xarray.DataArray` with dims
    ``(time, hybrid)`` (coordinates preserved), so downstream differences
    auto-align on matching dates.
    """
    da = ds[var]
    lat = ds['latitude']
    mask = (lat >= lat_min) & (lat <= lat_max)
    weights = np.cos(np.radians(lat))

    # Reduce over the horizontal dimensions, keeping (time, hybrid).
    reduce_dims = [d for d in da.dims if d not in ('time', 'hybrid')]
    return da.where(mask).weighted(weights).mean(dim=reduce_dims)


def compute_region_means(datasets, var, regions=None):
    """Compute area means per dataset and region.

    ``datasets`` is a dict ``{label: xr.Dataset}`` (order preserved). Returns
    ``means[label][region_name]`` with arrays of shape ``(time, hybrid)``.
    """
    if regions is None:
        regions = DEFAULT_REGIONS
    means = {}
    for label, ds in datasets.items():
        means[label] = {}
        for rname, lat_min, lat_max in regions:
            means[label][rname] = area_mean(ds, var, lat_min, lat_max)
    return means


# ---------------------------------------------------------------------------
# obstat departure files (observation space)
# ---------------------------------------------------------------------------

# Column indices of the (headerless, space-separated) USER.<obstype>.* files.
OBSTAT_COLUMNS = {
    'latitude': 1,
    'longitude': 2,
    'pressure': 3,        # [Pa] in the file, converted to hPa on read
    'obsvalue': 5,
    'an_depar': 6,
    'fg_depar': 7,
}

# Missing-data sentinel used throughout the obstat files.
OBSTAT_MISSING = -2147483647.

# Columns that are pressures [Pa] and get scaled to hPa on read.
_OBSTAT_PRESSURE_COLUMNS = ('pressure',)

_OBSTAT_DATE_RE = re.compile(r'(\d{10})')


def read_obstat_gz(path, columns=None, date=None, missing=OBSTAT_MISSING):
    """Read one gzipped obstat file into a tidy observation DataFrame.

    Parameters
    ----------
    path : str
        Path to a ``USER.<obstype>.<exp>.<YYYYMMDDHH>.gz`` file.
    columns : dict {name: column_index}, optional
        Which columns to keep. Defaults to :data:`OBSTAT_COLUMNS`.
    date : datetime-like, optional
        Analysis date of the file. By default the first 10-digit group in the
        filename is parsed as ``%Y%m%d%H``.
    missing : float
        Sentinel replaced by NaN (obstat uses ``-2147483647.``). Note that
        whole columns can be missing -- e.g. ``an_depar`` is often unset in
        first-guess departure files -- so check before relying on one.

    Returns
    -------
    pandas.DataFrame with one row per observation, a ``time`` column, and
    ``pressure`` converted from Pa to hPa.
    """
    if columns is None:
        columns = OBSTAT_COLUMNS
    if date is None:
        m = _OBSTAT_DATE_RE.search(os.path.basename(path))
        if m is None:
            raise ValueError("no YYYYMMDDHH date found in filename: %s" % path)
        date = pd.to_datetime(m.group(1), format='%Y%m%d%H')

    raw = pd.read_csv(path, compression='gzip', delimiter=' ', header=None,
                      usecols=sorted(columns.values()))
    df = pd.DataFrame({name: raw[idx].astype(float)
                       for name, idx in columns.items()})
    df = df.mask(df == missing)
    for name in _OBSTAT_PRESSURE_COLUMNS:
        if name in df:
            df[name] = df[name] / 100.0        # Pa -> hPa
    df.insert(0, 'time', date)
    return df


def obstat_to_dataset(files, columns=None, missing=OBSTAT_MISSING):
    """Read a list of gzipped obstat files into one flat observation Dataset.

    Returns an :class:`xarray.Dataset` with a single ``obs`` dimension holding
    every observation of every file, a ``time`` coordinate along it, and one
    variable per entry of ``columns`` (``latitude``, ``longitude``,
    ``pressure`` [hPa], ``obsvalue``, ``an_depar``, ``fg_depar`` by default).

    Keeping the observations un-aggregated means any statistic (mean, std,
    rms, count) over any latitude band can be computed afterwards -- see
    :func:`compute_obs_stats`.
    """
    frames = [read_obstat_gz(f, columns=columns, missing=missing)
              for f in files]
    df = pd.concat(frames, ignore_index=True)

    ds = xr.Dataset(
        data_vars={c: ('obs', df[c].values)
                   for c in df.columns if c != 'time'},
        coords={'time': ('obs', df['time'].values)},
    )
    ds['pressure'].attrs['units'] = 'hPa'
    return ds


# ---------------------------------------------------------------------------
# ODB / MARS .mfb files (observation space)
# ---------------------------------------------------------------------------

#: ODB column names behind the tidy names used downstream. Same names as the
#: obstat reader produces, so both feed :func:`compute_obs_stats`.
ODB_COLUMNS = {
    'latitude': 'lat@hdr',
    'longitude': 'lon@hdr',
    'pressure': 'vertco_reference_1@body',   # [Pa] for vertco_type=1
    'obsvalue': 'obsvalue@body',
    'an_depar': 'an_depar@body',
    'fg_depar': 'fg_depar@body',
}

#: Columns read to build the analysis ``time`` (date + cycle hour).
ODB_DATE_COLUMNS = ('andate', 'antime')

#: Columns read only to filter rows; not kept in the output.
ODB_FILTER_COLUMNS = {'varno': 'varno@body', 'reportype': 'reportype',
                      'datum_status': 'datum_status@body'}

# Columns that are pressures [Pa] and get scaled to hPa on read.
_ODB_PRESSURE_COLUMNS = ('pressure',)


def _odb_time(andate, antime):
    """Combine ODB ``andate`` (YYYYMMDD) and ``antime`` (HHMMSS) into datetimes.

    Only the (few) distinct date/cycle combinations are actually parsed, which
    keeps this cheap on the multi-million-row arrays ODB files produce.
    """
    key = (np.asarray(andate, dtype=np.int64) * 100
           + np.asarray(antime, dtype=np.int64) // 10000)
    uniq, inverse = np.unique(key, return_inverse=True)
    stamps = pd.to_datetime(uniq.astype(str), format='%Y%m%d%H')
    return stamps.values[inverse]


def read_odb(path, columns=None, varno=None, reportype=None,
             datum_status=None, dtype=np.float32, odc_kwargs=None):
    """Read one ODB (.mfb) file into a tidy observation DataFrame.

    Parameters
    ----------
    path : str
        Path to an ODB file as retrieved from MARS (``type=mfb``).
    columns : dict {name: odb_column}, optional
        Which columns to keep and what to call them. Defaults to
        :data:`ODB_COLUMNS`.
    varno : int or sequence of int, optional
        Keep only these ``varno@body`` (2 = temperature, 3/4 = u/v, 29 = RH).
        Files retrieved with a ``where varno@body==...`` filter already contain
        a single variable, in which case this is a no-op.
    reportype : int or sequence of int, optional
        Keep only these ``reportype`` (e.g. 16045 for land TEMP).
    datum_status : int or sequence of int, optional
        Keep only these ``datum_status@body`` (1 = active, i.e. assimilated).
    dtype : numpy dtype
        Dtype of the floating-point columns. ``float32`` halves the memory of
        the flat observation arrays and is ample for departures.
    odc_kwargs : dict, optional
        Extra keyword arguments forwarded to ``odc.read_odb``.

    Returns
    -------
    pandas.DataFrame with one row per observation, a ``time`` column built from
    ``andate``/``antime``, and ``pressure`` converted from Pa to hPa.
    """
    import earthkit.data as ekd          # imported lazily: heavy dependency

    if columns is None:
        columns = ODB_COLUMNS

    filters = {}
    if varno is not None:
        filters['varno'] = np.atleast_1d(varno)
    if reportype is not None:
        filters['reportype'] = np.atleast_1d(reportype)
    if datum_status is not None:
        filters['datum_status'] = np.atleast_1d(datum_status)

    # One read pass: the wanted columns, the date columns, and any column only
    # needed to apply a filter.
    read_columns = (tuple(columns.values()) + tuple(ODB_DATE_COLUMNS)
                    + tuple(ODB_FILTER_COLUMNS[f] for f in filters))
    kwargs = {'columns': tuple(dict.fromkeys(read_columns))}
    if odc_kwargs:
        kwargs.update(odc_kwargs)
    raw = ekd.from_source('file', path).to_pandas(odc_read_odb_kwargs=kwargs)

    keep = np.ones(len(raw), dtype=bool)
    for name, wanted in filters.items():
        keep &= np.isin(raw[ODB_FILTER_COLUMNS[name]].values, wanted)
    if not keep.all():
        raw = raw[keep]

    df = pd.DataFrame({name: raw[col].to_numpy(dtype=dtype)
                       for name, col in columns.items()})
    for name in _ODB_PRESSURE_COLUMNS:
        if name in df:
            df[name] = df[name] / 100.0    # Pa -> hPa
    df.insert(0, 'time', _odb_time(raw['andate'].values, raw['antime'].values))
    return df


def select_dates(ds, date_range):
    """Keep the observations of a flat ``obs`` Dataset inside ``date_range``.

    ``date_range`` is a ``(start, end)`` pair of anything :class:`pandas.Timestamp`
    accepts (e.g. ``'2007-06-01'``, ``'2007-06-15T12'``); either end may be
    None for an open interval. The interval is half-open, ``start <= time <
    end``, so ``('2007-06-01', '2007-06-16')`` covers 1-15 June inclusive.
    """
    if date_range is None:
        return ds
    start, end = date_range
    time = ds['time'].values
    keep = np.ones(time.shape, dtype=bool)
    if start is not None:
        keep &= time >= np.datetime64(pd.Timestamp(start))
    if end is not None:
        keep &= time < np.datetime64(pd.Timestamp(end))
    return ds.isel(obs=np.flatnonzero(keep))


def odb_to_dataset(files, columns=None, varno=None, reportype=None,
                   datum_status=None, dtype=np.float32, odc_kwargs=None,
                   date_range=None):
    """Read one or more ODB files into one flat observation Dataset.

    The counterpart of :func:`obstat_to_dataset` for ODB/MARS ``.mfb`` files:
    same output layout (a single ``obs`` dimension, a ``time`` coordinate along
    it, ``pressure`` in hPa), so the result can be handed straight to
    :func:`compute_obs_stats` / :func:`plot_pl_timeseries`.

    ``files`` may be a single path or a list of paths. Unlike the obstat files
    the analysis date is read from the data itself (``andate``/``antime``), not
    from the filename. ``date_range`` optionally restricts the analysis times
    to a ``(start, end)`` interval, see :func:`select_dates`.
    """
    if isinstance(files, str):
        files = [files]
    frames = [read_odb(f, columns=columns, varno=varno, reportype=reportype,
                       datum_status=datum_status, dtype=dtype,
                       odc_kwargs=odc_kwargs) for f in files]
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

    ds = xr.Dataset(
        data_vars={c: ('obs', df[c].values)
                   for c in df.columns if c != 'time'},
        coords={'time': ('obs', df['time'].values)},
    )
    if 'pressure' in ds:
        ds['pressure'].attrs['units'] = 'hPa'
    return select_dates(ds, date_range)


# ---------------------------------------------------------------------------
# Pressure binning
# ---------------------------------------------------------------------------

def l137_bins(l137=None, pressure_var='pf'):
    """Bin edges/centres of the L137 layers, in hPa.

    Returns ``(edges, centres)`` with 138 edges -- the half-level pressures,
    ``ph``, prefixed by the model top at 0 hPa -- and 137 centres, the
    ``pressure_var`` column (full-level pressure by default). Binning
    observations with these puts one bin on each model level, so the y axis of
    :func:`plot_pl_timeseries` becomes the model level exactly rather than an
    interpolated position.
    """
    if l137 is None:
        l137 = load_l137()
    edges = np.concatenate([[0.0], l137['ph'].values])
    return edges, l137[pressure_var].values


def _resolve_bins(pressure_bins, l137=None, pressure_var='pf'):
    """Normalise the ``pressure_bins`` argument to ``(edges, centres)``.

    Accepts ``'l137'`` (the model layers), a 1-D array of ``n+1`` bin edges
    [hPa] (centres become the geometric mean of each pair, matching the
    log-pressure axis), or an explicit ``(edges, centres)`` pair.
    """
    if isinstance(pressure_bins, str):
        if pressure_bins != 'l137':
            raise ValueError("unknown pressure_bins %r, expected 'l137', an "
                             "array of edges, or an (edges, centres) pair"
                             % pressure_bins)
        return l137_bins(l137, pressure_var=pressure_var)

    if (isinstance(pressure_bins, tuple) and len(pressure_bins) == 2
            and np.ndim(pressure_bins[0]) == 1
            and len(pressure_bins[0]) == len(pressure_bins[1]) + 1):
        return (np.asarray(pressure_bins[0], dtype=float),
                np.asarray(pressure_bins[1], dtype=float))

    edges = np.asarray(pressure_bins, dtype=float)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError("pressure_bins must be at least two bin edges")
    return edges, np.sqrt(edges[:-1] * edges[1:])


def bin_pressure(pressure, edges, centres, clip=True):
    """Map pressures [hPa] onto bin centres.

    Values below the first / above the last edge are pulled into the outermost
    bin when ``clip`` is True (the default -- near-surface observations do go
    below the standard-atmosphere bottom level) and set to NaN otherwise.
    """
    p = np.asarray(pressure, dtype=float)
    idx = np.digitize(p, edges) - 1
    if clip:
        idx = np.clip(idx, 0, len(centres) - 1)
        return np.asarray(centres, dtype=float)[idx]
    inside = (idx >= 0) & (idx < len(centres))
    out = np.full(p.shape, np.nan)
    out[inside] = np.asarray(centres, dtype=float)[idx[inside]]
    return out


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
        :func:`plot_pl_timeseries` so bin centres land on whole model levels.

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


# ---------------------------------------------------------------------------
# Shared panel-drawing core
# ---------------------------------------------------------------------------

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

    ``vlines`` is as for :func:`plot_ml_timeseries`. For the dict form each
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
    the ``ydim`` coordinate is the model level (integer or fractional). Shared
    by :func:`plot_ml_timeseries` and :func:`plot_pl_timeseries`; see those for
    the meaning of the individual arguments.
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
        if diff_pair is None:
            if len(labels) < 2:
                raise ValueError("diff=True needs at least two datasets")
            diff_pair = (labels[0], labels[1])
        # Normalise to a list of (a, b) pairs.
        if isinstance(diff_pair[0], str):
            pairs = [tuple(diff_pair)]
        else:
            pairs = [tuple(p) for p in diff_pair]
        for i, (a, b) in enumerate(pairs):
            key = '__diff%d__' % i
            means[key] = {}
            for rname in region_names:
                if diff_abs:
                    d = np.abs(means[a][rname]) - np.abs(means[b][rname])
                else:
                    d = means[a][rname] - means[b][rname]
                if diff_pct:
                    # Percentage change relative to the reference dataset b.
                    # The denominator is always |b|, so the sign of the
                    # percentage is the sign of the change itself even where
                    # the reference statistic is negative.
                    ref = np.abs(means[b][rname])
                    if diff_pct_min_ref is not None:
                        ref = ref.where(ref >= diff_pct_min_ref)
                    d = 100.0 * d / ref.where(ref != 0)
                means[key][rname] = d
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

    # if absolute difference, set label to 'abs. difference'
    label_diff = 'diff. abs fg_depar' if diff_abs else 'difference'
    if diff_pct:
        label_diff = ('change in abs fg_depar [%]' if diff_abs
                      else 'relative difference [%]')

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


# ---------------------------------------------------------------------------
# Main plotting routines
# ---------------------------------------------------------------------------

def plot_ml_timeseries(datasets, var='t', regions=None, time_freq=None,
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
                       vmax_frac=1.0, title=None, return_data=False,
                       figsize_x=4, figsize_y=4, vlines=None):
    """Plot (time x model-level) mean fields, one row per dataset.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}
        Datasets to plot, one row each (order preserved). Each must contain
        ``var`` with dims (time, hybrid, ...) plus ``latitude`` and a ``time``
        and ``hybrid`` coordinate.
    var : str
        Variable name to plot (default ``'t'``).
    regions : list of (name, lat_min, lat_max), optional
        Columns of the figure. Defaults to Global / NH / SH / Tropics.
    time_freq : str, optional
        Frequency the timeseries is averaged onto before plotting, e.g.
        ``'1D'`` to turn 6-hourly fields into daily means, or ``'5D'`` /
        ``'1MS'`` for longer aggregates. Any pandas offset alias works.
        ``None`` (the default) plots every time step as it is. Periods with no
        data show up as gaps. The counterpart of the ``time_freq`` of
        :func:`plot_pl_timeseries`.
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
        Restrict the plot to this inclusive model-level range, e.g. ``(1, 64)``.
        Defaults to all levels.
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
        DataArray each panel shows, with dims ``(time, level)``. The rows are
        the dataset labels plus ``'<a>-<b>'`` for each difference row.
    """
    if regions is None:
        regions = DEFAULT_REGIONS
    l137 = load_l137(l137_csv)

    labels = list(datasets.keys())
    region_names = [r[0] for r in regions]
    means = compute_region_means(datasets, var, regions)

    # Optionally average the timeseries onto a coarser frequency. Done after
    # the area mean, which changes nothing: the cos(lat) weights do not depend
    # on time, so averaging in space first and in time afterwards gives exactly
    # the same numbers as the other way round.
    if time_freq is not None:
        for key in means:
            for rname in means[key]:
                means[key][rname] = (means[key][rname].sortby('time')
                                     .resample(time=time_freq).mean())

    # Optionally restrict to a model-level range (inclusive). hybrid is sorted
    # ascending (1..137), so a slice selects the range cleanly.
    if level_range is not None:
        lo, hi = level_range
        for key in means:
            for rname in means[key]:
                means[key][rname] = means[key][rname].sel(hybrid=slice(lo, hi))

    fig, axes, data = _plot_panels(
        means, labels, region_names, 'hybrid',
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
        cbar_label=var, figsize_x=figsize_x, figsize_y=figsize_y,
        vlines=vlines)
    return (fig, axes, data) if return_data else (fig, axes)


def plot_pl_timeseries(datasets, var='fg_depar', stat='mean', regions=None,
                       pressure_dim='pressure', lat_var='latitude',
                       pressure_bins=None, min_count=0, time_freq=None,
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
    """Plot (time x level) statistics of observation-space data.

    Same layout as :func:`plot_ml_timeseries`, but the input is a flat
    observation dataset on pressure levels (e.g. the obstat GPSRO departures
    read with :func:`obstat_to_dataset`). Per dataset and latitude band the
    observations are reduced to a (time, pressure) statistic with
    :func:`compute_obs_stats`, and the pressure coordinate is then converted to
    a fractional L137 model level with :func:`pressure_to_ml`. That puts the
    model level on the primary y-axis with pressure as a reference on the
    right, directly comparable with the model-level plots. Only the y positions
    are remapped; the statistics themselves are not interpolated.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}
        One row per dataset (order preserved). Each holds one observation per
        entry of an ``obs`` dimension, with ``time``, ``latitude``,
        ``pressure`` [hPa] and the departure variable -- as returned by
        :func:`obstat_to_dataset` or :func:`odb_to_dataset`.
    var : str
        Observation-space variable to reduce, e.g. ``'fg_depar'``.
    stat : {'mean', 'std', 'rms', 'count', 'meanabs'}
        Statistic computed per (time, pressure) bin within each latitude band.
    regions : list of (name, lat_min, lat_max), optional
        Columns of the figure. Defaults to Global / NH / SH / Tropics.
    pressure_dim : str
        Name of the pressure variable in the datasets [hPa].
    lat_var : str
        Name of the latitude variable in the datasets.
    pressure_bins : {'l137', array of edges, (edges, centres)}, optional
        Bin the observations in the vertical before computing the statistic --
        required for data reported at arbitrary pressures such as radiosondes.
        ``'l137'`` gives one bin per model level. See
        :func:`compute_obs_stats`.
    min_count : int
        Blank out bins with fewer than this many observations.
    time_freq : str, optional
        Pandas frequency the observation times are floored to, e.g. ``'1D'``
        to merge the analysis cycles into daily columns.
    level_range : (min, max), optional
        Model-level range to show, e.g. ``(1, 64)`` to match a model-level
        plot. Applied as y-limits (the data is not sliced, so automatic colour
        limits still reflect all levels present).
    cbar_label : str, optional
        Label for the colorbars of the non-difference rows. Defaults to
        ``'{stat} {var}'``.
    return_data : bool
        If True, also return the data drawn in the panels. See Returns.
    vlines : list of dates or dict {label: date}, optional
        Dashed vertical date lines on every panel; see
        :func:`plot_ml_timeseries`. ``None`` (default) draws nothing.

    All remaining parameters behave as in :func:`plot_ml_timeseries`.

    Returns
    -------
    fig, axes : the created figure and the (n_rows, n_cols) array of axes.
    data : only with ``return_data=True``, ``data[row][region]`` -- the exact
        DataArray each pcolormesh shows, with dims ``(time, model_level)`` and
        the corresponding ``pressure`` [hPa] as a second coordinate. The rows
        are the dataset labels plus ``'<a>-<b>'`` for each difference row, so
        e.g. ``data['5975-5976']['Global'].mean('time')`` is the time-mean
        vertical profile of the change.
    """
    if regions is None:
        regions = DEFAULT_REGIONS
    region_names = [r[0] for r in regions]
    l137 = load_l137(l137_csv)

    labels = list(datasets.keys())

    means = compute_obs_stats(datasets, var=var, stat=stat, regions=regions,
                              pressure_var=pressure_dim, lat_var=lat_var,
                              pressure_bins=pressure_bins,
                              min_count=min_count, time_freq=time_freq,
                              l137=l137, l137_pressure_var=pressure_var)
    for label in means:
        for rname in means[label]:
            da = means[label][rname]
            plev = da[pressure_dim].values
            ml = pressure_to_ml(plev, l137, pressure_var=pressure_var)
            # Swap the pressure coordinate for the equivalent model level; the
            # values are untouched, only their y positions change. The pressure
            # is kept alongside as a non-dimension coordinate, so it survives
            # into the data returned by ``return_data``.
            means[label][rname] = (da.assign_coords({pressure_dim: ml})
                                     .rename({pressure_dim: 'model_level'})
                                     .assign_coords(
                                         pressure=('model_level', plev)))

    fig, axes, data = _plot_panels(
        means, labels, region_names, 'model_level',
        diff=diff, diff_pair=diff_pair, diff_abs=diff_abs,
        diff_pct=diff_pct, diff_pct_min_ref=diff_pct_min_ref,
        primary=primary, secondary=secondary, details=details,
        xlabels_per_row=xlabels_per_row, hspace=hspace,
        xticks_max=xticks_max,
        vmin=vmin, vmax=vmax, vmin_diff=vmin_diff, vmax_diff=vmax_diff,
        n_levels=n_levels, n_levels_diff=n_levels_diff, ylim=level_range,
        l137=l137, pressure_ticks=pressure_ticks, level_ticks=level_ticks,
        pressure_var=pressure_var,
        cmap=cmap, cmap_diff=cmap_diff, vmax_frac=vmax_frac, title=title,
        cbar_label=(cbar_label if cbar_label is not None
                    else '%s %s' % (stat, var)),figsize_x=figsize_x, figsize_y=figsize_y,
        vlines=vlines)
    return (fig, axes, data) if return_data else (fig, axes)


# ---------------------------------------------------------------------------
# Line plots of region means at selected levels
# ---------------------------------------------------------------------------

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
    figure). Complements the colour plots of :func:`plot_ml_timeseries` when a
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
        Pandas frequency to average onto, as in :func:`plot_ml_timeseries`.
    diff : bool
        If True, add under each level a shorter panel row with ``a - b`` and a
        zero line. Computed on the dates common to both datasets only.
    diff_pair : (label_a, label_b), optional
        Datasets to difference. Defaults to the first two.
    vlines : list of dates or dict {label: date}, optional
        Dashed vertical lines on every panel; see :func:`plot_ml_timeseries`.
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
        if diff_pair is None:
            if len(labels) < 2:
                raise ValueError("diff=True needs at least two datasets")
            diff_pair = (labels[0], labels[1])
        pair = tuple(diff_pair)
        if len(pair) != 2 or any(p not in datasets for p in pair):
            raise ValueError("diff_pair must be two dataset labels, got %r"
                             % (diff_pair,))
    diff_name = '%s-%s' % pair if diff else None

    if colors is None:
        cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
        colors = {l: cycle[i % len(cycle)] for i, l in enumerate(labels)}
    elif not isinstance(colors, dict):
        colors = {l: colors[i % len(colors)] for i, l in enumerate(labels)}

    means = compute_region_means(datasets, var, regions)
    if time_freq is not None:
        for key in means:
            for rname in means[key]:
                means[key][rname] = (means[key][rname].sortby('time')
                                     .resample(time=time_freq).mean())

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


# ---------------------------------------------------------------------------
# Timeseries of averaged vertical ranges (model or pressure bands)
# ---------------------------------------------------------------------------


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


def plot_level_range_timeseries(datasets, var='fg_depar', ranges=None,
                               level_dim='hybrid', time_dim='time',
                               lat_var=None, lat_bounds=None,
                               colors=None, markers=None, title=None,
                               figsize_x=7, figsize_y=3, zero_line=False,
                               xlabel=None, ylabel=None, ylim=None,
                               return_data=False):
    """Draw timeseries of the mean over specified model-level ranges.

    This matches the notebook style where multiple pressure or model-level bands
    are averaged vertically and then plotted as lines against time. Each range
    produces one subplot, and each dataset gets one line per subplot.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}
        Datasets to plot; each must contain ``var`` and the chosen vertical
        coordinate (``hybrid`` by default).
    var : str
        Variable to average within each selected level band.
    ranges : sequence of (lo, hi)
        Intervals over which to average, e.g. ``[(10, 20), (20, 40)]``.
    level_dim : str
        Name of the vertical dimension to average over.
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
    if not datasets:
        raise ValueError("datasets must not be empty")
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


def plot_pressure_range_timeseries(datasets, var='fg_depar', ranges=None,
                                 pressure_dim='pressure', time_dim='time',
                                 lat_var=None, lat_bounds=None,
                                 colors=None, markers=None, title=None,
                                 figsize_x=7, figsize_y=3, zero_line=False,
                                 xlabel=None, ylabel=None, ylim=None,
                                 return_data=False):
    """Convenience wrapper for averaging over pressure ranges and plotting them.

    This is equivalent to :func:`plot_level_range_timeseries`, but the vertical
    dimension is treated as pressure [hPa] rather than model level.
    """
    return plot_level_range_timeseries(
        datasets, var=var, ranges=ranges, level_dim=pressure_dim,
        time_dim=time_dim, lat_var=lat_var, lat_bounds=lat_bounds,
        colors=colors, markers=markers, title=title,
        figsize_x=figsize_x, figsize_y=figsize_y, zero_line=zero_line,
        xlabel=xlabel, ylabel=ylabel, ylim=ylim,
        return_data=return_data)


# ---------------------------------------------------------------------------
# Vertical profiles of a departure statistic (period mean, with error bars)
# ---------------------------------------------------------------------------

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
    :func:`plot_pl_timeseries`.

    For radiances the ``pressure`` of an observation is the weighting-function
    peak of its channel, so the y-axis reads as the impact height of the
    channel; pass ``point_labels`` to name the channels on the right-hand side.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}
        Flat observation datasets, as for :func:`plot_pl_timeseries`.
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


# ---------------------------------------------------------------------------
# Ensemble reliability (spread-skill) diagrams
# ---------------------------------------------------------------------------

#: ODB columns needed for the spread-skill diagnostics: those of
#: :data:`ODB_COLUMNS` plus the EDA spread and the assigned observation error,
#: both in observation space. Pass as ``columns=`` to :func:`odb_to_dataset`.
RELIABILITY_ODB_COLUMNS = dict(ODB_COLUMNS,
                               eda_spread='eda_spread@errstat',
                               obs_error='obs_error@errstat')

#: Pressure layers [hPa] used by default for the reliability diagrams.
DEFAULT_RELIABILITY_LAYERS = [(0, 3), (3, 30), (30, 100), (100, 300),
                              (300, 600), (600, 900), (900, 1030)]

#: Latitude bands used by default for the reliability diagrams (no global
#: column: extratropical and tropical spread behave too differently).
DEFAULT_RELIABILITY_REGIONS = [
    ('NH', 23.5, 90),
    ('SH', -90, -23.5),
    ('Tropics', -23.5, 23.5),
]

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


def compute_spread_skill(datasets, layers=None, regions=None, n_bins=10,
                         depar_var='fg_depar', spread_var='eda_spread',
                         obserr_var='obs_error', spread_scale=1.0,
                         obs_error_mode='obs', sqrt=True, min_count=None,
                         pressure_var='pressure', lat_var='latitude'):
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
        ``n_bins + 1``.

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
                edges = np.quantile(ss, np.linspace(0, 1, n_bins + 1))
                idx = np.digitize(ss, edges[1:-1], right=True)
                for b in range(n_bins):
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


def plot_spread_skill(datasets=None, layers=None, regions=None, n_bins=10,
                      depar_var='fg_depar', spread_var='eda_spread',
                      obserr_var='obs_error', spread_scale=1.0,
                      obs_error_mode='obs', sqrt=True, min_count=None,
                      pressure_var='pressure', lat_var='latitude',
                      table=None, details=None, legend_ratio=True,
                      colors=None, vmax=None, xlabel=None, ylabel=None,
                      title=None, figsize_x=3, figsize_y=3, add_legend=True):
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
            pressure_var=pressure_var, lat_var=lat_var)

    labels = (list(datasets.keys()) if datasets is not None
              else list(dict.fromkeys(table['dataset'])))
    region_names = ([r[0] for r in regions] if regions is not None
                    else list(dict.fromkeys(table['region'])))
    if layers is not None:
        layers = _normalise_level_ranges(layers)
    else:
        layers = sorted(set(zip(table['p_lo'], table['p_hi'])))
    det = _details_dict(details, labels)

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
                # First dataset solid, the others dashed and lighter, so a
                # reference experiment stands out.
                style, alpha = ('o-', 1.) if i == 0 else ('.--', .7)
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


# ---------------------------------------------------------------------------
# Gridded surface/column fields: latitude-time (Hovmoller) diagrams
# ---------------------------------------------------------------------------

def grib_to_dataarray(path, name=None):
    """Read a single-parameter GRIB file on a regular lat/lon (or regular
    Gaussian) grid into a ``DataArray`` with dims
    ``(number, time, latitude, longitude)``.

    ``number`` is the ensemble member; files without a ``number`` key get a
    single member 0. Uses ``earthkit.data`` fieldlists directly (not
    ``to_xarray``, which needs the eckit library). ``time`` is the GRIB valid
    datetime.
    """
    import earthkit.data as ekd
    fl = ekd.from_source('file', path).to_fieldlist()
    geo = fl[0].geography
    lat2d, lon2d = np.asarray(geo.latitudes()), np.asarray(geo.longitudes())
    if lat2d.ndim != 2:
        raise ValueError('grib_to_dataarray needs a regular (2D) lat/lon grid')
    times = np.asarray(pd.to_datetime(fl.metadata('valid_datetime')))
    try:
        numbers = np.asarray(fl.metadata('number'), dtype=int)
    except KeyError:
        numbers = np.zeros(len(fl), dtype=int)
    ut, un = np.unique(times), np.unique(numbers)
    data = np.full((len(un), len(ut)) + lat2d.shape, np.nan, dtype=np.float32)
    vals = fl.to_numpy()
    data[np.searchsorted(un, numbers), np.searchsorted(ut, times)] = vals
    return xr.DataArray(
        data,
        dims=('number', 'time', 'latitude', 'longitude'),
        coords={'number': un, 'time': ut,
                'latitude': lat2d[:, 0], 'longitude': lon2d[0, :]},
        name=name or fl[0].metadata('shortName'),
        attrs={'units': fl[0].metadata('units'), 'long_name': fl[0].metadata('name')},
    )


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


# ---------------------------------------------------------------------------
# Observation-space latitude-time (Hovmoller) diagrams, one panel per layer
# ---------------------------------------------------------------------------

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


def grib_ml_to_dataset(path, number=0):
    """Read a model-level GRIB file (regular lat/lon or Gaussian grid) into a
    ``Dataset`` that :func:`plot_ml_timeseries` accepts: one variable named
    after the GRIB ``shortName`` with dims ``(time, hybrid, latitude,
    longitude)``.

    ``number`` selects the ensemble member (default 0); files without a
    ``number`` key are taken as they are. Uses ``earthkit.data`` fieldlists
    directly (``to_xarray`` needs the eckit library).
    """
    import earthkit.data as ekd
    fl = ekd.from_source('file', path).to_fieldlist()
    try:
        nums = np.asarray(fl.metadata('number'), dtype=int)
        fl = fl[np.flatnonzero(nums == number).tolist()]
        if len(fl) == 0:
            raise KeyError(f'member {number} not in {path}')
    except KeyError as e:
        if 'member' in str(e):
            raise
    geo = fl[0].geography
    lat2d, lon2d = np.asarray(geo.latitudes()), np.asarray(geo.longitudes())
    times = np.asarray(pd.to_datetime(fl.metadata('valid_datetime')))
    levels = np.asarray(fl.metadata('level'), dtype=int)
    ut, ul = np.unique(times), np.unique(levels)
    data = np.full((len(ut), len(ul)) + lat2d.shape, np.nan, dtype=np.float32)
    data[np.searchsorted(ut, times), np.searchsorted(ul, levels)] = fl.to_numpy()
    name = fl[0].metadata('shortName')
    return xr.Dataset(
        {name: (('time', 'hybrid', 'latitude', 'longitude'), data,
                {'units': fl[0].metadata('units')})},
        coords={'time': ut, 'hybrid': ul,
                'latitude': lat2d[:, 0], 'longitude': lon2d[0, :]})


def plot_ml_latitude(datasets, var='o3', date=None, diff=True, cmap='viridis',
                     diff_cmap='RdBu_r', vmin=None, vmax=None, diff_lim=None,
                     pressure_ticks=None, level_range=None, label=None,
                     figsize=None, title=None):
    """Zonal-mean field on a given date: model level (y) vs latitude (x).

    ``datasets`` is a dict ``{label: xr.Dataset}`` with ``var`` of dims
    ``(time, hybrid, latitude, longitude)`` (e.g. from
    :func:`grib_ml_to_dataset`), one column per dataset. ``date`` is anything
    :class:`pandas.Timestamp` accepts; the nearest time step is used (default:
    the first time of the first dataset). With ``diff=True`` and two datasets
    a third column shows second minus first. Colour limits are shared between
    the datasets; pressure [hPa] is shown on the right of the last panel.
    Returns ``(fig, axes)``.
    """
    labels = list(datasets)
    first = datasets[labels[0]]
    date = first['time'].values[0] if date is None else np.datetime64(pd.Timestamp(date))
    zm = {}
    for k, d in datasets.items():
        z = d[var].sel(time=date, method='nearest').mean('longitude')
        if level_range is not None:
            z = z.sel(hybrid=slice(*level_range))
        zm[k] = z
    actual = pd.Timestamp(datasets[labels[0]][var].sel(time=date, method='nearest')['time'].values)

    do_diff = diff and len(labels) == 2
    ncols = len(labels) + int(do_diff)
    fig, axes = plt.subplots(1, ncols, sharey=True, squeeze=False,
                             figsize=figsize or (4.5 * ncols, 4))
    axes = axes[0]
    vals = np.concatenate([z.values.ravel() for z in zm.values()])
    vmin = np.nanmin(vals) if vmin is None else vmin
    vmax = np.nanmax(vals) if vmax is None else vmax
    units = first[var].attrs.get('units', '')
    label = label or f'{var} [{units}]'

    for ax, k in zip(axes, labels):
        pc = ax.pcolormesh(zm[k]['latitude'], zm[k]['hybrid'], zm[k],
                           cmap=cmap, vmin=vmin, vmax=vmax, shading='nearest')
        ax.set_title(k)
        cb = fig.colorbar(pc, ax=ax, label=label, orientation='horizontal', pad=0.15)
        cb.formatter = ScalarFormatter(useMathText=True)
        cb.locator = MaxNLocator(4)
        cb.update_ticks()
    if do_diff:
        d = zm[labels[1]] - zm[labels[0]]
        lim = diff_lim or float(np.nanmax(np.abs(d.values)))
        ax = axes[-1]
        pc = ax.pcolormesh(d['latitude'], d['hybrid'], d, cmap=diff_cmap,
                           vmin=-lim, vmax=lim, shading='nearest')
        ax.set_title(f'{labels[1]} - {labels[0]}')
        cb = fig.colorbar(pc, ax=ax, label=f'difference [{units}]',
                          orientation='horizontal', pad=0.15)
        cb.locator = MaxNLocator(4)
        cb.update_ticks()

    for ax in axes:
        ax.set_xlabel('Latitude [deg N]')
        ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    axes[0].invert_yaxis()
    axes[0].set_ylabel('model level')
    add_secondary_pl(axes[-1], pressure_ticks=pressure_ticks)
    fig.suptitle(title or f'Zonal-mean {var}, {actual:%Y-%m-%d %H:%M}')
    fig.tight_layout()
    return fig, axes
