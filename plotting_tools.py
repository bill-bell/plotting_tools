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

Per-member EDA observation files (ERA6 ``memberNNN_ccma.odb``), matched
member-to-member on an exact observation key (cached per analysis cycle):

    read_eda_members(root, start, end, ...) -> Dataset (obs, number) with
                                               obsvalue / fg_depar of every member
    odb_match_key(df, ...)                  -> the reusable key builder (also
                                               for a control ODB DataFrame)
    eda_match_stats(ds) / eda_match_summary(stats) -> matched / dropped counts

The secondary-axis helpers can also be used on their own:

    add_secondary_pl(ax)   -> pressure [hPa] on the right y-axis
    add_secondary_hl(ax)   -> geometric height [km] on the right y-axis
"""

import contextlib
import datetime
import hashlib
import io
import json
import os
import re
import warnings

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
# Per-member EDA observation files (ERA6 memberNNN_ccma.odb), matched
# member-to-member on an exact observation key, cached per analysis cycle
# ---------------------------------------------------------------------------

#: Version of the cache layout *and* of the merge rules; bump it when either
#: changes, so that old cache files are rebuilt.
EDA_CACHE_VERSION = 1

#: Observation key, in this order. ``cycle`` is the analysis cycle
#: (YYYYMMDDHH), ``date``/``time`` the report date (YYYYMMDD) and time
#: (HHMMSS), ``lat``/``lon`` degrees * 1e4 and ``level`` Pa * 10, all rounded
#: to integers (see :func:`odb_match_key`). The observation value is never part
#: of the key: the EDA members have perturbed observations.
ODB_KEY_COLUMNS = ('cycle', 'date', 'time', 'lat', 'lon', 'level',
                   'varno', 'vertco_type', 'reportype')

#: Decimals kept in the key: lat/lon in degrees (1e-4 deg ~ 11 m) and the level
#: in Pa (0.1 Pa).
ODB_KEY_LATLON_DECIMALS = 4
ODB_KEY_LEVEL_DECIMALS = 1

# Integer stored in the key where a float coordinate is missing.
_KEY_MISSING = -2147483647

# Accepted source columns for each key field (first one found is used): raw ODB
# names (ECMA/CCMA and MARS feedback) and the tidy names of :func:`read_odb`.
_KEY_COLUMN_NAMES = {
    'date': ('date@hdr', 'date'),
    'time': ('time@hdr',),
    'lat': ('lat@hdr', 'latitude'),
    'lon': ('lon@hdr', 'longitude'),
    'level': ('vertco_reference_1@body', 'pressure'),
    'varno': ('varno@body', 'varno'),
    'vertco_type': ('vertco_type@body', 'vertco_type'),
    'reportype': ('reportype@hdr', 'reportype'),
}

#: ODB columns read from each member file (``datum_status@body`` is added for
#: ``ecma`` files). The per-member files hold no other useful columns.
EDA_MEMBER_COLUMNS = ('date@hdr', 'time@hdr', 'lat@hdr', 'lon@hdr',
                      'varno@body', 'vertco_reference_1@body',
                      'vertco_type@body', 'reportype@hdr',
                      'obsvalue@body', 'fg_depar@body')

#: Conventional variables of the reliability study: T, u, v, q.
EDA_DEFAULT_VARNO = (2, 3, 4, 7)

#: Per-member variables of the matched dataset, in their ODB columns.
_EDA_VALUE_COLUMNS = {'obsvalue': 'obsvalue@body', 'fg_depar': 'fg_depar@body'}

#: Per-observation variables of the matched dataset (besides the key
#: ``cycle``, which is the ``time`` coordinate).
_EDA_OBS_VARS = ('latitude', 'longitude', 'pressure', 'varno', 'reportype',
                 'vertco_type', 'obs_date', 'obs_time',
                 'key_lat', 'key_lon', 'key_level')

# Number of threads codc decodes with; see _limited_cpu_count.
EDA_DECODE_THREADS = 16


@contextlib.contextmanager
def _limited_cpu_count(n=EDA_DECODE_THREADS):
    """Make ``os.cpu_count()`` return ``n`` while the block runs.

    ``codc`` has no setting for its decoder threads: ``codc.frame`` calls
    ``os.cpu_count()`` (256 on the login nodes) for ``odc_decode_threaded``, and
    several of those decoders at once exhaust threads and fail with
    ``ODCException: Error in function odc_decode_threaded``. So the value is
    lowered for the duration of each read only (the patch is process-wide while
    active, so do not read from several threads of one process at once) and
    always restored; nothing changes at import time.
    """
    original = os.cpu_count
    os.cpu_count = lambda: n
    try:
        yield
    finally:
        os.cpu_count = original


def _pick_column(df, name):
    """The column of ``df`` holding key field ``name`` (see _KEY_COLUMN_NAMES)."""
    for col in _KEY_COLUMN_NAMES[name]:
        if col in df:
            return col, df[col].to_numpy()
    raise KeyError('no column for %r among %s' % (name, _KEY_COLUMN_NAMES[name]))


def _as_int64(values):
    """Integer array of ``values``; non-finite floats become ``_KEY_MISSING``."""
    values = np.asarray(values)
    if values.dtype.kind == 'f':
        values = np.where(np.isfinite(values), np.rint(values), _KEY_MISSING)
    return values.astype(np.int64)


def odb_match_key(df, cycle=None, lat_lon_unit='deg', pressure_unit='auto',
                  latlon_decimals=ODB_KEY_LATLON_DECIMALS,
                  level_decimals=ODB_KEY_LEVEL_DECIMALS):
    """Integer observation key of every row of an ODB DataFrame.

    The same function builds the key of a per-member ECMA/CCMA DataFrame and of a
    control (MARS feedback) DataFrame, so equal keys mean the same observation.
    The key is made of integers so that matching never depends on float
    equality: the coordinates are converted to common units in float64 *before*
    any float32 down-cast and rounded (``numpy.rint``):

    ===========  =================================  ===========================
    key column   source column(s)                   value
    ===========  =================================  ===========================
    cycle        ``cycle`` argument, else           analysis cycle YYYYMMDDHH
                 ``andate`` * 100 + ``antime``//1e4
    date, time   ``date@hdr``, ``time@hdr``         YYYYMMDD, HHMMSS
    lat, lon     ``lat@hdr``, ``lon@hdr``           degrees * 10**latlon_decimals
                 (or ``latitude``, ``longitude``)   (lon wrapped to [-180, 180))
    level        ``vertco_reference_1@body``        Pa * 10**level_decimals
                 (or ``pressure``)
    varno, vertco_type, reportype                   as stored
    ===========  =================================  ===========================

    Parameters
    ----------
    df : pandas.DataFrame (or any mapping of columns)
        With the source columns of the table above, e.g. the output of
        ``codc.read_odb`` for a member file, or for a control ODB (columns named
        ``lat@hdr``, ``date@hdr``, ``andate``, ``antime``, ...).
    cycle : int or array, optional
        Analysis cycle YYYYMMDDHH. For the member files it comes from the folder
        name; for a control ODB leave it out and it is built from
        ``andate``/``antime``.
    lat_lon_unit : {'deg', 'rad'}
        Unit of the lat/lon columns. **ECMA/CCMA member files store radians**,
        MARS feedback and :func:`read_odb` degrees. A wrong unit raises
        ``ValueError`` if the latitudes fall outside +-90 deg.
    pressure_unit : {'auto', 'Pa', 'hPa'}
        Unit of the level column. ``'auto'`` is hPa for the tidy ``pressure``
        column of :func:`read_odb` and Pa for ``vertco_reference_1@body``.
    latlon_decimals, level_decimals : int
        Rounding of lat/lon (degrees) and level (Pa); defaults 4 (1e-4 deg) and 1
        (0.1 Pa). On the ERA6 CCMA data this creates no duplicates beyond the
        464 per cycle already present in the raw values.

    Returns
    -------
    pandas.DataFrame of int64 with the columns :data:`ODB_KEY_COLUMNS`.
    """
    if lat_lon_unit not in ('deg', 'rad'):
        raise ValueError("lat_lon_unit must be 'deg' or 'rad', not %r" % (lat_lon_unit,))
    n = len(_pick_column(df, 'varno')[1])
    out = {}

    if cycle is None:
        if 'andate' not in df or 'antime' not in df:
            raise ValueError('pass cycle=, or provide andate and antime columns')
        cycle = (_as_int64(df['andate'].to_numpy()) * 100
                 + _as_int64(df['antime'].to_numpy()) // 10000)
    out['cycle'] = np.broadcast_to(np.asarray(cycle, dtype=np.int64), (n,)).copy()

    out['date'] = _as_int64(_pick_column(df, 'date')[1])
    out['time'] = _as_int64(_pick_column(df, 'time')[1])

    lat = _pick_column(df, 'lat')[1].astype(np.float64)
    lon = _pick_column(df, 'lon')[1].astype(np.float64)
    limit = 90.0 + 1e-3
    if lat_lon_unit == 'rad':
        lat, lon = np.degrees(lat), np.degrees(lon)
    if lat.size and np.nanmax(np.abs(lat)) > limit:
        raise ValueError('latitudes up to %g deg: wrong lat_lon_unit=%r?'
                         % (np.nanmax(np.abs(lat)), lat_lon_unit))
    scale = 10.0 ** latlon_decimals
    out['lat'] = _as_int64(lat * scale)
    lon_q = _as_int64(lon * scale)
    period = int(round(360 * scale))
    out['lon'] = np.where(lon_q == _KEY_MISSING, lon_q,
                          (lon_q + period // 2) % period - period // 2)

    level_name, level = _pick_column(df, 'level')
    if pressure_unit == 'auto':
        pressure_unit = 'hPa' if level_name == 'pressure' else 'Pa'
    if pressure_unit not in ('Pa', 'hPa'):
        raise ValueError("pressure_unit must be 'auto', 'Pa' or 'hPa'")
    level = level.astype(np.float64) * (100.0 if pressure_unit == 'hPa' else 1.0)
    out['level'] = _as_int64(level * 10.0 ** level_decimals)

    for name in ('varno', 'vertco_type', 'reportype'):
        out[name] = _as_int64(_pick_column(df, name)[1])
    return pd.DataFrame({c: out[c] for c in ODB_KEY_COLUMNS})


def _group_codes(arrays):
    """Dense integer code (0..k-1, in order of first appearance) per distinct row.

    ``arrays`` are equally long integer arrays; rows with equal values in all of
    them get the same code. Column by column ``pandas.factorize``, which is far
    cheaper than a MultiIndex or ``groupby`` on ~10 M rows. Returns ``(codes, k)``.
    """
    codes, size = None, 1
    for a in arrays:
        c, uniques = pd.factorize(a)
        if codes is None:
            codes, size = c.astype(np.int64), len(uniques)
            continue
        if size * max(len(uniques), 1) >= 2 ** 62:       # avoid int64 overflow
            codes, uniq = pd.factorize(codes)
            size = len(uniq)
        codes = codes * len(uniques) + c
        size *= max(len(uniques), 1)
    codes, uniq = pd.factorize(codes)
    return codes.astype(np.int64), len(uniq)


def _compact_int(a):
    """``a`` as int32 when its values fit (halves the memory), else int64."""
    if a.size and (a.min() < -2 ** 31 or a.max() >= 2 ** 31):
        return a
    return a.astype(np.int32)


def match_member_frames(frames, cycle, lat_lon_unit='rad', pressure_unit='Pa'):
    """Match the observations of the EDA members of one analysis cycle.

    Merge rules (user decision, ERA6 EDA reliability study):

    1. A datum is identified by :data:`ODB_KEY_COLUMNS` (analysis cycle, date,
       time, lat, lon, level, varno, vertco_type, reportype), built by
       :func:`odb_match_key` from float64 values. The (perturbed) observation
       value is not used, and there are no ordinals.
    2. Only the intersection is kept: datums present in **all** members. Rows
       whose level differs between members simply have no partner and drop out.
    3. Everything is within the one ``cycle``; the caller joins nothing across
       cycles.
    4. One-to-one: a key that appears more than once in *any* member is ambiguous
       and dropped (and counted).

    Parameters
    ----------
    frames : iterable of pandas.DataFrame
        One per member, with the :data:`EDA_MEMBER_COLUMNS` (``codc`` names). Only
        the first member's frame is kept (for the geometry), so a generator that
        reads one file at a time keeps the memory low.
    cycle : int
        Analysis cycle YYYYMMDDHH.
    lat_lon_unit, pressure_unit :
        Units of the member files, see :func:`odb_match_key` (radians and Pa).

    Returns
    -------
    datums : pandas.DataFrame
        One row per matched datum, in the row order of the first member, with the
        columns ``latitude``/``longitude`` [deg, float32] and ``pressure`` [hPa,
        float32] (taken from the first member), ``varno``, ``reportype``,
        ``vertco_type``, ``obs_date`` (YYYYMMDD), ``obs_time`` (HHMMSS) and the
        integer key ``key_lat``, ``key_lon``, ``key_level`` (all int32).
    values : dict of numpy.ndarray
        ``obsvalue`` and ``fg_depar``, float32, shape ``(n_datums, n_members)``.
    stats : pandas.DataFrame
        Per ``varno`` x ``reportype`` of this cycle: ``n_keys`` (distinct keys in
        any member), ``n_matched``, ``n_ambiguous`` (a key repeated within a
        member), ``n_partial`` (a key missing in at least one member, not
        ambiguous) and the fractions of ``n_keys``; ``n_rows_first`` the rows of
        the first member and ``frac_first_matched`` = ``n_matched`` /
        ``n_rows_first``. A datum whose level differs between members counts as
        one partial key per distinct level.
    """
    # Stream over the members, keeping only compact arrays (int32 key columns,
    # float32 values): ~35 MB per member instead of the raw frames.
    key_cols = [c for c in ODB_KEY_COLUMNS if c != 'cycle']
    key_parts = {c: [] for c in key_cols}
    value_parts = {name: [] for name in _EDA_VALUE_COLUMNS}
    sizes = []
    first = k0 = None
    for frame in frames:
        k = odb_match_key(frame, cycle=cycle, lat_lon_unit=lat_lon_unit,
                          pressure_unit=pressure_unit)
        for c in key_cols:
            key_parts[c].append(_compact_int(k[c].to_numpy()))
        for name, col in _EDA_VALUE_COLUMNS.items():
            value_parts[name].append(frame[col].to_numpy().astype(np.float32))
        sizes.append(len(k))
        if first is None:
            first, k0 = frame, k          # geometry of the matched datums
        del k
    nmem = len(sizes)
    if nmem == 0:
        raise ValueError('no member frames')
    bounds = np.concatenate([[0], np.cumsum(sizes)])

    # one dense code per distinct key over all members (cycle is constant)
    cat = (np.concatenate(key_parts[c]) for c in key_cols)    # one column at a time
    codes, n_codes = _group_codes(cat)

    counts = np.empty((n_codes, nmem), dtype=np.int32)
    for j in range(nmem):
        counts[:, j] = np.bincount(codes[bounds[j]:bounds[j + 1]], minlength=n_codes)
    matched = (counts == 1).all(axis=1)
    ambiguous = (counts > 1).any(axis=1)
    del counts
    # first row of each code in the concatenated order (last write wins)
    first_row = np.empty(n_codes, dtype=np.int64)
    first_row[codes[::-1]] = np.arange(len(codes))[::-1]
    varno_all = np.concatenate(key_parts['varno'])
    report_all = np.concatenate(key_parts['reportype'])
    status = np.where(matched, 0, np.where(ambiguous, 1, 2))
    st = pd.DataFrame({'varno': varno_all[first_row],
                       'reportype': report_all[first_row],
                       'status': status})
    del varno_all, report_all, first_row
    stats = (st.groupby(['varno', 'reportype', 'status']).size()
             .unstack('status', fill_value=0)
             .reindex(columns=[0, 1, 2], fill_value=0))
    stats.columns = ['n_matched', 'n_ambiguous', 'n_partial']
    stats.insert(0, 'n_keys', stats.sum(axis=1))
    first_rows = (pd.DataFrame({'varno': k0['varno'].to_numpy(),
                                'reportype': k0['reportype'].to_numpy()})
                  .groupby(['varno', 'reportype']).size())
    stats['n_rows_first'] = first_rows.reindex(stats.index, fill_value=0)
    stats = stats.reset_index()
    stats.insert(0, 'cycle', np.int64(cycle))
    stats = _add_match_fractions(stats)

    # matched datums, in the row order of the first member
    codes0 = codes[:bounds[1]]
    rows0 = np.flatnonzero(matched[codes0])
    datum_of_code = np.full(n_codes, -1, dtype=np.int64)
    datum_of_code[codes0[rows0]] = np.arange(len(rows0))

    values = {}
    for name in _EDA_VALUE_COLUMNS:
        arr = np.full((len(rows0), nmem), np.nan, dtype=np.float32)
        for j in range(nmem):
            c = codes[bounds[j]:bounds[j + 1]]
            sel = np.flatnonzero(matched[c])
            arr[datum_of_code[c[sel]], j] = value_parts[name][j][sel]
        values[name] = arr

    lat = first['lat@hdr'].to_numpy()[rows0].astype(np.float64)
    lon = first['lon@hdr'].to_numpy()[rows0].astype(np.float64)
    if lat_lon_unit == 'rad':
        lat, lon = np.degrees(lat), np.degrees(lon)
    level = first['vertco_reference_1@body'].to_numpy()[rows0].astype(np.float64)
    pressure = level / 100.0 if pressure_unit == 'Pa' else level
    datums = pd.DataFrame({
        'latitude': lat.astype(np.float32),
        'longitude': lon.astype(np.float32),
        'pressure': pressure.astype(np.float32),
        'varno': k0['varno'].to_numpy()[rows0].astype(np.int32),
        'reportype': k0['reportype'].to_numpy()[rows0].astype(np.int32),
        'vertco_type': k0['vertco_type'].to_numpy()[rows0].astype(np.int32),
        'obs_date': k0['date'].to_numpy()[rows0].astype(np.int32),
        'obs_time': k0['time'].to_numpy()[rows0].astype(np.int32),
        'key_lat': k0['lat'].to_numpy()[rows0].astype(np.int32),
        'key_lon': k0['lon'].to_numpy()[rows0].astype(np.int32),
        'key_level': k0['level'].to_numpy()[rows0].astype(np.int32),
    })
    return datums, values, stats


def _add_match_fractions(stats):
    """Add the ``frac_*`` columns to a match-statistics table (in place)."""
    n = stats['n_keys'].to_numpy(dtype=float)
    n = np.where(n > 0, n, np.nan)
    stats['frac_matched'] = stats['n_matched'] / n
    stats['frac_ambiguous'] = stats['n_ambiguous'] / n
    stats['frac_partial'] = stats['n_partial'] / n
    rows = stats['n_rows_first'].to_numpy(dtype=float)
    stats['frac_first_matched'] = stats['n_matched'] / np.where(rows > 0, rows, np.nan)
    return stats


def eda_match_summary(stats, by=('varno', 'reportype')):
    """Sum the match statistics of several cycles and recompute the fractions.

    ``stats`` is the table returned for the cycles (see :func:`read_eda_members`);
    ``by`` the grouping columns, e.g. ``('varno',)`` for one line per variable,
    ``('varno', 'reportype')`` (default) or ``()`` for a grand total.
    """
    counts = ['n_keys', 'n_matched', 'n_ambiguous', 'n_partial', 'n_rows_first']
    by = list(by)
    if by:
        out = stats.groupby(by)[counts].sum().reset_index()
    else:
        out = stats[counts].sum().to_frame().T.astype(np.int64)
    return _add_match_fractions(out)


def eda_match_stats(ds):
    """The per-cycle match statistics stored in the attributes of an EDA dataset.

    Returns the ``varno`` x ``reportype`` x ``cycle`` table of matched,
    ambiguous and partial key counts and fractions (see
    :func:`match_member_frames`) of a dataset made by :func:`read_eda_members`.
    """
    return pd.DataFrame(json.loads(ds.attrs['match_stats']))


def eda_dataset_match_key(ds):
    """The :func:`odb_match_key` key of every observation of an EDA dataset.

    Rebuilt from the integer key stored with the dataset (no rounding again), so
    it can be joined with ``odb_match_key(control_df)``. Returns a DataFrame of
    int64 with the columns :data:`ODB_KEY_COLUMNS`.
    """
    stamp = pd.DatetimeIndex(ds['time'].values)
    cycle = (stamp.year * 1000000 + stamp.month * 10000 + stamp.day * 100
             + stamp.hour).to_numpy(dtype=np.int64)
    return pd.DataFrame({
        'cycle': cycle,
        'date': ds['obs_date'].values.astype(np.int64),
        'time': ds['obs_time'].values.astype(np.int64),
        'lat': ds['key_lat'].values.astype(np.int64),
        'lon': ds['key_lon'].values.astype(np.int64),
        'level': ds['key_level'].values.astype(np.int64),
        'varno': ds['varno'].values.astype(np.int64),
        'vertco_type': ds['vertco_type'].values.astype(np.int64),
        'reportype': ds['reportype'].values.astype(np.int64),
    })[list(ODB_KEY_COLUMNS)]


# -- reading one cycle --------------------------------------------------------

def _eda_member_path(root, cycle, member, kind):
    return os.path.join(root, str(cycle), 'member%03d_%s.odb' % (member, kind))


def _eda_source_files(root, cycle, members, kind):
    """``(files, problem)``: the member files of a cycle and what is wrong.

    ``files`` is a list of ``(path, size, mtime_ns)``; ``problem`` is None when
    the folder exists and every requested member file exists and is non-empty,
    else a short text naming the missing / empty files.
    """
    folder = os.path.join(root, str(cycle))
    if not os.path.isdir(folder):
        return [], 'folder %s does not exist' % folder
    files, missing, empty = [], [], []
    for m in members:
        path = _eda_member_path(root, cycle, m, kind)
        try:
            st = os.stat(path)
        except OSError:
            missing.append(m)
            continue
        if st.st_size == 0:
            empty.append(m)
        files.append((path, st.st_size, st.st_mtime_ns))
    problem = []
    if missing:
        problem.append('missing %s files of members %s' % (kind, missing))
    if empty:
        problem.append('empty (0-byte) %s files of members %s' % (kind, empty))
    return files, '; '.join(problem) or None


def read_eda_cycle(root, cycle, members=range(1, 11), varno=EDA_DEFAULT_VARNO,
                   kind='ccma', decode_threads=EDA_DECODE_THREADS, active_only=False):
    """Read and match the member ODB files of one analysis cycle (no cache).

    Reads ``root/<cycle>/member<NNN>_<kind>.odb`` for all ``members`` with
    ``codc`` (only the :data:`EDA_MEMBER_COLUMNS`, selected by name because codc
    reorders columns), keeps the ``varno`` rows and applies the merge rules of
    :func:`match_member_frames` (member lat/lon are radians, level in Pa).
    ``kind='ccma'`` files hold active data only; ``'ecma'`` files are filtered to
    ``datum_status@body==1``.

    Parameters
    ----------
    root : str
        Folder with the ``YYYYMMDDHH`` cycle folders, e.g. ``.../era6eda_2017``.
    cycle : int or str
        Analysis cycle YYYYMMDDHH (from the folder name).
    members : sequence of int
        Member numbers (``NNN`` in the file name).
    varno : int, sequence of int or None
        Keep only these ``varno@body`` (default T, u, v, q); None keeps all.
    kind : {'ccma', 'ecma'}
    decode_threads : int
        Threads codc decodes with (see :func:`_limited_cpu_count`).
    active_only : bool
        Default False. If True, keep only ``datum_status@body == 1`` rows of the
        member (the file must have that column) whatever the ``kind``; this is
        for kinds such as ``'ecma_resat'`` that the ``kind == 'ecma'`` test does
        not cover. Each member is filtered before the matching, so only data
        active in all members remain.

    Returns
    -------
    ``(datums, values, stats)`` as in :func:`match_member_frames`.
    """
    import codc                           # imported lazily: heavy dependency

    members = [int(m) for m in members]
    varnos = None if varno is None else np.atleast_1d(varno)
    status_filter = kind == 'ecma' or bool(active_only)
    columns = list(EDA_MEMBER_COLUMNS) + (['datum_status@body'] if status_filter else [])
    def frames():                         # one member file in memory at a time
        for m in members:
            path = _eda_member_path(root, cycle, m, kind)
            with _limited_cpu_count(decode_threads):
                df = codc.read_odb(path, columns=columns, single=True)
            keep = np.ones(len(df), dtype=bool)
            if varnos is not None:
                keep &= np.isin(df['varno@body'].to_numpy(), varnos)
            if status_filter:
                keep &= df['datum_status@body'].to_numpy() == 1
            df = df[list(EDA_MEMBER_COLUMNS)]
            df = df[keep] if not keep.all() else df
            if len(df) == 0:
                raise ValueError('member %03d has no rows for varno %s' % (m, varno))
            yield df

    return match_member_frames(frames(), int(cycle), lat_lon_unit='rad',
                               pressure_unit='Pa')


# -- cache --------------------------------------------------------------------

def _default_eda_cache_dir():
    scratch = os.environ.get('SCRATCH')
    base = scratch if scratch else os.path.join(os.path.expanduser('~'), '.cache')
    return os.path.join(base, 'eda_reliability_cache')


def _eda_identity(root, members, varno, kind, active_only=False):
    """What the cache content depends on (besides the cycle and source files).

    ``active_only`` enters the identity (and so the cache file name) only when
    True: the default identity, and so every existing cache file, is unchanged.
    """
    identity = {'root': os.path.abspath(root), 'kind': kind,
                'members': [int(m) for m in members],
                'varno': None if varno is None else sorted(int(v) for v in np.atleast_1d(varno)),
                'schema': EDA_CACHE_VERSION,
                'key': [list(ODB_KEY_COLUMNS), ODB_KEY_LATLON_DECIMALS, ODB_KEY_LEVEL_DECIMALS]}
    if active_only:
        identity['active_only'] = True
    return identity


def _eda_cache_path(cache_dir, root, cycle, identity):
    tag = hashlib.sha1(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:10]
    return os.path.join(cache_dir, os.path.basename(os.path.normpath(root)),
                        '%s_%s_%s.parquet' % (cycle, identity['kind'], tag))


def _eda_cache_meta(path):
    """The metadata dict of a cache file, or None if missing / unreadable."""
    import pyarrow.parquet as pq
    try:
        meta = pq.read_schema(path).metadata
        return json.loads(meta[b'eda_meta'])
    except Exception:                                    # corrupt or foreign file
        return None


def _eda_cache_valid(path, identity, files):
    """True when ``path`` holds this request for exactly these source files."""
    meta = _eda_cache_meta(path)
    return (meta is not None and meta.get('identity') == identity
            and meta.get('sources') == [[os.path.basename(p), s, t] for p, s, t in files])


def _eda_write_cache(path, datums, values, stats, identity, files, cycle):
    import pyarrow as pa
    import pyarrow.parquet as pq
    nmem = len(identity['members'])
    arrays, names = [], []
    for col in _EDA_OBS_VARS:
        arrays.append(pa.array(datums[col].to_numpy()))
        names.append(col)
    for name, arr in values.items():
        flat = pa.array(np.ascontiguousarray(arr).reshape(-1))
        arrays.append(pa.FixedSizeListArray.from_arrays(flat, nmem))
        names.append(name)
    meta = {'identity': identity, 'cycle': int(cycle), 'n_obs': int(len(datums)),
            'sources': [[os.path.basename(p), s, t] for p, s, t in files],
            'stats': stats.to_dict('list')}
    table = pa.Table.from_arrays(arrays, names=names).replace_schema_metadata(
        {'eda_meta': json.dumps(meta)})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = '%s.tmp%d' % (path, os.getpid())
    try:
        pq.write_table(table, tmp, compression='lz4')
        os.replace(tmp, path)                             # atomic
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _eda_read_cache(path):
    """``(datums, values, stats)`` from a cache file."""
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[b'eda_meta'])
    nmem = len(meta['identity']['members'])
    datums = {c: table.column(c).to_numpy() for c in _EDA_OBS_VARS}
    values = {name: table.column(name).combine_chunks().values.to_numpy()
              .reshape(-1, nmem) for name in _EDA_VALUE_COLUMNS}
    return datums, values, pd.DataFrame(meta['stats'])


def _eda_cycle_task(task):
    """Worker: make sure the cache file of one cycle is valid (build if not).

    Never raises: returns ``{'cycle', 'status', 'reason'}`` with status
    ``'cached'``, ``'built'`` or ``'skipped'``, so the parent can warn.
    """
    cycle, path, identity = task['cycle'], task['path'], task['identity']
    try:
        files, problem = _eda_source_files(task['root'], cycle, identity['members'],
                                           identity['kind'])
        if problem:
            return {'cycle': cycle, 'status': 'skipped', 'reason': problem}
        if not task['rebuild'] and _eda_cache_valid(path, identity, files):
            return {'cycle': cycle, 'status': 'cached', 'reason': None}
        datums, values, stats = read_eda_cycle(
            task['root'], cycle, identity['members'], identity['varno'],
            identity['kind'], task['decode_threads'],
            active_only=identity.get('active_only', False))
        if len(datums) == 0:
            return {'cycle': cycle, 'status': 'skipped',
                    'reason': 'no datum is present in all members'}
        _eda_write_cache(path, datums, values, stats, identity, files, cycle)
        return {'cycle': cycle, 'status': 'built', 'reason': None}
    except Exception as exc:                              # truncated file, ...
        return {'cycle': cycle, 'status': 'skipped',
                'reason': 'cannot read/match (%s: %s)' % (type(exc).__name__, exc)}


# -- date range -> cycles, and the public reader ------------------------------

def _eda_cycle_bound(value, is_end):
    """Timestamp of a start/end bound; a date without hour covers the whole day."""
    date_only = False
    if isinstance(value, (int, np.integer)):
        value = str(value)
    if isinstance(value, str):
        digits = re.sub(r'[-:T ]', '', value)
        if digits.isdigit() and len(digits) in (8, 10):
            date_only = len(digits) == 8
            value = pd.Timestamp(datetime.datetime.strptime(
                digits, '%Y%m%d' if date_only else '%Y%m%d%H'))
        else:
            value = pd.Timestamp(value)
    elif isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
        date_only = True
        value = pd.Timestamp(value)
    else:
        value = pd.Timestamp(value)
    if is_end and date_only:
        value += pd.Timedelta(hours=23, minutes=59, seconds=59)
    return value


def eda_cycles(start, end):
    """The 00 and 12 UTC analysis cycles from ``start`` to ``end``, inclusive.

    Bounds may be ints/strings ``YYYYMMDD`` (whole days: ``end`` includes both
    cycles of its day) or ``YYYYMMDDHH``, dates or timestamps. Returns a list of
    ``'YYYYMMDDHH'`` strings.
    """
    t0 = _eda_cycle_bound(start, False)
    t1 = _eda_cycle_bound(end, True)
    stamps = pd.date_range(t0.ceil('12h'), t1, freq='12h')
    return [s.strftime('%Y%m%d%H') for s in stamps]


def read_eda_members(root, start, end, members=range(1, 11), varno=EDA_DEFAULT_VARNO,
                     kind='ccma', cache_dir=None, workers=4, rebuild=False,
                     return_stats=False, mp_context='forkserver',
                     decode_threads=EDA_DECODE_THREADS, active_only=False):
    """Per-member EDA observations of a date range, matched across the members.

    For every 00/12 UTC analysis cycle in ``[start, end]`` the files
    ``root/<YYYYMMDDHH>/member<NNN>_<kind>.odb`` of all ``members`` are read
    (cycles in parallel), their observations matched on the exact key of
    :func:`odb_match_key` following the merge rules of
    :func:`match_member_frames` (intersection over the members, one-to-one,
    within one cycle), and the result is cached on disk per cycle. A second call
    for the same request only reads the cache files.

    Cycles whose folder is missing, or that have missing, empty (0-byte) or
    unreadable member files, or no common datum, are skipped with a
    ``UserWarning`` naming the cycle (the names are also kept in
    ``ds.attrs['skipped_cycles']``).

    Parameters
    ----------
    root : str
        Folder of the cycle folders, e.g. ``.../EDA_ECMA/era6eda_2017``.
    start, end : str, int, date or Timestamp
        First and last analysis time, inclusive. ``YYYYMMDD`` / ``'YYYY-MM-DD'``
        mean whole days (``end`` includes its 12 UTC cycle), ``YYYYMMDDHH`` a
        single cycle.
    members : sequence of int
        Member numbers, default 1..10. All of them must be present.
    varno : int, sequence of int or None
        ``varno@body`` to keep (default T, u, v, q = 2, 3, 4, 7); None keeps all.
    kind : {'ccma', 'ecma'}
        File kind. ``ccma`` (default) holds active data only.
    cache_dir : str, optional
        Cache folder; default ``$SCRATCH/eda_reliability_cache`` (one
        sub-folder per ``root`` name, one parquet file per cycle). The cache is
        keyed by root, cycle, kind, members, varno and the schema version, and
        stores the size and mtime of the source files: it is rebuilt when any
        of them changes.
    workers : int
        Processes, one cycle each (1 = in this process). Each worker lowers the
        codc decoder threads for its reads only, see :func:`_limited_cpu_count`.
        Default 4: a worker peaks at ~1.1 GB (10 members of one cycle), and
        interactive sessions on the ECMWF HPC are limited to 8 GB in total.
    rebuild : bool
        Ignore existing cache files and rewrite them.
    return_stats : bool
        Also return the match-statistics table.
    mp_context : str
        ``multiprocessing`` start method of the pool. The default
        ``'forkserver'`` avoids forking a multi-threaded process (``'fork'``
        warns and can deadlock) and costs ~1 s of start-up. Like ``'spawn'`` it
        re-imports the main script, so scripts need an ``if __name__ ==
        '__main__':`` guard (notebooks do not).
    decode_threads : int
        codc decoder threads per read.
    active_only : bool
        Default False (no change). If True, keep only ``datum_status@body == 1``
        rows in every member file, whatever ``kind`` (``kind == 'ecma'`` always
        does; this is for e.g. ``'ecma_resat'``, whose passive rows would
        otherwise stay). Needs the ``datum_status@body`` column. It is part of
        the cache key (an ``'active_only'`` entry in the identity, present only
        when True), so filtered and unfiltered reads never share a cache file.

    Returns
    -------
    xarray.Dataset with dims ``(obs, number)`` (``number`` = member numbers):
    ``obsvalue`` and ``fg_depar`` (obs, number) float32, and per observation
    ``latitude``/``longitude`` [deg], ``pressure`` [hPa], ``varno``,
    ``reportype``, ``vertco_type``, ``obs_date`` (YYYYMMDD), ``obs_time``
    (HHMMSS) and the integer key ``key_lat``, ``key_lon``, ``key_level``
    (see :func:`eda_dataset_match_key`), with the analysis time as ``time``
    coordinate. ``ds.attrs`` holds ``root``, ``kind``, ``cycles`` and
    ``skipped_cycles``; :func:`eda_match_stats` returns the match statistics
    (per cycle, varno, reportype; summarise with :func:`eda_match_summary`).
    With ``return_stats=True`` returns ``(ds, stats)``.
    """
    members = [int(m) for m in members]
    root = os.path.abspath(root)
    cache_dir = cache_dir or _default_eda_cache_dir()
    identity = _eda_identity(root, members, varno, kind, active_only)
    cycles = eda_cycles(start, end)
    if not cycles:
        raise ValueError('no 00/12 UTC cycle between %s and %s' % (start, end))

    tasks = [{'cycle': c, 'root': root, 'identity': identity, 'rebuild': rebuild,
              'path': _eda_cache_path(cache_dir, root, c, identity),
              'decode_threads': decode_threads} for c in cycles]

    # cycles with a valid cache need no worker
    results = {}
    todo = []
    for task in tasks:
        files, problem = _eda_source_files(root, task['cycle'], members, kind)
        if problem:
            results[task['cycle']] = {'cycle': task['cycle'], 'status': 'skipped',
                                      'reason': problem}
        elif not rebuild and _eda_cache_valid(task['path'], identity, files):
            results[task['cycle']] = {'cycle': task['cycle'], 'status': 'cached',
                                      'reason': None}
        else:
            todo.append(task)

    if todo and workers > 1 and len(todo) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(workers, len(todo)),
                                 mp_context=multiprocessing.get_context(mp_context)) as ex:
            outcomes = list(ex.map(_eda_cycle_task, todo))
    else:
        outcomes = [_eda_cycle_task(t) for t in todo]
    for res in outcomes:
        results[res['cycle']] = res

    parts, skipped = [], []
    for task in tasks:
        res = results[task['cycle']]
        if res['status'] == 'skipped':
            skipped.append(task['cycle'])
            warnings.warn('EDA cycle %s skipped: %s' % (task['cycle'], res['reason']),
                          UserWarning, stacklevel=2)
            continue
        parts.append((task['cycle'],) + _eda_read_cache(task['path']))
    if not parts:
        raise ValueError('no usable EDA cycle between %s and %s (all skipped)'
                         % (start, end))

    obs = {c: np.concatenate([p[1][c] for p in parts]) for c in _EDA_OBS_VARS}
    time = np.concatenate([
        np.full(len(p[1]['varno']),
                np.datetime64(datetime.datetime.strptime(p[0], '%Y%m%d%H'), 'ns'))
        for p in parts])
    stats = pd.concat([p[3] for p in parts], ignore_index=True)

    data_vars = {c: ('obs', obs[c]) for c in _EDA_OBS_VARS}
    for name in _EDA_VALUE_COLUMNS:
        data_vars[name] = (('obs', 'number'),
                           np.concatenate([p[2][name] for p in parts]))
    ds = xr.Dataset(data_vars, coords={'time': ('obs', time),
                                       'number': np.asarray(members)})
    ds['pressure'].attrs['units'] = 'hPa'
    ds['latitude'].attrs['units'] = 'degrees_north'
    ds['longitude'].attrs['units'] = 'degrees_east'
    ds.attrs.update(root=root, kind=kind, skipped_cycles=','.join(skipped),
                    cycles=','.join(p[0] for p in parts),
                    match_stats=json.dumps(stats.to_dict('list')))
    return (ds, stats) if return_stats else ds


# ---------------------------------------------------------------------------
# Control member (MARS ODB) joined to the matched EDA members, observation by
# observation, with a float tolerance on lat/lon/level
# ---------------------------------------------------------------------------

#: Tolerance of the control join on lat and lon [degrees]. The control (MARS
#: feedback) stores lat/lon as float32 degrees, the member files as float32
#: *radians* (converted to float64 degrees, then held as float32 degrees in the
#: ensemble Dataset). Each float32 rounding is at most half a spacing: 7.6e-6 deg
#: for |lon| in [128, 256), 1.5e-5 deg for lon in [256, 360) if the control uses
#: 0..360, 3.4e-6 deg for |lat| < 90. The combined worst case for the same
#: position is 2.2e-5 deg for longitudes in -180..180 (the 2017 control files)
#: and 3.0e-5 deg for 0..360. 4e-5 deg (4 m) covers both with a margin, while two
#: distinct observations with identical date, time, level, varno and reportype
#: are practically never so close (and, if they are, both are dropped as
#: ambiguous, not mixed up).
EDA_CONTROL_TOL_LATLON = 4e-5

#: Tolerance of the control join on the level [Pa]. The levels are stored as
#: double (control) and float32 hPa (ensemble Dataset: <= 0.004 Pa error at
#: 1000 hPa); real levels of one profile are >= several Pa apart (the levels that
#: differ between members differ by 7 Pa or more), so 0.5 Pa separates them.
EDA_CONTROL_TOL_PRESSURE = 0.5

#: Control columns kept, in tidy names (those of :func:`read_odb` /
#: :data:`RELIABILITY_ODB_COLUMNS`), so that :func:`compute_spread_skill`
#: defaults give the 'control' mode directly. The first two are required.
_CONTROL_VALUE_COLUMNS = {'obsvalue': 'obsvalue@body', 'fg_depar': 'fg_depar@body',
                          'an_depar': 'an_depar@body',
                          'eda_spread': 'eda_spread@errstat',
                          'obs_error': 'obs_error@errstat'}
_CONTROL_REQUIRED = ('obsvalue', 'fg_depar')

# Integer per-observation variables of a control Dataset.
_CONTROL_INT_VARS = ('varno', 'reportype', 'vertco_type', 'obs_date', 'obs_time')


def _cycle_ints(andate, antime):
    """Analysis cycle YYYYMMDDHH from ODB ``andate`` (YYYYMMDD) / ``antime`` (HHMMSS)."""
    return _as_int64(andate) * 100 + _as_int64(antime) // 10000


def _time_to_cycle(time):
    """Analysis cycle YYYYMMDDHH (int64) of an array of datetime64."""
    stamp = pd.DatetimeIndex(time)
    return (stamp.year * 1000000 + stamp.month * 10000 + stamp.day * 100
            + stamp.hour).to_numpy(dtype=np.int64)


def eda_control_dataset(df, varno=None, datum_status=1, cycles=None):
    """Tidy ``obs`` Dataset of a control ODB DataFrame (MARS feedback, degrees).

    ``df`` has the columns of ``PT/get_mfb_enda_rs.sh`` (names as ``codc.read_odb``
    gives them): ``andate``, ``antime``, ``date@hdr``, ``time@hdr``,
    ``reportype``, ``varno@body``, ``vertco_type@body``, ``vertco_reference_1@body``
    [Pa], ``lat@hdr``, ``lon@hdr`` [degrees], ``obsvalue@body``, ``fg_depar@body``
    and, if present, ``datum_status@body``, ``an_depar@body``,
    ``eda_spread@errstat``, ``obs_error@errstat``.

    Parameters
    ----------
    varno : int or sequence of int, optional
        Keep only these ``varno@body``.
    datum_status : int or sequence of int, optional
        Keep only these ``datum_status@body`` (default 1 = active; ignored when
        the column is absent). None keeps all.
    cycles : sequence of int or str, optional
        Keep only these analysis cycles YYYYMMDDHH.

    Returns
    -------
    xarray.Dataset along ``obs``, analysis time as the ``time`` coordinate, with
    ``obsvalue``, ``fg_depar``, ``an_depar``, ``eda_spread``, ``obs_error`` (float32;
    the last three if present), ``latitude`` / ``longitude`` [degrees, float64,
    unchanged from the file, so possibly 0..360], ``pressure`` [hPa, float32],
    ``varno``, ``reportype``, ``vertco_type``, ``obs_date`` (YYYYMMDD),
    ``obs_time`` (HHMMSS) (int32).
    """
    for col in ODB_DATE_COLUMNS:
        if col not in df:
            raise KeyError('control ODB has no column %r' % col)
    try:
        picked = {name: _pick_column(df, name)[1] for name in
                  ('date', 'time', 'lat', 'lon', 'level', 'varno',
                   'vertco_type', 'reportype')}
    except KeyError as exc:
        raise KeyError('control ODB lacks a key column (%s); date@hdr, time@hdr and '
                       'vertco_type@body must be in the retrieval, see '
                       'get_mfb_enda_rs.sh' % exc.args[0]) from None
    for name in _CONTROL_REQUIRED:
        if _CONTROL_VALUE_COLUMNS[name] not in df:
            raise KeyError('control ODB has no column %r' % _CONTROL_VALUE_COLUMNS[name])

    cycle = _cycle_ints(df['andate'].to_numpy(), df['antime'].to_numpy())
    keep = np.ones(len(df), dtype=bool)
    if varno is not None:
        keep &= np.isin(picked['varno'], np.atleast_1d(varno))
    if datum_status is not None and 'datum_status@body' in df:
        keep &= np.isin(df['datum_status@body'].to_numpy(), np.atleast_1d(datum_status))
    if cycles is not None:
        keep &= np.isin(cycle, [int(c) for c in cycles])
    sel = slice(None) if keep.all() else np.flatnonzero(keep)

    lat = picked['lat'][sel].astype(np.float64)
    lon = picked['lon'][sel].astype(np.float64)
    if lat.size and np.nanmax(np.abs(lat)) > 90.0 + 1e-3:
        raise ValueError('control latitudes up to %g: not degrees?'
                         % np.nanmax(np.abs(lat)))
    data_vars = {'latitude': ('obs', lat), 'longitude': ('obs', lon),
                 'pressure': ('obs', (picked['level'][sel].astype(np.float64)
                                      / 100.0).astype(np.float32))}
    for name, src in (('varno', 'varno'), ('reportype', 'reportype'),
                      ('vertco_type', 'vertco_type'), ('obs_date', 'date'),
                      ('obs_time', 'time')):
        data_vars[name] = ('obs', _as_int64(picked[src][sel]).astype(np.int32))
    for name, col in _CONTROL_VALUE_COLUMNS.items():
        if col in df:
            data_vars[name] = ('obs', df[col].to_numpy()[sel].astype(np.float32))
    time = _odb_time(df['andate'].to_numpy()[sel], df['antime'].to_numpy()[sel])
    ds = xr.Dataset(data_vars, coords={'time': ('obs', time)})
    ds['pressure'].attrs['units'] = 'hPa'
    ds['latitude'].attrs['units'] = 'degrees_north'
    ds['longitude'].attrs['units'] = 'degrees_east'
    return ds


def read_eda_control(files, varno=None, datum_status=1, cycles=None,
                     decode_threads=EDA_DECODE_THREADS):
    """Read control (MARS ``type=mfb``) ODB file(s) into one tidy Dataset.

    Reads every column with ``codc`` (the file holds only the ~16 columns of
    ``get_mfb_enda_rs.sh``; the decoder threads are limited as in
    :func:`read_eda_members`) and applies :func:`eda_control_dataset` file by
    file, so the filters ``varno``, ``datum_status`` and ``cycles`` keep the
    memory low. ``files`` is a path or a list of paths (a month retrieval and a
    week retrieval may overlap: duplicated control rows are then dropped as
    ambiguous by :func:`match_eda_control`).

    Returns the Dataset described in :func:`eda_control_dataset`; ``attrs['files']``
    lists the sources.
    """
    import codc                           # imported lazily: heavy dependency

    if isinstance(files, (str, os.PathLike)):
        files = [files]
    files = [os.fspath(f) for f in files]
    parts = []
    for path in files:
        if not os.path.isfile(path):
            raise FileNotFoundError('control ODB file not found: %s' % path)
        with _limited_cpu_count(decode_threads):
            df = codc.read_odb(path, single=True)
        parts.append(eda_control_dataset(df, varno=varno, datum_status=datum_status,
                                         cycles=cycles))
        del df
    ds = parts[0] if len(parts) == 1 else xr.concat(parts, dim='obs')
    ds.attrs['files'] = ','.join(files)
    return ds


def _equal_pairs(codes_a, codes_b):
    """All index pairs ``(i, j)`` with ``codes_a[i] == codes_b[j]`` (sorted join)."""
    order = np.argsort(codes_b, kind='stable')
    sorted_b = codes_b[order]
    lo = np.searchsorted(sorted_b, codes_a, side='left')
    hi = np.searchsorted(sorted_b, codes_a, side='right')
    count = hi - lo
    total = int(count.sum())
    i = np.repeat(np.arange(len(codes_a)), count)
    start = np.repeat(np.cumsum(count) - count, count)
    j = order[np.arange(total) - start + np.repeat(lo, count)]
    return i, j


def _grid_cells(x, width, period=None):
    """Cell indices of ``x`` on two grids of cell ``width``, offset by half a cell.

    Two values closer than ``width / 2`` fall in the same cell of at least one of
    the two grids. With ``period`` (e.g. 360 for a longitude) the cells wrap
    around: the number of cells is ``floor(period / width)`` and the effective
    width is ``period / n_cells`` (>= ``width``). Returns ``(cells_a, cells_b)``.
    """
    if period is not None:
        n = int(np.floor(period / width))
        width = period / n
        u = np.mod(x, period) / width
        return (np.floor(u).astype(np.int64) % n,
                np.floor(u + 0.5).astype(np.int64) % n)
    u = x / width
    return np.floor(u).astype(np.int64), np.floor(u + 0.5).astype(np.int64)


def _tolerance_pairs(exact_c, exact_e, geo_c, geo_e, tol):
    """Candidate pairs of control and ensemble rows of one cycle within tolerance.

    ``exact_*`` are lists of integer arrays that must be equal (date, time, varno,
    vertco_type, reportype); ``geo_*`` are ``(lat, lon, level)`` float64 arrays
    (degrees, degrees, Pa; missing values replaced by a common sentinel) that must
    agree within ``tol = (lat_tol, lon_tol, level_tol)``.

    Method: *offset grids*. Per dimension the values go into cells of width
    ``4 * tol`` on two grids shifted by half a cell; two values closer than
    ``tol < width / 2`` share a cell on at least one of the grids, so the 2**3
    combinations of grid choices, each an exact integer join on (exact fields,
    cell lat, cell lon, cell level), together contain every pair within the
    tolerance, whichever side of a rounding boundary it lies on. The union of
    the candidate pairs is filtered by the true distance. Linear in the number
    of rows (8 sorted joins), no pairwise comparison, longitude wraps at 360.
    """
    nc, ne = len(geo_c[0]), len(geo_e[0])
    empty = np.zeros(0, dtype=np.int64)
    if nc == 0 or ne == 0:
        return empty, empty
    group, _ = _group_codes([np.concatenate([a, b]) for a, b in zip(exact_c, exact_e)])
    cells = []
    for dim, (width, period) in enumerate(((4 * tol[0], None), (4 * tol[1], 360.0),
                                           (4 * tol[2], None))):
        cells.append(_grid_cells(np.concatenate([geo_c[dim], geo_e[dim]]),
                                 width, period))
    keys = []
    for choice in range(8):
        parts = [group] + [cells[d][(choice >> d) & 1] for d in range(3)]
        codes, _ = _group_codes(parts)
        i, j = _equal_pairs(codes[:nc], codes[nc:])
        keys.append(i * ne + j)
    keys = np.unique(np.concatenate(keys))
    i, j = np.divmod(keys, ne)
    dlat = np.abs(geo_c[0][i] - geo_e[0][j])
    dlon = np.abs(geo_c[1][i] - geo_e[1][j]) % 360.0
    dlon = np.minimum(dlon, 360.0 - dlon)
    dlev = np.abs(geo_c[2][i] - geo_e[2][j])
    ok = (dlat <= tol[0]) & (dlon <= tol[1]) & (dlev <= tol[2])
    return i[ok], j[ok]


def _finite_or(values, sentinel):
    values = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(values), values, sentinel)


def _control_geo(ds):
    """``(lat, lon, level)`` of a Dataset as float64 degrees / degrees / Pa."""
    return (_finite_or(ds['latitude'].values, -999.0),
            _finite_or(ds['longitude'].values, 999.0),
            _finite_or(ds['pressure'].values.astype(np.float64) * 100.0, -1.0e9))


def _status_table(cycle, varno, reportype, status, prefix):
    """Counts of unmatched / matched / ambiguous rows per cycle, varno, reportype."""
    df = pd.DataFrame({'cycle': cycle, 'varno': varno, 'reportype': reportype,
                       'status': status})
    t = (df.groupby(['cycle', 'varno', 'reportype', 'status']).size()
         .unstack('status', fill_value=0).reindex(columns=[0, 1, 2], fill_value=0))
    t.columns = ['n_%s_unmatched' % prefix, 'n_%s_matched' % prefix,
                 'n_%s_ambiguous' % prefix]
    t.insert(0, 'n_%s' % prefix, t.sum(axis=1))
    return t


def _add_control_fractions(stats):
    """Add ``frac_*`` and ``no_control_counterpart`` to the control-join statistics."""
    nc = stats['n_control'].to_numpy(dtype=float)
    ne = stats['n_ensemble'].to_numpy(dtype=float)
    for side, n in (('control', nc), ('ensemble', ne)):
        n = np.where(n > 0, n, np.nan)
        for kind in ('matched', 'ambiguous', 'unmatched'):
            stats['frac_%s_%s' % (side, kind)] = stats['n_%s_%s' % (side, kind)] / n
    stats['no_control_counterpart'] = (stats['n_control'] == 0) & (stats['n_ensemble'] > 0)
    return stats


_CONTROL_COUNT_COLUMNS = ['n_control', 'n_control_unmatched', 'n_control_matched',
                          'n_control_ambiguous', 'n_ensemble', 'n_ensemble_unmatched',
                          'n_ensemble_matched', 'n_ensemble_ambiguous']


def eda_control_match_summary(stats, by=('varno', 'reportype')):
    """Sum the control-join statistics of several cycles and recompute the fractions.

    ``stats`` is the table of :func:`eda_control_match_stats`; ``by`` the grouping
    columns, e.g. ``('varno',)``, ``('varno', 'reportype')`` (default) or ``()`` for
    a grand total. ``no_control_counterpart`` is True for a group with ensemble
    rows and no control row at all (e.g. a reportype missing from the control
    retrieval).
    """
    by = list(by)
    if by:
        out = stats.groupby(by)[_CONTROL_COUNT_COLUMNS].sum().reset_index()
    else:
        out = stats[_CONTROL_COUNT_COLUMNS].sum().to_frame().T.astype(np.int64)
    return _add_control_fractions(out)


def eda_control_match_stats(ds):
    """The control-join statistics stored in the attributes of a joined dataset.

    Returns the ``cycle`` x ``varno`` x ``reportype`` table of :func:`match_eda_control`
    (counts of control and ensemble rows: total, matched, ambiguous, unmatched,
    and their fractions; summarise with :func:`eda_control_match_summary`).
    """
    return pd.DataFrame(json.loads(ds.attrs['control_match_stats']))


def match_eda_control(ens, control, lat_tol=EDA_CONTROL_TOL_LATLON,
                      lon_tol=EDA_CONTROL_TOL_LATLON,
                      pressure_tol=EDA_CONTROL_TOL_PRESSURE, return_stats=False):
    """Join the control ODB to the matched EDA members, observation by observation.

    Merge rules (user decision, ERA6 EDA reliability study), as for the members
    (:func:`match_member_frames`):

    1. A datum is identified by analysis cycle + date, time, lat, lon, level,
       varno, vertco_type and reportype; the observation value is not used and
       there are no ordinals. The cycle comes from ``andate``/``antime`` of the
       control and from the ``time`` coordinate of the ensemble; the join is made
       within one cycle only. date, time, varno, vertco_type and reportype must be
       equal; lat, lon and level are compared **with a tolerance** (see below).
    2. Only the intersection is kept: control rows with a partner in the ensemble
       (matched in all members, see :func:`read_eda_members`).
    3. One-to-one: a control row is matched only if exactly one ensemble row is
       within tolerance of it and that ensemble row has exactly one such control
       row. Anything else (a duplicated key in the control or the ensemble, or two
       candidate rows) is *ambiguous*: dropped and counted, never "first wins".

    Why a tolerance rather than the rounded integer key of :func:`odb_match_key`:
    the control has float32 degrees, the members float32 radians, so equal
    positions can differ by ~1e-5 degree and fall on opposite sides of any
    rounding boundary (about 1 in 10 values for a 1e-4 degree grid). The join
    therefore uses *offset grids* (see :func:`_tolerance_pairs`): all pairs within
    the tolerance are found exactly, in linear time, and the final one-to-one
    test is made on the pairs within tolerance. Values further apart than the
    tolerance never match. The ensemble-internal matching is untouched (members
    share identical float32 values).

    Parameters
    ----------
    ens : xarray.Dataset
        From :func:`read_eda_members` (``obsvalue``/``fg_depar`` over
        ``(obs, number)``, ``latitude``, ``longitude`` [deg], ``pressure`` [hPa],
        ``varno``, ``reportype``, ``vertco_type``, ``obs_date``, ``obs_time``,
        analysis ``time``).
    control : xarray.Dataset
        From :func:`read_eda_control` / :func:`eda_control_dataset`. Only control
        rows of the ensemble's analysis cycles and varnos are considered (the
        others are counted in ``attrs['n_control_excluded']``).
    lat_tol, lon_tol : float
        Tolerance in degrees, default :data:`EDA_CONTROL_TOL_LATLON` (4e-5; the
        longitudes are compared modulo 360, so 0..360 and -180..180 agree).
    pressure_tol : float
        Tolerance of the level in Pa, default :data:`EDA_CONTROL_TOL_PRESSURE`.
    return_stats : bool
        Also return the statistics DataFrame.

    Returns
    -------
    xarray.Dataset with dims ``(obs, number)``, one ``obs`` per matched datum, in
    control row order:

    * control, per obs, with the names of :func:`read_odb`: ``fg_depar``,
      ``obsvalue``, ``eda_spread``, ``obs_error``, ``an_depar`` (those present in
      the control), ``latitude``, ``longitude`` (the control's), ``pressure``
      [hPa], ``varno``, ``reportype``, ``vertco_type``, ``obs_date``,
      ``obs_time``, and the analysis time as the ``time`` coordinate -- so
      ``compute_spread_skill`` defaults give the 'control' mode directly;
    * members: ``obsvalue_ens`` and ``fg_depar_ens`` over ``(obs, number)``;
    * ``latitude_ens``, ``longitude_ens``, ``pressure_ens`` (the ensemble's own
      geometry, to check the position differences), ``control_row`` and
      ``ensemble_row`` (row numbers in ``control`` and ``ens``).

    ``attrs`` also carry those of ``ens`` (so :func:`eda_match_stats` still gives the
    member matching statistics), and ``attrs['control_match_stats']`` holds the
    statistics of this join (see
    :func:`eda_control_match_stats`): per cycle, varno and reportype, the control
    rows and the ensemble rows: total, matched, ambiguous (dropped) and
    unmatched (no partner); ``no_control_counterpart`` flags groups that have
    ensemble rows but no control row at all. With ``return_stats=True`` returns
    ``(dataset, stats)``.
    """
    tol = (float(lat_tol), float(lon_tol), float(pressure_tol))
    if min(tol) <= 0:
        raise ValueError('tolerances must be positive')

    cyc_e = _time_to_cycle(ens['time'].values)
    cyc_c = _time_to_cycle(control['time'].values)
    var_e = ens['varno'].values.astype(np.int64)
    var_c = control['varno'].values.astype(np.int64)
    rep_e = ens['reportype'].values.astype(np.int64)
    rep_c = control['reportype'].values.astype(np.int64)
    exact_names = ('obs_date', 'obs_time', 'varno', 'vertco_type', 'reportype')

    def cycle_arrays(ds, rows):
        """Exact fields and float64 geometry of ``rows`` only (keeps the memory low)."""
        sub = ds[list(exact_names) + ['latitude', 'longitude', 'pressure']].isel(obs=rows)
        return ([sub[name].values.astype(np.int64) for name in exact_names],
                _control_geo(sub))

    considered = np.isin(cyc_c, np.unique(cyc_e)) & np.isin(var_c, np.unique(var_e))
    status_c = np.zeros(len(cyc_c), dtype=np.int8)
    status_e = np.zeros(len(cyc_e), dtype=np.int8)
    pairs_c, pairs_e = [], []
    for cycle in np.unique(cyc_e):
        rows_e = np.flatnonzero(cyc_e == cycle)
        rows_c = np.flatnonzero((cyc_c == cycle) & considered)
        exact_c, geo_c = cycle_arrays(control, rows_c)
        exact_e, geo_e = cycle_arrays(ens, rows_e)
        i, j = _tolerance_pairs(exact_c, exact_e, geo_c, geo_e, tol)
        n_c = np.bincount(i, minlength=len(rows_c))
        n_e = np.bincount(j, minlength=len(rows_e))
        one = (n_c[i] == 1) & (n_e[j] == 1)
        sc = np.where(n_c > 0, 2, 0).astype(np.int8)
        se = np.where(n_e > 0, 2, 0).astype(np.int8)
        sc[i[one]] = 1
        se[j[one]] = 1
        status_c[rows_c] = sc
        status_e[rows_e] = se
        pairs_c.append(rows_c[i[one]])
        pairs_e.append(rows_e[j[one]])

    ci = np.concatenate(pairs_c) if pairs_c else np.zeros(0, dtype=np.int64)
    ej = np.concatenate(pairs_e) if pairs_e else np.zeros(0, dtype=np.int64)
    order = np.argsort(ci, kind='stable')                  # control row order
    ci, ej = ci[order], ej[order]
    assert len(np.unique(ci)) == len(ci) and len(np.unique(ej)) == len(ej)

    stats = _status_table(cyc_c[considered], var_c[considered], rep_c[considered],
                          status_c[considered], 'control').join(
        _status_table(cyc_e, var_e, rep_e, status_e, 'ensemble'), how='outer')
    stats = stats.fillna(0).astype(np.int64).reset_index()
    stats = _add_control_fractions(stats[['cycle', 'varno', 'reportype']
                                         + _CONTROL_COUNT_COLUMNS])

    data_vars = {}
    for name in ('fg_depar', 'obsvalue', 'eda_spread', 'obs_error', 'an_depar',
                 'latitude', 'longitude', 'pressure') + _CONTROL_INT_VARS:
        if name in control:
            data_vars[name] = ('obs', control[name].values[ci])
    data_vars['obsvalue_ens'] = (('obs', 'number'), ens['obsvalue'].values[ej])
    data_vars['fg_depar_ens'] = (('obs', 'number'), ens['fg_depar'].values[ej])
    for name in ('latitude', 'longitude', 'pressure'):
        data_vars[name + '_ens'] = ('obs', ens[name].values[ej])
    data_vars['control_row'] = ('obs', ci)
    data_vars['ensemble_row'] = ('obs', ej)
    out = xr.Dataset(data_vars, coords={'time': ('obs', control['time'].values[ci]),
                                        'number': ens['number'].values})
    out['pressure'].attrs['units'] = 'hPa'
    out['pressure_ens'].attrs['units'] = 'hPa'
    for name in ('latitude', 'longitude', 'latitude_ens', 'longitude_ens'):
        out[name].attrs['units'] = 'degrees_north' if name.startswith('lat') else 'degrees_east'
    out.attrs.update(ens.attrs)          # incl. the member matching statistics
    out.attrs.update(
        control_match_stats=json.dumps(stats.to_dict('list')),
        control_tolerance='lat %g deg, lon %g deg, level %g Pa' % tol,
        n_control_excluded=int((~considered).sum()),
        control_files=control.attrs.get('files', ''))
    return (out, stats) if return_stats else out


def read_eda_with_control(root, control_files, start, end, varno=EDA_DEFAULT_VARNO,
                          members=range(1, 11), kind='ccma', cache_dir=None,
                          workers=4, rebuild=False, return_stats=False,
                          lat_tol=EDA_CONTROL_TOL_LATLON,
                          lon_tol=EDA_CONTROL_TOL_LATLON,
                          pressure_tol=EDA_CONTROL_TOL_PRESSURE, **eda_kwargs):
    """Load the EDA members and the control ODB of a period, joined per observation.

    Calls :func:`read_eda_members` (cached per cycle; ``root``, ``start``, ``end``,
    ``varno``, ``members``, ``kind``, ``cache_dir``, ``workers``, ``rebuild`` and
    any ``eda_kwargs`` are passed on), :func:`read_eda_control` for the
    ``control_files`` (a path or a list; only the ensemble's cycles and the
    requested ``varno`` are kept) and :func:`match_eda_control`.

    Returns the joined Dataset described in :func:`match_eda_control`. The
    statistics of the control join are ``eda_control_match_stats(ds)``, those of
    the member matching ``eda_match_stats(ds)``. With ``return_stats=True``
    returns ``(ds, control_stats)``.
    """
    ens = read_eda_members(root, start, end, members=members, varno=varno, kind=kind,
                           cache_dir=cache_dir, workers=workers, rebuild=rebuild,
                           **eda_kwargs)
    control = read_eda_control(control_files, varno=varno,
                               cycles=ens.attrs['cycles'].split(','))
    return match_eda_control(ens, control, lat_tol=lat_tol, lon_tol=lon_tol,
                             pressure_tol=pressure_tol, return_stats=return_stats)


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
    :func:`plot_ml_timeseries`."""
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


# ---------------------------------------------------------------------------
# The six reliability "modes" of the example notebooks
# ---------------------------------------------------------------------------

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


def plot_ml_latitude(datasets, var='o3', date=None, diff=True, diff_pair=None,
                     diff_abs=False, diff_pct=False, diff_pct_min_ref=None,
                     cmap='viridis', cmap_diff='RdBu_r', vmin=None, vmax=None,
                     vmin_diff=None, vmax_diff=None, n_levels=None,
                     n_levels_diff=11, details=None, pressure_ticks=None,
                     level_range=None, label=None, figsize=None, title=None,
                     return_data=False, diff_cmap=None, diff_lim=None):
    """Zonal-mean field on a given date: model level (y) vs latitude (x).

    One column per dataset, followed by one column per difference. The
    difference options work as in :func:`plot_ml_timeseries`.

    Parameters
    ----------
    datasets : dict {label: xr.Dataset}
        ``var`` with dims ``(time, hybrid, latitude, longitude)``, e.g. from
        :func:`grib_ml_to_dataset`. Order preserved.
    var : str
        Variable to plot.
    date : optional
        Anything :class:`pandas.Timestamp` accepts; the nearest time step of
        each dataset is used. Defaults to the first time of the first dataset.
    diff : bool
        If True, add difference column(s) after the dataset columns.
    diff_pair : (label_a, label_b) or list of such pairs, optional
        Which datasets to difference (a - b). A list of pairs, e.g.
        ``[('a', 'b'), ('a', 'c')]``, gives one difference column each.
        Defaults to the first two datasets (first minus second).
    diff_abs, diff_pct, diff_pct_min_ref
        As in :func:`plot_ml_timeseries`.
    cmap, cmap_diff : str
        Colormaps for the dataset and the difference panels.
    vmin, vmax : float, optional
        Colour limits of the dataset panels (shared); default data min/max.
    vmin_diff, vmax_diff : float, optional
        Colour limits of the difference panels, shared by all of them.
        Default symmetric about zero, ``+/- max|diff|`` (98th percentile
        with ``diff_pct``); only ``vmax_diff`` keeps it symmetric.
    n_levels, n_levels_diff : int or None
        Number of discrete colour levels (edges) for the dataset and the
        difference panels; ``None`` gives a continuous colormap.
    details : dict {label: str} or list, optional
        Extra description per dataset, on a second line of the panel title.
    pressure_ticks : list, optional
        Ticks [hPa] of the pressure axis on the right of the last panel.
    level_range : (min, max), optional
        Inclusive model-level range to show.
    label : str, optional
        Colorbar label of the dataset panels; default ``'{var} [{units}]'``.
    figsize : tuple, optional
        Default ``(4.5 * n_columns, 4)``.
    title : str, optional
        Figure suptitle; default names the variable and date.
    return_data : bool
        If True, also return ``data[name]``: the zonal-mean DataArray of each
        panel, keyed by dataset label and ``'<a>-<b>'`` for the differences.
    diff_cmap, diff_lim
        Old names of ``cmap_diff`` and ``vmax_diff``, still accepted.

    Returns
    -------
    fig, axes (, data with ``return_data=True``)
    """
    if diff_cmap is not None:
        cmap_diff = diff_cmap
    if diff_lim is not None and vmax_diff is None:
        vmax_diff = diff_lim

    labels = list(datasets)
    first = datasets[labels[0]]
    date = (first['time'].values[0] if date is None
            else np.datetime64(pd.Timestamp(date)))
    zm = {}
    for k, d in datasets.items():
        z = d[var].sel(time=date, method='nearest').mean('longitude')
        if level_range is not None:
            z = z.sel(hybrid=slice(*level_range))
        zm[k] = z
    actual = pd.Timestamp(zm[labels[0]]['time'].values)
    det = _details_dict(details, labels)
    units = first[var].attrs.get('units', '')
    label = label or f'{var} [{units}]'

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
    fig, axes = plt.subplots(1, ncols, sharey=True, squeeze=False,
                             figsize=figsize or (4.5 * ncols, 4))
    axes = axes[0]

    vals = np.concatenate([z.values.ravel() for z in zm.values()])
    vmin = np.nanmin(vals) if vmin is None else vmin
    vmax = np.nanmax(vals) if vmax is None else vmax
    vmin, vmax = _nondegenerate(vmin, vmax)
    if n_levels:
        cmap_a = plt.get_cmap(cmap, n_levels + 1)
        kw_abs = dict(cmap=cmap_a, norm=BoundaryNorm(
            np.linspace(vmin, vmax, n_levels), cmap_a.N, extend='both'))
    else:
        kw_abs = dict(cmap=cmap, vmin=vmin, vmax=vmax)

    for ax, k in zip(axes, labels):
        pc = ax.pcolormesh(zm[k]['latitude'], zm[k]['hybrid'], zm[k],
                           shading='nearest', **kw_abs)
        ax.set_title(f'{k}\n{det[k]}' if det.get(k) else k)
        cb = fig.colorbar(pc, ax=ax, label=label, orientation='horizontal',
                          pad=0.15, extend='both' if n_levels else 'neither')
        cb.formatter = ScalarFormatter(useMathText=True)
        cb.locator = MaxNLocator(4)
        cb.update_ticks()

    if diffs:
        dvals = np.concatenate([np.abs(d.values).ravel()
                                for _, _, d in diffs.values()])
        dmax = (np.nanpercentile(dvals, 98) if diff_pct
                else np.nanmax(dvals))
        d_vmax = vmax_diff if vmax_diff is not None else float(dmax)
        d_vmin = vmin_diff if vmin_diff is not None else -d_vmax
        d_vmin, d_vmax = _nondegenerate(d_vmin, d_vmax)
        if n_levels_diff:
            cmap_d = plt.get_cmap(cmap_diff, n_levels_diff + 1)
            kw_diff = dict(cmap=cmap_d, norm=BoundaryNorm(
                np.linspace(d_vmin, d_vmax, n_levels_diff), cmap_d.N,
                extend='both'))
        else:
            kw_diff = dict(cmap=cmap_diff, vmin=d_vmin, vmax=d_vmax)
        for ax, (name, (a, b, d)) in zip(axes[len(labels):], diffs.items()):
            pc = ax.pcolormesh(d['latitude'], d['hybrid'], d,
                               shading='nearest', **kw_diff)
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
    axes[0].invert_yaxis()
    axes[0].set_ylabel('model level')
    add_secondary_pl(axes[-1], pressure_ticks=pressure_ticks)
    fig.suptitle(title or f'Zonal-mean {var}, {actual:%Y-%m-%d %H:%M}')
    fig.tight_layout()

    if not return_data:
        return fig, axes
    data = dict(zm)
    for name, (_, _, d) in diffs.items():
        d = d.rename('diff')
        d.attrs['long_name'] = label_diff
        d.attrs['units'] = '%' if diff_pct else units
        data[name] = d
    return fig, axes, data


# =============================================================================
# MLS water vapour: ODB feedback and model-level humidity increments
# =============================================================================
#
# Helpers to fetch, from MARS and with a safe on-disk cache, what is needed to
# compare the MLS H2O (PWC) fit and the stratospheric humidity increments of
# EDA control experiments (class e6, stream elda, number 0):
#
#   mls_cycle_times(cycle)            -> dates/times of the three retrievals
#   retrieve_mls_feedback(...)        -> MFB (ODB, reportype 5004) of one cycle
#   retrieve_q_increment_fields(...)  -> q (levels 1-137) + lnsp, 4v and fc+3 h
#   ensure_codc()                     -> make ``import codc`` work (see below)
#
# A cycle is identified by the valid time of the 4v analysis, ``'YYYYMMDDHH'``
# (09 or 21 UTC). The first guess is the forecast from 3 h earlier at step 3,
# and the feedback file of that window is archived with andate/antime = the
# cycle time + 3 h.

#: Analysis hours (UTC) of the 12-h EDA windows the retrievals below are for.
MLS_CYCLE_HOURS = (9, 21)

#: Seconds before a MARS call is given up.
MLS_MARS_TIMEOUT = 3600


class MarsRetrievalError(RuntimeError):
    """A MARS retrieval failed, or returned a file that failed the checks."""


def ensure_codc():
    """Make ``import codc`` work without setting ``LD_LIBRARY_PATH`` by hand.

    ``findlibs`` looks for the odc library in a package called ``odc`` (the
    wheel is called ``odclib``) and ``libodccore.so`` needs the eckit
    libraries, which have no rpath. So: preload the eckit libraries into this
    process, set ``ODC_DIR`` (the ``findlibs`` "home" lookup) and put the two
    ``lib64`` directories on ``LD_LIBRARY_PATH`` for child processes (worker
    processes that are exec'ed afresh read the ODB there). Does nothing if
    ``import codc`` already works.

    Returns
    -------
    bool
        True if the workaround had to be applied, False if not needed.
    """
    import ctypes
    import glob
    import importlib.util
    try:
        import codc  # noqa: F401
        return False
    except (RuntimeError, OSError):
        pass
    site = os.path.dirname(os.path.dirname(importlib.util.find_spec('odclib').origin))
    odc, eck = os.path.join(site, 'odclib'), os.path.join(site, 'eckitlib')
    os.environ['LD_LIBRARY_PATH'] = os.pathsep.join(
        [os.path.join(odc, 'lib64'), os.path.join(eck, 'lib64')]
        + [p for p in os.environ.get('LD_LIBRARY_PATH', '').split(os.pathsep) if p])
    os.environ.setdefault('ODC_DIR', odc)
    pending = sorted(glob.glob(os.path.join(eck, 'lib64', '*.so')))
    for _ in range(5):                 # a few passes: the libraries depend on each other
        left = []
        for lib in pending:
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                left.append(lib)
        pending = left
        if not pending:
            break
    import codc  # noqa: F401
    return True


def mls_cycle_times(cycle):
    """Dates and times of the MARS retrievals that belong to one EDA cycle.

    Parameters
    ----------
    cycle : str or int
        Valid time of the 4v analysis, ``'YYYYMMDDHH'``, with HH 09 or 21
        (the 12-h EDA windows 21-09 and 09-21 UTC).

    Returns
    -------
    dict
        All dates are ``'YYYYMMDD'`` strings, all times ``'HH'`` strings:

        ``cycle``      the key, ``'YYYYMMDDHH'``
        ``4v_date``, ``4v_time``    the 4v analysis (= the cycle key)
        ``fc_date``, ``fc_time``    base of the first-guess forecast, 3 h
                                    before the cycle
        ``fc_step``    3 (hours; the forecast is valid at the cycle time)
        ``mfb_andate``, ``mfb_antime``  analysis date/time of the feedback
                                    (MFB) file, 3 h after the cycle

    The day, month and year rollovers are handled with :mod:`datetime`.
    """
    text = str(cycle).strip()
    if len(text) != 10 or not text.isdigit():
        raise ValueError(f"cycle must be 'YYYYMMDDHH', got {cycle!r}")
    try:
        t0 = datetime.datetime.strptime(text, '%Y%m%d%H')
    except ValueError as exc:
        raise ValueError(f"cycle {cycle!r} is not a valid 'YYYYMMDDHH' time") from exc
    if t0.hour not in MLS_CYCLE_HOURS:
        raise ValueError(f'cycle hour must be one of {MLS_CYCLE_HOURS} UTC, '
                         f'got {t0.hour:02d} in {cycle!r}')
    fc = t0 - datetime.timedelta(hours=3)
    mfb = t0 + datetime.timedelta(hours=3)
    return {
        'cycle': text,
        '4v_date': t0.strftime('%Y%m%d'), '4v_time': t0.strftime('%H'),
        'fc_date': fc.strftime('%Y%m%d'), 'fc_time': fc.strftime('%H'),
        'fc_step': 3,
        'mfb_andate': mfb.strftime('%Y%m%d'), 'mfb_antime': mfb.strftime('%H'),
    }


def _mars_run(request, workdir):
    """Run ``mars`` on a request text; return ``(returncode, output_text)``."""
    import shutil
    import subprocess
    import tempfile
    mars = shutil.which('mars') or '/usr/local/bin/mars'
    fd, req_path = tempfile.mkstemp(suffix='.req', prefix='mars_', dir=workdir)
    try:
        with os.fdopen(fd, 'w') as fh:
            fh.write(request)
        try:
            proc = subprocess.run([mars, req_path], capture_output=True,
                                  text=True, timeout=MLS_MARS_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout or ''
            if isinstance(out, bytes):
                out = out.decode(errors='replace')
            return -1, out + f'\nmars timed out after {MLS_MARS_TIMEOUT} s'
        return proc.returncode, (proc.stdout or '') + (proc.stderr or '')
    finally:
        with contextlib.suppress(OSError):
            os.remove(req_path)


def _mars_to_file(requests, path, check, what):
    """Retrieve into ``path`` through a temporary file, with a check.

    ``requests`` is a list of complete MARS request texts, each writing to the
    placeholder ``{target}``; they run in one MARS call and append to the same
    file. The temporary
    file is renamed to ``path`` only if every MARS call returns 0 and
    ``check(tmp_path)`` returns no problems (a list of strings); otherwise it
    is deleted and :class:`MarsRetrievalError` is raised with the end of the
    MARS log. An existing ``path`` is left untouched on failure.
    """
    outdir = os.path.dirname(os.path.abspath(path))
    os.makedirs(outdir, exist_ok=True)
    tmp = f'{path}.part{os.getpid()}'
    with contextlib.suppress(OSError):
        os.remove(tmp)
    log = ''
    try:
        # One MARS run, one request file: the retrieves append to the target.
        rc, log = _mars_run('\n'.join(r.format(target=tmp) for r in requests),
                            outdir)
        if rc != 0:
            raise MarsRetrievalError(
                f'MARS failed for {what} (exit code {rc}). Last log lines:\n'
                + '\n'.join(log.strip().splitlines()[-15:]))
        if not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
            raise MarsRetrievalError(
                f'MARS returned no data for {what}. Last log lines:\n'
                + '\n'.join(log.strip().splitlines()[-15:]))
        problems = check(tmp)
        if problems:
            raise MarsRetrievalError(
                f'MARS data for {what} failed the checks: ' + '; '.join(problems)
                + '\nLast log lines:\n' + '\n'.join(log.strip().splitlines()[-8:]))
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            os.remove(tmp)
    return path


def _check_mls_odb(path, andate, antime_hour, reportype=5004, varno=9):
    """Problems (list of str, empty if fine) found in a retrieved MLS ODB file.

    The file must be readable, non-empty, contain the ``reportype``, rows with
    ``varno`` (9 = MLS precipitable water content layers), and have the
    expected ``andate``/``antime``.
    """
    import earthkit.data as ekd
    cols = ('andate', 'antime', 'reportype', 'varno@body')
    try:
        raw = ekd.from_source('file', path).to_pandas(
            odc_read_odb_kwargs={'columns': cols})
    except Exception as exc:               # unreadable / truncated ODB
        return [f'ODB not readable: {type(exc).__name__}: {exc}']
    if len(raw) == 0:
        return ['ODB is empty']
    problems = []
    if int(reportype) not in set(raw['reportype'].unique().tolist()):
        problems.append(f'no reportype {reportype}')
    if not (raw['varno@body'].values == varno).any():
        problems.append(f'no varno {varno} rows')
    got = set(zip(raw['andate'].astype(int).tolist(),
                  (raw['antime'].astype(int) // 10000).tolist()))
    if got != {(int(andate), int(antime_hour))}:
        problems.append(f'andate/antime(hour) {sorted(got)}, expected '
                        f'{[(int(andate), int(antime_hour))]}')
    return problems


def _check_q_grib(path, valid_date, valid_time, expver, number, grid,
                  msg_type, step):
    """Problems (list of str, empty if fine) found in a q + lnsp GRIB file.

    Expected: 137 ``q`` fields (levels 1..137, each once) and 1 ``lnsp`` field
    (level 1), all valid at ``valid_date``/``valid_time`` (``'YYYYMMDD'`` and
    ``'HH'``), with the given ``expver``, ``number``, ``msg_type`` (``'4v'`` or
    ``'fc'``) and ``step``, on a regular lat/lon grid of ``grid`` degrees
    (global, ``'dlon/dlat'``), with the vertical coordinate array (``pv``).
    """
    import eccodes
    dlon, dlat = (float(x) for x in str(grid).split('/'))
    ni, nj = int(round(360 / dlon)), int(round(180 / dlat)) + 1
    want_vt = int(valid_time) * 100
    q_levels, lnsp_levels, problems, n_msg = [], [], set(), 0
    try:
        with open(path, 'rb') as fh:
            while True:
                h = eccodes.codes_grib_new_from_file(fh)
                if h is None:
                    break
                n_msg += 1
                try:
                    get = lambda k: eccodes.codes_get(h, k)    # noqa: E731
                    name, level = get('shortName'), get('level')
                    if name == 'q':
                        q_levels.append(level)
                    elif name == 'lnsp':
                        lnsp_levels.append(level)
                    else:
                        problems.add(f'unexpected field {name}')
                    if (get('validityDate'), get('validityTime')) != (int(valid_date), want_vt):
                        problems.add('validity date/time is not '
                                     f'{valid_date} {valid_time}')
                    if get('number') != int(number):
                        problems.add(f'number is not {number}')
                    if str(get('expver')) != str(expver):
                        problems.add(f'expver is not {expver}')
                    if get('type') != msg_type:
                        problems.add(f'type is not {msg_type}')
                    if get('step') != int(step):
                        problems.add(f'step is not {step}')
                    if (get('gridType') != 'regular_ll' or get('Ni') != ni
                            or get('Nj') != nj
                            or abs(get('iDirectionIncrementInDegrees') - dlon) > 1e-6
                            or abs(get('jDirectionIncrementInDegrees') - dlat) > 1e-6):
                        problems.add(f'grid is not global regular {grid}')
                    if not get('PVPresent') or get('numberOfVerticalCoordinateValues') < 2:
                        problems.add('no pv array (vertical coordinate values)')
                finally:
                    eccodes.codes_release(h)
    except Exception as exc:               # corrupt / truncated GRIB
        return [f'GRIB not readable: {type(exc).__name__}: {exc}']
    if sorted(q_levels) != list(range(1, 138)):
        problems.add(f'q levels are not 1..137 once each ({len(q_levels)} q fields)')
    if lnsp_levels != [1]:
        problems.add(f'lnsp is not a single level-1 field ({len(lnsp_levels)} fields)')
    if n_msg == 0:
        problems.add('GRIB is empty')
    return sorted(problems)


def _use_cached(path, check, overwrite, what):
    """True if ``path`` exists, ``overwrite`` is off, and ``check`` passes."""
    if overwrite or not os.path.exists(path):
        return False
    problems = check(path)
    if problems:
        print(f'cached {what} {path} rejected ({"; ".join(problems)}); retrieving again')
        return False
    print(f'reusing cached {what} {path}')
    return True


def retrieve_mls_feedback(expver, cycle, outdir='odbfiles', cls='e6',
                          stream='elda', number=0, reportype=5004,
                          overwrite=False):
    """Retrieve the MLS feedback (MFB, ODB) of one EDA cycle from MARS.

    Parameters
    ----------
    expver : str or int
        Experiment version, e.g. ``'6284'``.
    cycle : str
        4v valid time ``'YYYYMMDDHH'`` (see :func:`mls_cycle_times`). The
        feedback is retrieved with ``date``/``time`` = cycle + 3 h.
    outdir : str
        Output directory (created if needed).
    cls, stream, number, reportype
        MARS class, stream, ensemble member and report type (5004 = MLS).
    overwrite : bool
        Retrieve again even if a valid cached file exists.

    Returns
    -------
    str
        ``<outdir>/mls_<expver>_<cls>_<stream>_<cycle>_<reportype>_n<number>.mfb``;
        the member is part of the name, so files of different members never
        replace or reuse each other. (The ODB has no ensemble-member column, so
        the name is the only record of the member.)

    An existing file is reused only if it passes the check (readable,
    non-empty, contains ``reportype`` and varno 9 rows, expected
    andate/antime). A new file is written under a temporary name and renamed
    only after MARS returned 0 and the check passed. Raises
    :class:`MarsRetrievalError` with the tail of the MARS log otherwise.
    """
    t = mls_cycle_times(cycle)
    number = int(number)
    path = os.path.join(
        outdir,
        f"mls_{expver}_{cls}_{stream}_{t['cycle']}_{reportype}_n{number}.mfb")

    def check(p):
        return _check_mls_odb(p, t['mfb_andate'], int(t['mfb_antime']), reportype)

    what = f"MLS feedback {expver} {t['cycle']}"
    if _use_cached(path, check, overwrite, what):
        return path
    request = (
        'retrieve,\n'
        f'    class={cls},\n    stream={stream},\n    expver={expver},\n'
        f"    type=mfb,\n    date={t['mfb_andate']},\n"
        f"    time={t['mfb_antime']}:00:00,\n    reportype={reportype},\n"
        '    number=%s,\n    target="{target}"\n' % number)
    print(f'retrieving {what} ...')
    return _mars_to_file([request], path, check, what)


def retrieve_q_increment_fields(expver, cycle, outdir='gribfiles', cls='e6',
                                stream='elda', number=0, grid='1.0/1.0',
                                overwrite=False):
    """Retrieve the model-level humidity fields for one cycle's q increment.

    Two GRIB files are retrieved, each with q (param 133, levels 1-137) and
    ln(surface pressure) (param 152, level 1), both valid at the cycle time:

    * ``'4v'``: the 4v analysis (``type=4v, anoffset=12, step=0``);
    * ``'fc'``: the first guess, the forecast from 3 h earlier (``type=fc,
      anoffset=3, step=3``).

    The increment is then ``q(4v) - q(fc)``; each file carries its own lnsp
    (and the vertical coordinate ``pv``) for the pressure of its levels.

    Parameters
    ----------
    expver : str or int
        Experiment version, e.g. ``'6284'``.
    cycle : str
        4v valid time ``'YYYYMMDDHH'`` (see :func:`mls_cycle_times`).
    outdir : str
        Output directory (created if needed).
    cls, stream, number : MARS class, stream, ensemble member.
    grid : str
        Output lat/lon grid ``'dlon/dlat'`` in degrees.
    overwrite : bool
        Retrieve again even if valid cached files exist.

    Returns
    -------
    dict
        ``{'4v': path, 'fc': path}`` with paths
        ``<outdir>/q_<expver>_<cls>_<stream>_<cycle>_<4v|fc>_n<number>.grib``.

    Caching as in :func:`retrieve_mls_feedback`; the member is part of the
    file name and a file is accepted only with 137 q fields + 1 lnsp field,
    validity date/time = the cycle, the right expver/type/step, the GRIB
    ``number`` key equal to the requested member, the requested grid and the
    ``pv`` array.
    """
    t = mls_cycle_times(cycle)
    number = int(number)
    grid = str(grid)
    kinds = {
        '4v': dict(type='4v', anoffset=12, date=t['4v_date'], time=t['4v_time'],
                   step=0),
        'fc': dict(type='fc', anoffset=3, date=t['fc_date'], time=t['fc_time'],
                   step=t['fc_step']),
    }
    paths = {}
    for kind, k in kinds.items():
        path = os.path.join(
            outdir, f"q_{expver}_{cls}_{stream}_{t['cycle']}_{kind}_n{number}.grib")
        paths[kind] = path

        def check(p, k=k):
            return _check_q_grib(p, t['4v_date'], t['4v_time'], expver, number,
                                 grid, k['type'], k['step'])

        what = f"q/lnsp {kind} {expver} {t['cycle']}"
        if _use_cached(path, check, overwrite, what):
            continue
        # Every keyword in every request: MARS inherits from the previous one.
        requests = []
        for param, levelist in ((133, '1/to/137'), (152, '1')):
            requests.append(
                'retrieve,\n'
                f'    class={cls},\n    stream={stream},\n    expver={expver},\n'
                f"    type={k['type']},\n    anoffset={k['anoffset']},\n"
                f"    date={k['date']},\n    time={k['time']},\n"
                f"    step={k['step']},\n    levtype=ml,\n"
                f'    levelist={levelist},\n    param={param},\n'
                f'    number={number},\n    grid={grid},\n    target="{{target}}"\n')
        print(f'retrieving {what} ...')
        _mars_to_file(requests, path, check, what)
    return paths


#: ODB columns of the MLS feedback read by :func:`read_mls_feedback`.
#: ``vertco_reference_1/2@body`` are the top and bottom of the MLS layer in Pa.
MLS_ODB_COLUMNS = {
    'lat': 'lat@hdr', 'lon': 'lon@hdr',
    'p_top': 'vertco_reference_1@body', 'p_bottom': 'vertco_reference_2@body',
    'obsvalue': 'obsvalue@body', 'fg_depar': 'fg_depar@body',
    'an_depar': 'an_depar@body', 'obs_error': 'obs_error@errstat',
    'final_obs_error': 'final_obs_error@errstat', 'fg_error': 'fg_error@errstat',
    'datum_status': 'datum_status@body',
}

#: Molar-mass ratio Md/Mw (28.9644 / 18.01528) times 1e6: q [kg/kg] -> ppmv.
Q_TO_PPMV = 1.0e6 * 28.9644 / 18.01528


def read_mls_feedback(path, varno=9):
    """Read the MLS layer observations of a feedback (MFB) file.

    Parameters
    ----------
    path : str
        ODB file from :func:`retrieve_mls_feedback`.
    varno : int
        ``varno@body`` to keep; 9 = MLS H2O as precipitable water content
        (PWC) of a pressure layer (the file also holds varno 206 rows).

    Returns
    -------
    pandas.DataFrame, one row per MLS layer observation, float64, with
    ``lat``, ``lon``; ``p_top``, ``p_bottom`` [hPa] (``p_top < p_bottom``; from
    ``vertco_reference_1@body`` = top and ``vertco_reference_2@body`` = bottom
    of the layer, both stored in Pa); ``obsvalue``, ``fg_depar`` (O-B),
    ``an_depar`` (O-A), ``obs_error``, ``final_obs_error``, ``fg_error``
    (the PWC units of the ODB); ``datum_status`` (int); ``used`` = ``datum_status
    == 1`` (active, not rejected) and ``rejected`` = ``(datum_status & 4) != 0``.

    Rows that are neither used nor rejected (e.g. passive data) are dropped.
    ``df.attrs['datum_status_counts']`` has the count of every ``datum_status``
    value in the file before that (``{value: n}``). In the 6231 and 6284 files
    of 2006-01-02 21 UTC only 1 (active) and 5 (active + the rejection bit 4)
    occur.
    """
    df = read_odb(path, columns=MLS_ODB_COLUMNS, varno=varno,
                  dtype=np.float64).drop(columns='time')
    df[['p_top', 'p_bottom']] = df[['p_top', 'p_bottom']] / 100.0    # Pa -> hPa
    status = df['datum_status'].round().astype(np.int64)
    counts = {int(k): int(v) for k, v in status.value_counts().sort_index().items()}
    df['datum_status'] = status
    df['used'] = status == 1
    df['rejected'] = (status & 4) != 0
    df = df[df['used'] | df['rejected']].reset_index(drop=True)
    df.attrs['datum_status_counts'] = counts
    return df


def mls_layer_stats(df):
    """Statistics per MLS layer from :func:`read_mls_feedback` output.

    Parameters
    ----------
    df : pandas.DataFrame
        With ``p_top``, ``p_bottom`` [hPa], ``obsvalue``, ``fg_depar``,
        ``an_depar``, ``final_obs_error``, ``fg_error``, ``used``, ``rejected``.

    Returns
    -------
    pandas.DataFrame, one row per layer, sorted by pressure (top first):
    ``p_top``, ``p_bottom``, ``p_mid`` (geometric mean) [hPa]; ``n_used`` and
    ``n_rejected`` (each counted from its own rows); then, from the used rows
    only: ``mean_obs``; ``mean_ob``, ``std_ob`` (O-B = ``fg_depar``);
    ``mean_oa``, ``std_oa`` (O-A = ``an_depar``); ``rms_final_obs_error``;
    ``rms_fg_error``; each of those again in per cent of ``mean_obs`` as
    ``<name>_pct``; and ``reduction`` = 1 - std_oa / std_ob. ``std`` is the
    population standard deviation (ddof 0). Layers without used rows have NaN
    statistics.
    """
    d = df.assign(_top=df['p_top'].round(4), _bot=df['p_bottom'].round(4))
    keys = ['_top', '_bot']
    used = d[d['used']]
    g = used.groupby(keys)
    out = pd.DataFrame({
        'n_used': g.size(),
        'mean_obs': g['obsvalue'].mean(),
        'mean_ob': g['fg_depar'].mean(),
        'std_ob': g['fg_depar'].std(ddof=0),
        'mean_oa': g['an_depar'].mean(),
        'std_oa': g['an_depar'].std(ddof=0),
        'rms_final_obs_error': g['final_obs_error'].agg(lambda x: np.sqrt(np.mean(np.square(x)))),
        'rms_fg_error': g['fg_error'].agg(lambda x: np.sqrt(np.mean(np.square(x)))),
    })
    out = out.reindex(d.groupby(keys).size().index)
    out['n_used'] = out['n_used'].fillna(0).astype(int)
    out['n_rejected'] = d[d['rejected']].groupby(keys).size().reindex(out.index).fillna(0).astype(int)
    for name in ('mean_ob', 'std_ob', 'mean_oa', 'std_oa',
                 'rms_final_obs_error', 'rms_fg_error'):
        out[f'{name}_pct'] = 100.0 * out[name] / out['mean_obs']
    out['reduction'] = 1.0 - out['std_oa'] / out['std_ob']
    out = out.reset_index().rename(columns={'_top': 'p_top', '_bot': 'p_bottom'})
    out.insert(2, 'p_mid', np.sqrt(out['p_top'] * out['p_bottom']))
    cols = ['p_top', 'p_bottom', 'p_mid', 'n_used', 'n_rejected', 'mean_obs']
    cols += [c for c in out.columns if c not in cols]
    return out.sort_values('p_top')[cols].reset_index(drop=True)


def _read_q_lnsp_grib(path):
    """Read a file from :func:`retrieve_q_increment_fields`.

    Returns a dict with ``q`` (137, nlat, nlon) float64 [kg/kg] on levels
    1..137, ``lnsp`` (nlat, nlon), ``lat`` (ascending, deg N), ``lon`` (deg E)
    and ``pv`` (the 2 * 138 hybrid coefficients, A [Pa] then B).
    """
    import eccodes
    q, lnsp, geo = {}, None, None
    with open(path, 'rb') as fh:
        while True:
            h = eccodes.codes_grib_new_from_file(fh)
            if h is None:
                break
            try:
                name = eccodes.codes_get(h, 'shortName')
                if geo is None:
                    if (eccodes.codes_get(h, 'gridType') != 'regular_ll'
                            or eccodes.codes_get(h, 'iScansNegatively')
                            or eccodes.codes_get(h, 'jPointsAreConsecutive')):
                        raise ValueError(f'{path}: unsupported grid layout')
                    ni, nj = eccodes.codes_get(h, 'Ni'), eccodes.codes_get(h, 'Nj')
                    lat = eccodes.codes_get_array(h, 'latitudes').reshape(nj, ni)[:, 0]
                    lon = eccodes.codes_get_array(h, 'longitudes').reshape(nj, ni)[0, :]
                    pv = eccodes.codes_get_array(h, 'pv')
                    geo = (nj, ni, lat, lon, pv)
                vals = eccodes.codes_get_values(h).reshape(geo[0], geo[1])
                if name == 'q':
                    q[eccodes.codes_get(h, 'level')] = vals
                elif name == 'lnsp':
                    lnsp = vals
            finally:
                eccodes.codes_release(h)
    if sorted(q) != list(range(1, 138)) or lnsp is None:
        raise ValueError(f'{path}: expected q on levels 1-137 and lnsp')
    nj, ni, lat, lon, pv = geo
    q = np.stack([q[k] for k in range(1, 138)])
    if lat[0] > lat[-1]:                    # north to south in the file
        q, lnsp, lat = q[:, ::-1, :], lnsp[::-1, :], lat[::-1]
    return {'q': np.ascontiguousarray(q), 'lnsp': np.ascontiguousarray(lnsp),
            'lat': np.asarray(lat), 'lon': np.asarray(lon), 'pv': np.asarray(pv)}


def _full_level_pressure(pv, lnsp):
    """Full-level pressure [Pa], shape (137, ...) of ``lnsp`` (``ln(ps/Pa)``).

    Half levels are ``A + B ps`` from the GRIB ``pv`` array (A then B, 138
    values each); the full level is the mean of its two half levels.
    """
    pv = np.asarray(pv, dtype=np.float64)
    n = pv.size // 2
    a, b = pv[:n], pv[n:]
    ps = np.exp(np.asarray(lnsp, dtype=np.float64))
    p_half = a[:, None, None] + b[:, None, None] * ps[None]
    return 0.5 * (p_half[:-1] + p_half[1:])


def mls_default_pressure_levels(pv):
    """Default pressure levels [hPa] for :func:`q_increment_on_pressure`.

    The standard-atmosphere (ps = 1013.25 hPa) full-level pressures of the
    L137 model levels between 0.5 and 250 hPa, plus 200, 100, 70, 50, 30 and
    10 hPa (model levels within 2 % of one of those are dropped), ascending.
    ``pv`` is the hybrid coefficient array of the GRIB files.
    """
    std = _full_level_pressure(pv, np.full((1, 1), np.log(101325.0)))[:, 0, 0] / 100.0
    std = std[(std >= 0.5) & (std <= 250.0)]
    extra = np.array([200.0, 100.0, 70.0, 50.0, 30.0, 10.0])
    keep = ~np.any(np.isclose(std[:, None], extra[None, :], rtol=0.02), axis=1)
    return np.unique(np.round(np.concatenate([std[keep], extra]), 3))


def _interp_logp(q, p_full, p_target):
    """Linear interpolation of ``q`` (137, ...) in log p to ``p_target`` [Pa].

    ``p_full`` has the shape of ``q`` and increases with the first axis.
    Returns (n_target, ...) with NaN above the first and below the last full
    level (no extrapolation).
    """
    logp = np.log(p_full)
    out = np.full((len(p_target),) + q.shape[1:], np.nan)
    for i, pt_ in enumerate(p_target):
        lt = np.log(pt_)
        hi = (logp < lt).sum(axis=0)                  # first level with p >= target
        ok = (hi > 0) & (hi < q.shape[0])
        hi_c = np.clip(hi, 1, q.shape[0] - 1)
        lo_c = hi_c - 1
        lp_lo = np.take_along_axis(logp, lo_c[None], 0)[0]
        lp_hi = np.take_along_axis(logp, hi_c[None], 0)[0]
        q_lo = np.take_along_axis(q, lo_c[None], 0)[0]
        q_hi = np.take_along_axis(q, hi_c[None], 0)[0]
        w = (lt - lp_lo) / (lp_hi - lp_lo)
        out[i] = np.where(ok, q_lo + w * (q_hi - q_lo), np.nan)
    return out


def q_increment_on_pressure(paths, levels_hpa=None):
    """Specific-humidity background, analysis and increment on pressure levels.

    Parameters
    ----------
    paths : dict
        ``{'4v': path, 'fc': path}`` from :func:`retrieve_q_increment_fields`
        (analysis and first guess, each with q on model levels 1-137 and lnsp).
    levels_hpa : sequence of float, optional
        Target pressures [hPa]; default :func:`mls_default_pressure_levels`.

    Returns
    -------
    xarray.Dataset with, in ppmv (1e6 q Md/Mw, :data:`Q_TO_PPMV`):

    * ``q_bg`` (first guess, fc + 3 h), ``q_an`` (4v) and ``inc`` = ``q_an -
      q_bg`` on ``(pressure, latitude, longitude)``. The full-level pressure
      of each field comes from the ``pv`` array and that field's own lnsp
      (4v and fc separately), q is interpolated linearly in log p, and the
      result is NaN above the top and below the lowest model full level, i.e.
      below the surface.
    * ``inc_ml``: the increment on the model levels, ``(hybrid, latitude,
      longitude)`` (float32), to check where the analysis changes nothing
      (exactly 0 means identical fields).

    Latitude is ascending. Memory is about 70 MB per 137-level field in
    float64, so process one experiment at a time.
    """
    an = _read_q_lnsp_grib(paths['4v'])
    bg = _read_q_lnsp_grib(paths['fc'])
    if (an['q'].shape != bg['q'].shape or not np.allclose(an['lat'], bg['lat'])
            or not np.allclose(an['lon'], bg['lon'])):
        raise ValueError('4v and fc fields are not on the same grid')
    levels = (mls_default_pressure_levels(an['pv']) if levels_hpa is None
              else np.asarray(levels_hpa, dtype=np.float64))
    p_t = levels * 100.0
    q_an = _interp_logp(an['q'], _full_level_pressure(an['pv'], an['lnsp']), p_t) * Q_TO_PPMV
    q_bg = _interp_logp(bg['q'], _full_level_pressure(bg['pv'], bg['lnsp']), p_t) * Q_TO_PPMV
    inc_ml = ((an['q'].astype(np.float32) - bg['q'].astype(np.float32))
              .astype(np.float64) * Q_TO_PPMV).astype(np.float32)
    dims = ('pressure', 'latitude', 'longitude')
    attrs = {'units': 'ppmv'}
    return xr.Dataset(
        {'q_bg': (dims, q_bg, attrs), 'q_an': (dims, q_an, attrs),
         'inc': (dims, q_an - q_bg, attrs),
         'inc_ml': (('hybrid', 'latitude', 'longitude'), inc_ml, attrs)},
        coords={'pressure': ('pressure', levels, {'units': 'hPa'}),
                'hybrid': np.arange(1, 138),
                'latitude': an['lat'], 'longitude': an['lon']},
        attrs={'paths': json.dumps(dict(paths))})


def q_increment_summary(incs, levels_hpa=(200, 100, 70, 50, 30, 10)):
    """Area-weighted size of the q increment per level and experiment.

    Parameters
    ----------
    incs : dict {label: xarray.Dataset}
        Datasets from :func:`q_increment_on_pressure` (``inc``, ``q_bg``).
    levels_hpa : sequence of float
        Levels to summarise; each must be a level of every dataset.

    Returns
    -------
    pandas.DataFrame, one row per (label, level), with columns ``label``,
    ``pressure`` [hPa], ``rms_inc_ppmv`` = sqrt(sum(w inc^2) / sum(w)),
    ``mean_bg_ppmv`` = sum(w q_bg) / sum(w), ``rms_pct`` = 100 rms_inc_ppmv /
    mean_bg_ppmv and ``valid_fraction`` (share of the area weight with data).
    The weight is w = cos(latitude); points where ``inc`` or ``q_bg`` is NaN
    (below the surface) are left out.
    """
    rows = []
    for label, ds in incs.items():
        w2d = np.cos(np.deg2rad(ds['latitude'].values))[:, None] * np.ones(ds['longitude'].size)
        for lev in levels_hpa:
            sel = ds.sel(pressure=lev, method='nearest')
            if not np.isclose(float(sel['pressure']), lev, rtol=1e-6):
                raise KeyError(f'{label}: no {lev} hPa level in the dataset')
            inc, bg = sel['inc'].values, sel['q_bg'].values
            ok = np.isfinite(inc) & np.isfinite(bg)
            w = np.where(ok, w2d, 0.0)
            sw = w.sum()
            if sw == 0:
                rms = mean_bg = np.nan
            else:
                rms = np.sqrt(np.sum(w * np.where(ok, inc, 0.0) ** 2) / sw)
                mean_bg = np.sum(w * np.where(ok, bg, 0.0)) / sw
            rows.append({'label': label, 'pressure': float(lev),
                         'rms_inc_ppmv': rms, 'mean_bg_ppmv': mean_bg,
                         'rms_pct': 100.0 * rms / mean_bg,
                         'valid_fraction': sw / w2d.sum()})
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# MLS water vapour: figures
# -----------------------------------------------------------------------------
# Each function takes a dict {label: data} (any number of experiments, the
# insertion order is the column / legend order) and returns the Figure.

#: Pressure ticks [hPa] of the log-pressure axes of the MLS figures.
MLS_PRESSURE_TICKS = (0.1, 0.3, 1, 3, 10, 30, 50, 70, 100, 200)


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


def _log_pressure_axis(ax, pmin, pmax, ticks=MLS_PRESSURE_TICKS):
    """Log pressure y axis, ``pmin`` at the top, labelled ticks inside the range."""
    from matplotlib.ticker import NullFormatter
    ax.set_yscale('log')
    ax.set_ylim(pmax, pmin)
    shown = [t for t in ticks if pmin <= t <= pmax]
    ax.set_yticks(shown)
    ax.set_yticklabels([f'{t:g}' for t in shown])
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_mls_pwc_profiles(stats, title=None):
    """Fit of the analysis to MLS PWC per layer, one panel per experiment.

    Parameters
    ----------
    stats : dict {label: pandas.DataFrame}
        Output of :func:`mls_layer_stats` for each experiment.
    title : str, optional
        Figure title.

    One panel per experiment shows, against the layer pressure (log, 0.1 hPa
    at the top) and in per cent of the mean observed layer PWC (log x):
    std(O-B) (red, solid, dots), std(O-A) (blue, dashed, squares), the final
    observation error (black, dotted) and the background error (grey,
    dash-dot). A last panel compares the reduction 1 - std(O-A)/std(O-B)
    [%] of all experiments (linear x). Returns the figure.
    """
    labels = list(stats)
    n = len(labels)
    fig, axes = plt.subplots(1, n + 1, sharey=True, figsize=(4.3 * (n + 1), 6.2),
                             gridspec_kw={'width_ratios': [1] * n + [0.85]},
                             layout='constrained')
    axes = np.atleast_1d(axes)
    for ax in axes[1:n]:
        ax.sharex(axes[0])
    for ax, k in zip(axes[:n], labels):
        s = stats[k]
        p = s['p_mid']
        ax.plot(s['std_ob_pct'], p, color='tab:red', ls='-', marker='o', ms=3,
                label='std(o - b)')
        ax.plot(s['std_oa_pct'], p, color='tab:blue', ls='--', marker='s', ms=3,
                label='std(o - a)')
        ax.plot(s['rms_final_obs_error_pct'], p, color='k', ls=':', lw=1.6,
                label='obs error (final)')
        ax.plot(s['rms_fg_error_pct'], p, color='grey', ls='-.', lw=1.6,
                label='background error')
        ax.set_xscale('log')
        ax.set_title(f'MLS PWC, {k}', fontsize=10)
        ax.set_xlabel('% of mean observed layer PWC')
        ax.grid(True, which='both', alpha=0.3)
    axes[0].legend(loc='lower right', fontsize=8)
    axes[0].set_ylabel('layer pressure (hPa)')
    pmin = min(float(stats[k]['p_top'].min()) for k in labels)
    pmax = max(float(stats[k]['p_bottom'].max()) for k in labels)
    _log_pressure_axis(axes[0], 0.9 * pmin, 1.1 * pmax)

    ax = axes[-1]
    colors = _label_colors(labels)
    for k in labels:
        s = stats[k]
        ax.plot(100.0 * s['reduction'], s['p_mid'], color=colors[k], marker='o',
                ms=3, label=f"{k} (n used {int(s['n_used'].sum())})")
    ax.axvline(0, color='k', lw=0.8)
    ax.set_title('reduction 1 - std(o - a) / std(o - b)', fontsize=10)
    ax.set_xlabel('% of std(o - b)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(loc='upper right', fontsize=8)
    if title:
        fig.suptitle(title)
    return fig


def _mls_layer_rows(df, level):
    """Rows of a :func:`read_mls_feedback` frame whose layer contains ``level`` [hPa].

    A level on a layer boundary belongs to the layer above it, ``p_top < level
    <= p_bottom``: this reproduces the counts on the maps of the 6231 report
    (100 hPa is in the 82.5-100 hPa layer, 10 hPa in 8.25-10 hPa).
    """
    return df[(df['p_top'] < level) & (level <= df['p_bottom'])]


def plot_q_increment_maps(incs, levels=(200, 100, 70, 50, 30, 10), mls=None,
                          title=None, scale='row'):
    """Maps of the q increment, rows = pressure levels, columns = experiments.

    Parameters
    ----------
    incs : dict {label: xarray.Dataset}
        Output of :func:`q_increment_on_pressure`; the levels must be in it.
    levels : sequence of float
        Pressure levels [hPa], one row each.
    mls : dict {label: pandas.DataFrame}, optional
        :func:`read_mls_feedback` output per experiment. If given, the MLS
        profiles whose layer contains the level (``p_top < level <=
        p_bottom``, as in the 6231 report) are drawn: used as black dots, rejected as magenta
        crosses, and their numbers go into the panel title.
    title : str, optional
    scale : {'row', 'panel'}
        ``'row'`` (default): one symmetric colour scale per row, shared by all
        experiments, and one colour bar per row. ``'panel'``: every panel has
        its own symmetric scale and colour bar, which shows the pattern of an
        experiment whose increments are much smaller than those of another.

    The increment [ppmv] uses ``RdBu_r``; a symmetric scale is the 98th
    percentile of the absolute increment (over all experiments at that level
    for ``'row'``, of the panel itself for ``'panel'``), rounded up to 1, 1.5,
    2, 2.5, 3, 4, 5, 6, 8 x 10^k. Returns the figure.
    """
    import cartopy.crs as ccrs
    if scale not in ('row', 'panel'):
        raise ValueError(f"scale must be 'row' or 'panel', got {scale!r}")
    per_panel = scale == 'panel'
    labels, levels = list(incs), list(levels)
    nrow, ncol = len(levels), len(labels)
    if per_panel:
        fig = plt.figure(figsize=(4.6 * ncol + 0.6, 3.3 * nrow + 0.9))
        gs = fig.add_gridspec(nrow, ncol, wspace=0.10, hspace=0.45, left=0.03,
                              right=0.97, top=0.94 if title else 0.97, bottom=0.03)
    else:
        fig = plt.figure(figsize=(4.6 * ncol + 1.3, 2.6 * nrow + 0.9))
        gs = fig.add_gridspec(nrow, ncol + 1, width_ratios=[1] * ncol + [0.03],
                              wspace=0.10, hspace=0.32, left=0.03, right=0.90,
                              top=0.94 if title else 0.97, bottom=0.03)
    proj = ccrs.PlateCarree()
    # longitudes -180..180 plus a repeated first column to close the map
    lon_src = incs[labels[0]]['longitude'].values
    lon_w = ((lon_src + 180.0) % 360.0) - 180.0
    order = np.argsort(lon_w)
    lon_plot = np.append(lon_w[order], lon_w[order][0] + 360.0)
    for i, lev in enumerate(levels):
        fields = {}
        for k in labels:
            sel = incs[k].sel(pressure=lev, method='nearest')
            if not np.isclose(float(sel['pressure']), lev, rtol=1e-6):
                raise KeyError(f'{k}: no {lev} hPa level in the dataset')
            f = sel['inc'].values[:, order]
            fields[k] = np.concatenate([f, f[:, :1]], axis=1)
        def _vmax(arrs):
            v = np.abs(np.concatenate([a[np.isfinite(a)] for a in arrs]))
            return _nice_ceil(np.percentile(v, 98)) if v.size else 1.0
        vmax = None if per_panel else _vmax(fields.values())
        cs = None
        for j, k in enumerate(labels):
            if per_panel:
                vmax = _vmax([fields[k]])
            clev = np.linspace(-vmax, vmax, 21)
            ax = fig.add_subplot(gs[i, j], projection=proj)
            ax.set_global()
            cs = ax.contourf(lon_plot, incs[k]['latitude'].values, fields[k],
                             levels=clev, cmap='RdBu_r', extend='both',
                             transform=proj)
            ax.coastlines(linewidth=0.4)
            head = f'{k}, {lev:g} hPa'
            if mls is not None and k in mls:
                rows = _mls_layer_rows(mls[k], lev)
                u, r = rows[rows['used']], rows[rows['rejected']]
                ax.scatter(u['lon'], u['lat'], s=2.5, c='k', marker='o',
                           linewidths=0, transform=proj, zorder=3)
                ax.scatter(r['lon'], r['lat'], s=6, c='magenta', marker='x',
                           linewidths=0.5, transform=proj, zorder=4)
                head += f'  (MLS used {len(u)}, rejected {len(r)})'
            ax.set_title(head, fontsize=8)
            if per_panel:
                cb = fig.colorbar(cs, ax=ax, orientation='horizontal',
                                  fraction=0.06, pad=0.05, shrink=0.85)
                cb.set_label('ppmv', fontsize=8)
                cb.ax.tick_params(labelsize=7)
                cb.set_ticks(np.linspace(-vmax, vmax, 5))
        if not per_panel:
            cax = fig.add_subplot(gs[i, ncol])
            cb = fig.colorbar(cs, cax=cax)
            cb.set_label('ppmv', fontsize=8)
            cb.ax.tick_params(labelsize=7)
            cb.set_ticks(np.linspace(-vmax, vmax, 5))
    if title:
        fig.suptitle(title)
    return fig


def _zonal_mean_pair(ds, pmin, pmax):
    """Zonal mean of inc [% of the zonal-mean background] and of q_bg [ppmv]."""
    sub = ds.sel(pressure=slice(pmin, pmax))
    bg = np.nanmean(sub['q_bg'].values, axis=2)
    inc = np.nanmean(sub['inc'].values, axis=2)
    with np.errstate(invalid='ignore', divide='ignore'):
        pct = 100.0 * inc / bg
    return sub['pressure'].values, sub['latitude'].values, pct, bg


def plot_q_increment_zonal(incs, pmin=1, pmax=200, vmax=None, title=None):
    """Zonal-mean q increment in % of the zonal-mean background, per experiment.

    Parameters
    ----------
    incs : dict {label: xarray.Dataset}
        Output of :func:`q_increment_on_pressure`.
    pmin, pmax : float
        Pressure range [hPa]; ``pmin`` is at the top of the log axis.
    vmax : float, optional
        Symmetric colour limit [%], shared by all panels. Default: the 95th
        percentile of the absolute values above 100 hPa (within the range) of
        all experiments, rounded up to 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8 x 10^k.
    title : str, optional

    Latitude against log pressure, one panel per experiment, one colour bar,
    grey contours of the zonal-mean background [ppmv]. Returns the figure.
    """
    labels = list(incs)
    zm = {k: _zonal_mean_pair(incs[k], pmin, pmax) for k in labels}
    if vmax is None:
        vals = []
        for p, _, pct, _ in zm.values():
            v = np.abs(pct[p <= 100.0])
            vals.append(v[np.isfinite(v)])
        vals = np.concatenate(vals)
        vmax = _nice_ceil(np.percentile(vals, 95)) if vals.size else 1.0
    clev = np.linspace(-vmax, vmax, 21)
    n = len(labels)
    fig, axes = plt.subplots(1, n, sharey=True, figsize=(5.0 * n + 1.2, 5.2),
                             layout='constrained', squeeze=False)
    axes = axes[0]
    bg_levels = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 20, 50, 100, 200], dtype=float)
    cs = None
    for ax, k in zip(axes, labels):
        p, lat, pct, bg = zm[k]
        cs = ax.contourf(lat, p, pct, levels=clev, cmap='RdBu_r', extend='both')
        inside = bg_levels[(bg_levels >= np.nanmin(bg)) & (bg_levels <= np.nanmax(bg))]
        if inside.size:
            cl = ax.contour(lat, p, bg, levels=inside, colors='dimgrey',
                            linewidths=0.7)
            ax.clabel(cl, fontsize=7, fmt='%g')
        _log_pressure_axis(ax, pmin, pmax, ticks=(1, 2, 5, 10, 30, 50, 70, 100, 200))
        ax.set_xlim(-90, 90)
        ax.set_xlabel('latitude')
        ax.set_title(k, fontsize=10)
        for t in (10, 30, 50, 70, 100):
            if pmin < t < pmax:
                ax.axhline(t, color='grey', lw=0.4, ls=':')
    axes[0].set_ylabel('pressure (hPa)')
    cb = fig.colorbar(cs, ax=list(axes), pad=0.02, shrink=0.9)
    cb.set_ticks(np.linspace(-vmax, vmax, 5))
    cb.set_label('% of zonal-mean background')
    fig.suptitle(title or 'Zonal-mean q increment (4v - fc+3h); grey contours: '
                 'zonal-mean background (ppmv)', fontsize=10)
    return fig


def plot_q_increment_rms_profile(incs, pmin=1, pmax=200, title=None):
    """Global RMS q increment in % of the mean background against pressure.

    Parameters
    ----------
    incs : dict {label: xarray.Dataset}
        Output of :func:`q_increment_on_pressure`; every level of each
        dataset inside ``pmin``-``pmax`` hPa is used.
    pmin, pmax : float
        Pressure range [hPa]; ``pmin`` is at the top of the log axis.
    title : str, optional

    One line per experiment of ``rms_pct`` of :func:`q_increment_summary`
    (cos-lat weighted RMS increment / weighted mean background, log x).
    Levels where the increment is exactly zero cannot be drawn on the log
    axis and are left out. Returns the figure.
    """
    colors = _label_colors(list(incs))
    fig, ax = plt.subplots(figsize=(5.6, 6.0), layout='constrained')
    zero_above = 0.0
    for k, ds in incs.items():
        lev = ds['pressure'].values
        lev = lev[(lev >= pmin) & (lev <= pmax)]
        s = q_increment_summary({k: ds}, levels_hpa=lev)
        pct = s['rms_pct'].where(s['rms_pct'] > 0)
        zero = s['pressure'][s['rms_pct'] == 0]
        if len(zero):
            zero_above = max(zero_above, float(zero.max()))
        ax.plot(pct, s['pressure'], color=colors[k], marker='o', ms=3, label=k)
    ax.set_xscale('log')
    _log_pressure_axis(ax, pmin, pmax, ticks=(1, 2, 5, 10, 30, 50, 70, 100, 200))
    ax.set_xlabel('RMS increment, % of mean background (cos-lat weighted)')
    ax.set_ylabel('pressure (hPa)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(loc='best', fontsize=9)
    if zero_above:
        ax.text(0.02, 0.02, f'exactly zero increment (not drawn)\nat {zero_above:.3g} hPa and above',
                transform=ax.transAxes, fontsize=8, va='bottom')
    ax.set_title(title or 'Global RMS q increment (4v - fc+3h)', fontsize=10)
    return fig
