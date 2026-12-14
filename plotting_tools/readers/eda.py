"""Per-member EDA observation files: matching members on an exact
observation key, per-cycle caching and the control-member join.
"""

import contextlib
import datetime
import hashlib
import json
import os
import re
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from ..cycles import cycle_int, time_to_cycle
from .odb import ODB_DATE_COLUMNS, _odb_time

__all__ = [
    'EDA_CACHE_VERSION',
    'ODB_KEY_COLUMNS',
    'ODB_KEY_LATLON_DECIMALS',
    'ODB_KEY_LEVEL_DECIMALS',
    'EDA_MEMBER_COLUMNS',
    'EDA_DEFAULT_VARNO',
    'EDA_DECODE_THREADS',
    'odb_match_key',
    'match_member_frames',
    'eda_match_summary',
    'eda_match_stats',
    'eda_dataset_match_key',
    'read_eda_cycle',
    'eda_cycles',
    'read_eda_members',
    'EDA_CONTROL_TOL_LATLON',
    'EDA_CONTROL_TOL_PRESSURE',
    'eda_control_dataset',
    'read_eda_control',
    'eda_control_match_summary',
    'eda_control_match_stats',
    'match_eda_control',
    'read_eda_with_control',
]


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
        cycle = cycle_int(_as_int64(df['andate'].to_numpy()),
                          _as_int64(df['antime'].to_numpy()))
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
    cycle = time_to_cycle(ds['time'].values)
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


def eda_control_dataset(df, varno=None, datum_status=1, cycles=None):
    """Tidy ``obs`` Dataset of a control ODB DataFrame (MARS feedback, degrees).

    ``df`` has the columns of ``get_odb.sh`` (names as ``codc.read_odb``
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
                       'get_odb.sh' % exc.args[0]) from None
    for name in _CONTROL_REQUIRED:
        if _CONTROL_VALUE_COLUMNS[name] not in df:
            raise KeyError('control ODB has no column %r' % _CONTROL_VALUE_COLUMNS[name])

    cycle = cycle_int(_as_int64(df['andate'].to_numpy()),
                      _as_int64(df['antime'].to_numpy()))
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
    ``get_odb.sh``; the decoder threads are limited as in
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

    cyc_e = time_to_cycle(ens['time'].values)
    cyc_c = time_to_cycle(control['time'].values)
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
