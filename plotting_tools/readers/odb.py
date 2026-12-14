"""ODB (MARS feedback, ``.mfb``) readers: tidy observation datasets via
earthkit / codc, and the codc loader workaround.
"""

import os

import numpy as np
import pandas as pd
import xarray as xr

from ..cycles import cycle_int

__all__ = [
    'ODB_COLUMNS',
    'ODB_DATE_COLUMNS',
    'ODB_FILTER_COLUMNS',
    'read_odb',
    'select_dates',
    'odb_to_dataset',
    'RELIABILITY_ODB_COLUMNS',
    'ensure_codc',
    'MLS_ODB_COLUMNS',
]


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
    key = cycle_int(andate, antime)
    uniq, inverse = np.unique(key, return_inverse=True)
    stamps = pd.to_datetime(uniq.astype(str), format='%Y%m%d%H')
    return stamps.values[inverse]


def read_odb(path, columns=None, varno=None, reportype=None,
             datum_status=None, dtype=np.float32, odc_kwargs=None,
             pressure_columns=None, status_flags=False, drop_unflagged=False,
             keep_time=True):
    """Read one ODB (.mfb) file into a tidy observation DataFrame.

    Parameters
    ----------
    path : str
        Path to an ODB file as retrieved from MARS (``type=mfb``).
    columns : dict {name: odb_column}, optional
        Which columns to keep and what to call them. Defaults to
        :data:`ODB_COLUMNS`. Any ODB column can be added, e.g. the layer
        columns ``vertco_reference_2@body`` or ``fg_error@errstat`` of layer
        observations (see :data:`MLS_ODB_COLUMNS`).
    varno : int or sequence of int, optional
        Keep only these ``varno@body`` (2 = temperature, 3/4 = u/v, 29 = RH,
        9 = MLS layer water vapour). Files retrieved with a ``where
        varno@body==...`` filter already contain a single variable, in which
        case this is a no-op.
    reportype : int or sequence of int, optional
        Keep only these ``reportype`` (e.g. 16045 for land TEMP, 5004 for MLS).
    datum_status : int or sequence of int, optional
        Keep only these ``datum_status@body`` (1 = active, i.e. assimilated).
    dtype : numpy dtype
        Dtype of the floating-point columns. ``float32`` halves the memory of
        the flat observation arrays and is ample for departures.
    odc_kwargs : dict, optional
        Extra keyword arguments forwarded to ``odc.read_odb``.
    pressure_columns : sequence of str, optional
        Names (keys of ``columns``) of the columns that are pressures in Pa and
        get converted to hPa. Default ``('pressure',)``; pass e.g.
        ``('p_top', 'p_bottom')`` for the layer pressures.
    status_flags : bool
        Add the boolean columns ``used`` (``datum_status == 1``, active) and
        ``rejected`` (``datum_status & 4``, the rejection bit set), made from
        the ODB ``datum_status@body``, which has to be in ``columns`` under the
        name ``datum_status`` (it is then an integer column). The count of
        every ``datum_status`` value in the file (after the filters above,
        before ``drop_unflagged``) is in ``df.attrs['datum_status_counts']``.
    drop_unflagged : bool
        With ``status_flags``, drop the rows that are neither used nor
        rejected (e.g. passive data).
    keep_time : bool
        Keep the ``time`` column (default); False leaves it out.

    Returns
    -------
    pandas.DataFrame with one row per observation, a ``time`` column built from
    ``andate``/``antime`` (unless ``keep_time=False``), and the pressure
    columns converted from Pa to hPa.
    """
    import earthkit.data as ekd          # imported lazily: heavy dependency

    if columns is None:
        columns = ODB_COLUMNS
    if pressure_columns is None:
        pressure_columns = _ODB_PRESSURE_COLUMNS
    if status_flags and 'datum_status' not in columns:
        raise ValueError("status_flags needs 'datum_status' in columns, e.g. "
                         "{'datum_status': 'datum_status@body'}")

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
    for name in pressure_columns:
        if name in df:
            df[name] = df[name] / 100.0    # Pa -> hPa
    if keep_time:
        df.insert(0, 'time', _odb_time(raw['andate'].values, raw['antime'].values))
    if status_flags:
        status = df['datum_status'].round().astype(np.int64)
        counts = {int(k): int(v)
                  for k, v in status.value_counts().sort_index().items()}
        df['datum_status'] = status
        df['used'] = status == 1
        df['rejected'] = (status & 4) != 0
        if drop_unflagged:
            df = df[df['used'] | df['rejected']].reset_index(drop=True)
        df.attrs['datum_status_counts'] = counts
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
                   date_range=None, pressure_columns=None, status_flags=False,
                   drop_unflagged=False):
    """Read one or more ODB files into one flat observation Dataset.

    The counterpart of :func:`obstat_to_dataset` for ODB/MARS ``.mfb`` files:
    same output layout (a single ``obs`` dimension, a ``time`` coordinate along
    it, ``pressure`` in hPa), so the result can be handed straight to
    :func:`compute_obs_stats` / :func:`plot_level_timeseries`.

    ``files`` may be a single path or a list of paths. Unlike the obstat files
    the analysis date is read from the data itself (``andate``/``antime``), not
    from the filename. ``date_range`` optionally restricts the analysis times
    to a ``(start, end)`` interval, see :func:`select_dates`. ``columns``,
    ``varno``, ``reportype``, ``datum_status``, ``dtype``, ``odc_kwargs``,
    ``pressure_columns``, ``status_flags`` and ``drop_unflagged`` are as in
    :func:`read_odb`; the pressure columns get the attribute ``units = 'hPa'``.
    """
    if isinstance(files, str):
        files = [files]
    frames = [read_odb(f, columns=columns, varno=varno, reportype=reportype,
                       datum_status=datum_status, dtype=dtype,
                       odc_kwargs=odc_kwargs, pressure_columns=pressure_columns,
                       status_flags=status_flags, drop_unflagged=drop_unflagged)
              for f in files]
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

    ds = xr.Dataset(
        data_vars={c: ('obs', df[c].values)
                   for c in df.columns if c != 'time'},
        coords={'time': ('obs', df['time'].values)},
    )
    for name in (_ODB_PRESSURE_COLUMNS if pressure_columns is None
                 else pressure_columns):
        if name in ds:
            ds[name].attrs['units'] = 'hPa'
    return select_dates(ds, date_range)


#: ODB columns needed for the spread-skill diagnostics: those of
#: :data:`ODB_COLUMNS` plus the EDA spread and the assigned observation error,
#: both in observation space. Pass as ``columns=`` to :func:`odb_to_dataset`.
RELIABILITY_ODB_COLUMNS = dict(ODB_COLUMNS,
                               eda_spread='eda_spread@errstat',
                               obs_error='obs_error@errstat')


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
        importlib.import_module('codc')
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
    importlib.import_module('codc')
    return True


#: ODB columns of the MLS feedback (``columns`` of :func:`read_odb`, e.g. with
#: ``reportype=5004, varno=9, pressure_columns=('p_top', 'p_bottom'),
#: status_flags=True``).
#: ``vertco_reference_1/2@body`` are the top and bottom of the MLS layer in Pa.
MLS_ODB_COLUMNS = {
    'lat': 'lat@hdr', 'lon': 'lon@hdr',
    'p_top': 'vertco_reference_1@body', 'p_bottom': 'vertco_reference_2@body',
    'obsvalue': 'obsvalue@body', 'fg_depar': 'fg_depar@body',
    'an_depar': 'an_depar@body', 'obs_error': 'obs_error@errstat',
    'final_obs_error': 'final_obs_error@errstat', 'fg_error': 'fg_error@errstat',
    'datum_status': 'datum_status@body',
}
