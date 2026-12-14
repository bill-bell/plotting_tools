"""Readers of one-off data sources.

* gzipped OBSTAT departure files (:func:`read_obstat_gz`,
  :func:`obstat_to_dataset`);
* UARS-MLS Level 3AL (temperature) and Level 3LP (quality) files, gzipped
  big-endian binary (:func:`read_uars_mls_day`, :func:`read_uars_mls_days`,
  :func:`find_uars_mls_files`). The UARS-MLS profiles can be compared with a
  model with :func:`plotting_tools.colocate_profiles`.

The UARS-MLS reader follows these documents (V4 specs; JPL states that the V5
L3 formats are identical):

* ``mls_l3al_v4.sfdu``  SFDU format description of L3AL: label and data
  record layout.
* ``mls_l3lp_v4.sfdu``  SFDU format description of L3LP: parameter list,
  QUALITY_TEMP, MMAF_STAT.
* ``uarsl3a.readme``    GSFC DAAC README: file structure, pressure grid
  ``1000 * 10 ** (-i / 6)``.
* ``read_l3a/readump/src/readump_l3al_data.c`` and
  ``readump_mls_l3lp_data.c``: official C readers (byte offsets used here),
  ``l3atread.pro`` (Pumphrey's IDL reader, layout autodetection).
* ``umls_v5_data_quality.txt``  V5 data quality document: temperature
  screening rules.

File layout (verified on the real files, big-endian IEEE, ASCII labels):

* Fixed-length records of ``L`` bytes. Record 0 is the SFDU label, record 1
  the file label, followed by ``n_cont`` continuation label records and one
  data record per profile.
* Each record normally starts with a 20-byte ASCII *record key* (``K = 20``);
  a key-less layout (``K = 0``) is also supported. The offsets in the
  docstrings are given for K=20 and shifted by K-20. ``L`` and ``K`` are
  **detected** from the file (:func:`_detect_uars_mls_layout`), never assumed.
* Fill values: ``|x| >= 3.4e38`` (readers), the SFDU invalid number
  ``0x00008000``, or non-finite.

Records in a daily file are ordered by latitude (the 20-byte key starts with a
latitude code), not by time; :func:`read_uars_mls_day` sorts the profiles by
time after pairing.
"""

import gzip
import os
import re
from dataclasses import dataclass
from glob import glob

import numpy as np
import pandas as pd
import xarray as xr

from ..interpolation import great_circle_km

__all__ = [
    'OBSTAT_COLUMNS',
    'OBSTAT_MISSING',
    'read_obstat_gz',
    'obstat_to_dataset',
    'UARS_MLS_FILL_LIMIT',
    'UARS_MLS_GOOD_MMAF_STAT',
    'UARS_MLS_GOOD_QUALITY_TEMP',
    'UARS_MLS_LEVEL_INDEX_RANGE',
    'UARS_MLS_DAY1',
    'uars_mls_level_pressure',
    'uars_mls_day_date',
    'find_uars_mls_files',
    'read_uars_mls_l3al',
    'read_uars_mls_l3lp',
    'read_uars_mls_day',
    'read_uars_mls_days',
    'flag_uars_mls_track_outliers',
]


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


# ----------------------------------------------------------------------------
# UARS-MLS
# ----------------------------------------------------------------------------
#: ``|x| >= 3.4e38`` is a fill value (readump_l3al_data.c).
UARS_MLS_FILL_LIMIT = 3.4e38
#: MMAF_STAT values of a good profile (umls_v5_data_quality.txt).
UARS_MLS_GOOD_MMAF_STAT = ('G', 't', 'T')
#: QUALITY_TEMP of a good profile (umls_v5_data_quality.txt).
UARS_MLS_GOOD_QUALITY_TEMP = 4
#: Pressure-level indices (inclusive) of the screened temperature, 31.6 to
#: 0.464 hPa (umls_v5_data_quality.txt, "32-0.46 hPa").
UARS_MLS_LEVEL_INDEX_RANGE = (9, 20)
#: Calendar date of UARS day 1 (uarsl3a.readme).
UARS_MLS_DAY1 = np.datetime64('1991-09-12')

# mls_l3al_v4.sfdu 4.15: INVALID_REAL_NUMBER X'00008000'.
_UARS_MLS_SFDU_FILL_WORD = 0x00008000

# L3LP parameter block, readump_mls_l3lp_data.c / mls_l3lp_v4.sfdu (K=20
# offsets).
_L3LP_FLOATS = ['COLUMN_O3', 'COLUMN_O3_SDEV', 'COLUMN_O3_183',
                'COLUMN_O3_183_SDEV', 'COLUMN_O3_205', 'COLUMN_O3_205_SDEV',
                'PREF', 'QUALITY_CLO', 'QUALITY_H2O', 'QUALITY_O3',
                'QUALITY_O3_183', 'QUALITY_O3_205', 'QUALITY_TEMP',
                'TNGT_GEOD_ALT_REFR_MAX', 'TNGT_GEOD_ALT_REFR_MIN',
                'ZREF_GEOPOT', 'ZREF_GEOM']
# 17 float32 from byte 88; QUALITY_TEMP at 88 + 4 * 12 = 136.
_L3LP_FLOAT_OFF = 88
# MANEUVER_STAT, MMAFNO, REF_SOLAR_ILLUM (int32).
_L3LP_INT_OFF = 156
# FLAG_ASCEND, SCAN_CHANGE, MMAF_STAT (ASCII char, byte 170), PAD.
_L3LP_BYTE_OFF = 168

_BE_I4 = np.dtype('>i4')
_BE_F4 = np.dtype('>f4')

_UARS_MLS_STEMP_GLOB = 'MLS_L3AL_STEMP_D*.V0005_C02_PROD.gz'
_UARS_MLS_SPARAM_NAME = 'MLS_L3LP_SPARAM_L3LP_D%s.V0005_C02_PROD.gz'


def uars_mls_level_pressure(index):
    """Pressure [hPa] of UARS grid index ``i``: ``1000 * 10 ** (-i / 6)``.

    The index runs 0 to 42 in the L3AL files (1000 to 1e-4 hPa), see the
    ``level_index`` variable of :func:`read_uars_mls_day`. The 12 levels of
    the temperature plots (``i = 6 ... 17``) are the named level set
    ``get_levels('uars_levels')``.
    """
    return 1000.0 * 10.0 ** (-np.asarray(index, dtype=float) / 6.0)


def uars_mls_day_date(stemp_path):
    """Calendar date (``datetime64[D]``) of a UARS-MLS day file.

    Taken from the UARS day number in the file name
    (``..._D<uarsday>.V0005...``); UARS day 1 is :data:`UARS_MLS_DAY1`.
    """
    m = re.search(r'_D(\d+)\.', os.path.basename(str(stemp_path)))
    if m is None:
        raise ValueError('no UARS day number (_D<day>.) in file name: %s'
                         % stemp_path)
    return UARS_MLS_DAY1 + np.timedelta64(int(m.group(1)) - 1, 'D')


def find_uars_mls_files(folder, period=None):
    """``(stemp_path, sparam_path)`` of the UARS-MLS days in a folder.

    Matches ``MLS_L3AL_STEMP_D<day>.V0005_C02_PROD.gz`` (temperature) with
    ``MLS_L3LP_SPARAM_L3LP_D<day>.V0005_C02_PROD.gz`` (quality parameters).

    Parameters
    ----------
    folder : str
        Folder with the downloaded ``.gz`` files.
    period : (start, end), optional
        Keep only the days with ``start <= date < end`` (anything
        ``numpy.datetime64`` accepts, e.g. ``('1996-06-01', '1996-07-01')``).

    Returns
    -------
    list of (str, str)
        One pair per day, sorted by UARS day.

    Raises
    ------
    FileNotFoundError
        If a day has no parameter file.
    """
    folder = str(folder)
    pairs = []
    for f in glob(os.path.join(folder, _UARS_MLS_STEMP_GLOB)):
        day = re.search(r'_D(\d+)\.V0005', os.path.basename(f)).group(1)
        sp = os.path.join(folder, _UARS_MLS_SPARAM_NAME % day)
        if not os.path.isfile(sp):
            raise FileNotFoundError('missing parameter file %s' % sp)
        pairs.append((int(day), f, sp))
    pairs = [(s, p) for _, s, p in sorted(pairs)]
    if period is not None:
        first, last = np.datetime64(period[0]), np.datetime64(period[1])
        pairs = [pair for pair in pairs
                 if first <= uars_mls_day_date(pair[0]) < last]
    return pairs


def _read_bytes(path):
    path = str(path)
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rb') as fh:
        return fh.read()


def _int_field(buf, a, b, what):
    txt = bytes(buf[a:b]).decode('ascii', 'replace').strip()
    try:
        return int(txt)
    except ValueError as exc:
        raise ValueError('label field %s [%d:%d] is not an integer: %r'
                         % (what, a, b, txt)) from exc


def _udtf_to_time(yyddd, ms):
    """UDTF words (``yyddd`` = YYDDD, milliseconds of day) -> datetime64[ns].

    YYDDD is year-1900 (two digits for 1991..1999) and day of year; the
    decoding is verified against the label's first/last record time.
    """
    yyddd = np.asarray(yyddd, dtype=np.int64)
    ms = np.asarray(ms, dtype=np.int64)
    yy, doy = np.divmod(yyddd, 1000)
    year = np.where(yy >= 50, 1900 + yy, 2000 + yy)       # UARS: 1991-2005
    base = (year - 1970).astype('datetime64[Y]').astype('datetime64[ns]')
    return base + (doy - 1).astype('timedelta64[D]') + ms.astype('timedelta64[ms]')


@dataclass(frozen=True)
class _UarsMlsLayout:
    """Detected record layout of an L3AL/L3LP file.

    ``record_length`` is the bytes per record L, ``key_length`` K (20 = record
    key present, 0 = absent), ``n_records`` the total records incl. SFDU and
    label, ``first_data_record`` the index of the first profile and
    ``stated_record_length`` the (informational, sometimes wrong) length in
    the file label.
    """
    record_length: int
    key_length: int
    n_records: int
    n_cont: int
    first_data_record: int
    n_profiles: int
    n_points: int
    base_index: int
    stated_record_length: int
    species: str
    uars_day: int
    label_first: np.datetime64
    label_last: np.datetime64
    byte_order: str = 'big-endian'

    @property
    def has_key(self):
        return self.key_length > 0


def _parse_uars_mls_label(buf, rec_len, key_len):
    """Parse the file label (record 1) with record length L and key length K.

    Offsets follow readump_l3al_data.c (K=20) shifted by K-20. Raises
    ValueError if the label does not look like a label or does not agree with
    the file size.
    """
    sh = key_len - 20

    def o(x):
        return x + sh

    lab = buf[rec_len:2 * rec_len]
    if bytes(lab[o(20):o(24)]) != b'UARS':
        raise ValueError('no UARS id in label record')
    nrecs = _int_field(lab, o(66), o(74), 'number of physical records')
    n_cont = _int_field(lab, o(62), o(66), 'continuation records')
    n_pts = _int_field(lab, o(132), o(136), 'points per record')
    base = _int_field(lab, o(136), o(140), 'base index')
    stated = _int_field(lab, o(140), o(145), 'stated record length')
    day = _int_field(lab, o(128), o(132), 'UARS day')
    n_total = len(buf) // rec_len
    if len(buf) % rec_len:
        raise ValueError('size %d is not a multiple of %d'
                         % (len(buf), rec_len))
    if nrecs + 1 != n_total:
        raise ValueError('label says %d records (+1 SFDU), file has %d'
                         % (nrecs, n_total))

    def stamp(a):
        yy = _int_field(lab, o(a), o(a + 3), 'yr')
        dd = _int_field(lab, o(a + 3), o(a + 6), 'doy')
        ms = _int_field(lab, o(a + 6), o(a + 14), 'ms')
        return _udtf_to_time(yy * 1000 + dd, ms)

    species = bytes(lab[o(38):o(50)]).decode('ascii', 'replace').strip()
    return _UarsMlsLayout(
        record_length=rec_len, key_length=key_len, n_records=n_total,
        n_cont=n_cont, first_data_record=2 + n_cont,
        n_profiles=nrecs - 1 - n_cont, n_points=n_pts, base_index=base,
        stated_record_length=stated, species=species, uars_day=day,
        label_first=stamp(97), label_last=stamp(111))


def _detect_uars_mls_layout(buf):
    """Detect record length L and key length K from the bytes of a file.

    Method (l3atread.pro idea; the l3a readers need L from a META file which
    V5 lacks):

    1. The first two ``b'UARS'`` strings in the first 4000 bytes sit at
       ``K+L`` and ``K+2L`` (record 0, the SFDU label, has none), so ``L`` is
       their distance and ``K = p0 - L``. If the size is not a whole number of
       such records a ValueError is raised.
    2. The estimate is validated against the file label:
       ``label['n_records'] + 1`` must equal ``size / L`` and the label must
       parse.
    3. If that fails, every divisor L of the file size and K in (20, 0) is
       tested with the same label validation; exactly one candidate must
       remain.
    """
    size = len(buf)
    pos = [m.start() for m in re.finditer(b'UARS', bytes(buf[:4000]))]
    err_est = None
    if len(pos) >= 2:
        rec_len = pos[1] - pos[0]
        key_len = pos[0] - rec_len
        if key_len in (0, 20):
            if size % rec_len:
                raise ValueError(
                    'file size %d is not a whole number of records of %d '
                    'bytes (estimated from record spacing)' % (size, rec_len))
            try:
                return _parse_uars_mls_label(buf, rec_len, key_len)
            except ValueError as exc:
                err_est = exc
    found = []
    for rec_len in range(64, min(4096, size // 3) + 1):
        if size % rec_len:
            continue
        for key_len in (20, 0):
            if bytes(buf[rec_len + key_len:rec_len + key_len + 4]) == b'UARS':
                try:
                    found.append(_parse_uars_mls_label(buf, rec_len, key_len))
                except ValueError:
                    pass
    if len(found) == 1:
        return found[0]
    raise ValueError('cannot detect record layout (size %d bytes; %d '
                     'candidate layouts; first attempt: %s)'
                     % (size, len(found), err_est))


def _records(buf, lay):
    arr = np.frombuffer(buf, dtype=np.uint8,
                        count=lay.n_records * lay.record_length)
    return arr.reshape(lay.n_records, lay.record_length)[lay.first_data_record:]


def _col(rec, off, dtype, n=1):
    """Columns of fixed-offset values from the (nrec, L) byte array, native."""
    size = dtype.itemsize * n
    out = np.ascontiguousarray(rec[:, off:off + size]).view(dtype)
    return out.astype(out.dtype.newbyteorder('='))


def read_uars_mls_l3al(path):
    """Read a UARS-MLS L3AL STEMP file (gzipped or plain) into numpy arrays.

    Data record layout (readump_l3al_data.c, mls_l3al_v4.sfdu section 4;
    offsets for K=20, big-endian): 48 total points n, 52 actual points, 56
    start index of the first point, 60/64 UDTF (YYDDD, ms of day), 68 lat, 72
    lon (0..360), 76 local solar time, 80 solar zenith angle, 84 n x float32
    data (K), 84+4n n x float32 uncertainty (K). Element j has pressure index
    ``start + j``. Fill (|x| >= 3.4e38, 0x00008000, non-finite, or outside the
    actual points) is returned as NaN.

    Parameters
    ----------
    path : str
        ``MLS_L3AL_STEMP_D<uarsday>.V0005_C02_PROD.gz``.

    Returns
    -------
    dict
        Keys ``layout``, ``time``, ``lat``, ``lon`` (0..360 as stored),
        ``local_solar_time``, ``solar_zenith_angle``, ``start_index``,
        ``n_actual``, ``level_index`` (nlev,), ``T``, ``T_err`` (nprof, nlev)
        and ``uars_day``. Profiles are in file order (sorted by latitude, not
        time).
    """
    buf = _read_bytes(path)
    lay = _detect_uars_mls_layout(buf)
    sh = lay.key_length - 20

    def o(x):
        return x + sh

    rec = _records(buf, lay)
    nprof = len(rec)
    if nprof != lay.n_profiles:
        raise ValueError('%s: %d data records but label announces %d'
                         % (path, nprof, lay.n_profiles))
    ntot = _col(rec, o(48), _BE_I4)[:, 0]
    nact = _col(rec, o(52), _BE_I4)[:, 0]
    start = _col(rec, o(56), _BE_I4)[:, 0]
    if not (ntot == lay.n_points).all():
        raise ValueError('%s: points per record differ from the label (%d)'
                         % (path, lay.n_points))
    n = lay.n_points
    if o(84) + 8 * n > lay.record_length:
        raise ValueError('%s: record length %d too short for %d points'
                         % (path, lay.record_length, n))
    udtf = _col(rec, o(60), _BE_I4, 2)
    time = _udtf_to_time(udtf[:, 0], udtf[:, 1])
    lat = _col(rec, o(68), _BE_F4)[:, 0].astype(float)
    lon = _col(rec, o(72), _BE_F4)[:, 0].astype(float)
    lst = _col(rec, o(76), _BE_F4)[:, 0].astype(float)
    sza = _col(rec, o(80), _BE_F4)[:, 0].astype(float)
    raw_t = np.ascontiguousarray(rec[:, o(84):o(84) + 4 * n]).view('>u4')
    raw_q = np.ascontiguousarray(rec[:, o(84) + 4 * n:o(84) + 8 * n]).view('>u4')
    out = {}
    for name, raw in (('T', raw_t), ('T_err', raw_q)):
        with np.errstate(invalid='ignore'):
            val = raw.view('>f4').astype(float)
            bad = (~np.isfinite(val) | (np.abs(val) >= UARS_MLS_FILL_LIMIT)
                   | (raw == _UARS_MLS_SFDU_FILL_WORD))
        val[bad] = np.nan
        out[name] = val
    # Place the values on the common level axis: element j of a record has
    # index start + j.
    lo = int(start.min())
    hi = int((start + n).max())
    level_index = np.arange(lo, hi)
    T = np.full((nprof, len(level_index)), np.nan)
    Q = np.full_like(T, np.nan)
    j = np.arange(n)
    valid_j = j[None, :] < nact[:, None]                  # only the actual points
    cols = (start[:, None] - lo) + j[None, :]
    rows = np.broadcast_to(np.arange(nprof)[:, None], cols.shape)
    T[rows[valid_j], cols[valid_j]] = out['T'][valid_j]
    Q[rows[valid_j], cols[valid_j]] = out['T_err'][valid_j]
    return dict(layout=lay, time=time, lat=lat, lon=lon,
                local_solar_time=lst, solar_zenith_angle=sza,
                start_index=start, n_actual=nact, level_index=level_index,
                T=T, T_err=Q, uars_day=lay.uars_day)


def read_uars_mls_l3lp(path):
    """Read a UARS-MLS L3LP SPARAM file (gzipped or plain) into numpy arrays.

    Record layout (readump_mls_l3lp_data.c, mls_l3lp_v4.sfdu section 4;
    offsets for K=20): 60/64 UDTF, 68 lat, 72 lon, 84 number of parameter
    words (21), 88.. 17 x float32 parameters (QUALITY_TEMP at 136; -99.99 =
    not retrieved; values 1..4), 156.. MANEUVER_STAT, MMAFNO, REF_SOLAR_ILLUM
    (int32), byte 168 FLAG_ASCEND, 169 SCAN_CHANGE, 170 MMAF_STAT (ASCII).

    Parameters
    ----------
    path : str
        ``MLS_L3LP_SPARAM_L3LP_D<uarsday>.V0005_C02_PROD.gz``.

    Returns
    -------
    dict
        Keys ``layout``, ``time``, ``lat``, ``lon``, ``quality_temp``
        (float), ``mmaf_stat`` (1-char str array), ``params`` (dict name ->
        array for all 17 float parameters), ``maneuver_stat``, ``mmafno``,
        ``ref_solar_illum``, ``flag_ascend``, ``scan_change`` and
        ``uars_day``.
    """
    buf = _read_bytes(path)
    lay = _detect_uars_mls_layout(buf)
    if 'L3LP' not in lay.species and 'PARAM' not in lay.species:
        raise ValueError('%s: not an L3LP parameter file (species %r)'
                         % (path, lay.species))
    sh = lay.key_length - 20

    def o(x):
        return x + sh

    rec = _records(buf, lay)
    if len(rec) != lay.n_profiles:
        raise ValueError('%s: %d data records but label announces %d'
                         % (path, len(rec), lay.n_profiles))
    if o(_L3LP_BYTE_OFF) + 4 > lay.record_length:
        raise ValueError('%s: record length %d too short for L3LP'
                         % (path, lay.record_length))
    npar = _col(rec, o(84), _BE_I4)[:, 0]
    if not (npar == 21).all():
        raise ValueError('%s: unexpected number of parameter words %s'
                         % (path, np.unique(npar)))
    udtf = _col(rec, o(60), _BE_I4, 2)
    fl = _col(rec, o(_L3LP_FLOAT_OFF), _BE_F4, len(_L3LP_FLOATS)).astype(float)
    ints = _col(rec, o(_L3LP_INT_OFF), _BE_I4, 3)
    by = rec[:, o(_L3LP_BYTE_OFF):o(_L3LP_BYTE_OFF) + 3]
    params = {name: fl[:, i] for i, name in enumerate(_L3LP_FLOATS)}
    stat = np.frombuffer(np.ascontiguousarray(by[:, 2]).tobytes(),
                         dtype='S1').astype('U1')
    return dict(layout=lay, time=_udtf_to_time(udtf[:, 0], udtf[:, 1]),
                lat=_col(rec, o(68), _BE_F4)[:, 0].astype(float),
                lon=_col(rec, o(72), _BE_F4)[:, 0].astype(float),
                quality_temp=params['QUALITY_TEMP'], mmaf_stat=stat,
                params=params, maneuver_stat=ints[:, 0], mmafno=ints[:, 1],
                ref_solar_illum=ints[:, 2], flag_ascend=by[:, 0].astype(int),
                scan_change=by[:, 1].astype(int), uars_day=lay.uars_day)


def read_uars_mls_day(stemp_path, sparam_path, tol_deg=0.01,
                      tol_time=np.timedelta64(1, 's')):
    """Read one UARS-MLS day into a screened Dataset ``(profile, level)``.

    The L3AL and L3LP records pair one-to-one by record order (BADC mlshelp;
    verified here). A ValueError is raised if the counts differ or lat/lon/time
    differ by more than ``tol_deg`` / ``tol_time`` (longitude compared modulo
    360).

    Parameters
    ----------
    stemp_path, sparam_path : str
        The L3AL temperature file and the L3LP parameter file of one day, see
        :func:`find_uars_mls_files`.
    tol_deg : float
        Largest allowed lat/lon difference between the two files [degrees].
    tol_time : numpy.timedelta64
        Largest allowed time difference between the two files.

    Returns
    -------
    xarray.Dataset
        Profiles sorted by time (the files are ordered by latitude).
        Variables: ``time`` (UTC), ``lat``, ``lon`` (-180..180),
        ``local_solar_time``, ``solar_zenith_angle``, ``uars_day``
        (profile); ``pressure`` [hPa], ``level_index`` (level); ``T``,
        ``T_err`` [K], ``quality_ok`` (bool), ``mmaf_stat``,
        ``quality_temp`` (profile). ``quality_ok`` implements the V5
        temperature screening of umls_v5_data_quality.txt: level index
        :data:`UARS_MLS_LEVEL_INDEX_RANGE` (32-0.46 hPa), positive uncertainty
        (negative = a-priori dominated), per-profile MMAF_STAT in
        :data:`UARS_MLS_GOOD_MMAF_STAT` and QUALITY_TEMP ==
        :data:`UARS_MLS_GOOD_QUALITY_TEMP`, and finite T. Fill values
        (|x| >= 3.4e38) are NaN in ``T`` and ``T_err``.
    """
    a = read_uars_mls_l3al(stemp_path)
    p = read_uars_mls_l3lp(sparam_path)
    na, npr = len(a['time']), len(p['time'])
    if na != npr:
        raise ValueError('L3AL/L3LP record counts differ: %d vs %d (%s, %s)'
                         % (na, npr, stemp_path, sparam_path))
    dlat = np.abs(a['lat'] - p['lat'])
    dlon = np.abs((a['lon'] - p['lon'] + 180.0) % 360.0 - 180.0)
    dt = np.abs(a['time'] - p['time'])
    if dlat.max() > tol_deg or dlon.max() > tol_deg or dt.max() > tol_time:
        bad = int(np.argmax((dlat > tol_deg) | (dlon > tol_deg)
                            | (dt > tol_time)))
        raise ValueError(
            'L3AL/L3LP records do not pair (first mismatch at record %d: '
            'lat %s vs %s, lon %s vs %s, time %s vs %s)'
            % (bad, a['lat'][bad], p['lat'][bad], a['lon'][bad],
               p['lon'][bad], a['time'][bad], p['time'][bad]))
    order = np.lexsort((a['lat'], a['time']))             # by time, ties by latitude

    def sel(x):
        return x[order]

    lvl = a['level_index']
    pressure = uars_mls_level_pressure(lvl)
    stat = sel(p['mmaf_stat'])
    qt = sel(p['quality_temp'])
    T, Q = sel(a['T']), sel(a['T_err'])
    lo, hi = UARS_MLS_LEVEL_INDEX_RANGE
    in_range = (lvl >= lo) & (lvl <= hi)
    with np.errstate(invalid='ignore'):
        ok_prof = (np.isin(stat, UARS_MLS_GOOD_MMAF_STAT)
                   & (qt == UARS_MLS_GOOD_QUALITY_TEMP))
        ok = (ok_prof[:, None] & in_range[None, :] & np.isfinite(T)
              & np.isfinite(Q) & (Q > 0))
    lon = (sel(a['lon']) + 180.0) % 360.0 - 180.0
    ds = xr.Dataset(
        data_vars=dict(
            time=('profile', sel(a['time']),
                  dict(long_name='profile time (UTC)')),
            lat=('profile', sel(a['lat']), dict(units='degrees_north')),
            lon=('profile', lon, dict(units='degrees_east',
                                      long_name='longitude (-180..180)')),
            local_solar_time=('profile', sel(a['local_solar_time']),
                              dict(units='h')),
            solar_zenith_angle=('profile', sel(a['solar_zenith_angle']),
                                dict(units='degree')),
            uars_day=('profile', np.full(npr, a['uars_day'], dtype=np.int32)),
            mmaf_stat=('profile', stat,
                       dict(long_name='MMAF_STAT from L3LP')),
            quality_temp=('profile', qt,
                          dict(long_name='QUALITY_TEMP from L3LP')),
            pressure=('level', pressure,
                      dict(units='hPa', long_name='1000*10**(-i/6)')),
            level_index=('level', lvl.astype(np.int32)),
            T=(('profile', 'level'), T, dict(units='K')),
            T_err=(('profile', 'level'), Q,
                   dict(units='K', long_name='estimated uncertainty')),
            quality_ok=(('profile', 'level'), ok,
                        dict(long_name='V5 screening: 32-0.46 hPa, T_err>0, '
                                       'MMAF_STAT in G/t/T, QUALITY_TEMP==4')),
        ),
        attrs=dict(source_stemp=str(stemp_path),
                   source_sparam=str(sparam_path),
                   uars_day=a['uars_day'],
                   record_length=a['layout'].record_length,
                   key_length=a['layout'].key_length),
    )
    return ds


def read_uars_mls_days(pairs):
    """Read several UARS-MLS days and concatenate them on ``profile``.

    Parameters
    ----------
    pairs : list of (stemp_path, sparam_path)
        E.g. from :func:`find_uars_mls_files`.

    Returns
    -------
    xarray.Dataset
        As :func:`read_uars_mls_day` with the profiles of all days (day by day,
        not re-sorted); the ``attrs`` list the source files and UARS days.
    """
    pairs = list(pairs)
    if not pairs:
        raise ValueError('no (stemp, sparam) pairs given')
    days = [read_uars_mls_day(s, p) for s, p in pairs]
    for d in days[1:]:
        if not np.array_equal(d['level_index'].values,
                              days[0]['level_index'].values):
            raise ValueError('level grids differ between days')
    per_level = ['pressure', 'level_index']
    ds = xr.concat([d.drop_vars(per_level) for d in days], dim='profile',
                   data_vars='all', coords='minimal', join='exact')
    ds = ds.assign(pressure=days[0]['pressure'],
                   level_index=days[0]['level_index'])
    ds.attrs = dict(source_stemp=[str(s) for s, _ in pairs],
                    source_sparam=[str(p) for _, p in pairs],
                    uars_days=[int(d.attrs['uars_day']) for d in days])
    return ds


def flag_uars_mls_track_outliers(ds, max_speed=8.0):
    """Flag UARS-MLS profiles whose position does not fit the satellite track.

    A data quirk: about 0.5-1 % of the profiles per day carry a wrong
    longitude. Per UARS day the profiles are ordered by time and the
    great-circle speed [km/s] between consecutive profiles is computed
    (:func:`plotting_tools.great_circle_km`). The satellite moves at about
    7.5 km/s, so a profile is flagged if both steps touching it exceed
    ``max_speed``. The first and last profile of a day cannot be tested and
    are never flagged.

    Parameters
    ----------
    ds : xarray.Dataset
        ``time``, ``lat``, ``lon`` along ``profile`` (and ``uars_day`` if it
        holds several days; otherwise all profiles are treated as one day),
        e.g. from :func:`read_uars_mls_days`. The profile order need not be
        time-sorted.
    max_speed : float
        Speed limit [km/s].

    Returns
    -------
    xarray.DataArray
        ``track_outlier``, boolean along ``profile``: True for the outliers.
    """
    time = ds['time'].values.astype('datetime64[ns]').astype('int64') / 1e9
    lat, lon = ds['lat'].values, ds['lon'].values
    day = (ds['uars_day'].values if 'uars_day' in ds
           else np.zeros(len(time), dtype=int))
    out = np.zeros(len(time), dtype=bool)
    for d in np.unique(day):
        idx = np.flatnonzero(day == d)
        idx = idx[np.argsort(time[idx], kind='stable')]
        if len(idx) < 3:
            continue
        la, lo, t = lat[idx], lon[idx], time[idx]
        dist = great_circle_km(la[:-1], lo[:-1], la[1:], lo[1:])
        fast = dist / np.maximum(np.diff(t), 1) > max_speed
        flag = np.zeros(len(idx), dtype=bool)
        flag[1:-1] = fast[:-1] & fast[1:]
        out[idx] = flag
    return xr.DataArray(
        out, dims='profile', name='track_outlier',
        attrs=dict(long_name='along-track great-circle speed test failed',
                   max_speed_km_s=max_speed))
