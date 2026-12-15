"""TIMED/SABER temperature profiles: download the monthly files and read them.

SABER (Sounding of the Atmosphere using Broadband Emission Radiometry, on
NASA's TIMED satellite) retrieves kinetic temperature from about 15 to over
100 km. The SABER team (GATS Inc.) distributes monthly "custom Level 2A"
netCDF files with temperature, ozone and water vapour for every profile
("event"); NASA's SPDF archive holds copies of the same Level 2A data.

* Download: :func:`saber_file_url` gives the address of a monthly file,
  :func:`download_saber` fetches the months of a period (no login needed).
  Also a command line::

      python -m plotting_tools.readers.saber --start 2010-05 --end 2010-10 \\
          --dest <folder>

* Reading: :func:`read_saber_month` / :func:`read_saber_months` return a
  Dataset ``(profile, level)`` with the same names as the MLS readers
  (``time``, ``lat``, ``lon``, ``pressure`` [hPa], ``T``, ``quality_ok``),
  so the profiles can be compared with a model with
  :func:`plotting_tools.colocate_profiles`. SABER profiles come on a
  tangent-altitude grid with their own pressure at every point; give
  ``pressure=`` to interpolate every profile linearly in ln(p) to fixed
  levels (no extrapolation), e.g. the MLS levels.

File layout (verified on ``SABER_Temp_O3_H2O_May2010_v2.0.nc``, netCDF3,
``Data_Product_Version`` 02.07): dimensions ``event`` (profiles) and
``altitude`` (389 points, top down); per event ``orbit`` and ``date``
(yyyyddd, the day the event starts); per (event, altitude) ``time`` (ms since
midnight), ``tpaltitude`` [km], ``tplatitude``, ``tplongitude`` (0-360),
``tpSolarLT`` (ms), ``tpSolarZen``, ``pressure`` [hPa], ``ktemp`` [K],
``O3_96``, ``O3_127``, ``H2O``. Missing values are -999.

A profile's tangent point drifts by a few hundred kilometres from top to
bottom; the profile's time and position are taken where its pressure is
nearest ``ref_pressure`` (default 1 hPa). The files carry no quality flags;
``quality_ok`` marks finite temperatures between 100 and 400 K.

``netCDF4`` (or ``scipy``) and ``requests`` are optional dependencies and
imported only inside the functions that need them.
"""

import os
import re
from glob import glob

import numpy as np
import xarray as xr

__all__ = [
    'SABER_GATS_URL',
    'SABER_PRODUCT',
    'SABER_FILL',
    'saber_file_name',
    'saber_file_url',
    'download_saber',
    'check_saber_file',
    'find_saber_files',
    'read_saber_month',
    'read_saber_months',
]

#: Folder of the monthly temperature/O3/H2O files on the SABER data server.
SABER_GATS_URL = 'https://data.gats-inc.com/saber/custom/Temp_O3_H2O/v2.0'
#: Product name in the file names.
SABER_PRODUCT = 'Temp_O3_H2O'
#: Missing value in the files.
SABER_FILL = -999.0

_MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
           'August', 'September', 'October', 'November', 'December']
_NAME = re.compile(r'SABER_(?P<product>[A-Za-z0-9_]+?)_(?P<month>[A-Z][a-z]+)'
                   r'(?P<year>\d{4})_v(?P<version>[\d.]+)\.nc$')


def _months(start, end):
    """First days of the months from ``start`` to ``end`` (inclusive)."""
    m0 = np.datetime64(str(start)[:7], 'M')
    m1 = np.datetime64(str(end)[:7], 'M')
    return list(np.arange(m0, m1 + 1))


def saber_file_name(month, product=SABER_PRODUCT, version='2.0'):
    """File name of a monthly file, e.g. ``SABER_Temp_O3_H2O_May2010_v2.0.nc``.

    ``month``: anything ``numpy.datetime64`` accepts (``'2010-05'``).
    """
    m = np.datetime64(str(month)[:7], 'M')
    year, mon = int(str(m)[:4]), int(str(m)[5:7])
    return 'SABER_%s_%s%d_v%s.nc' % (product, _MONTHS[mon - 1], year, version)


def saber_file_url(month, product=SABER_PRODUCT, version='2.0',
                   base_url=SABER_GATS_URL):
    """Address of a monthly file on the SABER data server."""
    return '%s/%s' % (base_url.rstrip('/'), saber_file_name(month, product, version))


def _file_month(path):
    m = _NAME.search(os.path.basename(path))
    if not m:
        return None
    return np.datetime64('%s-%02d' % (m['year'], _MONTHS.index(m['month']) + 1), 'M')


def check_saber_file(path):
    """True if ``path`` is a netCDF file (classic or netCDF-4/HDF5)."""
    try:
        with open(path, 'rb') as f:
            magic = f.read(8)
    except OSError:
        return False
    return magic[:3] == b'CDF' or magic == b'\x89HDF\r\n\x1a\n'


def download_saber(dest, start, end, product=SABER_PRODUCT, version='2.0',
                   base_url=SABER_GATS_URL, overwrite=False, session=None,
                   verbose=True):
    """Download the monthly SABER files of the months from ``start`` to ``end``.

    Files go to ``dest/<product>/v<version>/<year>/<name>``. Each is written
    to ``<name>.part`` and renamed once complete and recognised as netCDF;
    valid files already present are skipped unless ``overwrite``. The files
    are large (about 800 MB per month for ``Temp_O3_H2O``).

    Parameters
    ----------
    dest : str
    start, end : str or datetime64
        First and last month, e.g. ``'2010-05'`` and ``'2010-10'``.
    product, version, base_url : str
    overwrite : bool
    session : requests.Session, optional
        For tests; default a new session.
    verbose : bool

    Returns
    -------
    dict
        ``downloaded``, ``skipped`` (paths) and ``failed`` (``(url, reason)``).
    """
    if session is None:
        import requests
        session = requests.Session()
    out = dict(downloaded=[], skipped=[], failed=[])
    for month in _months(start, end):
        name = saber_file_name(month, product, version)
        url = saber_file_url(month, product, version, base_url)
        folder = os.path.join(dest, product, 'v%s' % version, str(month)[:4])
        path = os.path.join(folder, name)
        if not overwrite and os.path.exists(path) and check_saber_file(path):
            out['skipped'].append(path)
            continue
        os.makedirs(folder, exist_ok=True)
        part = path + '.part'
        try:
            with session.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(part, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=1 << 22):
                        f.write(chunk)
            if not check_saber_file(part):
                raise RuntimeError('not a netCDF file')
            os.replace(part, path)
        except Exception as exc:          # keep going; report at the end
            if os.path.exists(part):
                os.remove(part)
            out['failed'].append((url, str(exc)))
            if verbose:
                print('FAILED %s: %s' % (name, exc))
            continue
        out['downloaded'].append(path)
        if verbose:
            print('ok %s' % name)
    if verbose:
        print('%d downloaded, %d skipped, %d failed' % (
            len(out['downloaded']), len(out['skipped']), len(out['failed'])))
    return out


def find_saber_files(folder, period=None, product=SABER_PRODUCT):
    """Monthly SABER files below a folder (recursive), sorted by month.

    ``period``: ``(start, end)``; only the months overlapping it are kept.
    """
    paths = [p for p in glob(os.path.join(folder, '**', 'SABER_%s_*.nc' % product),
                             recursive=True) if _file_month(p) is not None]
    paths.sort(key=_file_month)
    if period is not None:
        m0, m1 = (np.datetime64(str(t)[:7], 'M') for t in period)
        paths = [p for p in paths if m0 <= _file_month(p) <= m1]
    return paths


def _open(path):
    try:
        import netCDF4
        ds = netCDF4.Dataset(path)
        ds.set_auto_mask(False)
        return ds, (lambda v, idx=slice(None): ds[v][idx])
    except ImportError:
        from scipy.io import netcdf_file
        ds = netcdf_file(path, mmap=False)
        return ds, (lambda v, idx=slice(None): np.asarray(ds.variables[v][idx]))


def _interp_lnp(p, x, target):
    """Interpolate the rows of ``x`` linearly in ln(p) to ``target`` (no extrapolation)."""
    out = np.full((p.shape[0], target.size), np.nan, dtype='float32')
    lt = np.log(target)
    for i in range(p.shape[0]):
        ok = np.isfinite(p[i]) & np.isfinite(x[i]) & (p[i] > 0)
        if ok.sum() < 2:
            continue
        lp, xx = np.log(p[i][ok]), x[i][ok]
        order = np.argsort(lp)
        lp, xx = lp[order], xx[order]
        inside = (lt >= lp[0]) & (lt <= lp[-1])
        out[i, inside] = np.interp(lt[inside], lp, xx)
    return out


def read_saber_month(path, period=None, pressure=None, ref_pressure=1.0,
                     p_range=None, t_valid=(100.0, 400.0)):
    """Read the temperature profiles of a monthly SABER file.

    Parameters
    ----------
    path : str
    period : (start, end), optional
        Keep only profiles with times in ``[start, end]``; a date without a
        time as ``end`` includes that whole day.
    pressure : array, optional
        Pressure levels [hPa] to interpolate every profile to (linear in
        ln p, no extrapolation). Default: the native altitude grid, with the
        pressure per profile and level.
    ref_pressure : float
        Pressure [hPa] at which the time and position of a profile are taken.
    p_range : (p_max, p_min), optional
        With the native grid, keep only the altitudes where some profile has
        a pressure in this range (to make the result smaller).
    t_valid : (float, float)
        Range of temperatures marked ``quality_ok``.

    Returns
    -------
    xarray.Dataset
        ``(profile, level)``: ``time``, ``lat``, ``lon`` (-180..180),
        ``local_solar_time`` [h], ``solar_zenith_angle``, ``orbit`` per
        profile; ``pressure`` [hPa] (per level with ``pressure=``, else per
        profile and level), ``T`` [K], ``quality_ok``; with the native grid
        also ``altitude`` [km].
    """
    ds, get = _open(path)
    try:
        date = get('date').astype('int64')
        valid_day = date > 0
        if period is not None:
            t0 = np.datetime64(str(period[0]), 'ms')
            end = str(period[1])
            t1 = np.datetime64(end, 'ms') + (np.timedelta64(1, 'D') if len(end) <= 10 else np.timedelta64(0, 'ms'))
            day = _yyyyddd_to_date(np.where(valid_day, date, 1970001))
            keep = np.flatnonzero(valid_day & (day >= t0.astype('datetime64[D]') - np.timedelta64(1, 'D'))
                                  & (day <= t1.astype('datetime64[D]')))
        else:
            keep = np.flatnonzero(valid_day)
        lo = keep.min() if keep.size else 0
        hi = keep.max() + 1 if keep.size else 0
        sl = slice(lo, hi)
        fields = {v: get(v, sl) for v in ('time', 'tplatitude', 'tplongitude', 'tpSolarLT',
                                          'tpSolarZen', 'pressure', 'ktemp', 'tpaltitude')}
        orbit = get('orbit', sl)
        date = date[sl]
    finally:
        ds.close()
    idx = keep - lo
    f = {k: v[idx].astype('float64') for k, v in fields.items()}
    for k in f:
        f[k][f[k] <= SABER_FILL + 0.5] = np.nan
    orbit, date = orbit[idx], date[idx]
    p, temp = f['pressure'], f['ktemp']
    # reference point of each profile: the altitude where the pressure is nearest ref_pressure
    lp = np.where(np.isfinite(p) & (p > 0), np.abs(np.log(np.where(p > 0, p, 1.0)) - np.log(ref_pressure)), np.inf)
    has = np.isfinite(lp).any(axis=1)
    j = np.argmin(lp, axis=1)
    r = np.arange(p.shape[0])
    ms = f['time'][r, j]
    tf = np.isfinite(f['time'])
    first = f['time'][r, np.argmax(tf, axis=1)] if f['time'].size else ms   # start of the event (top)
    # a profile crossing midnight: keep the reference time on the day of the event's top point
    ms = np.where(ms < first - 43_200_000, ms + 86_400_000, np.where(ms > first + 43_200_000, ms - 86_400_000, ms))
    time = _yyyyddd_to_date(date).astype('datetime64[ms]') + np.nan_to_num(ms).astype('int64').astype('timedelta64[ms]')
    ok_prof = has & np.isfinite(ms)
    if period is not None:
        ok_prof &= (time >= t0) & (time < t1 if len(end) <= 10 else time <= t1)
    sel = np.flatnonzero(ok_prof)
    lon = f['tplongitude'][r, j]
    lon = ((lon + 180.0) % 360.0) - 180.0
    coords = dict(
        time=('profile', time[sel].astype('datetime64[ns]')),
        lat=('profile', f['tplatitude'][r, j][sel]),
        lon=('profile', lon[sel]),
        local_solar_time=('profile', f['tpSolarLT'][r, j][sel] / 3.6e6, {'units': 'h'}),
        solar_zenith_angle=('profile', f['tpSolarZen'][r, j][sel], {'units': 'degrees'}),
        orbit=('profile', orbit[sel].astype('int64')),
    )
    if pressure is not None:
        target = np.asarray(pressure, dtype='float64')
        tt = _interp_lnp(p[sel], temp[sel], target)
        out = xr.Dataset(
            dict(T=(('profile', 'level'), tt, {'units': 'K', 'long_name': 'SABER kinetic temperature'})),
            coords=dict(coords, pressure=('level', target, {'units': 'hPa'})))
    else:
        cols = np.arange(p.shape[1])
        if p_range is not None:
            inr = (p[sel] <= p_range[0]) & (p[sel] >= p_range[1])
            cols = np.flatnonzero(inr.any(axis=0))
        out = xr.Dataset(
            dict(T=(('profile', 'level'), temp[sel][:, cols].astype('float32'), {'units': 'K'}),
                 pressure=(('profile', 'level'), p[sel][:, cols].astype('float32'), {'units': 'hPa'}),
                 altitude=(('profile', 'level'), f['tpaltitude'][sel][:, cols].astype('float32'), {'units': 'km'})),
            coords=coords)
    t = out['T'].values
    out['quality_ok'] = (('profile', 'level'), np.isfinite(t) & (t >= t_valid[0]) & (t <= t_valid[1]))
    out.attrs.update(source=os.path.basename(path), ref_pressure_hPa=ref_pressure)
    return out


def _yyyyddd_to_date(d):
    d = np.asarray(d, dtype='int64')
    year = d // 1000
    return ((year - 1970).astype('datetime64[Y]').astype('datetime64[D]')
            + (d % 1000 - 1).astype('timedelta64[D]'))


def read_saber_months(paths, period=None, pressure=None, ref_pressure=1.0, **kw):
    """Read several monthly files (see :func:`read_saber_month`) along ``profile``."""
    if isinstance(paths, str):
        paths = [paths]
    parts = [read_saber_month(p, period=period, pressure=pressure,
                              ref_pressure=ref_pressure, **kw) for p in paths]
    parts = [x for x in parts if x.sizes['profile']]
    if not parts:
        raise ValueError('no SABER profiles in %s for %s' % (paths, period))
    if pressure is None and len({x.sizes['level'] for x in parts}) > 1:
        raise ValueError('native grids differ between files; give pressure=')
    # 'minimal': only variables along profile are joined; fixed pressure levels stay (level,)
    return xr.concat(parts, dim='profile', data_vars='minimal', coords='minimal',
                     compat='override', join='override') if len(parts) > 1 else parts[0]


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Download monthly SABER files (no login needed).')
    ap.add_argument('--start', required=True, help='first month, YYYY-MM')
    ap.add_argument('--end', required=True, help='last month, YYYY-MM')
    ap.add_argument('--dest', required=True, help='destination folder')
    ap.add_argument('--product', default=SABER_PRODUCT)
    ap.add_argument('--version', default='2.0')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    res = download_saber(a.dest, a.start, a.end, product=a.product,
                         version=a.version, overwrite=a.overwrite)
    for url, reason in res['failed']:
        print('failed: %s (%s)' % (url, reason))
    return 1 if res['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(_main())
