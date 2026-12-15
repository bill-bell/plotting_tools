"""Aura MLS Level 2 (L2GP) profiles: download from NASA GES DISC and read.

* Download: :func:`aura_mls_file_urls` lists the daily files of a product
  (default ``ML2T``, version ``006``) on GES DISC, :func:`download_aura_mls`
  fetches them with the NASA Earthdata login of a ``.netrc`` file. Also a
  command line::

      python -m plotting_tools.readers.aura_mls --start 2010-05-01 \\
          --end 2010-10-31 --dest <folder>

* Reading: :func:`read_aura_mls_day` / :func:`read_aura_mls_days` read
  HDF-EOS5 ``.he5`` day files into a Dataset ``(profile, level)`` with the
  same names as the UARS-MLS reader (``time``, ``lat``, ``lon``,
  ``pressure`` [hPa], ``T``, ``T_err``, ``quality_ok``), so the profiles can
  be compared with a model with :func:`plotting_tools.colocate_profiles`.

The screening follows the Aura MLS v6.0x Level 2 and 3 data quality and
description document (Livesey et al., JPL D-105336 Rev. C), section 3.23.6
"Data screening" for Temperature: pressure 261-0.00046 hPa, precision > 0,
even ``Status``, ``Quality`` > 0.2 at 83 hPa and smaller pressures and > 0.9
at 100 hPa and larger pressures, ``Convergence`` < 1.03
(:data:`AURA_MLS_T_SCREENING`). The optional tropospheric cloud screening of
that section (IWC at 215 hPa, precision at 316-215 hPa) is not applied.

File layout (verified on ``MLS-Aura_L2GP-Temperature_v06-01-c01_2010d121.he5``):
``HDFEOS/SWATHS/<swath>/Data Fields/{L2gpValue, L2gpPrecision}`` (nTimes,
nLevels), ``Status``, ``Quality``, ``Convergence`` (nTimes);
``Geolocation Fields/{Time, Latitude, Longitude, LocalSolarTime,
SolarZenithAngle}`` (nTimes) and ``Pressure`` (nLevels) [hPa]. Fill value
-999.99. ``Time`` is TAI-93: seconds since 1993-01-01 00:00 UTC, counting
leap seconds.

``h5py`` and ``requests`` are optional dependencies (``pip install .[mls]``)
and imported only inside the functions that need them.
"""

import os
import re
from glob import glob

import numpy as np
import xarray as xr

__all__ = [
    'AURA_MLS_GESDISC_URL',
    'AURA_MLS_PRODUCT',
    'AURA_MLS_VERSION',
    'AURA_MLS_FILL',
    'AURA_MLS_T_SCREENING',
    'aura_mls_tai93_to_utc',
    'aura_mls_file_date',
    'aura_mls_file_urls',
    'download_aura_mls',
    'check_aura_mls_file',
    'find_aura_mls_files',
    'read_aura_mls_day',
    'read_aura_mls_days',
]

#: Root of the Aura MLS Level 2 collections on NASA GES DISC.
AURA_MLS_GESDISC_URL = 'https://acdisc.gesdisc.eosdis.nasa.gov/data/Aura_MLS_Level2'
#: Default product (Temperature) and collection version.
AURA_MLS_PRODUCT = 'ML2T'
AURA_MLS_VERSION = '006'
#: Fill value of the L2GP floating-point fields.
AURA_MLS_FILL = -999.99

#: v6.0x Temperature screening, data quality document section 3.23.6.
#: ``quality_split_hpa`` separates "83 hPa and smaller pressures"
#: (``quality_min_upper``) from "100 hPa and larger pressures"
#: (``quality_min_lower``); there is no level between 82.5 and 100 hPa.
AURA_MLS_T_SCREENING = dict(
    p_max=261.0,              # hPa, useful range 261-0.00046 hPa
    p_min=0.00046,
    quality_split_hpa=90.0,
    quality_min_upper=0.2,    # Quality > 0.2 for p <= 83 hPa
    quality_min_lower=0.9,    # Quality > 0.9 for p >= 100 hPa
    convergence_max=1.03,     # Convergence < 1.03
)

_EARTHDATA_HOST = 'urs.earthdata.nasa.gov'
_TAI93_EPOCH = np.datetime64('1993-01-01T00:00:00', 'ns')
# UTC dates at which a leap second had just been inserted (after 1993-01-01).
_LEAP_SECONDS = np.array([
    '1993-07-01', '1994-07-01', '1996-01-01', '1997-07-01', '1999-01-01',
    '2006-01-01', '2009-01-01', '2012-07-01', '2015-07-01', '2017-01-01',
], dtype='datetime64[ns]')
_DATE_RE = re.compile(r'_(\d{4})d(\d{3})\.he5$')


def aura_mls_tai93_to_utc(tai93):
    """Convert MLS TAI-93 times (s since 1993-01-01, with leap seconds) to UTC.

    Parameters
    ----------
    tai93 : array_like
        Seconds; NaN or fill values give NaT.

    Returns
    -------
    numpy.ndarray of datetime64[ns]
    """
    t = np.asarray(tai93, dtype='float64')
    bad = ~np.isfinite(t) | (t <= AURA_MLS_FILL + 1)
    # TAI-93 value at which leap second k has been inserted: elapsed UTC
    # seconds + the k earlier leap seconds + this one.
    thresholds = ((_LEAP_SECONDS - _TAI93_EPOCH) / np.timedelta64(1, 's')
                  + np.arange(1, len(_LEAP_SECONDS) + 1))
    n_leap = np.searchsorted(thresholds, np.where(bad, 0.0, t), side='right')
    sec = np.where(bad, 0.0, t) - n_leap
    out = _TAI93_EPOCH + np.round(sec * 1e9).astype('int64').astype('timedelta64[ns]')
    return np.where(bad, np.datetime64('NaT', 'ns'), out)


def aura_mls_file_date(path):
    """Date (``datetime64[D]``) of an MLS L2 day file from its ``YYYYdDDD`` tag."""
    m = _DATE_RE.search(os.path.basename(str(path)))
    if m is None:
        raise ValueError('no _YYYYdDDD.he5 date in file name: %s' % path)
    year, doy = int(m.group(1)), int(m.group(2))
    return np.datetime64('%04d-01-01' % year) + np.timedelta64(doy - 1, 'D')


def _days(start, end):
    first, last = np.datetime64(start, 'D'), np.datetime64(end, 'D')
    if last < first:
        raise ValueError('end %s is before start %s' % (last, first))
    return first + np.arange((last - first).astype(int) + 1)


def _earthdata_session(netrc_path=None):
    """requests Session that sends the Earthdata login only to/from URS.

    The pattern of the NASA Earthdata "How to access data with Python" page:
    on a redirect the Authorization header is kept only when the old or the
    new host is ``urs.earthdata.nasa.gov``.
    """
    import netrc
    from urllib.parse import urlparse

    import requests

    class _Session(requests.Session):
        def rebuild_auth(self, prepared_request, response):
            headers = prepared_request.headers
            if 'Authorization' in headers:
                old = urlparse(response.request.url).hostname
                new = urlparse(prepared_request.url).hostname
                if old != new and _EARTHDATA_HOST not in (old, new):
                    del headers['Authorization']

    auth = netrc.netrc(netrc_path).authenticators(_EARTHDATA_HOST)
    if auth is None:
        raise RuntimeError('no "machine %s" entry in %s' % (
            _EARTHDATA_HOST, netrc_path or '~/.netrc'))
    session = _Session()
    session.auth = (auth[0], auth[2])
    return session


def _list_year(session, url):
    r = session.get(url, timeout=120)
    r.raise_for_status()
    names = set(re.findall(r'href="([^"/?]+\.he5)"', r.text))
    return sorted(names)


def aura_mls_file_urls(start, end, product=AURA_MLS_PRODUCT,
                       version=AURA_MLS_VERSION, base_url=AURA_MLS_GESDISC_URL,
                       session=None):
    """URLs of the MLS L2 day files between two dates (inclusive).

    Parameters
    ----------
    start, end : str or datetime64
        First and last day, e.g. ``'2010-05-01'``.
    product, version : str
        GES DISC collection, e.g. ``'ML2T'`` and ``'006'`` (``ML2T.006``).
    base_url : str
        Root of the Level 2 collections.
    session : requests.Session, optional
        Defaults to a plain session (the directory listings need no login).

    Returns
    -------
    urls : dict
        ``{datetime64[D]: url}`` for the days that have a file. If a day has
        several files (reprocessed collection suffixes ``cNN``), the last
        name in sort order (highest suffix) is used.
    missing : list of datetime64[D]
        Days in the range without a file.
    """
    if session is None:
        import requests
        session = requests.Session()
    days = _days(start, end)
    root = '%s/%s.%s' % (base_url.rstrip('/'), product, version)
    urls = {}
    for year in sorted({int(str(d)[:4]) for d in days}):
        year_url = '%s/%d/' % (root, year)
        for name in _list_year(session, year_url):
            try:
                day = aura_mls_file_date(name)
            except ValueError:
                continue
            urls[day] = year_url + name          # sorted: last suffix wins
    wanted = {d: urls[d] for d in days if d in urls}
    missing = [d for d in days if d not in urls]
    return wanted, missing


def check_aura_mls_file(path, swath=None):
    """True if ``path`` is an HDF5 file with the expected MLS swath.

    Parameters
    ----------
    path : str
    swath : str, optional
        Swath under ``HDFEOS/SWATHS``; any swath if None.
    """
    import h5py
    try:
        with h5py.File(path, 'r') as f:
            swaths = f['HDFEOS/SWATHS']
            return (swath in swaths) if swath else len(swaths) > 0
    except (OSError, KeyError):
        return False


_PRODUCT_SWATH = {'ML2T': 'Temperature'}


def download_aura_mls(dest, start, end, product=AURA_MLS_PRODUCT,
                      version=AURA_MLS_VERSION, base_url=AURA_MLS_GESDISC_URL,
                      overwrite=False, netrc_path=None, session=None,
                      verbose=True):
    """Download the MLS L2 day files between two dates from GES DISC.

    Files go to ``dest/<product>.<version>/<year>/<name>`` (the GES DISC
    tree). Each file is written to ``<name>.part`` and renamed once it is
    complete and opens as HDF5 with the product's swath. Files already
    present and valid are skipped unless ``overwrite``. The login comes from
    the ``urs.earthdata.nasa.gov`` entry of ``netrc_path`` (default
    ``~/.netrc``); the account must have authorized the "NASA GESDISC DATA
    ARCHIVE" application.

    Parameters
    ----------
    dest : str
        Destination folder.
    start, end : str or datetime64
        First and last day (inclusive).
    product, version, base_url : str
        Collection, see :func:`aura_mls_file_urls`.
    overwrite : bool
        Download again even if a valid file exists.
    netrc_path : str, optional
    session : requests.Session, optional
        For tests; by default an Earthdata session from ``netrc_path``.
    verbose : bool
        Print one line per file.

    Returns
    -------
    dict
        ``downloaded``, ``skipped``, ``failed`` (lists of paths, failed as
        ``(url, reason)``) and ``missing`` (days without a file on GES DISC).
    """
    if session is None:
        session = _earthdata_session(netrc_path)
    swath = _PRODUCT_SWATH.get(product)
    urls, missing = aura_mls_file_urls(start, end, product, version,
                                       base_url, session=session)
    out = dict(downloaded=[], skipped=[], failed=[], missing=missing)
    for day, url in sorted(urls.items()):
        name = url.rsplit('/', 1)[1]
        folder = os.path.join(dest, '%s.%s' % (product, version), str(day)[:4])
        path = os.path.join(folder, name)
        if not overwrite and os.path.exists(path) and check_aura_mls_file(path, swath):
            out['skipped'].append(path)
            continue
        os.makedirs(folder, exist_ok=True)
        part = path + '.part'
        try:
            with session.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(part, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            with open(part, 'rb') as f:
                magic = f.read(8)
            if magic != b'\x89HDF\r\n\x1a\n':
                raise RuntimeError(
                    'not an HDF5 file (an Earthdata login or approval page?). '
                    'Check the urs.earthdata.nasa.gov entry of ~/.netrc and that '
                    'the "NASA GESDISC DATA ARCHIVE" application is authorized '
                    'in the Earthdata profile')
            if not check_aura_mls_file(part, swath):
                raise RuntimeError('HDF5 file without HDFEOS/SWATHS/%s' % swath)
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
        print('%d downloaded, %d skipped, %d failed, %d days without a file' % (
            len(out['downloaded']), len(out['skipped']), len(out['failed']),
            len(out['missing'])))
    return out


def find_aura_mls_files(folder, period=None, product='Temperature'):
    """MLS L2 day files below a folder (recursive), sorted by date.

    Parameters
    ----------
    folder : str
    period : (start, end), optional
        Inclusive dates, e.g. ``('2010-05-01', '2010-05-31')``.
    product : str
        File-name product, ``MLS-Aura_L2GP-<product>_...``.

    Returns
    -------
    list of str
    """
    files = glob(os.path.join(folder, '**', 'MLS-Aura_L2GP-%s_*.he5' % product),
                 recursive=True)
    files = sorted(files, key=lambda p: (aura_mls_file_date(p), p))
    if period is not None:
        lo, hi = np.datetime64(period[0], 'D'), np.datetime64(period[1], 'D')
        files = [p for p in files if lo <= aura_mls_file_date(p) <= hi]
    return files


def _fill_to_nan(x):
    x = np.asarray(x, dtype='float64')
    return np.where(np.isclose(x, AURA_MLS_FILL, atol=0.01), np.nan, x)


def read_aura_mls_day(path, swath='Temperature', screening=None):
    """Read one MLS L2GP day file into a screened Dataset ``(profile, level)``.

    Parameters
    ----------
    path : str
        ``.he5`` file.
    swath : str
        Swath under ``HDFEOS/SWATHS`` (``'Temperature'``).
    screening : dict, optional
        Thresholds as :data:`AURA_MLS_T_SCREENING` (the default).

    Returns
    -------
    xarray.Dataset
        Variables: ``time`` (UTC, from TAI-93), ``lat``, ``lon`` (-180..180),
        ``local_solar_time``, ``solar_zenith_angle``, ``status``,
        ``quality``, ``convergence`` (profile); ``pressure`` [hPa] (level);
        ``T`` and ``T_err`` (L2gpPrecision) [K], ``quality_ok`` (bool)
        (profile, level). ``quality_ok`` applies the v6.0x screening:
        pressure range, ``T_err`` > 0, even ``status``, ``quality`` above
        the pressure-dependent minimum, ``convergence`` below the maximum
        and finite ``T``. Fill values (-999.99) are NaN.
    """
    import h5py
    scr = dict(AURA_MLS_T_SCREENING if screening is None else screening)
    with h5py.File(path, 'r') as f:
        g = f['HDFEOS/SWATHS/%s' % swath]
        d, geo = g['Data Fields'], g['Geolocation Fields']
        T = _fill_to_nan(d['L2gpValue'][()])
        T_err = _fill_to_nan(d['L2gpPrecision'][()])
        status = d['Status'][()].astype(np.int32)
        quality = _fill_to_nan(d['Quality'][()])
        convergence = _fill_to_nan(d['Convergence'][()])
        time = aura_mls_tai93_to_utc(geo['Time'][()])
        lat = _fill_to_nan(geo['Latitude'][()])
        lon = _fill_to_nan(geo['Longitude'][()])
        lst = _fill_to_nan(geo['LocalSolarTime'][()])
        sza = _fill_to_nan(geo['SolarZenithAngle'][()])
        pressure = _fill_to_nan(geo['Pressure'][()])
    lon = (lon + 180.0) % 360.0 - 180.0
    with np.errstate(invalid='ignore'):
        in_range = (pressure <= scr['p_max'] * 1.001) & (pressure >= scr['p_min'] * 0.999)
        qmin = np.where(pressure < scr['quality_split_hpa'],
                        scr['quality_min_upper'], scr['quality_min_lower'])
        ok_prof = ((status % 2 == 0) & (convergence < scr['convergence_max'])
                   & np.isfinite(lat) & ~np.isnat(time))
        ok = (ok_prof[:, None] & in_range[None, :]
              & (quality[:, None] > qmin[None, :])
              & np.isfinite(T) & (T_err > 0))
    screen_text = ('v6.0x DQD 3.23.6: %g-%g hPa, T_err>0, Status even, '
                   'Quality>%g (p<%g hPa) / >%g, Convergence<%g' % (
                       scr['p_max'], scr['p_min'], scr['quality_min_upper'],
                       scr['quality_split_hpa'], scr['quality_min_lower'],
                       scr['convergence_max']))
    return xr.Dataset(
        data_vars=dict(
            time=('profile', time, dict(long_name='profile time (UTC)')),
            lat=('profile', lat, dict(units='degrees_north')),
            lon=('profile', lon, dict(units='degrees_east',
                                      long_name='longitude (-180..180)')),
            local_solar_time=('profile', lst, dict(units='h')),
            solar_zenith_angle=('profile', sza, dict(units='degree')),
            status=('profile', status, dict(long_name='MLS Status')),
            quality=('profile', quality, dict(long_name='MLS Quality')),
            convergence=('profile', convergence,
                         dict(long_name='MLS Convergence')),
            pressure=('level', pressure, dict(units='hPa')),
            T=(('profile', 'level'), T, dict(units='K')),
            T_err=(('profile', 'level'), T_err,
                   dict(units='K', long_name='L2gpPrecision (<= 0: a priori '
                                             'dominated)')),
            quality_ok=(('profile', 'level'), ok,
                        dict(long_name=screen_text)),
        ),
        attrs=dict(source=str(path), swath=swath),
    )


def read_aura_mls_days(paths, swath='Temperature', screening=None):
    """Read several MLS L2GP day files and concatenate them on ``profile``.

    Parameters
    ----------
    paths : list of str
        E.g. from :func:`find_aura_mls_files`.
    swath, screening
        As :func:`read_aura_mls_day`.

    Returns
    -------
    xarray.Dataset
        As :func:`read_aura_mls_day`, the days in the given order; the
        ``attrs`` list the source files.
    """
    paths = list(paths)
    if not paths:
        raise ValueError('no MLS files given')
    days = [read_aura_mls_day(p, swath, screening) for p in paths]
    for d, p in zip(days[1:], paths[1:]):
        if not np.allclose(d['pressure'].values, days[0]['pressure'].values,
                           equal_nan=True):
            raise ValueError('pressure grid of %s differs from %s' % (p, paths[0]))
    ds = xr.concat([d.drop_vars('pressure') for d in days], dim='profile',
                   data_vars='all', coords='minimal', join='exact',
                   combine_attrs='drop')
    ds = ds.assign(pressure=days[0]['pressure'])
    ds['quality_ok'].attrs = days[0]['quality_ok'].attrs
    ds.attrs = dict(source=[str(p) for p in paths], swath=swath)
    return ds


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description='Download Aura MLS L2 day files from NASA GES DISC '
                    '(login from the urs.earthdata.nasa.gov entry of ~/.netrc).')
    ap.add_argument('--start', required=True, help='first day, YYYY-MM-DD')
    ap.add_argument('--end', required=True, help='last day, YYYY-MM-DD')
    ap.add_argument('--dest', required=True, help='destination folder')
    ap.add_argument('--product', default=AURA_MLS_PRODUCT)
    ap.add_argument('--version', default=AURA_MLS_VERSION)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--netrc', default=None, help='netrc file (default ~/.netrc)')
    a = ap.parse_args(argv)
    res = download_aura_mls(a.dest, a.start, a.end, product=a.product,
                            version=a.version, overwrite=a.overwrite,
                            netrc_path=a.netrc)
    for url, reason in res['failed']:
        print('failed: %s (%s)' % (url, reason))
    for day in res['missing']:
        print('no file on GES DISC for %s' % day)
    return 1 if res['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(_main())
