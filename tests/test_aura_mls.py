"""Aura MLS L2GP reader and GES DISC download, offline.

No real MLS files are used: a small HDF-EOS5 file with the layout of
``MLS-Aura_L2GP-Temperature_v06-01-c01_*.he5`` is written with h5py, and the
download runs against a fake session (no network, no Earthdata login).
"""
import os

import numpy as np
import pytest

import plotting_tools as pt
from plotting_tools.readers import aura_mls

h5py = pytest.importorskip('h5py')

FILL = np.float32(-999.99)
PRESSURE = np.array([316.0, 100.0, 82.5, 1.0, 0.0001], dtype=np.float32)
NAME = 'MLS-Aura_L2GP-Temperature_v06-01-c01_2010d121.he5'


def _write_he5(path, n=4):
    """Synthetic day file: n profiles x 5 levels with one case per flag."""
    T = np.full((n, PRESSURE.size), 220.0, dtype=np.float32)
    prec = np.full((n, PRESSURE.size), 1.0, dtype=np.float32)
    T[0, 3] = FILL                    # fill value -> NaN, not ok
    prec[0, 2] = -1.0                 # a priori dominated -> not ok
    status = np.array([0, 1, 0, 0][:n], dtype=np.int32)          # profile 1 odd
    quality = np.array([1.5, 1.5, 0.5, 1.5][:n], dtype=np.float32)  # 2: low
    conv = np.array([1.0, 1.0, 1.0, 1.05][:n], dtype=np.float32)    # 3: bad
    # TAI-93 of 2010-05-01 00:00:00 UTC: 6329 days + 7 leap seconds (1993-2009)
    t0 = 6329 * 86400.0 + 7
    with h5py.File(path, 'w') as f:
        g = f.create_group('HDFEOS/SWATHS/Temperature')
        d, geo = g.create_group('Data Fields'), g.create_group('Geolocation Fields')
        d['L2gpValue'] = T
        d['L2gpPrecision'] = prec
        d['Status'] = status
        d['Quality'] = quality
        d['Convergence'] = conv
        geo['Time'] = t0 + 60.0 * np.arange(n)
        geo['Latitude'] = np.linspace(-10, 10, n).astype(np.float32)
        geo['Longitude'] = np.array([10.0, 190.0, 350.0, -170.0][:n], dtype=np.float32)
        geo['LocalSolarTime'] = np.zeros(n, dtype=np.float32)
        geo['SolarZenithAngle'] = np.zeros(n, dtype=np.float32)
        geo['Pressure'] = PRESSURE
    return path


@pytest.fixture
def he5(tmp_path):
    return _write_he5(str(tmp_path / NAME))


def test_tai93_to_utc_leap_seconds():
    t = pt.aura_mls_tai93_to_utc([0.0, 6329 * 86400.0 + 7, np.nan, -999.99])
    assert t[0] == np.datetime64('1993-01-01T00:00:00')
    assert t[1] == np.datetime64('2010-05-01T00:00:00')
    assert np.isnat(t[2]) and np.isnat(t[3])


def test_file_date():
    assert pt.aura_mls_file_date('/x/' + NAME) == np.datetime64('2010-05-01')
    assert pt.aura_mls_file_date('a_2010d304.he5') == np.datetime64('2010-10-31')
    with pytest.raises(ValueError):
        pt.aura_mls_file_date('nodate.he5')


def test_read_day_layout_and_screening(he5):
    ds = pt.read_aura_mls_day(he5)
    assert dict(ds.sizes) == {'profile': 4, 'level': 5}
    for v in ('time', 'lat', 'lon', 'pressure', 'T', 'T_err', 'quality_ok',
              'status', 'quality', 'convergence'):
        assert v in ds
    assert ds['time'].values[0] == np.datetime64('2010-05-01T00:00:00')
    np.testing.assert_allclose(ds['lon'].values, [10.0, -170.0, -10.0, -170.0])
    assert np.isnan(ds['T'].values[0, 3])
    ok = ds['quality_ok'].values
    # levels: 316 hPa and 0.0001 hPa are outside 261-0.00046 hPa
    assert not ok[:, 0].any() and not ok[:, 4].any()
    # profile 0: ok at 100 hPa, not at 82.5 (negative precision) or 1 hPa (fill)
    assert ok[0].tolist() == [False, True, False, False, False]
    assert not ok[1].any()            # odd status
    # profile 2: Quality 0.5 passes above 83 hPa (> 0.2) but not at 100 hPa (> 0.9)
    assert ok[2].tolist() == [False, False, True, True, False]
    assert not ok[3].any()            # convergence 1.05


def test_find_and_read_days(tmp_path):
    for doy in (122, 121, 123):
        sub = tmp_path / 'ML2T.006' / '2010'
        sub.mkdir(parents=True, exist_ok=True)
        _write_he5(str(sub / NAME.replace('d121', 'd%03d' % doy)))
    files = pt.find_aura_mls_files(str(tmp_path))
    assert [os.path.basename(f)[-8:-4] for f in files] == ['d121', 'd122', 'd123']
    two = pt.find_aura_mls_files(str(tmp_path), period=('2010-05-02', '2010-05-03'))
    assert len(two) == 2
    ds = pt.read_aura_mls_days(files)
    assert ds.sizes['profile'] == 12 and ds.sizes['level'] == 5
    assert ds.attrs['source'] == files


# ---------------------------------------------------------------------------
# download with a fake session
# ---------------------------------------------------------------------------
class _Resp:
    def __init__(self, content, text=''):
        self.content, self.text = content, text

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i:i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Session:
    def __init__(self, listing, files):
        self.listing, self.files, self.got = listing, files, []

    def get(self, url, **kw):
        self.got.append(url)
        if url.endswith('/'):
            return _Resp(b'', self.listing)
        return _Resp(self.files[url.rsplit('/', 1)[1]])


def _listing(names):
    return ''.join('<a href="%s">%s</a><a href="%s.xml">x</a>' % (n, n, n)
                   for n in names)


def test_file_urls_and_missing_days():
    names = [NAME, NAME.replace('d121', 'd123'),
             NAME.replace('d123', 'd123').replace('c01', 'c02').replace('d121', 'd123')]
    s = _Session(_listing(names), {})
    urls, missing = pt.aura_mls_file_urls('2010-05-01', '2010-05-03', session=s,
                                          base_url='https://x/L2')
    assert s.got == ['https://x/L2/ML2T.006/2010/']
    assert sorted(urls) == [np.datetime64('2010-05-01'), np.datetime64('2010-05-03')]
    assert urls[np.datetime64('2010-05-03')].endswith('c02_2010d123.he5')   # newest
    assert missing == [np.datetime64('2010-05-02')]


def test_download_writes_skips_and_rejects_html(tmp_path):
    good = open(_write_he5(str(tmp_path / 'src.he5')), 'rb').read()
    bad_name = NAME.replace('d121', 'd122')
    s = _Session(_listing([NAME, bad_name]),
                 {NAME: good, bad_name: b'<html>Earthdata login</html>'})
    dest = str(tmp_path / 'out')
    res = pt.download_aura_mls(dest, '2010-05-01', '2010-05-02', session=s,
                               base_url='https://x/L2', verbose=False)
    path = os.path.join(dest, 'ML2T.006', '2010', NAME)
    assert res['downloaded'] == [path]
    assert len(res['failed']) == 1 and 'not an HDF5 file' in res['failed'][0][1]
    assert not os.path.exists(os.path.join(dest, 'ML2T.006', '2010', bad_name))
    assert not any(f.endswith('.part') for f in os.listdir(os.path.dirname(path)))
    assert aura_mls.check_aura_mls_file(path, 'Temperature')
    # second run: the valid file is skipped, not fetched again
    s.got.clear()
    res = pt.download_aura_mls(dest, '2010-05-01', '2010-05-01', session=s,
                               base_url='https://x/L2', verbose=False)
    assert res['skipped'] == [path] and res['downloaded'] == []
    assert all(u.endswith('/') for u in s.got)
