"""SABER monthly-file reader and download, offline.

A small netCDF3 file with the layout of ``SABER_Temp_O3_H2O_<Month><YYYY>_v2.0.nc``
is written with xarray; the download runs against a fake session (no network).
"""
import os

import numpy as np
import pytest
import xarray as xr

import plotting_tools as pt
from plotting_tools.readers import saber

FILL = -999.0
NAME = 'SABER_Temp_O3_H2O_May2010_v2.0.nc'


def _write(path):
    """3 events x 6 altitudes (top down); event 2 crosses midnight, event 1 has a gap."""
    nalt = 6
    p = np.array([0.001, 0.01, 0.1, 1.0, 10.0, FILL])
    pres = np.tile(p, (3, 1)).astype('float32')
    ktemp = np.tile([180.0, 200.0, 230.0, 260.0, 230.0, FILL], (3, 1)).astype('float32')
    ktemp[1, 2] = FILL                                     # missing point
    ktemp[0, 1] = 50.0                                     # outside 100-400 K
    date = np.array([2010125, 2010125, 2010125], dtype='int32')
    time = np.tile(np.arange(nalt) * 100, (3, 1)) + np.array([[3_600_000], [7_200_000], [86_399_800]])
    time[:, -1] = FILL
    lat = np.tile(np.linspace(10, 11, nalt), (3, 1)) + np.array([[0], [20], [40]])
    lon = np.tile(np.full(nalt, 350.0), (3, 1))
    ds = xr.Dataset({
        'orbit': ('event', np.array([1, 1, 2], dtype='int32')),
        'date': ('event', date),
        'time': (('event', 'altitude'), np.where(time >= 86_400_000, time - 86_400_000, time).astype('int32')),
        'tpaltitude': (('event', 'altitude'), np.tile(np.linspace(100, 30, nalt), (3, 1)).astype('float32')),
        'tplatitude': (('event', 'altitude'), lat.astype('float32')),
        'tplongitude': (('event', 'altitude'), lon.astype('float32')),
        'tpSolarLT': (('event', 'altitude'), np.full((3, nalt), 3.6e7, dtype='float32')),
        'tpSolarZen': (('event', 'altitude'), np.full((3, nalt), 90.0, dtype='float32')),
        'pressure': (('event', 'altitude'), pres),
        'ktemp': (('event', 'altitude'), ktemp),
    })
    ds.to_netcdf(path, format='NETCDF3_CLASSIC', engine='scipy')
    return path


@pytest.fixture
def ncfile(tmp_path):
    d = tmp_path / 'Temp_O3_H2O' / 'v2.0' / '2010'
    d.mkdir(parents=True)
    return _write(str(d / NAME))


def test_names_and_urls():
    assert pt.saber_file_name('2010-05') == NAME
    assert pt.saber_file_url('2010-10').endswith('/Temp_O3_H2O/v2.0/SABER_Temp_O3_H2O_October2010_v2.0.nc')
    assert saber._months('2010-11-15', '2011-01') == [np.datetime64('2010-11'), np.datetime64('2010-12'),
                                                      np.datetime64('2011-01')]


def test_find_files(ncfile, tmp_path):
    assert pt.find_saber_files(str(tmp_path)) == [ncfile]
    assert pt.find_saber_files(str(tmp_path), period=('2010-06-01', '2010-07-01')) == []
    assert pt.check_saber_file(ncfile)


def test_read_native(ncfile):
    d = pt.read_saber_month(ncfile)
    assert d.sizes == {'profile': 3, 'level': 6}
    assert d['pressure'].dims == ('profile', 'level')
    # reference point at 1 hPa (index 3): time 1 h + 300 ms on 5 May 2010
    assert d['time'].values[0] == np.datetime64('2010-05-05T01:00:00.300')
    # the third event starts before midnight; at 1 hPa it is the next day
    assert d['time'].values[2] == np.datetime64('2010-05-06T00:00:00.100')
    assert d['lon'].values[0] == pytest.approx(-10.0)
    assert d['lat'].values[1] == pytest.approx(30.6, abs=1e-4)
    assert np.isnan(d['T'].values[0, 5]) and not d['quality_ok'].values[0, 5]
    assert not d['quality_ok'].values[0, 1]           # 50 K
    assert d['local_solar_time'].values[0] == pytest.approx(10.0)


def test_read_on_pressure_levels(ncfile):
    target = np.array([20.0, 10.0, np.sqrt(0.1), 0.1, 0.0001])
    d = pt.read_saber_month(ncfile, pressure=target)
    assert d['pressure'].dims == ('level',)
    t = d['T'].values
    assert np.isnan(t[:, 0]).all() and np.isnan(t[:, -1]).all()     # no extrapolation
    assert t[0, 1] == pytest.approx(230.0)
    assert t[0, 2] == pytest.approx(245.0, abs=1e-3)                 # halfway in ln p
    assert t[1, 2] == pytest.approx(260.0 - 0.5 * (260.0 - 200.0) / 2, abs=1e-3)  # gap at 0.1 hPa bridged


def test_read_two_months(ncfile, tmp_path):
    june = os.path.join(os.path.dirname(ncfile), NAME.replace('May', 'June'))
    _write(june)
    d = pt.read_saber_months([ncfile, june], pressure=[10.0, 1.0])
    assert d.sizes['profile'] == 6 and d['pressure'].dims == ('level',)
    assert d['T'].dims == ('profile', 'level') and d['time'].dims == ('profile',)
    n = pt.read_saber_months([ncfile, june])
    assert n['pressure'].dims == ('profile', 'level') and n.sizes['profile'] == 6


def test_read_period(ncfile):
    d = pt.read_saber_months([ncfile], period=('2010-05-06', '2010-05-06'))
    assert d.sizes['profile'] == 1
    d = pt.read_saber_months([ncfile], period=('2010-05-05', '2010-05-05T02:00'))
    assert d.sizes['profile'] == 1


class _Resp:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError('HTTP %d' % self.status_code)

    def iter_content(self, chunk_size=1):
        yield self.body


class _Session:
    def __init__(self, files):
        self.files, self.calls = files, []

    def get(self, url, **kw):
        self.calls.append(url)
        name = url.rsplit('/', 1)[1]
        return _Resp(self.files[name]) if name in self.files else _Resp(b'', 404)


def test_download(tmp_path, ncfile):
    body = open(ncfile, 'rb').read()
    s = _Session({NAME: body, 'SABER_Temp_O3_H2O_June2010_v2.0.nc': b'<html>not found</html>'})
    res = pt.download_saber(str(tmp_path / 'dl'), '2010-05', '2010-07', session=s, verbose=False)
    path = str(tmp_path / 'dl' / 'Temp_O3_H2O' / 'v2.0' / '2010' / NAME)
    assert res['downloaded'] == [path] and len(res['failed']) == 2
    assert not os.path.exists(path.replace('May', 'June') + '.part')
    res = pt.download_saber(str(tmp_path / 'dl'), '2010-05', '2010-05', session=s, verbose=False)
    assert res['skipped'] == [path]
