"""One-off sources and model-to-observation colocation.

No UARS-MLS files are used (they live in /perm): the geometry, weights and
``colocate_profiles`` are tested on synthetic points, and on the radiosonde
example placed in time at the T example (checked against a brute-force search).
"""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import plotting_tools as pt


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _pf(levels):
    """Nominal L137 full-level pressure [hPa] of model levels."""
    return pt.load_l137().set_index('ml')['pf'].loc[list(levels)].values


def _brute_force(t_ds, rs, k_obs, times_shift):
    """Nearest-point / nearest-time / ln p interpolation, one obs at a time."""
    t = t_ds['t']
    glat, glon = t['latitude'].values, t['longitude'].values
    mtimes = t['time'].values
    pf = _pf(t['hybrid'].values)
    out = []
    for k in k_obs:
        lat, lon = float(rs['latitude'].values[k]), float(rs['longitude'].values[k])
        d = pt.great_circle_km(lat, lon, glat[:, None], glon[None, :])
        j, i = np.unravel_index(np.argmin(d), d.shape)
        it = int(np.argmin(np.abs(mtimes - times_shift[k])))
        col = t.values[it, :, j, i].astype(float)
        p = float(rs['pressure'].values[k])
        out.append(np.interp(np.log(p), np.log(pf), col, left=np.nan,
                             right=np.nan))
    return np.array(out)


@pytest.fixture(scope='module')
def t_model(t_datasets):
    return t_datasets['0001']


@pytest.fixture(scope='module')
def rs_profiles(rs_dataset, t_model):
    """Radiosonde obs (every 40th) given times within +-3 h of the model times."""
    rs = rs_dataset.isel(obs=slice(None, None, 40)).load()
    n = rs.sizes['obs']
    mtimes = t_model['time'].values
    shift = mtimes[1] + ((np.arange(n) * 37) % 360 - 180).astype(
        'timedelta64[m]')
    rs = rs.drop_vars('time').assign_coords(time=('obs', shift))
    return rs


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def test_great_circle_km():
    assert pt.great_circle_km(10, 20, 10, 20) == 0
    one_degree = 2 * np.pi * pt.EARTH_RADIUS_KM / 360
    np.testing.assert_allclose(pt.great_circle_km(0, 0, 0, 1), one_degree)
    np.testing.assert_allclose(pt.great_circle_km(0, 0, 1, 0), one_degree)
    np.testing.assert_allclose(pt.great_circle_km(0, 0, 0, 180),
                               np.pi * pt.EARTH_RADIUS_KM)
    # across the dateline, symmetric, and broadcasting
    np.testing.assert_allclose(pt.great_circle_km(0, 179.5, 0, -179.5),
                               one_degree)
    d = pt.great_circle_km(np.array([0., 45.]), 10, np.array([[0.], [90.]]), 10)
    assert d.shape == (2, 2)
    np.testing.assert_allclose(d[1, 0], 90 * one_degree)
    np.testing.assert_allclose(pt.great_circle_km(30, 40, 50, 60),
                               pt.great_circle_km(50, 60, 30, 40))


def test_nearest_gridpoint_regular():
    glat = np.arange(-90, 90.1, 2.0)
    glon = np.arange(0, 360, 2.0)
    j, i, d = pt.nearest_gridpoint([0.4, -89.9, 90.0, -33.0],
                                   [0.9, -0.5, 359.2, -0.5], glat, glon)
    assert list(j) == [45, 0, 90, 28]                # lat 0, -90, +90, -34
    # lon 0.9 -> 0; 359.2 -> 0; -0.5 (= 359.5) -> 0, nearer than 358.
    # (At the poles every longitude is equally near.)
    assert i[0] == 0 and i[2] == 0 and i[3] == 0
    assert d[0] < 120 and d[1] < 12
    assert (d >= 0).all()


def test_nearest_gridpoint_cyclic_and_axis_order():
    glon = np.arange(0, 360, 2.0)
    up = np.arange(-90, 90.1, 2.0)
    down = up[::-1]
    lat = np.array([-33.3, 12.6, 80.1])
    lon = np.array([-179.9, 358.9, 181.1])
    ju, iu, du = pt.nearest_gridpoint(lat, lon, up, glon)
    jd, idn, dd = pt.nearest_gridpoint(lat, lon, down, glon)
    np.testing.assert_array_equal(up[ju], down[jd])
    np.testing.assert_array_equal(iu, idn)
    np.testing.assert_allclose(du, dd)
    # -179.9 and 180.1 are the same point: nearest longitude is 180
    assert glon[iu[0]] == 180.0
    assert glon[iu[1]] == 358.0 and glon[iu[2]] == 182.0
    # another longitude convention (-180..178) gives the same distances
    glon2 = np.arange(-180, 180, 2.0)
    _, _, d2 = pt.nearest_gridpoint(lat, lon, up, glon2)
    np.testing.assert_allclose(du, d2)


def test_nearest_gridpoint_gaussian_latitudes_vs_brute_force(t_model):
    glat, glon = t_model['latitude'].values, t_model['longitude'].values
    assert not np.allclose(np.diff(glat), glat[1] - glat[0])    # not regular
    rng = np.random.default_rng(3)
    lat = rng.uniform(-90, 90, 300)
    lon = rng.uniform(-180, 360, 300)
    j, i, d = pt.nearest_gridpoint(lat, lon, glat, glon)
    full = pt.great_circle_km(lat[:, None, None], lon[:, None, None],
                              glat[None, :, None], glon[None, None, :])
    flat = full.reshape(len(lat), -1).argmin(axis=1)
    np.testing.assert_allclose(d, full.reshape(len(lat), -1).min(axis=1))
    np.testing.assert_array_equal(j * len(glon) + i, flat)


def test_nearest_gridpoint_errors():
    glon = np.arange(0, 360, 2.0)
    with pytest.raises(ValueError, match='cover 360'):
        pt.nearest_gridpoint(0, 0, np.arange(-90, 91, 2.0), glon[:90])
    with pytest.raises(ValueError, match='regular'):
        pt.nearest_gridpoint(0, 0, np.arange(-90, 91, 2.0),
                             np.r_[0., 1., glon[2:]])
    with pytest.raises(ValueError, match='monotonic'):
        pt.nearest_gridpoint(0, 0, np.array([0., 10., 5.]), glon)


# ---------------------------------------------------------------------------
# time
# ---------------------------------------------------------------------------
def test_nearest_time():
    avail = np.datetime64('2020-01-01T00:00') + np.arange(4) * np.timedelta64(6, 'h')
    t = np.array(['2019-12-31T23:00', '2020-01-01T02:00', '2020-01-01T04:00',
                  '2020-01-01T09:00', '2020-01-01T20:00'], dtype='datetime64[m]')
    idx, gap = pt.nearest_time(t, avail)
    np.testing.assert_array_equal(idx, [0, 0, 1, 1, 3])
    np.testing.assert_allclose(gap, [60, -120, 120, -180, -120])
    # a single time, and a tie goes to the earlier time
    idx, gap = pt.nearest_time(np.datetime64('2020-01-01T03:00'), avail)
    assert idx[0] == 0 and gap[0] == -180
    with pytest.raises(ValueError, match='sorted'):
        pt.nearest_time(t, avail[::-1])


# ---------------------------------------------------------------------------
# vertical
# ---------------------------------------------------------------------------
def test_vertical_weights_and_interp_columns_linear_in_lnp():
    p_model = np.array([1., 10., 100., 1000.])
    targets = np.array([0.5, 1., 3., 10., 31.6, 1000., 1500.])
    m, w, ok = pt.vertical_weights(targets, p_model)
    np.testing.assert_array_equal(ok, [False, True, True, True, True, True, False])
    np.testing.assert_array_equal(m[ok], [0, 0, 1, 1, 2])
    np.testing.assert_allclose(w[ok][:3], [0, np.log(3) / np.log(10), 0])
    # a function linear in ln p is reproduced exactly; NaN outside the range
    col = np.vstack([2.0 + 3.0 * np.log(p_model), -1.0 - np.log(p_model)])
    out = pt.interp_columns(col, m, w, ok)
    np.testing.assert_allclose(out[0, ok], 2.0 + 3.0 * np.log(targets[ok]))
    np.testing.assert_allclose(out[1, ok], -1.0 - np.log(targets[ok]))
    assert np.isnan(out[:, ~ok]).all()
    assert out.shape == (2, len(targets))


def test_interp_columns_per_row_targets_and_bad_values():
    p_model = np.array([1., 10., 100.])
    targets = np.array([[2., 20.], [np.nan, 50.], [-5., 0.]])
    m, w, ok = pt.vertical_weights(targets, p_model)
    assert m.shape == w.shape == ok.shape == targets.shape
    np.testing.assert_array_equal(ok, [[True, True], [False, True], [False, False]])
    col = np.tile(np.log(p_model), (3, 1))
    out = pt.interp_columns(col, m, w, ok)
    np.testing.assert_allclose(out[ok], np.log(targets[ok]))
    assert np.isnan(out[~ok]).all()
    with pytest.raises(ValueError, match='increase'):
        pt.vertical_weights(targets, p_model[::-1])


# ---------------------------------------------------------------------------
# colocate_profiles
# ---------------------------------------------------------------------------
def test_colocate_profiles_at_grid_points_returns_model_values(t_model):
    t = t_model['t']
    ij = [(3, 5), (20, 0), (47, 95), (10, 50)]
    its = [0, 1, 3, 2]
    levels = [10, 30, 63]
    prof = xr.Dataset(
        {'time': ('profile', t['time'].values[its]),
         'lat': ('profile', t['latitude'].values[[a for a, _ in ij]]),
         'lon': ('profile', t['longitude'].values[[b for _, b in ij]] - 360.0),
         'pressure': ('level', _pf(levels))})
    res = pt.colocate_profiles(t_model, prof, var='t')
    assert res['model_t'].dims == ('profile', 'level')
    assert res['model_t'].shape == (4, 3)
    np.testing.assert_allclose(res['distance_km'], 0, atol=1e-3)
    np.testing.assert_array_equal(res['time_gap_min'], 0)
    assert res['valid'].all() and res['matched'].all()
    for n, ((j, i), it) in enumerate(zip(ij, its)):
        want = t.values[it, [l - 1 for l in levels], j, i]
        np.testing.assert_allclose(res['model_t'].values[n], want, rtol=1e-5)
    np.testing.assert_array_equal(res['match_lon'].values,
                                  t['longitude'].values[[b for _, b in ij]])


def test_colocate_profiles_radiosondes_vs_brute_force(t_model, rs_profiles):
    rs = rs_profiles
    n = rs.sizes['obs']
    res = pt.colocate_profiles(t_model, rs, var='t')
    # one pressure per observation: the result has the dimension obs only
    assert res['model_t'].dims == ('obs',)
    assert res.sizes['obs'] == n
    for v in ('time', 'latitude', 'longitude', 'pressure'):
        assert v in res
    np.testing.assert_array_equal(res['pressure'].values, rs['pressure'].values)
    assert (np.abs(res['time_gap_min']) <= 180 + 1e-6).all()
    assert (res['distance_km'] < 1500).all()
    k_obs = np.arange(0, n, 3)
    want = _brute_force(t_model, rs, k_obs, rs['time'].values)
    got = res['model_t'].values[k_obs]
    np.testing.assert_allclose(got, want, rtol=1e-5, equal_nan=True)
    # valid <=> finite; the example model has 64 levels (0.01 to 121 hPa), so
    # only the observations above ~121 hPa have a value
    np.testing.assert_array_equal(res['valid'].values,
                                  np.isfinite(res['model_t'].values))
    inside = (rs['pressure'].values >= 0.01) & (rs['pressure'].values <= 121.05)
    np.testing.assert_array_equal(res['valid'].values, inside)
    assert 0.1 < res['valid'].mean() < 0.9
    assert res['model_t'].dtype == np.float32
    assert res['model_t'].attrs['units'] == 'K'


def test_colocate_profiles_limits(t_model, rs_profiles):
    rs = rs_profiles
    full = pt.colocate_profiles(t_model, rs, var='t')
    # a time limit: only the obs within 30 min are matched
    res = pt.colocate_profiles(t_model, rs, var='t', max_time_gap=30)
    near = np.abs(full['time_gap_min'].values) <= 30
    assert 0 < near.sum() < len(near)
    np.testing.assert_array_equal(res['matched'].values, near)
    assert res['valid'].values[~near].sum() == 0
    assert np.isnan(res['model_t'].values[~near]).all()
    np.testing.assert_array_equal(res['model_t'].values[near],
                                  full['model_t'].values[near])
    # timedelta limit == minutes limit
    res2 = pt.colocate_profiles(t_model, rs, var='t',
                                max_time_gap=pd.Timedelta('30min'))
    np.testing.assert_array_equal(res2['matched'].values, near)
    # a distance limit
    res3 = pt.colocate_profiles(t_model, rs, var='t', max_distance_km=100.)
    close = full['distance_km'].values <= 100.
    assert 0 < close.sum() < len(close)
    np.testing.assert_array_equal(res3['matched'].values, close)
    # both
    res4 = pt.colocate_profiles(t_model, rs, var='t', max_time_gap=30,
                                max_distance_km=100.)
    np.testing.assert_array_equal(res4['matched'].values, near & close)
    assert res4.attrs['max_time_gap_min'] == 30


def test_colocate_profiles_level_layouts_agree(t_model):
    """(level,), (profile, level) and flat pressures give the same values."""
    t = t_model['t']
    rng = np.random.default_rng(5)
    n = 12
    lat = rng.uniform(-80, 80, n)
    lon = rng.uniform(-180, 180, n)
    time = t['time'].values[1] + rng.integers(-90, 90, n).astype('timedelta64[m]')
    p = np.array([0.005, 1., 5., 20., 100., 500.])
    shared = xr.Dataset({'time': ('profile', time), 'lat': ('profile', lat),
                         'lon': ('profile', lon), 'pressure': ('level', p)})
    r1 = pt.colocate_profiles(t_model, shared, var='t')
    assert r1['model_t'].dims == ('profile', 'level')
    # 0.005 hPa is above the top level and 500 hPa below the lowest one:
    # no extrapolation
    got = r1['model_t'].values
    assert np.isnan(got[:, [0, -1]]).all()
    assert np.isfinite(got[:, 1:-1]).all()
    assert not r1['valid'].values[:, [0, -1]].any()

    per_profile = shared.assign(pressure=(('profile', 'level'),
                                          np.tile(p, (n, 1))))
    r2 = pt.colocate_profiles(t_model, per_profile, var='t')
    np.testing.assert_array_equal(r1['model_t'].values, r2['model_t'].values)

    flat = pd.DataFrame({'time': np.repeat(time, len(p)),
                         'lat': np.repeat(lat, len(p)),
                         'lon': np.repeat(lon, len(p)),
                         'pressure': np.tile(p, n)})
    r3 = pt.colocate_profiles(t_model, flat, var='t')
    assert r3['model_t'].dims == ('profile',)
    np.testing.assert_allclose(r3['model_t'].values.reshape(n, len(p)),
                               r1['model_t'].values, rtol=1e-6)


def test_colocate_profiles_model_pressure_options(t_model):
    t = t_model['t']
    levels = t['hybrid'].values
    prof = xr.Dataset({'time': ('profile', t['time'].values[:2]),
                       'lat': ('profile', [10., -40.]),
                       'lon': ('profile', [20., -100.]),
                       'pressure': ('level', [0.5, 10., 100.])})
    base = pt.colocate_profiles(t_model, prof, var='t')
    # an explicit array == the default table
    arr = pt.colocate_profiles(t_model, prof, var='t',
                               model_pressure=_pf(levels))
    np.testing.assert_array_equal(arr['model_t'].values, base['model_t'].values)
    # a coordinate holding hPa; the model levels in reverse order
    rev = t.isel(hybrid=slice(None, None, -1)).assign_coords(
        p_hpa=('hybrid', _pf(levels)[::-1]))
    via = pt.colocate_profiles(rev, prof, model_pressure='p_hpa')
    np.testing.assert_array_equal(via['model_t'].values, base['model_t'].values)
    assert via['model_t'].name == 'model_t'
    # the output name
    named = pt.colocate_profiles(t_model, prof, var='t', name='T_model')
    assert 'T_model' in named and 'model_t' not in named
    # different pressure => different values
    shifted = pt.colocate_profiles(t_model, prof, var='t',
                                   model_pressure=_pf(levels) * 1.5)
    assert not np.allclose(shifted['model_t'].values, base['model_t'].values,
                           equal_nan=True)


def test_colocate_profiles_keep_and_single_time(t_model):
    t = t_model['t']
    prof = xr.Dataset({'time': ('profile', t['time'].values[:2]),
                       'lat': ('profile', [10., -40.]),
                       'lon': ('profile', [20., -100.]),
                       'quality': ('profile', [True, False]),
                       'pressure': ('level', [10., 100.])})
    res = pt.colocate_profiles(t_model, prof, var='t', keep=['quality'])
    np.testing.assert_array_equal(res['quality'].values, [True, False])
    # a DataArray with a single (scalar) analysis time
    one = t.isel(time=0)
    assert 'time' not in one.dims
    res1 = pt.colocate_profiles(one, prof.isel(profile=[0]))
    assert res1['model_t'].shape == (1, 2)
    np.testing.assert_allclose(
        res1['model_t'].values, res['model_t'].values[:1], rtol=1e-6)


def test_colocate_profiles_unknown_positions_are_not_matched(t_model):
    t = t_model['t']
    prof = xr.Dataset({'time': ('profile', t['time'].values[[0, 0, 0]]),
                       'lat': ('profile', [10., np.nan, 10.]),
                       'lon': ('profile', [20., 20., np.nan]),
                       'pressure': ('level', [10., 100.])})
    res = pt.colocate_profiles(t_model, prof, var='t')
    np.testing.assert_array_equal(res['matched'].values, [True, False, False])
    assert np.isfinite(res['model_t'].values[0]).all()
    assert np.isnan(res['model_t'].values[1:]).all()
    nat = prof.assign(time=('profile', np.array(['NaT', '1996-06-01',
                                                 '1996-06-01'],
                                                dtype='datetime64[ns]')),
                      lat=('profile', [10., 10., 10.]),
                      lon=('profile', [20., 20., 20.]))
    res = pt.colocate_profiles(t_model, nat, var='t')
    np.testing.assert_array_equal(res['matched'].values, [False, True, True])


def test_colocate_profiles_errors(t_model, t_datasets):
    t = t_model['t']
    prof = xr.Dataset({'time': ('profile', t['time'].values[:1]),
                       'lat': ('profile', [10.]), 'lon': ('profile', [20.]),
                       'pressure': ('level', [10., 100.])})
    two = t_model.assign(t2=t_model['t'] + 1)
    with pytest.raises(ValueError, match='give var'):
        pt.colocate_profiles(two, prof)
    with pytest.raises(KeyError, match='level dimension'):
        pt.colocate_profiles(t.rename(hybrid='z'), prof)
    with pytest.raises(KeyError, match='pressure variable'):
        pt.colocate_profiles(t_model, prof.rename(pressure='x'), var='t')
    with pytest.raises(ValueError, match='L137'):
        pt.colocate_profiles(t.assign_coords(hybrid=t['hybrid'] + 200), prof)
    with pytest.raises(ValueError, match='one value per model level'):
        pt.colocate_profiles(t_model, prof, var='t', model_pressure=[1., 2.])
    with pytest.raises(ValueError, match='unique'):
        dup = xr.concat([t, t.isel(time=[0])], dim='time')
        pt.colocate_profiles(dup, prof)


def test_colocated_to_dataframe(t_model, rs_profiles):
    t = t_model['t']
    prof = xr.Dataset({'time': ('profile', t['time'].values[:3]),
                       'lat': ('profile', [10., -40., 70.]),
                       'lon': ('profile', [20., -100., 5.]),
                       'pressure': ('level', [1., 100., 1500.])})
    res = pt.colocate_profiles(t_model, prof, var='t')
    df = pt.colocated_to_dataframe(res)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 9
    for c in ('profile', 'level', 'time', 'lat', 'lon', 'pressure', 'model_t',
              'valid', 'distance_km', 'time_gap_min'):
        assert c in df.columns, c
    ok = pt.colocated_to_dataframe(res, valid_only=True)
    assert len(ok) == 6 and ok['valid'].all() and ok['model_t'].notna().all()
    # observations with one pressure each: one row per observation
    flat = pt.colocated_to_dataframe(pt.colocate_profiles(
        t_model, rs_profiles, var='t'), valid_only=True)
    assert len(flat) > 0 and flat['model_t'].notna().all()
    assert {'obs', 'latitude', 'pressure', 'model_t'} <= set(flat.columns)


# ---------------------------------------------------------------------------
# UARS-MLS helpers that need no data file
# ---------------------------------------------------------------------------
def test_uars_mls_level_pressure_and_day_date():
    np.testing.assert_allclose(pt.uars_mls_level_pressure([0, 6, 12]),
                               [1000., 100., 10.])
    # the named set of the UARS temperature plots is a part of the file grid
    np.testing.assert_allclose(pt.uars_mls_level_pressure(np.arange(6, 18)),
                               pt.get_levels('uars_levels'))
    name = 'MLS_L3AL_STEMP_D1729.V0005_C02_PROD.gz'
    assert pt.uars_mls_day_date('/some/dir/' + name) == np.datetime64('1996-06-05')
    assert pt.uars_mls_day_date('..._D1.') == pt.UARS_MLS_DAY1
    with pytest.raises(ValueError, match='UARS day'):
        pt.uars_mls_day_date('nothing.gz')


def test_find_uars_mls_files(tmp_path):
    for d in (1733, 1729, 1740):
        (tmp_path / ('MLS_L3AL_STEMP_D%d.V0005_C02_PROD.gz' % d)).write_bytes(b'')
        (tmp_path / ('MLS_L3LP_SPARAM_L3LP_D%d.V0005_C02_PROD.gz' % d)).write_bytes(b'')
    (tmp_path / 'MLS_L3AL_STEMP_D1729.V0005_C02_PROD.gz.xml').write_text('x')
    pairs = pt.find_uars_mls_files(str(tmp_path))
    assert [p[0].split('_D')[1][:4] for p in pairs] == ['1729', '1733', '1740']
    assert all('SPARAM' in p[1] for p in pairs)
    # UARS day 1729 = 1996-06-05, 1733 = 06-09, 1740 = 06-16
    sel = pt.find_uars_mls_files(str(tmp_path), period=('1996-06-06', '1996-06-16'))
    assert [p[0].split('_D')[1][:4] for p in sel] == ['1733']
    (tmp_path / 'MLS_L3LP_SPARAM_L3LP_D1740.V0005_C02_PROD.gz').unlink()
    with pytest.raises(FileNotFoundError, match='parameter file'):
        pt.find_uars_mls_files(str(tmp_path))


def test_flag_uars_mls_track_outliers():
    n = 40
    t = np.datetime64('1996-06-05T00:00') + np.arange(n) * np.timedelta64(65, 's')
    lat = np.linspace(-30., 30., n) * 0 + 10.0
    lon = np.linspace(0., 4., n)                       # ~ 7 km/s at 10 degrees
    lon[17] += 40.                                      # one wrong longitude
    ds = xr.Dataset({'time': ('profile', t), 'lat': ('profile', lat),
                     'lon': ('profile', lon)})
    flag = pt.flag_uars_mls_track_outliers(ds)
    assert flag.dims == ('profile',) and flag.dtype == bool
    assert list(np.flatnonzero(flag.values)) == [17]
    # shuffled profile order gives the same flag per profile
    order = np.random.default_rng(0).permutation(n)
    flag2 = pt.flag_uars_mls_track_outliers(ds.isel(profile=order))
    np.testing.assert_array_equal(flag2.values, flag.values[order])
    # the end profiles are never flagged
    lon_end = lon.copy()
    lon_end[-1] += 50.
    assert not pt.flag_uars_mls_track_outliers(
        ds.assign(lon=('profile', lon_end)))[-1]
    # profiles of different days are tested separately
    both = xr.concat([ds, ds], dim='profile').assign(
        uars_day=('profile', np.repeat([1729, 1730], n)))
    f = pt.flag_uars_mls_track_outliers(both)
    assert list(np.flatnonzero(f.values)) == [17, n + 17]
