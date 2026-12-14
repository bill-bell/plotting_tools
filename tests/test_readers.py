"""Readers: GRIB, ODB, obstat files, and the EDA matching on synthetic frames."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest
import xarray.testing as xr_testing

import plotting_tools as pt

N_RS = 53251          # rows of rs_2017.mfb (examples/data/README.md)
N_MLS, N_MLS_USED, N_MLS_REJECTED = 26413, 24216, 2197


# ------------------------------------------------------------------ GRIB
@pytest.mark.parametrize('expver', ['0001', '6112'])
def test_grib_ml_to_dataset(t_paths, t_datasets, expver):
    ds = pt.grib_ml_to_dataset(t_paths[expver])
    assert list(ds.data_vars) == ['t']
    assert ds['t'].dims == ('time', 'hybrid', 'latitude', 'longitude')
    assert ds['t'].shape == (4, 64, 48, 96)
    assert ds['hybrid'].values.tolist() == list(range(1, 65))
    assert ds['t'].attrs['units'] == 'K'
    assert str(ds['time'].values[0])[:10] == '1996-06-01'
    assert ds['latitude'].values[0] > ds['latitude'].values[-1]   # N to S
    # same numbers as the cfgrib reading used by the other tests
    assert np.array_equal(ds['t'].values, t_datasets[expver]['t'].values)
    assert 150 < float(ds['t'].min()) < float(ds['t'].max()) < 330


def test_grib_ml_to_dataset_experiments_share_the_grid(t_datasets):
    a, b = t_datasets['0001'], t_datasets['6112']
    assert np.array_equal(a['time'].values, b['time'].values)
    assert np.array_equal(a['latitude'].values, b['latitude'].values)
    assert not np.array_equal(a['t'].values, b['t'].values)


def test_grib_to_dataarray(t_paths):
    da = pt.grib_to_dataarray(t_paths['0001'])
    assert da.name == 't'
    assert da.dims == ('number', 'time', 'latitude', 'longitude')
    assert da.shape == (1, 4, 48, 96)
    assert da['number'].values.tolist() == [0]
    assert da.attrs['units'] == 'K'
    assert da.name == 't' and da.attrs['long_name'] == 'Temperature'


Q_LEVELS = [29, 30, 40, 41, 48, 49, 60, 61]      # model levels in the q files


def _grib_messages(path):
    """``[(shortName, level, step, size of pv)]`` of every message of a file."""
    import eccodes
    out = []
    with open(path, 'rb') as fh:
        while True:
            handle = eccodes.codes_grib_new_from_file(fh)
            if handle is None:
                break
            try:
                out.append((eccodes.codes_get(handle, 'shortName'),
                            eccodes.codes_get(handle, 'level'),
                            eccodes.codes_get(handle, 'step'),
                            eccodes.codes_get_size(handle, 'pv')))
            finally:
                eccodes.codes_release(handle)
    return out


@pytest.mark.parametrize('kind, step', [('4v', 0), ('fc', 3)])
def test_q_example_files_hold_levels_lnsp_and_pv(q_paths, kind, step):
    messages = _grib_messages(q_paths[kind])
    assert sorted(lev for name, lev, _, _ in messages if name == 'q') == Q_LEVELS
    assert [m[:2] for m in messages if m[0] == 'lnsp'] == [('lnsp', 1)]
    assert len(messages) == len(Q_LEVELS) + 1
    assert {m[2] for m in messages} == {step}
    assert {m[3] for m in messages} == {276}          # pv of the 137 levels


@pytest.mark.parametrize('kind', ['4v', 'fc'])
def test_q_example_files_open_with_cfgrib(q_paths, kind):
    import xarray as xr
    opened = {}
    for name in ('q', 'lnsp'):
        opened[name] = xr.open_dataset(
            q_paths[kind], engine='cfgrib',
            backend_kwargs={'filter_by_keys': {'shortName': name}, 'indexpath': ''})
    q, lnsp = opened['q']['q'], opened['lnsp']['lnsp']
    assert q['hybrid'].values.tolist() == Q_LEVELS
    assert q.shape[-2:] == lnsp.shape[-2:] == (181, 360)      # 1 degree grid
    assert float(q.min()) >= 0 and float(q.max()) < 0.01       # kg/kg
    assert 9 < float(lnsp.mean()) < 12                         # ln(ps/Pa)


# ------------------------------------------- model-level fields, increments
@pytest.fixture(scope='module')
def increments(q_paths):
    """q increments in ppmv at the stratospheric levels, interpolated."""
    return pt.increment_on_pressure(q_paths, 'q', levels=[100, 50, 30, 10],
                                    scale=pt.Q_TO_PPMV, units='ppmv')


def _point_pressure(ds, j, i):
    """Full-level pressure [Pa] of every model level of ``ds`` at one point,
    from the pv array of the file and its lnsp (computed point by point)."""
    pv = ds.attrs['pv']
    a, b = pv[:138], pv[138:]
    ps = np.exp(float(ds['lnsp'].values[j, i]))
    half = a + b * ps
    return np.array([0.5 * (half[k - 1] + half[k]) for k in ds['hybrid'].values])


def test_read_ml_fields(q_paths):
    ds = pt.read_ml_fields(q_paths['4v'])
    assert list(ds.data_vars) == ['q', 'lnsp']
    assert ds['q'].dims == ('hybrid', 'latitude', 'longitude')
    assert ds['q'].shape == (8, 181, 360) and ds['lnsp'].shape == (181, 360)
    assert ds['hybrid'].values.tolist() == Q_LEVELS
    assert np.all(np.diff(ds['latitude'].values) > 0)        # ascending
    assert ds['latitude'].values[[0, -1]].tolist() == [-90.0, 90.0]
    assert ds['q'].dtype == np.float64
    assert ds['q'].attrs['units'] == 'kg kg**-1'
    assert ds.attrs['pv'].shape == (276,)
    assert ds.attrs['pv'][0] == 0.0 and ds.attrs['pv'][138] == 0.0     # A0, B0
    assert ds.attrs['pv'][-1] == 1.0                                   # B137

    import xarray as xr
    ref = xr.open_dataset(q_paths['4v'], engine='cfgrib',
                          backend_kwargs={'filter_by_keys': {'shortName': 'q'},
                                          'indexpath': ''})['q']
    flip = ref['latitude'].values[0] > ref['latitude'].values[-1]
    ref_values = ref.values[:, ::-1] if flip else ref.values
    assert np.allclose(ds['q'].values, ref_values, rtol=1e-6)


def test_read_ml_fields_options(q_paths, t_paths):
    path = q_paths['4v']
    full = pt.read_ml_fields(path)
    assert 'lnsp' not in pt.read_ml_fields(path, with_lnsp=False)
    by_id = pt.read_ml_fields(path, params=133)                 # paramId
    assert by_id['q'].equals(full['q'])
    sub = pt.read_ml_fields(path, levels=[30, 61], dtype=np.float32)
    assert sub['hybrid'].values.tolist() == [30, 61]
    assert sub['q'].dtype == np.float32
    assert np.array_equal(sub['q'].values, full['q'].sel(hybrid=[30, 61]).values.astype(np.float32))
    with pytest.raises(ValueError, match='not in the file'):
        pt.read_ml_fields(path, levels=[30, 62])
    with pytest.raises(ValueError, match="no model-level field 't'"):
        pt.read_ml_fields(path, params=('q', 't'))
    # a T file (Gaussian grid): 4 times -> the levels repeat
    for with_lnsp in (True, False):
        with pytest.raises(ValueError, match='more than once'):
            pt.read_ml_fields(t_paths['0001'], params='t', with_lnsp=with_lnsp)


def test_read_ml_fields_without_lnsp(q_paths, tmp_path):
    import eccodes
    path = tmp_path / 'q_only.grib'
    with open(q_paths['4v'], 'rb') as src, open(path, 'wb') as out:
        while True:
            handle = eccodes.codes_grib_new_from_file(src)
            if handle is None:
                break
            if eccodes.codes_get(handle, 'shortName') == 'q':
                eccodes.codes_write(handle, out)
            eccodes.codes_release(handle)
    with pytest.raises(ValueError, match='no lnsp'):
        pt.read_ml_fields(str(path))
    ds = pt.read_ml_fields(str(path), with_lnsp=False)
    assert list(ds.data_vars) == ['q'] and ds['hybrid'].size == 8


def test_increment_on_pressure_on_the_level_subset(q_paths, increments):
    ds = increments
    assert ds['pressure'].values.tolist() == [100, 50, 30, 10]
    assert ds['pressure'].attrs['units'] == 'hPa'
    for name in ('fg', 'an', 'inc'):
        assert ds[name].dims == ('pressure', 'latitude', 'longitude')
        assert ds[name].attrs['units'] == 'ppmv'
        assert ds[name].shape == (4, 181, 360)
    assert ds['inc_ml'].dims == ('hybrid', 'latitude', 'longitude')
    assert ds['inc_ml'].dtype == np.float32
    assert ds['hybrid'].values.tolist() == Q_LEVELS            # levels present
    assert np.allclose(ds['inc'].values, ds['an'].values - ds['fg'].values)
    assert ds.attrs['param'] == 'q' and ds.attrs['method'] == 'interp'
    assert ds.attrs['scale'] == pt.Q_TO_PPMV
    assert set(json.loads(ds.attrs['paths'])) == {'4v', 'fc'}
    # the bracketing levels are present: no NaN, stratospheric ppmv
    assert np.isfinite(ds['fg'].values).all() and np.isfinite(ds['an'].values).all()
    assert 2 < float(ds['fg'].sel(pressure=50).mean()) < 8
    assert 0 < float(np.sqrt((ds['inc'] ** 2).mean())) < 1
    # model-level increment = (an - fg) * scale
    an = pt.read_ml_fields(q_paths['4v'])['q'].values
    fg = pt.read_ml_fields(q_paths['fc'])['q'].values
    assert np.allclose(ds['inc_ml'].values, (an - fg) * pt.Q_TO_PPMV, atol=1e-5)
    assert float(np.abs(ds['inc_ml']).max()) > 0


def test_increment_on_pressure_interp_by_hand(q_paths, increments):
    an = pt.read_ml_fields(q_paths['4v'])
    j, i = 100, 50
    p = _point_pressure(an, j, i)
    q = an['q'].values[:, j, i]
    for target in (50.0, 10.0):
        lo = np.flatnonzero(p < target * 100)[-1]
        w = (np.log(target * 100) - np.log(p[lo])) / (np.log(p[lo + 1]) - np.log(p[lo]))
        expected = (q[lo] + w * (q[lo + 1] - q[lo])) * pt.Q_TO_PPMV
        assert 0 < w < 1
        got = float(increments['an'].sel(pressure=target).values[j, i])
        assert got == pytest.approx(expected, rel=1e-9)


def test_increment_on_pressure_nearest_and_range(q_paths):
    levels = [1000, 100, 50, 10, 0.1]
    near = pt.increment_on_pressure(q_paths, 'q', levels=levels, method='nearest')
    interp = pt.increment_on_pressure(q_paths, 'q', levels=levels)
    for ds in (near, interp):
        # no extrapolation: NaN below the lowest and above the highest level
        assert np.isnan(ds['an'].sel(pressure=[1000, 0.1]).values).all()
        assert np.isfinite(ds['an'].sel(pressure=[100, 50, 10]).values).all()
        assert ds['inc'].attrs['units'] == 'kg kg**-1'          # scale None
    an = pt.read_ml_fields(q_paths['4v'])
    j, i = 100, 50
    p, q = _point_pressure(an, j, i), an['q'].values[:, j, i]
    for target in (100.0, 50.0, 10.0):
        expected = q[np.abs(np.log(p) - np.log(target * 100)).argmin()]
        assert float(near['an'].sel(pressure=target).values[j, i]) == pytest.approx(expected)
    assert near.attrs['method'] == 'nearest'
    # nearest and interpolated values are of the same size
    ratio = near['an'].sel(pressure=50) / interp['an'].sel(pressure=50)
    assert 0.5 < float(ratio.mean()) < 2


def test_increment_on_pressure_arguments(q_paths):
    default = pt.increment_on_pressure(q_paths)                    # subset: q_increment
    assert default['pressure'].values.tolist() == sorted(pt.get_levels('q_increment'))
    assert np.isnan(default['an'].sel(pressure=200).values).all()  # above the levels
    named = pt.increment_on_pressure(q_paths, levels='q_increment_short')
    assert named['pressure'].values.tolist() == [100, 50, 30, 10]
    scaled = pt.increment_on_pressure(q_paths, levels=[50], scale=1.0e6)
    plain = pt.increment_on_pressure(q_paths, levels=[50])
    assert np.allclose(scaled['inc'].values, plain['inc'].values * 1.0e6)
    assert plain['inc'].attrs['units'] == 'kg kg**-1'
    assert scaled['inc'].attrs['units'].endswith('* 1e+06')
    assert pt.increment_on_pressure(q_paths, levels=50, scale=2, units='x')['fg'].attrs['units'] == 'x'
    with pytest.raises(ValueError, match='method'):
        pt.increment_on_pressure(q_paths, method='linear')
    with pytest.raises(ValueError, match="no model-level field 't'"):
        pt.increment_on_pressure(q_paths, param='t')
    swapped = dict(zip(('4v', 'fc'), reversed(list(q_paths.values()))))
    back = pt.increment_on_pressure(swapped, levels=[50])
    assert np.allclose(back['inc'].values, -pt.increment_on_pressure(q_paths, levels=[50])['inc'].values)


def test_increment_on_pressure_in_ppmv(q_paths, increments):
    assert set(increments.data_vars) == {'fg', 'an', 'inc', 'inc_ml'}
    for name in ('fg', 'an', 'inc'):
        assert increments[name].attrs['units'] == 'ppmv'
    assert increments.attrs['scale'] == pt.Q_TO_PPMV
    plain = pt.increment_on_pressure(q_paths, levels=[100, 50, 30, 10])
    assert np.allclose(increments['inc'].values, plain['inc'].values * pt.Q_TO_PPMV)
    xr_testing.assert_allclose(increments['pressure'], plain['pressure'])
    # the default levels: the named set 'q_increment'
    default = pt.increment_on_pressure(q_paths)
    assert default['pressure'].values.tolist() == sorted(pt.get_levels('q_increment'))


# ------------------------------------------------------------------- ODB
def test_ensure_codc_is_idempotent():
    assert pt.ensure_codc() is False      # the session fixture already did it
    import codc
    assert hasattr(codc, 'read_odb')


def test_read_odb(rs_path):
    df = pt.read_odb(rs_path, columns=pt.RELIABILITY_ODB_COLUMNS)
    assert isinstance(df, pd.DataFrame) and len(df) == N_RS
    assert list(df.columns) == ['time'] + list(pt.RELIABILITY_ODB_COLUMNS)
    assert df['pressure'].between(1, 1100).all()          # hPa, not Pa
    assert df['fg_depar'].dtype == np.float32
    assert df['time'].nunique() == 1
    assert str(df['time'].iloc[0]) == '2017-01-01 00:00:00'
    assert pt.read_odb(rs_path, dtype=np.float64)['obsvalue'].dtype == np.float64


def test_read_odb_filters(rs_path):
    cols = pt.RELIABILITY_ODB_COLUMNS
    assert len(pt.read_odb(rs_path, cols, varno=2)) == N_RS
    assert len(pt.read_odb(rs_path, cols, varno=3)) == 0
    assert len(pt.read_odb(rs_path, cols, reportype=16045)) == 25740
    active = pt.read_odb(rs_path, cols, datum_status=1)
    assert 0 < len(active) < N_RS


def test_odb_to_dataset(rs_dataset):
    ds = rs_dataset
    assert ds.sizes == {'obs': N_RS}
    assert set(pt.RELIABILITY_ODB_COLUMNS) <= set(ds.data_vars) | set(ds.coords)
    assert ds['time'].dims == ('obs',)
    assert ds['pressure'].attrs['units'] == 'hPa'
    assert np.isfinite(ds['fg_depar'].values).all()
    assert (ds['eda_spread'].values >= 0).all()


def test_odb_to_dataset_several_files_and_dates(rs_path):
    two = pt.odb_to_dataset([rs_path, rs_path], columns=pt.RELIABILITY_ODB_COLUMNS)
    assert two.sizes['obs'] == 2 * N_RS
    inside = pt.odb_to_dataset(rs_path, date_range=('2017-01-01', '2017-01-02'))
    assert inside.sizes['obs'] == N_RS
    assert list(inside.data_vars) == list(pt.ODB_COLUMNS)    # default columns
    outside = pt.odb_to_dataset(rs_path, date_range=('2017-01-02', None))
    assert outside.sizes['obs'] == 0


def test_select_dates(rs_dataset):
    assert pt.select_dates(rs_dataset, None).sizes['obs'] == N_RS
    assert pt.select_dates(rs_dataset, (None, '2017-01-01')).sizes['obs'] == 0
    assert pt.select_dates(rs_dataset, ('2017-01-01', None)).sizes['obs'] == N_RS


def test_read_odb_mls_columns(mls_path):
    df = pt.read_odb(mls_path, pt.MLS_ODB_COLUMNS, varno=9, reportype=5004,
                      dtype=np.float64, pressure_columns=('p_top', 'p_bottom'),
                      status_flags=True, drop_unflagged=True, keep_time=False)
    assert len(df) == N_MLS
    assert list(df.columns) == list(pt.MLS_ODB_COLUMNS) + ['used', 'rejected']
    assert int(df['used'].sum()) == N_MLS_USED
    assert int(df['rejected'].sum()) == N_MLS_REJECTED
    assert not (df['used'] & df['rejected']).any()
    assert (df['p_top'] < df['p_bottom']).all()
    assert df['p_bottom'].max() < 1100 and df['p_top'].min() > 0.001   # hPa
    assert df['lat'].between(-90, 90).all()
    assert (df['obsvalue'] > 0).all()
    assert df['fg_depar'].dtype == np.float64
    assert len(pt.read_odb(mls_path, pt.MLS_ODB_COLUMNS, varno=2)) == 0


RS_COLUMNS = dict(pt.RELIABILITY_ODB_COLUMNS, datum_status='datum_status@body')


def test_read_odb_status_flags_on_radiosondes(rs_path):
    df = pt.read_odb(rs_path, RS_COLUMNS, varno=2, status_flags=True)
    assert list(df.columns) == ['time'] + list(RS_COLUMNS) + ['used', 'rejected']
    assert len(df) == N_RS
    assert df['datum_status'].dtype == np.int64
    assert df['used'].dtype == bool and df['rejected'].dtype == bool
    assert df.attrs['datum_status_counts'] == {1: 52861, 5: 390}
    assert int(df['used'].sum()) == 52861 and int(df['rejected'].sum()) == 390
    assert (df['used'] == (df['datum_status'] == 1)).all()
    # the flags agree with the datum_status filter
    assert len(pt.read_odb(rs_path, RS_COLUMNS, datum_status=1)) == df['used'].sum()
    # nothing is passive here, so dropping the unflagged rows changes nothing
    kept = pt.read_odb(rs_path, RS_COLUMNS, status_flags=True, drop_unflagged=True)
    assert len(kept) == N_RS and kept.attrs == df.attrs
    with pytest.raises(ValueError, match='datum_status'):
        pt.read_odb(rs_path, status_flags=True)       # default columns lack it


def test_read_odb_reportype_pressure_columns_and_time(rs_path, mls_path):
    layer = pt.read_odb(rs_path, {'p': 'vertco_reference_1@body', 'v': 'obsvalue@body'},
                        pressure_columns=('p',), reportype=16045, keep_time=False)
    assert list(layer.columns) == ['p', 'v'] and len(layer) == 25740
    assert layer['p'].between(1, 1100).all()              # hPa, not Pa
    raw = pt.read_odb(rs_path, {'p': 'vertco_reference_1@body'},
                      pressure_columns=(), reportype=16045, keep_time=False)
    assert np.allclose(raw['p'] / 100.0, layer['p'])      # left in Pa
    # the MLS file holds only reportype 5004
    mls = pt.read_odb(mls_path, pt.MLS_ODB_COLUMNS, reportype=5004, varno=9)
    assert len(mls) == N_MLS
    assert len(pt.read_odb(mls_path, pt.MLS_ODB_COLUMNS, reportype=16045)) == 0


def test_read_odb_reads_the_mls_feedback(mls_path):
    df = pt.read_odb(mls_path, pt.MLS_ODB_COLUMNS, varno=9, reportype=5004,
                     dtype=np.float64, pressure_columns=('p_top', 'p_bottom'),
                     status_flags=True, drop_unflagged=True, keep_time=False)
    assert sum(df.attrs['datum_status_counts'].values()) == len(df)
    assert set(df.attrs['datum_status_counts']) == {1, 5}
    assert df['p_bottom'].max() < 1100                    # hPa
    # without the flags: the raw ODB columns, in Pa for p_top / p_bottom
    raw = pt.read_odb(mls_path, pt.MLS_ODB_COLUMNS, varno=9, pressure_columns=())
    assert 'used' not in raw and 'time' in raw
    assert np.allclose(raw['p_bottom'].max() / 100.0, df['p_bottom'].max(), rtol=1e-5)


def test_odb_to_dataset_options(rs_path, mls_path):
    ds = pt.odb_to_dataset(rs_path, columns=RS_COLUMNS, varno=2, status_flags=True)
    assert ds.sizes == {'obs': N_RS}
    assert ds['used'].dtype == bool and int(ds['rejected'].sum()) == 390
    assert ds['pressure'].attrs['units'] == 'hPa'
    layers = pt.odb_to_dataset(mls_path, columns=pt.MLS_ODB_COLUMNS, varno=9,
                               pressure_columns=('p_top', 'p_bottom'),
                               status_flags=True, drop_unflagged=True,
                               dtype=np.float64)
    df = pt.read_odb(mls_path, pt.MLS_ODB_COLUMNS, varno=9,
                     pressure_columns=('p_top', 'p_bottom'), status_flags=True,
                     drop_unflagged=True, dtype=np.float64, keep_time=False)
    assert layers.sizes == {'obs': len(df)}
    assert layers['p_top'].attrs['units'] == layers['p_bottom'].attrs['units'] == 'hPa'
    assert np.array_equal(layers['p_bottom'].values, df['p_bottom'].values)
    assert int(layers['used'].sum()) == N_MLS_USED
    assert {'p_top', 'p_bottom', 'fg_error', 'final_obs_error'} <= set(layers.data_vars)


# ---------------------------------------------------------------- obstat
def _write_obstat(path, rows):
    with gzip.open(path, 'wt') as fh:
        for row in rows:
            fh.write(' '.join(str(v) for v in row) + '\n')


def test_obstat_readers(tmp_path):
    missing = int(pt.OBSTAT_MISSING)
    # columns: 0 id, 1 lat, 2 lon, 3 pressure [Pa], 4 (unused), 5 obs,
    # 6 an_depar, 7 fg_depar
    rows = [(1, 10.0, 20.0, 50000.0, 0, 250.0, 0.2, 0.5),
            (2, -30.0, 120.0, 85000.0, 0, 280.0, missing, 1.5)]
    files = []
    for hour in ('1996060100', '1996060112'):
        path = tmp_path / f'USER.2.0001.{hour}.gz'
        _write_obstat(path, rows)
        files.append(str(path))

    df = pt.read_obstat_gz(files[0])
    assert list(df.columns) == ['time'] + list(pt.OBSTAT_COLUMNS)
    assert df['pressure'].tolist() == [500.0, 850.0]            # Pa -> hPa
    assert df['time'].iloc[0] == pd.Timestamp('1996-06-01 00:00')
    assert np.isnan(df['an_depar'].iloc[1]) and df['an_depar'].iloc[0] == 0.2
    with pytest.raises(ValueError, match='YYYYMMDDHH'):
        pt.read_obstat_gz(str(_copy(files[0], tmp_path / 'USER.nodate.gz')))

    ds = pt.obstat_to_dataset(files)
    assert ds.sizes == {'obs': 4}
    assert set(pt.OBSTAT_COLUMNS) - {'pressure'} <= set(ds.data_vars)
    assert ds['pressure'].attrs['units'] == 'hPa'
    assert ds['time'].values.tolist()[0] != ds['time'].values.tolist()[-1]


def _copy(src, dst):
    import shutil
    shutil.copy(src, dst)
    return dst


# --------------------------------------------- EDA matching, synthetic data
def _member_frame(shift=0.0, drop=(), duplicate=()):
    """A tiny per-member frame (radians, Pa) with 6 observations."""
    lat_deg = np.array([10., 20., 30., -10., -20., -30.])
    lon_deg = np.array([5., 100., 200., 300., 350., 0.])
    frame = pd.DataFrame({
        'date@hdr': np.full(6, 20170101), 'time@hdr': np.full(6, 10000),
        'lat@hdr': np.radians(lat_deg), 'lon@hdr': np.radians(lon_deg),
        'varno@body': np.full(6, 2),
        'vertco_reference_1@body': np.array([85000., 70000., 50000., 30000.,
                                             20000., 10000.]),
        'vertco_type@body': np.full(6, 1),
        'reportype@hdr': np.full(6, 16045),
        'obsvalue@body': 250.0 + np.arange(6) + shift,
        'fg_depar@body': 0.1 * np.arange(6) + shift,
    })
    frame = pd.concat([frame, frame.iloc[list(duplicate)]], ignore_index=True)
    return frame.drop(index=list(drop)).reset_index(drop=True)


def test_odb_match_key_columns_and_units():
    frame = _member_frame()
    key = pt.odb_match_key(frame, cycle=2017010100, lat_lon_unit='rad')
    assert list(key.columns) == list(pt.ODB_KEY_COLUMNS)
    assert len(key) == 6 and (key.dtypes == np.int64).all()
    assert (key['cycle'] == 2017010100).all()
    assert key['lat'].iloc[0] == 10 * 10 ** pt.ODB_KEY_LATLON_DECIMALS
    assert key['lon'].iloc[2] == -160 * 10 ** pt.ODB_KEY_LATLON_DECIMALS  # wrapped
    assert key['level'].iloc[0] == 85000 * 10 ** pt.ODB_KEY_LEVEL_DECIMALS
    # the same key from a control-style frame in degrees and hPa
    control = pd.DataFrame({
        'andate': np.full(6, 20170101), 'antime': np.full(6, 0),
        'date': frame['date@hdr'], 'time@hdr': frame['time@hdr'],
        'latitude': np.degrees(frame['lat@hdr']),
        'longitude': np.degrees(frame['lon@hdr']),
        'pressure': frame['vertco_reference_1@body'] / 100.0,
        'varno': 2, 'vertco_type': 1, 'reportype': 16045})
    assert pt.odb_match_key(control).equals(key)
    with pytest.raises(ValueError):
        pt.odb_match_key(control, lat_lon_unit='rad')  # degrees read as radians


def test_match_member_frames_and_summary():
    frames = [_member_frame(shift=0.0), _member_frame(shift=1.0, drop=[5]),
              _member_frame(shift=2.0, duplicate=[0])]
    datums, values, stats = pt.match_member_frames(frames, cycle=2017010100)
    # observation 5 is missing in member 2 and observation 0 is repeated in
    # member 3 (ambiguous): 4 datums are left
    assert len(datums) == 4
    assert set(datums.columns) >= {'latitude', 'longitude', 'pressure', 'varno',
                                   'reportype', 'key_lat', 'key_lon', 'key_level'}
    assert datums['pressure'].tolist() == [700.0, 500.0, 300.0, 200.0]
    assert datums['latitude'].iloc[0] == pytest.approx(20.0, abs=1e-4)
    assert set(values) == {'obsvalue', 'fg_depar'}
    assert values['obsvalue'].shape == (4, 3)
    assert values['fg_depar'][0].tolist() == pytest.approx([0.1, 1.1, 2.1])
    row = stats.iloc[0]
    assert (row['n_keys'], row['n_matched'], row['n_ambiguous'], row['n_partial']) \
        == (6, 4, 1, 1)

    total = pt.eda_match_summary(stats, by=())
    assert total['n_matched'].iloc[0] == 4
    assert total['frac_matched'].iloc[0] == pytest.approx(4 / 6)
    by_varno = pt.eda_match_summary(pd.concat([stats, stats]), by=('varno',))
    assert by_varno['n_keys'].tolist() == [12]
    with pytest.raises(ValueError):
        pt.match_member_frames([], cycle=2017010100)


def test_eda_cycles():
    assert pt.eda_cycles(20170101, 20170102) == [
        '2017010100', '2017010112', '2017010200', '2017010212']
    assert pt.eda_cycles('2017010112', '2017010200') == ['2017010112', '2017010200']


def test_eda_control_dataset():
    frame = _member_frame()
    control = pd.DataFrame({
        'andate': 20170101, 'antime': 0,
        'date@hdr': frame['date@hdr'], 'time@hdr': frame['time@hdr'],
        'reportype': 16045, 'varno@body': 2, 'vertco_type@body': 1,
        'vertco_reference_1@body': frame['vertco_reference_1@body'],
        'lat@hdr': np.degrees(frame['lat@hdr']),
        'lon@hdr': np.degrees(frame['lon@hdr']),
        'obsvalue@body': frame['obsvalue@body'],
        'fg_depar@body': frame['fg_depar@body'],
        'datum_status@body': [1, 1, 1, 1, 0, 0]})
    ds = pt.eda_control_dataset(control)
    assert ds.sizes == {'obs': 4}                       # datum_status 1 only
    assert ds['pressure'].values.tolist() == [850.0, 700.0, 500.0, 300.0]
    assert {'obsvalue', 'fg_depar', 'varno', 'latitude'} <= set(ds.data_vars)
    assert pt.eda_control_dataset(control, datum_status=None).sizes['obs'] == 6
    assert pt.eda_control_dataset(control, varno=3).sizes['obs'] == 0
