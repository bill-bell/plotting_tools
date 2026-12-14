"""Statistics on the radiosonde, T and MLS example data."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import plotting_tools as pt

REGIONS = ['Global', 'NH', 'SH', 'Tropics']


@pytest.fixture(scope='module')
def mls_df(mls_path):
    return pt.read_odb(mls_path, pt.MLS_ODB_COLUMNS, varno=9, reportype=5004,
                       dtype=np.float64, pressure_columns=('p_top', 'p_bottom'),
                       status_flags=True, drop_unflagged=True, keep_time=False)


# --------------------------------------------------------- observation stats
def test_compute_obs_stats_count_and_mean(rs_dataset):
    ds = {'rs': rs_dataset}
    count = pt.compute_obs_stats(ds, var='fg_depar', stat='count',
                                 pressure_bins='l137')
    assert list(count) == ['rs'] and list(count['rs']) == REGIONS
    glob = count['rs']['Global']
    assert glob.dims == ('time', 'pressure') and glob.sizes['time'] == 1
    assert 0 < glob.sizes['pressure'] <= 137
    assert float(glob.sum()) == rs_dataset.sizes['obs']          # nothing lost
    parts = sum(float(count['rs'][r].sum()) for r in ('NH', 'SH', 'Tropics'))
    assert parts == pytest.approx(float(glob.sum()), abs=2)       # band edges

    mean = pt.compute_obs_stats(ds, var='fg_depar', stat='mean',
                                pressure_bins='l137')['rs']['Global']
    weighted = float((mean * glob).sum() / glob.sum())
    assert weighted == pytest.approx(float(rs_dataset['fg_depar'].mean()), abs=1e-5)


@pytest.mark.parametrize('stat', pt.OBS_STATS)
def test_compute_obs_stats_all_stats(rs_dataset, stat):
    out = pt.compute_obs_stats({'rs': rs_dataset}, var='fg_depar', stat=stat,
                               pressure_bins='l137', regions=[('NH', 23.5, 90)])
    da = out['rs']['NH']
    assert da.dims == ('time', 'pressure')
    assert np.isfinite(da.values).any()
    if stat in ('std', 'rms', 'count', 'meanabs'):
        assert (da.values[np.isfinite(da.values)] >= 0).all()


def test_compute_obs_stats_rejects_unknown_stat(rs_dataset):
    with pytest.raises(ValueError):
        pt.compute_obs_stats({'rs': rs_dataset}, stat='median',
                             pressure_bins='l137')


def test_compute_obs_profile(rs_dataset):
    prof = pt.compute_obs_profile({'rs': rs_dataset}, var='fg_depar', stat='rms')
    assert isinstance(prof, pd.DataFrame)
    assert list(prof.columns) == ['dataset', 'region', 'pressure', 'n', 'value', 'err']
    assert set(prof['dataset']) == {'rs'} and set(prof['region']) == set(REGIONS)
    assert (prof['value'].dropna() >= 0).all()
    assert prof.loc[prof['region'] == 'Global', 'n'].sum() == rs_dataset.sizes['obs']


def test_compute_obs_profile_binned_with_errors(rs_dataset):
    prof = pt.compute_obs_profile({'rs': rs_dataset}, var='fg_depar',
                                  stat='mean', pressure_bins='l137', err='sem',
                                  regions=[('Global', -90, 90)])
    assert set(prof['region']) == {'Global'} and len(prof) <= 137
    assert prof['pressure'].is_monotonic_increasing
    assert prof['err'].notna().any()


def test_compute_obs_hovmoller(rs_dataset):
    edges = np.array([100.0, 300.0, 600.0, 1030.0])
    centres = np.array([200.0, 450.0, 800.0])
    ds = rs_dataset.assign(
        pressure=('obs', pt.bin_pressure(rs_dataset['pressure'].values,
                                         edges, centres)))
    hov = pt.compute_obs_hovmoller(ds, 'obsvalue', lat_bin=10.0)
    assert hov.dims == ('pressure', 'time', 'latitude')
    assert hov['pressure'].values.tolist() == [200.0, 450.0, 800.0]
    assert hov.sizes['time'] == 1 and hov.sizes['latitude'] <= 18
    assert np.all(np.abs(hov['latitude'].values) < 90)
    counts = pt.compute_obs_hovmoller(ds, 'obsvalue', stat='count')
    assert float(counts.sum()) == rs_dataset.sizes['obs']


# ------------------------------------------------------------- range means
def test_compute_range_means_gridded(t_datasets):
    means = {k: pt.area_mean(d, 't', -90, 90).to_dataset()
             for k, d in t_datasets.items()}
    out = pt.compute_range_means(means, 't', ranges=[(1, 10), (10, 30)])
    assert list(out) == ['0001', '6112']
    assert len(out['0001']) == 2
    for da in out['0001']:
        assert da.dims == ('time',) and da.shape == (4,)
    # levels 1-10 are colder than 11-30 near the stratopause/mesosphere top
    assert not np.allclose(out['0001'][0].values, out['0001'][1].values)
    with pytest.raises(ValueError):
        pt.compute_range_means(means, 't', ranges=[(1, 2, 3)])


def test_compute_range_means_observations(rs_dataset):
    out = pt.compute_range_means({'rs': rs_dataset}, 'fg_depar',
                                 ranges=[(100, 300), (300, 1100)],
                                 level_dim='pressure')
    assert len(out['rs']) == 2
    for da in out['rs']:
        assert da.dims == ('time',) and da.sizes['time'] == 1
    sel = rs_dataset['pressure'].values
    ok = (sel >= 100) & (sel <= 300)
    assert float(out['rs'][0].values[0]) == pytest.approx(
        float(rs_dataset['fg_depar'].values[ok].mean()), abs=1e-5)


# ------------------------------------------------------------- spread-skill
def test_compute_spread_skill(rs_dataset):
    table = pt.compute_spread_skill({'rs': rs_dataset})
    assert isinstance(table, pd.DataFrame)
    for col in ('dataset', 'region', 'p_lo', 'p_hi', 'bin', 'n', 'spread',
                'skill', 'n_layer', 'ratio'):
        assert col in table.columns
    layers = {(r.p_lo, r.p_hi) for r in table.itertuples()}
    assert layers == set(pt.DEFAULT_RELIABILITY_LAYERS[1:])      # 3-1030 hPa here
    assert set(table['region']) == {'NH', 'SH', 'Tropics'}
    assert (table['spread'] > 0).all() and (table['skill'] > 0).all()
    per_layer = table.drop_duplicates(['region', 'p_lo', 'p_hi'])
    assert 0.95 * rs_dataset.sizes['obs'] < per_layer['n_layer'].sum() \
        <= rs_dataset.sizes['obs']
    assert table['bin'].nunique() == 10


def test_compute_spread_skill_options(rs_dataset):
    table = pt.compute_spread_skill({'rs': rs_dataset}, n_bins=5,
                                    layers=[(100, 300)], regions=[('NH', 23.5, 90)],
                                    spread_scale=0.95 / 0.707,
                                    binning='notebook', lat_bounds='notebook')
    assert set(table['region']) == {'NH'} and table['bin'].nunique() <= 5
    base = pt.compute_spread_skill({'rs': rs_dataset}, n_bins=5,
                                   layers=[(100, 300)], regions=[('NH', 23.5, 90)],
                                   binning='notebook', lat_bounds='notebook')
    assert np.allclose(table['spread'], base['spread'] * 0.95 / 0.707)


def test_spread_skill_summary(rs_dataset):
    summary = pt.spread_skill_summary(pt.compute_spread_skill({'rs': rs_dataset}))
    assert list(summary.columns) == ['dataset', 'region', 'p_lo', 'p_hi', 'n',
                                     'spread', 'skill', 'ratio']
    assert len(summary) == 18                 # 3 regions x 6 layers
    assert np.allclose(summary['ratio'], summary['spread'] / summary['skill'])


# ----------------------------------------- EDA reliability modes (synthetic)
@pytest.fixture(scope='module')
def eda_like(rs_dataset):
    """A small combined control + member Dataset (random members)."""
    ds = rs_dataset.isel(obs=slice(0, 4000)).copy()
    rng = np.random.default_rng(0)
    n_mem = 5
    obs_ens = ds['obsvalue'].values[:, None] + rng.normal(0, 0.5, (ds.sizes['obs'], n_mem))
    bg_ens = ds['obsvalue'].values[:, None] - ds['fg_depar'].values[:, None] \
        + rng.normal(0, 0.3, (ds.sizes['obs'], n_mem))
    ds['obsvalue_ens'] = (('obs', 'number'), obs_ens.astype(np.float32))
    ds['fg_depar_ens'] = (('obs', 'number'), (obs_ens - bg_ens).astype(np.float32))
    return ds.assign_coords(number=np.arange(1, n_mem + 1))


def test_eda_mode_dataset(eda_like):
    same = pt.eda_mode_dataset(eda_like)
    assert 'obsvalue_ens' not in same and same.sizes == {'obs': 4000}
    assert same['fg_depar'].equals(eda_like['fg_depar'])
    fair = pt.eda_mode_dataset(eda_like, depar='control', spread='eda', obserr='eda')
    assert fair.attrs['reliability_mode'] == 'depar=control, spread=eda, obserr=eda'
    assert np.allclose(fair['eda_spread'].values.mean(), 0.3, atol=0.05)
    assert np.allclose(fair['obs_error'].values.mean(), 0.5, atol=0.05)
    assert fair['fg_depar'].equals(eda_like['fg_depar'])
    with pytest.raises(ValueError):
        pt.eda_mode_dataset(eda_like, spread='median')


def test_eda_reliability_datasets(eda_like):
    modes = pt.eda_reliability_datasets(eda_like)
    assert list(modes) == list(pt.RELIABILITY_MODES)
    for label, ds in modes.items():
        assert {'fg_depar', 'eda_spread', 'obs_error', 'latitude'} <= set(ds.data_vars)
        assert 'number' not in ds.dims
    table = pt.compute_spread_skill({'a': modes['Rodwell (2015)']})
    assert len(table) > 0
    subset = pt.eda_reliability_datasets(eda_like, {'x': ('control', 'eda', 'control')})
    assert list(subset) == ['x']


# --------------------------------------------------------------- gridded
def test_select_member_and_zonal_mean(t_datasets):
    da = t_datasets['0001']['t']
    assert pt.select_member(da, 0) is da                 # no member dimension
    members = xr.concat([da, da + 1.0], dim=pd.Index([0, 1], name='number'))
    one = pt.select_member(members, 1)
    assert 'number' not in one.dims and np.allclose(one.values, da.values + 1.0)
    with pytest.raises(KeyError):
        pt.select_member(members, 7)
    zm = pt.zonal_mean(da)
    assert zm.dims == ('time', 'hybrid', 'latitude') and zm.shape == (4, 64, 48)
    assert np.allclose(zm.values, da.values.mean(axis=-1), rtol=1e-6)


# ------------------------------------------------------- zonal-mean sections
def test_common_times(t_datasets):
    ds = t_datasets
    t = pt.common_times(ds)
    assert t.dtype == np.dtype('datetime64[ns]') and len(t) == 4
    # a dataset with fewer times limits the common ones; DataArrays and lists work
    short = ds['6112']['t'].isel(time=slice(1, 3))
    assert pt.common_times([ds['0001'], short]).tolist() == \
        short['time'].values.astype('datetime64[ns]').tolist()
    # half-open period, open bounds
    assert len(pt.common_times(ds, ('1996-06-02', '1996-06-04'))) == 2
    assert len(pt.common_times(ds, (None, '1996-06-02'))) == 1
    assert len(pt.common_times(ds, ('1996-06-03', None))) == 2
    assert len(pt.common_times(ds, ('1997-01-01', '1997-02-01'))) == 0
    with pytest.raises(ValueError):
        pt.common_times([])


def test_zonal_time_mean(t_datasets):
    ds = t_datasets['0001']
    zm = pt.zonal_time_mean(ds, 't')
    assert zm.dims == ('hybrid', 'latitude') and zm.shape == (64, 48)
    assert np.all(np.diff(zm['latitude'].values) > 0)         # ascending
    ref = ds['t'].mean(['time', 'longitude']).sortby('latitude')
    np.testing.assert_array_equal(zm.values, ref.values)
    assert zm.attrs['units'] == 'K'
    # DataArray, times and period selections agree and differ from the full mean
    times = pt.common_times(t_datasets, ('1996-06-02', '1996-06-04'))
    by_times = pt.zonal_time_mean(ds['t'], times=times)
    by_period = pt.zonal_time_mean(ds, 't', period=('1996-06-02', '1996-06-04'))
    np.testing.assert_array_equal(by_times.values, by_period.values)
    ref = ds['t'].sel(time=times).mean(['time', 'longitude']).sortby('latitude')
    np.testing.assert_array_equal(by_times.values, ref.values)
    assert not np.allclose(by_times.values, zm.values)
    # no time dimension: zonal mean only
    one = pt.zonal_time_mean(ds['t'].isel(time=0))
    assert one.shape == (64, 48)
    with pytest.raises(ValueError, match='var is needed'):
        pt.zonal_time_mean(ds.assign(u=ds['t']))
    with pytest.raises(ValueError, match='no times'):
        pt.zonal_time_mean(ds, 't', period=('1997-01-01', None))
    with pytest.raises(KeyError):
        pt.zonal_time_mean(ds, 't', times=np.array(['1996-06-01T06'], 'datetime64[ns]'))


def test_section_differences(t_datasets):
    times = pt.common_times(t_datasets)
    secs = {k: pt.zonal_time_mean(d, 't', times=times) for k, d in t_datasets.items()}
    diffs = pt.section_differences(secs, '0001')
    assert list(diffs) == ['6112-0001']
    np.testing.assert_array_equal(diffs['6112-0001'].values,
                                  (secs['6112'] - secs['0001']).values)
    assert np.abs(diffs['6112-0001']).max() > 0
    pairs = pt.section_differences(secs, '0001', pairs=[('0001', '6112'),
                                                         ('0001', '0001')])
    assert list(pairs) == ['0001-6112', '0001-0001']
    np.testing.assert_array_equal(pairs['0001-6112'].values,
                                  -diffs['6112-0001'].values)
    assert float(np.abs(pairs['0001-0001']).max()) == 0
    with pytest.raises(KeyError):
        pt.section_differences(secs, 'nope')
    with pytest.raises(KeyError):
        pt.section_differences(secs, '0001', pairs=[('0001', 'nope')])


def test_select_pressure_range(t_datasets, l137):
    sec = pt.zonal_time_mean(t_datasets['0001'], 't')
    sub = pt.select_pressure_range(sec, (1, 100))
    pf = l137.set_index('ml')['pf']
    p = pf.reindex(sub['hybrid'].values.astype(int)).values
    assert p.min() >= 1 and p.max() <= 100
    inside = (pf.reindex(sec['hybrid'].values.astype(int)).values >= 1) & \
             (pf.reindex(sec['hybrid'].values.astype(int)).values <= 100)
    assert sub.sizes['hybrid'] == inside.sum() > 10
    np.testing.assert_array_equal(sub.values, sec.values[inside])
    # reversed bounds, explicit table, pressure dimension
    rev = pt.select_pressure_range(sec, (100, 1), l137=l137)
    assert rev.identical(sub)
    on_p = sec.assign_coords(pressure=('hybrid', pf.reindex(
        sec['hybrid'].values.astype(int)).values)).swap_dims(hybrid='pressure')
    sub_p = pt.select_pressure_range(on_p, (1, 100))
    np.testing.assert_array_equal(sub_p.values, sub.values)
    with pytest.raises(ValueError):
        pt.select_pressure_range(sec.rename(hybrid='x'), (1, 100))


def test_stratopause_parabola(l137):
    """A parabolic profile is recovered exactly, between model levels."""
    lev = np.arange(1, 65)
    lat = np.array([-60.0, 0.0, 60.0])
    centres = np.array([30.25, 40.5, 44.8])
    T = 250 - 0.5 * (lev[:, None] - centres[None, :]) ** 2
    sec = xr.DataArray(T, dims=('hybrid', 'latitude'),
                       coords={'hybrid': lev.astype(float), 'latitude': lat})
    pf = l137.set_index('ml')['pf']
    sp = pt.stratopause(sec, (pf[10], pf[60]))
    assert list(sp.data_vars) == ['level', 'pressure']
    np.testing.assert_allclose(sp['level'].values, centres, atol=1e-10)
    expect = np.exp(np.interp(centres, lev, np.log(pf.reindex(lev).values)))
    np.testing.assert_allclose(sp['pressure'].values, expect, rtol=1e-10)
    np.testing.assert_array_equal(sp['latitude'].values, lat)
    # a range that excludes the warmest points still finds the others
    narrow = pt.stratopause(sec, (pf[35], pf[60]))
    np.testing.assert_allclose(narrow['level'].values[1:], centres[1:], atol=1e-10)
    # all-NaN columns give NaN; transposed input is accepted
    nan = sec.copy()
    nan[:, 1] = np.nan
    out = pt.stratopause(nan.transpose('latitude', 'hybrid'), (pf[10], pf[60]))
    assert np.isnan(out['level'].values[1]) and np.isnan(out['pressure'].values[1])
    np.testing.assert_allclose(out['level'].values[[0, 2]], centres[[0, 2]], atol=1e-10)
    with pytest.raises(ValueError, match='fewer than 3'):
        pt.stratopause(sec, (pf[10], pf[11]))


def test_stratopause_on_t_example(t_datasets, l137):
    sec = pt.zonal_time_mean(t_datasets['0001'], 't')
    sp = pt.stratopause(sec, (0.1, 20))
    assert sp.sizes['latitude'] == 48
    pf = l137.set_index('ml')['pf']
    inside = sec['hybrid'].values[(pf.reindex(sec['hybrid'].values.astype(int)).values >= 0.1)
                                  & (pf.reindex(sec['hybrid'].values.astype(int)).values <= 20)]
    assert np.all(sp['level'] >= inside.min()) and np.all(sp['level'] <= inside.max())
    assert np.all(sp['pressure'] >= 0.1) and np.all(sp['pressure'] <= 20)
    # the notebook's formula: argmax within the range, clipped, parabola
    lev = sec['hybrid'].values
    p = pf.reindex(lev.astype(int)).values
    ins = (p >= 0.1) & (p <= 20)
    T, lv = sec.values[ins], lev[ins]
    k = np.clip(np.argmax(T, axis=0), 1, len(lv) - 2)
    c = np.arange(T.shape[1])
    tm, t0, tp = T[k - 1, c], T[k, c], T[k + 1, c]
    den = tm - 2 * t0 + tp
    off = np.where(den < 0, 0.5 * (tm - tp) / den, 0.)
    np.testing.assert_array_equal(sp['level'].values, lv[k] + off)


# --------------------------------------------------------------- layer stats
MLS_VALUES = {'obs': 'obsvalue', 'ob': 'fg_depar', 'oa': 'an_depar',
              'final_obs_error': 'final_obs_error', 'fg_error': 'fg_error'}
MLS_STATS = {'obs': ('mean',), 'ob': ('mean', 'std'), 'oa': ('mean', 'std'),
             'final_obs_error': ('rms',), 'fg_error': ('rms',)}


def _mls_layer_stats(df):
    return pt.layer_stats(df, MLS_VALUES, ('p_top', 'p_bottom'), MLS_STATS,
                          relative_to='mean_obs', reduction=('std_oa', 'std_ob'))


def test_layer_stats_on_the_mls_layers(mls_df):
    stats = _mls_layer_stats(mls_df)
    assert len(stats) == 34
    assert list(stats.columns[:6]) == ['p_top', 'p_bottom', 'p_mid', 'n_used',
                                       'n_rejected', 'mean_obs']
    assert stats['p_top'].is_monotonic_increasing
    for col in ('mean_ob', 'std_ob', 'mean_oa', 'std_oa', 'rms_final_obs_error',
                'rms_fg_error', 'std_ob_pct', 'rms_fg_error_pct', 'reduction'):
        assert col in stats.columns
    assert 'mean_obs_pct' not in stats.columns
    assert (stats['n_used'] > 0).all()
    assert stats['n_used'].sum() == int(mls_df['used'].sum())
    assert stats['n_rejected'].sum() == int(mls_df['rejected'].sum())
    assert (stats['p_mid'] > stats['p_top']).all() and (stats['p_mid'] < stats['p_bottom']).all()
    assert np.allclose(stats['p_mid'], np.sqrt(stats['p_top'] * stats['p_bottom']))
    assert np.allclose(stats['reduction'], 1 - stats['std_oa'] / stats['std_ob'])
    assert np.allclose(stats['std_ob_pct'], 100 * stats['std_ob'] / stats['mean_obs'])
    assert (stats['std_oa'] < stats['std_ob']).mean() > 0.5     # the analysis fits better

    # one layer by hand, from the used rows
    row = stats.iloc[10]
    layer = mls_df[(mls_df['p_top'].round(4) == row['p_top'])
                   & (mls_df['p_bottom'].round(4) == row['p_bottom'])]
    used = layer[layer['used']]
    assert row['n_used'] == len(used) and row['n_rejected'] == int(layer['rejected'].sum())
    assert row['mean_obs'] == pytest.approx(used['obsvalue'].mean())
    assert row['std_ob'] == pytest.approx(used['fg_depar'].std(ddof=0))
    assert row['mean_oa'] == pytest.approx(used['an_depar'].mean())
    assert row['rms_fg_error'] == pytest.approx(np.sqrt((used['fg_error'] ** 2).mean()))


def test_layer_stats_options(mls_df):
    # other statistics, no flags: every row counts, no n_rejected, no centre
    out = pt.layer_stats(mls_df, ['obsvalue', 'fg_depar'], ('p_top', 'p_bottom'),
                         stats=('mean', 'rms', 'meanabs', 'count'),
                         used=None, rejected=None, mid_column=None)
    assert list(out.columns[:3]) == ['p_top', 'p_bottom', 'n_used']
    assert 'n_rejected' not in out and 'p_mid' not in out
    assert out['n_used'].sum() == len(mls_df)
    assert (out['count_obsvalue'] == out['n_used']).all()
    row = out.iloc[0]
    layer = mls_df[(mls_df['p_top'].round(4) == row['p_top'])
                   & (mls_df['p_bottom'].round(4) == row['p_bottom'])]
    assert row['rms_fg_depar'] == pytest.approx(np.sqrt((layer['fg_depar'] ** 2).mean()))
    assert row['meanabs_fg_depar'] == pytest.approx(layer['fg_depar'].abs().mean())
    assert row['mean_obsvalue'] == pytest.approx(layer['obsvalue'].mean())
    assert (out['rms_fg_depar'] >= out['meanabs_fg_depar'] - 1e-12).all()

    # a single layer column (levels), per-value statistics
    lev = mls_df.assign(level=np.sqrt(mls_df['p_top'] * mls_df['p_bottom']))
    one = pt.layer_stats(lev, {'ob': 'fg_depar'}, ['level'],
                         stats={'ob': ('mean',)})
    assert list(one.columns) == ['level', 'n_used', 'n_rejected', 'mean_ob']
    assert one['level'].is_monotonic_increasing
    assert one['n_used'].sum() == int(mls_df['used'].sum())

    with pytest.raises(ValueError, match='unknown statistics'):
        pt.layer_stats(mls_df, ['fg_depar'], stats=('median',))
    with pytest.raises(KeyError):
        pt.layer_stats(mls_df, ['fg_depar'], stats={'other': ('mean',)})
    with pytest.raises(KeyError):
        pt.layer_stats(mls_df, ['fg_depar'], relative_to='mean_other')


def test_layer_stats_on_radiosondes(rs_path):
    cols = dict(pt.RELIABILITY_ODB_COLUMNS, datum_status='datum_status@body')
    df = pt.read_odb(rs_path, cols, varno=2, status_flags=True,
                     dtype=np.float64).drop(columns='time')
    layers = pt.get_levels('reliability_layers')
    edges = [top for top, _ in layers] + [layers[-1][1]]
    index = np.clip(np.digitize(df['pressure'], edges) - 1, 0, len(layers) - 1)
    df['p_top'] = np.asarray(edges[:-1])[index]
    df['p_bottom'] = np.asarray(edges[1:])[index]
    stats = pt.layer_stats(df, {'ob': 'fg_depar', 'oa': 'an_depar'},
                           stats=('mean', 'std', 'count'),
                           reduction=('std_oa', 'std_ob'))
    assert len(stats) == 6                      # nothing above 3 hPa
    assert stats['p_top'].tolist() == edges[1:-1]
    assert stats['n_used'].sum() == int(df['used'].sum()) == 52861
    assert stats['n_rejected'].sum() == 390
    assert (stats['count_ob'] == stats['n_used']).all()
    assert 'mean_obs' not in stats and 'std_ob_pct' not in stats
    # a layer by hand
    top, bottom = layers[3]
    used = df[(df['p_top'] == top) & df['used']]
    row = stats[stats['p_top'] == top].iloc[0]
    assert row['p_bottom'] == bottom
    assert row['mean_ob'] == pytest.approx(used['fg_depar'].mean())
    assert row['std_oa'] == pytest.approx(used['an_depar'].std(ddof=0))
    assert row['reduction'] == pytest.approx(1 - row['std_oa'] / row['std_ob'])
    assert 0 < row['reduction'] < 1                  # the analysis draws to the data
    # the same with the dataset reader: flags and layer columns are variables
    ds = pt.odb_to_dataset(rs_path, columns=cols, varno=2, status_flags=True)
    assert int(ds['used'].sum()) == int(df['used'].sum())


# ------------------------------------------------------------ increments
@pytest.fixture(scope='module')
def q_increments(q_paths):
    return {'6231': pt.increment_on_pressure(
                q_paths, 'q', levels=[100, 50, 30, 10], scale=pt.Q_TO_PPMV,
                units='ppmv'),
            'copy': pt.increment_on_pressure(
                q_paths, 'q', levels=[100, 50, 30, 10], scale=pt.Q_TO_PPMV,
                units='ppmv', method='nearest')}


def test_increment_summary(q_increments):
    out = pt.increment_summary(q_increments, levels=[100, 50, 30, 10])
    assert list(out.columns) == ['label', 'pressure', 'rms_inc', 'mean_bg',
                                 'rms_pct', 'valid_fraction']
    assert out['label'].tolist() == ['6231'] * 4 + ['copy'] * 4
    assert out['pressure'].tolist() == [100., 50., 30., 10.] * 2
    assert out.attrs['units'] == 'ppmv'
    assert (out['valid_fraction'] == 1).all()          # all four levels present
    assert (out['rms_inc'] > 0).all() and out['mean_bg'].between(2, 8).all()
    assert np.allclose(out['rms_pct'], 100 * out['rms_inc'] / out['mean_bg'])
    first = out.iloc[1]                                # 6231 at 50 hPa
    ds = q_increments['6231'].sel(pressure=50)
    w = np.cos(np.deg2rad(ds['latitude'].values))[:, None] * np.ones(ds['longitude'].size)
    assert first['rms_inc'] == pytest.approx(
        np.sqrt((w * ds['inc'].values ** 2).sum() / w.sum()))
    assert first['mean_bg'] == pytest.approx((w * ds['fg'].values).sum() / w.sum())
    # the increments are largest at the lowest level, relative to the background
    assert out['rms_pct'].iloc[0] > out['rms_pct'].iloc[3]


def test_increment_summary_levels_and_missing_data(q_increments, q_paths):
    named = pt.increment_summary(q_increments, levels='q_increment_short')
    assert named['pressure'].tolist() == [100., 50., 30., 10.] * 2
    with pytest.raises(KeyError, match='no 70 pressure level'):
        pt.increment_summary(q_increments, levels=[70])
    # a level above the levels present is all NaN: no data, valid_fraction 0
    wide = pt.increment_on_pressure(q_paths, levels=[200, 50])
    out = pt.increment_summary({'x': wide}, levels=[200, 50])
    assert out['valid_fraction'].tolist() == [0.0, 1.0]
    assert np.isnan(out['rms_inc'].iloc[0]) and np.isfinite(out['rms_inc'].iloc[1])
    assert out.attrs['units'] == 'kg kg**-1'
    # default levels: the named set 'q_increment' (includes 200 and 70 hPa)
    default = pt.increment_summary({'x': pt.increment_on_pressure(q_paths)})
    assert default['pressure'].tolist() == pt.get_levels('q_increment')
