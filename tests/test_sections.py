"""Hovmoeller diagrams and latitude-level sections."""
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

import plotting_tools as pt


def _quadmesh_count(ax):
    return sum(type(c).__name__ == 'QuadMesh' for c in ax.collections)


@pytest.fixture(scope='module')
def level30(t_datasets):
    """T on model level 30 for both experiments: (time, latitude, longitude)."""
    return {e: d['t'].sel(hybrid=30) for e, d in t_datasets.items()}


@pytest.fixture(scope='module')
def binned_obs(rs_dataset):
    """Radiosonde data on three pressure layers, for the observation Hovmoeller."""
    edges = np.array([100.0, 300.0, 600.0, 1030.0])
    centres = np.array([200.0, 450.0, 800.0])
    full = rs_dataset.assign(
        pressure=('obs', pt.bin_pressure(rs_dataset['pressure'].values,
                                         edges, centres)))
    return {'a': full, 'b': full.isel(obs=slice(None, None, 2))}


# --------------------------------------------------------------- Hovmoeller
def test_plot_hovmoller_with_diff(level30):
    fig, axes = pt.plot_hovmoller(level30, diff=True)
    assert isinstance(fig, plt.Figure)
    assert axes.shape == (3,)                       # 2 experiments + difference
    assert all(_quadmesh_count(ax) == 1 for ax in axes)
    assert axes[2].get_title() == '6112 - 0001'
    assert axes[0].get_ylabel() == 'Latitude [deg N]'


def test_plot_hovmoller_without_diff(level30):
    fig, axes = pt.plot_hovmoller(level30, diff=False, title='level 30',
                                  vmin=180, vmax=260)
    assert axes.shape == (2,) and fig._suptitle.get_text() == 'level 30'
    fig, axes = pt.plot_hovmoller({'0001': level30['0001']})
    assert axes.shape == (1,)


def test_plot_hovmoller_members(level30):
    members = xr.concat([level30['0001'], level30['6112']],
                        dim=xr.DataArray([0, 1], dims='number', name='number'))
    fig, axes = pt.plot_hovmoller_members(members)
    assert isinstance(fig, plt.Figure)
    assert axes.shape == (2, 2)                     # 2 members + spread panel
    visible = [ax for ax in axes.ravel() if ax.get_visible()]
    assert len(visible) == 3
    fig, axes = pt.plot_hovmoller_members(members, numbers=[1], spread=False)
    assert sum(ax.get_visible() for ax in axes.ravel()) == 1


def test_plot_obs_hovmoller(binned_obs):
    fig, axes = pt.plot_obs_hovmoller(binned_obs, var='fg_depar', symmetric=True,
                                      diff=True)
    assert isinstance(fig, plt.Figure)
    assert axes.shape == (3, 3)                     # 3 layers x (2 datasets + diff)
    assert 'hPa' in axes[0, 0].get_title()
    fig, axes = pt.plot_obs_hovmoller({'a': binned_obs['a']}, var='obsvalue',
                                      stat='count', diff=False, lat_bin=30.0)
    assert axes.shape == (3, 1)


# --------------------------------------------------------- latitude sections
@pytest.fixture(scope='module')
def q_incs(q_paths):
    """q increments on pressure levels [ppmv] of two (identical) experiments."""
    inc = pt.increment_on_pressure(q_paths, 'q', scale=pt.Q_TO_PPMV, units='ppmv')
    return {'a': inc, 'b': inc.assign(inc=2.0 * inc['inc'])}


def test_plot_latitude_section_with_diff(t_datasets):
    fig, axes = pt.plot_latitude_section(t_datasets, var='t', diff=True)
    assert isinstance(fig, plt.Figure)
    assert len(axes) == 3                           # 2 experiments + difference
    assert all(_quadmesh_count(ax) == 1 for ax in axes[:3])
    assert axes[0].get_ylabel() == 'model level' and axes[0].yaxis_inverted()


def test_plot_latitude_section_options(t_datasets):
    fig, axes, data = pt.plot_latitude_section(
        t_datasets, var='t', date='1996-06-03', diff=True, diff_pct=True,
        level_range=(10, 50), return_data=True, title='sections')
    assert isinstance(fig, plt.Figure) and fig._suptitle.get_text() == 'sections'
    assert list(data) == ['0001', '6112', '0001-6112']
    zonal = data['0001']
    assert 'longitude' not in zonal.dims
    assert set(zonal.dims) == {'hybrid', 'latitude'}
    assert zonal.sizes['hybrid'] == 41 and zonal.sizes['latitude'] == 48
    ref = t_datasets['0001']['t'].sel(time='1996-06-03', hybrid=slice(10, 50))
    assert np.allclose(zonal.values.squeeze(), ref.mean('longitude').values.squeeze(),
                       rtol=1e-5)
    fig, axes = pt.plot_latitude_section({'0001': t_datasets['0001']}, var='t',
                                         diff=False, n_levels=11)
    assert isinstance(fig, plt.Figure)
    with pytest.raises(ValueError):
        pt.plot_latitude_section(t_datasets, var='t', ytype='height')


def test_plot_latitude_section_pressure_axis(q_incs):
    """The q zonal-mean section: pressure axis, % of the background, contours."""
    fig, axes, data = pt.plot_latitude_section(
        q_incs, var='inc', ytype='pl', relative_to='fg', contour_var='fg',
        contour_levels=[1, 2, 3, 4, 5, 6, 7, 8, 10, 20, 50, 100, 200],
        kind='contourf', cmap='RdBu_r', symmetric=True, percentile=95,
        scale_range=(0, 100), n_levels=21, diff=False, level_range=(5, 200),
        colorbar='shared', return_data=True)
    assert isinstance(fig, plt.Figure) and len(axes) == 2
    assert list(data) == ['a', 'b']
    assert axes[0].get_yscale() == 'log' and axes[0].get_ylim() == (200, 5)
    assert axes[0].get_ylabel() == 'pressure (hPa)'
    assert axes[0].get_xlabel() == 'Latitude [deg N]'
    # zonal mean of the increment in % of the zonal mean of the background
    inc = q_incs['a']
    ref = (100.0 * inc['inc'].mean('longitude') / inc['fg'].mean('longitude'))
    ref = ref.sel(pressure=slice(5, 200))
    np.testing.assert_allclose(data['a'].values, ref.values, rtol=1e-12)
    np.testing.assert_allclose(data['b'].values, 2 * ref.values, rtol=1e-12)
    # symmetric colour limits, rounded up from the 95th percentile (<= 100 hPa)
    vals = np.abs(data['a'].sel(pressure=slice(0, 100)).values)
    # the colour bar is shared: one more axes than the two panels
    assert len(fig.axes) == 3
    cb = fig.axes[-1]
    lo, hi = cb.get_ylim()
    assert lo == -hi and hi >= np.nanpercentile(vals, 95)
    assert fig._suptitle.get_text() == 'Zonal-mean inc'
    # grey background contours were drawn on both panels
    assert all(len(ax.collections) >= 2 for ax in axes)
    fig, axes, data = pt.plot_latitude_section(
        q_incs, var='inc', ytype='pl', diff=True, vmax_diff=0.1, return_data=True,
        pressure_ticks=[10, 100])
    assert len(axes) == 3 and list(data) == ['a', 'b', 'a-b']
    assert _quadmesh_count(axes[2]) == 1
    assert [t.get_text() for t in axes[0].get_yticklabels()] == ['10', '100']
    np.testing.assert_allclose(data['a-b'].values,
                               (-q_incs['a']['inc'].mean('longitude')).values,
                               atol=1e-12)


# ------------------------------------------- zonal-mean T sections (periods)
def _secondary_labels(ax):
    """Y labels of the secondary axes attached to ``ax``."""
    return [c.get_ylabel() for c in ax.child_axes]


def _line_labels(ax):
    return [ln.get_label() for ln in ax.lines if not ln.get_label().startswith('_')]


def test_section_period_mean_and_reference_diff(t_datasets):
    """Mean over the common times, differences to a reference, notebook figure."""
    period = ('1996-06-02', '1996-06-04')
    fig, axes, data = pt.plot_latitude_section(
        t_datasets, var='t', period=period, reference='0001', cmap='turbo',
        contour_step=10, stratopause=True, left_axis='pressure',
        pressure_ticks=[0.01, 0.1, 1, 10, 100], right_axis='height',
        height_ticks=[20, 40, 60, 80], diff_percentile=99,
        diff_p_range=(1, 100), diff_round=1, return_data=True)
    assert len(axes) == 3                         # 2 experiments + difference
    assert list(data) == ['0001', '6112', '6112-0001', 'stratopause 0001',
                          'stratopause 6112']
    times = pt.common_times(t_datasets, period)
    assert len(times) == 2
    for k in ('0001', '6112'):
        ref = t_datasets[k]['t'].sel(time=times).mean(['time', 'longitude'])
        np.testing.assert_allclose(data[k].sortby('latitude').values,
                                   ref.sortby('latitude').values, rtol=1e-6)
    np.testing.assert_array_equal(
        data['6112-0001'].values, (data['6112'] - data['0001']).values)
    assert data['6112-0001'].attrs['units'] == 'K'
    # the difference colour limit: 99th percentile within 1-100 hPa, rounded up
    sub = pt.select_pressure_range(data['6112-0001'], (1, 100))
    lim = np.ceil(np.nanpercentile(np.abs(sub.values), 99))
    assert axes[2].collections[0].get_clim() == (-lim, lim)
    # stratopause lines: solid halo on the datasets, a solid and a dashed
    # line on the difference
    assert _line_labels(axes[0]) == ['stratopause']
    assert _line_labels(axes[2]) == ['stratopause 0001', 'stratopause 6112']
    assert [ln.get_linestyle() for ln in axes[2].lines] == ['--', '-']
    sp = pt.stratopause(data['0001'], (0.1, 20))
    np.testing.assert_array_equal(data['stratopause 0001']['level'].values,
                                  sp['level'].values)
    np.testing.assert_array_equal(axes[0].lines[1].get_ydata(), sp['level'].values)
    # contours every 10 K, labelled; model-level axis labelled in pressure
    levels = axes[0].collections[-1].levels
    z0 = data['0001'].values
    steps = np.arange(np.ceil(z0.min() / 10), np.floor(z0.max() / 10) + 1)
    assert levels.tolist() == (10 * steps).tolist()
    assert axes[0].yaxis_inverted()
    assert [t.get_text() for t in axes[0].get_yticklabels()] == \
        ['0.01', '0.1', '1', '10', '100']
    assert axes[0].get_ylabel() == 'Pressure [hPa]'
    assert _secondary_labels(axes[2]) == ['Height [km]']
    assert _secondary_labels(axes[0]) == []
    assert fig._suptitle.get_text() == \
        'Zonal-mean t, mean over 2 times (1996-06-02 to 1996-06-03)'
    assert axes[0].get_xlim() == (-90, 90)


def test_section_reference_pairs_and_limits(t_datasets):
    fig, axes, data = pt.plot_latitude_section(
        t_datasets, var='t', period=(None, None), reference='6112',
        return_data=True)
    assert list(data) == ['0001', '6112', '0001-6112']          # 'a - ref'
    times = pt.common_times(t_datasets)
    ref = t_datasets['0001']['t'].sel(time=times).mean(['time', 'longitude'])
    np.testing.assert_allclose(data['0001'].sortby('latitude').values,
                               ref.sortby('latitude').values, rtol=1e-6)
    # default limit is the maximum; a percentile in a pressure range is smaller
    lim_max = axes[2].collections[0].get_clim()[1]
    assert lim_max == pytest.approx(float(np.abs(data['0001-6112']).max()))
    fig, axes = pt.plot_latitude_section(t_datasets, var='t', diff_percentile=50)
    assert axes[2].collections[0].get_clim()[1] < lim_max
    fig, axes = pt.plot_latitude_section(t_datasets, var='t', diff_p_range=(1, 100))
    assert axes[2].collections[0].get_clim()[1] <= lim_max
    fig, axes = pt.plot_latitude_section(t_datasets, var='t', vmax_diff=3.0)
    assert axes[2].collections[0].get_clim() == (-3.0, 3.0)
    # three datasets with a reference: two difference panels
    three = dict(t_datasets, x=t_datasets['0001'].assign(
        t=t_datasets['0001']['t'] + 1.0))
    fig, axes, data = pt.plot_latitude_section(
        three, var='t', period=(None, None), reference='0001', return_data=True)
    assert len(axes) == 5 and list(data)[-2:] == ['6112-0001', 'x-0001']
    np.testing.assert_allclose(data['x-0001'].values, 1.0, atol=1e-4)
    with pytest.raises(KeyError):
        pt.plot_latitude_section(t_datasets, var='t', reference='nope')
    with pytest.raises(ValueError, match='no time common'):
        pt.plot_latitude_section(t_datasets, var='t',
                                 period=('1997-01-01', '1997-02-01'))


def test_section_default_axes_and_contours(t_datasets):
    """Default model-level axis with a pressure scale; contour of another variable."""
    ds = {k: d.assign(t2=d['t'] * 0.5) for k, d in t_datasets.items()}
    fig, axes, data = pt.plot_latitude_section(
        ds, var='t', diff=False, contour_var='t2', contour_step=20,
        right_axis='height', return_data=True)
    assert len(axes) == 2 and list(data) == ['0001', '6112']
    assert axes[0].get_ylabel() == 'model level'
    assert _secondary_labels(axes[1]) == ['Height [km]']
    levels = axes[0].collections[-1].levels
    assert all(v % 20 == 0 for v in levels)
    assert levels.min() >= float(ds['0001']['t2'].mean('longitude').min()) - 1e-6
    fig, axes = pt.plot_latitude_section(ds, var='t', diff=False, right_axis=None,
                                         left_axis='pressure', level_range=(1, 40))
    assert _secondary_labels(axes[1]) == []
    assert axes[0].get_ylabel() == 'Pressure [hPa]'
    fig, axes = pt.plot_latitude_section(ds, var='t', diff=False, left_axis='pressure',
                                         right_axis='level')
    assert _secondary_labels(axes[1]) == ['model level']
    with pytest.raises(ValueError):
        pt.plot_latitude_section(ds, var='t', left_axis='top')
    with pytest.raises(ValueError):
        pt.plot_latitude_section(ds, var='t', right_axis='km')
    with pytest.raises(ValueError):
        pt.plot_latitude_section(ds, var='t', contour_step=5, contour_levels=[250])
    with pytest.raises(ValueError, match='relative_to'):
        pt.plot_latitude_section(ds, var='t', relative_to='t2', stratopause=True)


def test_section_pressure_axis_with_stratopause(t_datasets, l137):
    """The same figure with a pressure y axis (T interpolated to its own pf)."""
    pf = l137.set_index('ml')['pf']

    def on_pressure(d):
        t = d['t']
        t = t.assign_coords(pressure=('hybrid', pf.reindex(
            t['hybrid'].values.astype(int)).values)).swap_dims(hybrid='pressure')
        return xr.Dataset({'t': t.drop_vars('hybrid')})

    pl = {k: on_pressure(d) for k, d in t_datasets.items()}
    fig, axes, data = pt.plot_latitude_section(
        pl, var='t', ytype='pl', period=(None, None), reference='0001',
        stratopause=(0.1, 20), diff_p_range=(1, 100), level_range=(0.01, 200),
        return_data=True)
    assert len(axes) == 3 and axes[0].get_yscale() == 'log'
    assert axes[0].get_ylim() == (200, 0.01)
    assert list(data)[-2:] == ['stratopause 0001', 'stratopause 6112']
    # same stratopause as on model levels (pressure from the same table)
    ml = pt.zonal_time_mean(t_datasets['0001'], 't')
    sp_ml = pt.stratopause(ml, (0.1, 20))
    np.testing.assert_allclose(
        data['stratopause 0001'].sortby('latitude')['pressure'].values,
        sp_ml['pressure'].values, rtol=1e-6)
    y = axes[0].lines[1].get_ydata()
    assert np.all((y >= 0.1) & (y <= 20))
    assert _line_labels(axes[2]) == ['stratopause 0001', 'stratopause 6112']
