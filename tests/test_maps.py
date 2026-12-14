"""Track maps: any field with observation tracks on top.

Case (a): q increments with the MLS layer observations; case (b): a T field on
model levels with radiosonde tracks.
"""
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

import plotting_tools as pt

LEVELS = [100, 50, 10]


@pytest.fixture(scope='module')
def q_inc(q_paths):
    """q increment on pressure levels in ppmv (``fg``, ``an``, ``inc``)."""
    return pt.increment_on_pressure(q_paths, 'q', scale=pt.Q_TO_PPMV, units='ppmv')


@pytest.fixture(scope='module')
def mls(mls_path):
    """MLS layer observations with the used / rejected flags."""
    return pt.read_odb(mls_path, columns=pt.MLS_ODB_COLUMNS, varno=9,
                       dtype=np.float64, pressure_columns=('p_top', 'p_bottom'),
                       status_flags=True, drop_unflagged=True, keep_time=False)


@pytest.fixture(scope='module')
def rs_frame(rs_path):
    """Radiosonde temperatures (varno 2) with the used / rejected flags."""
    columns = dict(pt.ODB_COLUMNS, datum_status='datum_status@body')
    return pt.read_odb(rs_path, columns=columns, varno=2, status_flags=True,
                       drop_unflagged=True)


def _scatters(ax):
    """Point collections (observation tracks) of a map axis."""
    return [c for c in ax.collections
            if type(c).__name__ == 'PathCollection']


# ------------------------------------------------------------ (a) q and MLS
def test_track_map_q_increment_with_mls(q_inc, mls):
    fig, axes, data = pt.plot_track_map(
        {'a': q_inc, 'b': q_inc}, obs={'a': mls}, levels=LEVELS, obs_label='MLS',
        title='q', return_data=True)
    assert isinstance(fig, plt.Figure) and fig._suptitle.get_text() == 'q'
    assert axes.shape == (3, 2)                       # levels x experiments
    # 6 maps + one colour bar per row ('row' scale)
    assert len(fig.axes) == 6 + 3
    for i, lev in enumerate(LEVELS):
        layer = mls[(mls['p_top'] < lev) & (lev <= mls['p_bottom'])]
        n_used, n_rej = int(layer['used'].sum()), int(layer['rejected'].sum())
        assert n_used > 0
        assert axes[i, 0].get_title() == (f'a, {lev:g} hPa  '
                                          f'(MLS used {n_used}, rejected {n_rej})')
        assert axes[i, 1].get_title() == f'b, {lev:g} hPa'      # no tracks
        sc = _scatters(axes[i, 0])
        assert [len(c.get_offsets()) for c in sc] == [n_used, n_rej]
        assert _scatters(axes[i, 1]) == []
        # the field drawn is the increment at that level
        np.testing.assert_array_equal(data['fields'][('a', lev)].values,
                                      q_inc['inc'].sel(pressure=lev).values)
        assert len(data['obs'][('a', lev)]['used']) == n_used
        vmin, vmax = data['limits'][('a', lev)]
        assert vmin == -vmax > -np.inf
        assert data['limits'][('b', lev)] == (vmin, vmax)      # shared per row


def test_track_map_scales(q_inc, mls):
    fig, axes, data = pt.plot_track_map({'a': q_inc, 'b': q_inc}, levels=LEVELS[:2],
                                        scale='panel', return_data=True)
    assert len(fig.axes) == 4 + 4                     # one colour bar per panel
    fig, axes, data = pt.plot_track_map(q_inc, levels=LEVELS[:2], scale=0.5,
                                        return_data=True)
    assert axes.shape == (2, 1)
    assert set(data['limits'].values()) == {(-0.5, 0.5)}
    assert axes[0, 0].get_title() == 'inc, 100 hPa'    # a single Dataset
    with pytest.raises(ValueError):
        pt.plot_track_map(q_inc, levels=[100], scale='all')
    with pytest.raises(KeyError):
        pt.plot_track_map(q_inc, levels=[123])          # not a level of the data


def test_track_map_obs_style_and_select(q_inc, mls):
    # the layer rule given explicitly, one category 'all' in a custom style
    fig, axes = pt.plot_track_map(
        q_inc, obs=mls, levels=[50], obs_select=('p_top', 'p_bottom'),
        obs_style={'all': dict(color='tab:green', marker='^', s=9, label='MLS')})
    layer = mls[(mls['p_top'] < 50) & (50 <= mls['p_bottom'])]
    (sc,) = _scatters(axes[0, 0])
    assert len(sc.get_offsets()) == len(layer)
    assert axes[0, 0].get_title().endswith(f'(obs MLS {len(layer)})')
    # a callable rule: layers with the level inside +- 10%
    fig, axes, data = pt.plot_track_map(
        q_inc, obs=mls, levels=[50],
        obs_select=lambda df, lev: df['p_top'] > 0.9 * lev,
        return_data=True)
    assert len(data['obs'][('inc', 50)]['used']) > 0
    with pytest.raises(KeyError):
        pt.plot_track_map(q_inc, obs=mls, levels=[50], obs_style={'bad': {}})


def test_track_map_extent_and_no_levels(q_inc):
    two_d = q_inc['inc'].sel(pressure=50)
    fig, axes = pt.plot_track_map(two_d, extent=(-60, 60, -30, 30), title=None)
    assert axes.shape == (1, 1) and axes[0, 0].get_title() == 'inc'
    with pytest.raises(ValueError):
        pt.plot_track_map(xr.concat([q_inc['inc']] * 13, dim='pressure'))


# ------------------------------------------------- (b) T and radiosonde tracks
def test_track_map_t_on_model_levels_with_radiosondes(t_datasets, rs_frame):
    mlev = [55, 60]
    pres = pt.ml_to_pressure(mlev)

    def near_level(df, level):
        p = float(pt.ml_to_pressure(level))
        return (df['pressure'] - p).abs() <= 0.15 * p

    fig, axes, data = pt.plot_track_map(
        {'0001': t_datasets['0001'], '6112': t_datasets['6112']},
        obs={'0001': rs_frame}, var='t', level_dim='hybrid', levels=mlev,
        time='1996-06-02', obs_select=near_level, obs_label='RS', units='K',
        symmetric=False, scale='panel', return_data=True)
    assert axes.shape == (2, 2)
    for i, (lev, p) in enumerate(zip(mlev, pres)):
        sel = rs_frame[(rs_frame['pressure'] - p).abs() <= 0.15 * p]
        n_used, n_rej = int(sel['used'].sum()), int(sel['rejected'].sum())
        assert len(sel) > 0
        assert axes[i, 0].get_title() == (f'0001, level {lev}  '
                                          f'(RS used {n_used}, rejected {n_rej})')
        ref = t_datasets['0001']['t'].sel(time='1996-06-02', hybrid=lev,
                                          method='nearest')
        np.testing.assert_array_equal(data['fields'][('0001', lev)].values,
                                      ref.values)
        vmin, vmax = data['limits'][('0001', lev)]
        assert vmin < vmax and vmin > 100                   # not symmetric about 0
        assert data['limits'][('6112', lev)] != (vmin, vmax)  # own panel scale


def test_track_map_t_on_pressure_with_radiosonde_dataset(t_datasets, rs_dataset):
    """A DataArray on a pressure axis and a flat observation Dataset, with the
    tolerance rule."""
    t = t_datasets['0001']['t'].sel(time='1996-06-02')
    field = xr.concat([t.sel(hybrid=lev).drop_vars('hybrid') for lev in (50, 60)],
                      dim=xr.DataArray(pt.ml_to_pressure([50, 60]), dims='pressure',
                                       name='pressure'))
    p0 = float(field['pressure'][1])
    fig, axes, data = pt.plot_track_map(
        {'T': field}, obs=rs_dataset, levels=[p0],
        obs_select={'column': 'pressure', 'tol': 5.0},
        obs_style={'all': dict(color='r', s=4, label='radiosondes')},
        symmetric=False, percentile=100, return_data=True)
    close = np.abs(rs_dataset['pressure'].values - p0) <= 5.0
    assert close.any()
    rows = data['obs'][('T', p0)]['all']
    assert len(rows) == int(close.sum())
    assert axes[0, 0].get_title() == f'T, {p0:g} hPa  (obs radiosondes {len(rows)})'
    # percentile=100: the colour range is the data range
    vmin, vmax = data['limits'][('T', p0)]
    vals = field.sel(pressure=p0).values
    assert vmin == pytest.approx(float(vals.min()), rel=1e-6)
    assert vmax == pytest.approx(float(vals.max()), rel=1e-6)
    with pytest.raises(ValueError):
        pt.plot_track_map({'T': field}, levels=[p0], obs=rs_dataset,
                          obs_select={'column': 'pressure'})
