"""Profile plots: observation departures, spread-skill, layer statistics and
RMS increment profiles."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import plotting_tools as pt


@pytest.fixture(scope='module')
def rs_pair(rs_dataset):
    return {'rs': rs_dataset, 'half': rs_dataset.isel(obs=slice(None, None, 2))}


def test_plot_obs_profile(rs_dataset):
    fig, axes, profile = pt.plot_obs_profile({'rs': rs_dataset}, var='fg_depar')
    assert isinstance(fig, plt.Figure)
    assert axes.shape == (1, 4)                          # one panel per region
    assert all(len(ax.lines) >= 1 for ax in axes[0])
    assert axes[0, 0].xaxis.get_label().get_text() != ''
    assert isinstance(profile, pd.DataFrame)
    assert set(profile['region']) == {'Global', 'NH', 'SH', 'Tropics'}


def test_plot_obs_profile_options(rs_pair):
    fig, axes, profile = pt.plot_obs_profile(
        rs_pair, var='an_depar', stat='rms', pressure_bins='l137', err='sem',
        regions=[('NH', 23.5, 90), ('SH', -90, -23.5)], zero_line=True,
        title='RS')
    assert isinstance(fig, plt.Figure) and axes.shape == (1, 2)
    assert fig._suptitle.get_text() == 'RS'
    assert set(profile['dataset']) == {'rs', 'half'}
    assert set(profile['region']) == {'NH', 'SH'}
    # two datasets -> two curves in the legend of the first panel
    assert len(axes[0, 0].get_legend_handles_labels()[1]) == 2


def test_plot_spread_skill(rs_dataset):
    fig, axes, table = pt.plot_spread_skill({'rs': rs_dataset},
                                            spread_scale=0.95 / 0.707)
    assert isinstance(fig, plt.Figure)
    assert axes.shape == (6, 3)                 # 6 layers (3-1030 hPa) x 3 regions
    assert isinstance(table, pd.DataFrame)
    assert set(table['dataset']) == {'rs'} and set(table['region']) == {'NH', 'SH', 'Tropics'}
    assert (table['spread'] > 0).all()
    assert all(len(ax.lines) >= 1 for ax in axes.ravel())


def test_plot_spread_skill_options(rs_pair):
    fig, axes, table = pt.plot_spread_skill(
        rs_pair, layers=[(100, 300), (300, 900)], regions=[('NH', 23.5, 90)],
        n_bins=5, obs_error_mode='obs', title='spread-skill')
    assert isinstance(fig, plt.Figure) and axes.shape == (2, 1)
    assert set(table['dataset']) == {'rs', 'half'}
    assert table['bin'].nunique() == 5


# ---------------------------------------------------------- layer statistics
MLS_VALUES = {'obs': 'obsvalue', 'ob': 'fg_depar', 'oa': 'an_depar',
              'final_obs_error': 'final_obs_error', 'fg_error': 'fg_error'}
MLS_STATS = {'obs': ('mean',), 'ob': ('mean', 'std'), 'oa': ('mean', 'std'),
             'final_obs_error': ('rms',), 'fg_error': ('rms',)}


@pytest.fixture(scope='module')
def mls_stats(mls_path):
    mls = pt.read_odb(mls_path, columns=pt.MLS_ODB_COLUMNS, varno=9,
                      dtype=np.float64, pressure_columns=('p_top', 'p_bottom'),
                      status_flags=True, drop_unflagged=True, keep_time=False)
    return pt.layer_stats(mls, MLS_VALUES, stats=MLS_STATS,
                          relative_to='mean_obs', reduction=('std_oa', 'std_ob'))


def test_plot_layer_profiles_mls(mls_stats):
    fig, axes = pt.plot_layer_profiles({'6231': mls_stats}, obs_name='MLS PWC',
                                       xlabel='% of mean observed layer PWC',
                                       title='MLS')
    assert isinstance(fig, plt.Figure)
    assert len(axes) == 2                              # one experiment + reduction
    assert fig._suptitle.get_text() == 'MLS'
    assert axes[0].get_title() == 'MLS PWC, 6231'
    lines = axes[0].lines
    assert [ln.get_label() for ln in lines] == [
        'std(o - b)', 'std(o - a)', 'obs error (final)', 'background error']
    np.testing.assert_array_equal(lines[0].get_xdata(),
                                  mls_stats['std_ob_pct'].values)
    np.testing.assert_array_equal(lines[0].get_ydata(), mls_stats['p_mid'].values)
    assert axes[0].get_xscale() == 'log' and axes[0].get_yscale() == 'log'
    assert axes[0].get_ylim()[0] > axes[0].get_ylim()[1]       # pressure down
    red = axes[1].lines[0]
    np.testing.assert_allclose(red.get_xdata(), 100 * mls_stats['reduction'].values)
    assert axes[1].get_legend().get_texts()[0].get_text().startswith('6231 (n used')
    fig, axes = pt.plot_layer_profiles({'a': mls_stats, 'b': mls_stats})
    assert len(axes) == 3


def test_plot_layer_profiles_columns_and_levels(rs_path):
    """Any value columns, single levels instead of layers, no reduction panel."""
    columns = dict(pt.ODB_COLUMNS, datum_status='datum_status@body')
    rs = pt.read_odb(rs_path, columns=columns, varno=2, status_flags=True,
                     drop_unflagged=True)
    stats = pt.layer_stats(rs, {'ob': 'fg_depar', 'oa': 'an_depar'},
                           layer_columns=('pressure',), stats=('mean', 'std'),
                           decimals=0)
    fig, axes = pt.plot_layer_profiles(
        {'rs': stats}, columns={'mean_ob': dict(label='bias O-B', color='k'),
                                'std_ob': {}, 'std_oa': {}},
        mid_column='pressure', reduction=None, xscale='linear', xlabel='K')
    assert len(axes) == 1 and axes[0].get_xscale() == 'linear'
    assert [ln.get_label() for ln in axes[0].lines] == ['bias O-B', 'std_ob', 'std_oa']
    assert axes[0].lines[0].get_color() == 'k'
    with pytest.raises(ValueError):
        pt.plot_layer_profiles({'rs': stats})        # none of the default columns


# ------------------------------------------------------------- RMS profile
@pytest.fixture(scope='module')
def q_incs(q_paths):
    inc = pt.increment_on_pressure(q_paths, 'q', scale=pt.Q_TO_PPMV, units='ppmv')
    return {'a': inc, 'b': inc.assign(inc=2.0 * inc['inc'])}


def test_plot_rms_profile(q_incs):
    fig, ax, summary = pt.plot_rms_profile(q_incs, pmin=5, pmax=200,
                                           title='RMS q increment')
    assert isinstance(fig, plt.Figure) and ax.get_title() == 'RMS q increment'
    assert len(ax.lines) == 2
    assert ax.get_xscale() == 'log' and ax.get_yscale() == 'log'
    assert ax.get_ylim() == (200, 5)
    ref = pt.increment_summary(q_incs, levels=q_incs['a']['pressure'].values)
    a = summary[summary['label'] == 'a'].set_index('pressure')
    b = summary[summary['label'] == 'b'].set_index('pressure')
    pd.testing.assert_series_equal(
        a['rms_pct'], ref[ref['label'] == 'a'].set_index('pressure')['rms_pct'])
    np.testing.assert_allclose(b['rms_pct'].dropna(), 2 * a['rms_pct'].dropna())
    assert summary.attrs['units'] == 'ppmv'
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), a.index.values)
    np.testing.assert_allclose(ax.lines[0].get_xdata(), a['rms_pct'].values)


def test_plot_rms_profile_absolute_and_levels(q_incs):
    fig, ax, summary = pt.plot_rms_profile(
        q_incs, bg_var=None, relative=False, levels=[100, 50, 10],
        xscale='linear')
    assert 'rms_pct' not in summary and list(summary['pressure'][:3]) == [100, 50, 10]
    assert 'ppmv' in ax.get_xlabel() and ax.get_xscale() == 'linear'
    np.testing.assert_allclose(ax.lines[0].get_xdata(),
                               summary[summary['label'] == 'a']['rms_inc'])
    with pytest.raises(ValueError):
        pt.plot_rms_profile(q_incs, bg_var=None)           # relative needs bg_var
    # levels with exactly zero RMS are left out of the log plot and noted
    zero = {'z': q_incs['a'].assign(inc=0.0 * q_incs['a']['inc'])}
    fig, ax, summary = pt.plot_rms_profile(zero, levels=[100, 50])
    assert not np.isfinite(ax.lines[0].get_xdata().astype(float)).any()
    assert 'exactly zero' in ax.texts[0].get_text()


def test_plot_rms_profile_default_pressure_range(q_incs):
    # pmin / pmax left at None: all pressure levels of the dataset are used
    fig, ax, summary = pt.plot_rms_profile(q_incs)
    levels = q_incs['a']['pressure'].values
    a = summary[summary['label'] == 'a']
    assert sorted(a['pressure']) == sorted(levels)
    # only pmin given
    fig, ax, summary = pt.plot_rms_profile(q_incs, pmin=50)
    a = summary[summary['label'] == 'a']
    assert sorted(a['pressure']) == sorted(levels[levels >= 50])


