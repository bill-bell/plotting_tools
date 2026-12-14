"""Timeseries plots on the T model-level fields and the radiosonde departures."""
import matplotlib.pyplot as plt
import numpy as np
import pytest

import plotting_tools as pt

N_REGIONS = 4


def _quadmesh_count(ax):
    return sum(type(c).__name__ == 'QuadMesh' for c in ax.collections)


@pytest.fixture(scope='module')
def rs_pair(rs_dataset):
    """Two radiosonde 'experiments': all observations and every second one."""
    return {'rs': rs_dataset, 'half': rs_dataset.isel(obs=slice(None, None, 2))}


@pytest.fixture(scope='module')
def region_means(t_datasets):
    """Global-mean T as datasets of dims (time, hybrid)."""
    return {k: pt.area_mean(d, 't', -90, 90).to_dataset()
            for k, d in t_datasets.items()}


def test_old_timeseries_names_are_gone():
    for name in ('plot_ml_timeseries', 'plot_pl_timeseries',
                 'plot_pressure_range_timeseries'):
        assert not hasattr(pt, name)


# ------------------------------------------- plot_level_timeseries, ytype='ml'
def test_plot_level_timeseries_ml_with_diff(t_datasets):
    fig, axes = pt.plot_level_timeseries(t_datasets, var='t', ytype='ml',
                                         diff=True)
    assert isinstance(fig, plt.Figure)
    assert axes.shape == (3, N_REGIONS)                   # 2 datasets + diff row
    assert all(_quadmesh_count(ax) == 1 for ax in axes[:, 0])
    assert 'NH' in axes[0, 1].get_title()


def test_plot_level_timeseries_ml_without_diff_and_regions(t_datasets):
    fig, axes = pt.plot_level_timeseries(t_datasets, var='t', diff=False)
    assert isinstance(fig, plt.Figure) and axes.shape == (2, N_REGIONS)
    fig, axes = pt.plot_level_timeseries(t_datasets, var='t', diff=False,
                                         regions=[('NH', 23.5, 90)])
    assert axes.shape == (2, 1)


def test_plot_level_timeseries_ml_is_the_default_and_var_defaults_to_t(
        t_datasets):
    _, _, explicit = pt.plot_level_timeseries(
        t_datasets, var='t', ytype='ml', diff=False, return_data=True)
    _, _, default = pt.plot_level_timeseries(
        t_datasets, diff=False, return_data=True)
    for label in explicit:
        assert explicit[label]['Global'].equals(default[label]['Global'])


def test_plot_level_timeseries_ml_options(t_datasets):
    fig, axes, data = pt.plot_level_timeseries(
        t_datasets, var='t', diff=True, level_range=(10, 40), time_freq='2D',
        vlines={'join': '1996-06-02'}, return_data=True, title='T')
    assert isinstance(fig, plt.Figure) and fig._suptitle.get_text() == 'T'
    assert list(data) == ['0001', '6112', '0001-6112']
    for per_region in data.values():
        assert list(per_region) == ['Global', 'NH', 'SH', 'Tropics']
        assert per_region['Global'].dims == ('time', 'hybrid')
        assert per_region['Global'].shape == (2, 31)      # 2-day bins, levels 10-40
    diff = data['0001-6112']['Global']
    assert np.allclose(diff.values, data['0001']['Global'].values
                       - data['6112']['Global'].values, equal_nan=True)
    assert diff['hybrid'].values.min() == 10 and diff['hybrid'].max() == 40


def test_plot_level_timeseries_ml_needs_two_datasets_for_diff(t_datasets):
    with pytest.raises(ValueError, match='two datasets'):
        pt.plot_level_timeseries({'0001': t_datasets['0001']}, var='t',
                                 ytype='ml', diff=True)


# ------------------------------------------- plot_level_timeseries, ytype='pl'
def test_plot_level_timeseries_pl_with_diff(rs_pair):
    fig, axes = pt.plot_level_timeseries(rs_pair, var='fg_depar', ytype='pl',
                                         pressure_bins='l137', diff=True)
    assert isinstance(fig, plt.Figure)
    assert axes.shape == (3, N_REGIONS)
    assert all(_quadmesh_count(ax) == 1 for ax in axes[:, 0])


def test_plot_level_timeseries_pl_without_diff(rs_pair):
    fig, axes = pt.plot_level_timeseries(
        {'rs': rs_pair['rs']}, var='obsvalue', ytype='pl', stat='rms',
        pressure_bins='l137', diff=False, min_count=2,
        regions=[('Tropics', -23.5, 23.5)], level_range=(1, 137))
    assert isinstance(fig, plt.Figure) and axes.shape == (1, 1)
    assert _quadmesh_count(axes[0, 0]) == 1
    assert axes[0, 0].get_ylabel().startswith('rs')
    assert 'rms obsvalue' in fig.axes[-1].get_ylabel()    # default colorbar label


def test_plot_level_timeseries_pl_data_and_default_var(rs_pair):
    _, _, data = pt.plot_level_timeseries(
        rs_pair, ytype='pl', pressure_bins='l137', diff=True,
        regions=[('Global', -90, 90)], return_data=True)
    assert list(data) == ['rs', 'half', 'rs-half']
    da = data['rs']['Global']
    assert da.dims == ('time', 'model_level') and da.name == 'fg_depar'
    assert 'pressure' in da.coords                       # kept next to the level
    assert np.allclose(data['rs-half']['Global'].values,
                       (data['rs']['Global'] - data['half']['Global']).values,
                       equal_nan=True)


# ----------------------------------------- level_range selects model levels
def test_plot_level_timeseries_pl_level_range_selects_levels(rs_pair):
    kw = dict(ytype='pl', pressure_bins='l137', diff=True,
              regions=[('Global', -90, 90)], return_data=True)
    _, _, full = pt.plot_level_timeseries(rs_pair, **kw)
    _, _, sel = pt.plot_level_timeseries(rs_pair, level_range=(30, 100), **kw)
    lev_full = full['rs']['Global']['model_level'].values
    for name, per_region in sel.items():
        lev = per_region['Global']['model_level'].values
        assert lev.size and lev.min() >= 30 and lev.max() <= 100
        assert np.array_equal(lev, lev_full[(lev_full >= 30)
                                            & (lev_full <= 100)])
        assert np.array_equal(per_region['Global'].values,
                              full[name]['Global'].sel(model_level=lev).values,
                              equal_nan=True)
    assert lev_full.min() < 30 or lev_full.max() > 100   # a real restriction


def test_plot_level_timeseries_level_range_selecting_nothing(t_datasets,
                                                            rs_pair):
    with pytest.raises(ValueError, match='selects no model levels'):
        pt.plot_level_timeseries(t_datasets, var='t', level_range=(500, 600))
    with pytest.raises(ValueError, match='selects no model levels'):
        pt.plot_level_timeseries(rs_pair, ytype='pl', pressure_bins='l137',
                                 level_range=(500, 600))


# ----------------------------------------------------------- argument errors
@pytest.mark.parametrize('kwargs', [
    {'stat': 'rms'}, {'pressure_dim': 'p'}, {'lat_var': 'lat'},
    {'pressure_bins': 'l137'}, {'min_count': 3}, {'cbar_label': 'x'}])
def test_plot_level_timeseries_pl_only_arguments_fail_with_ml(t_datasets,
                                                              kwargs):
    name = next(iter(kwargs))
    with pytest.raises(ValueError, match=name) as err:
        pt.plot_level_timeseries(t_datasets, var='t', ytype='ml', **kwargs)
    assert "ytype='pl'" in str(err.value)


def test_plot_level_timeseries_unknown_ytype(t_datasets):
    with pytest.raises(ValueError, match='ytype'):
        pt.plot_level_timeseries(t_datasets, var='t', ytype='hl')
    with pytest.raises(ValueError, match='ytype'):
        pt.plot_level_range_timeseries(t_datasets, ranges=[(1, 2)],
                                       ytype='hl')


# ------------------------------------------ region lines and range means
def test_plot_region_level_timeseries(t_datasets):
    fig, axes = pt.plot_region_level_timeseries(t_datasets, var='t',
                                                pressures=[100, 10], diff=True)
    assert isinstance(fig, plt.Figure)
    assert axes.shape == (4, N_REGIONS)           # (2 levels x (line + diff)) rows
    assert len(axes[0, 0].lines) >= 2             # one line per dataset
    fig, axes = pt.plot_region_level_timeseries(t_datasets, var='t', levels=[30, 60],
                                                regions=[('Global', -90, 90)])
    assert axes.shape == (2, 1)
    with pytest.raises(ValueError):
        pt.plot_region_level_timeseries(t_datasets, var='t')       # no levels


def test_plot_region_level_timeseries_diff_pair_and_resample(t_datasets):
    fig, axes, data = pt.plot_region_level_timeseries(
        t_datasets, var='t', levels=[30], regions=[('Global', -90, 90)],
        diff=True, diff_pair=('6112', '0001'), time_freq='2D',
        return_data=True)
    series = data['Global'][30]
    assert list(series) == ['0001', '6112', '6112-0001']
    assert series['0001'].shape == (2,)                   # 2-day bins
    assert np.allclose(series['6112-0001'].values,
                       (series['6112'] - series['0001']).values)
    with pytest.raises(ValueError, match='two datasets'):
        pt.plot_region_level_timeseries({'0001': t_datasets['0001']}, var='t',
                                        levels=[30], diff=True)
    with pytest.raises(KeyError, match='nope'):
        pt.plot_region_level_timeseries(t_datasets, var='t', levels=[30],
                                        diff=True, diff_pair=('0001', 'nope'))
    with pytest.raises(ValueError, match='one pair'):
        pt.plot_region_level_timeseries(
            t_datasets, var='t', levels=[30], diff=True,
            diff_pair=[('0001', '6112'), ('6112', '0001')])


# ------------------------------------------------ range means, both ytypes
def test_plot_level_range_timeseries_ml(region_means):
    fig, axes = pt.plot_level_range_timeseries(
        region_means, var='t', ytype='ml', ranges=[(1, 10), (10, 30)],
        zero_line=True)
    assert isinstance(fig, plt.Figure) and len(axes) == 2
    assert all(len(ax.lines) >= 2 for ax in axes)
    assert 'hybrid' in axes[0].get_title()
    fig, axes, data = pt.plot_level_range_timeseries(
        region_means, ranges=[(30, 64)], return_data=True)      # var, ytype default
    assert list(data[0]) == ['0001', '6112'] and data[0]['0001'].shape == (4,)


def test_plot_level_range_timeseries_pl(rs_pair):
    fig, axes = pt.plot_level_range_timeseries(
        rs_pair, var='fg_depar', ytype='pl', ranges=[(100, 300), (300, 1100)])
    assert isinstance(fig, plt.Figure) and len(axes) == 2
    assert all('pressure' in ax.get_title() for ax in axes)
    assert all(len(ax.lines) == 2 for ax in axes)
    # var defaults to fg_depar for 'pl'
    _, _, default = pt.plot_level_range_timeseries(
        rs_pair, ytype='pl', ranges=[(100, 300)], return_data=True)
    _, _, explicit = pt.plot_level_range_timeseries(
        rs_pair, var='fg_depar', ytype='pl', ranges=[(100, 300)],
        return_data=True)
    assert default[0]['rs'].equals(explicit[0]['rs'])
