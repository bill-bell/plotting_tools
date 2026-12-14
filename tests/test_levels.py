"""Level tables, regions, interpolation helpers and axes helpers."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes._secondary_axes import SecondaryAxis

import plotting_tools as pt


# ---------------------------------------------------------------- levels
def test_load_l137(l137):
    assert len(l137) == 137
    assert {'ml', 'pf', 'ph', 'geom_alt_km'} <= set(l137.columns)
    assert l137['ml'].tolist() == list(range(1, 138))
    assert np.all(np.diff(l137['pf'].values) > 0)       # pressure grows downwards
    assert np.all(np.diff(l137['ph'].values) > 0)


def test_default_l137_csv_is_in_definitions():
    assert os.path.isfile(pt.DEFAULT_L137_CSV)
    assert os.path.basename(os.path.dirname(pt.DEFAULT_L137_CSV)) == 'definitions'
    assert os.path.basename(pt.DEFAULT_L137_CSV) == 'L137_def.csv'


def test_l137_bins(l137):
    edges, centres = pt.l137_bins()
    assert edges.shape == (138,) and centres.shape == (137,)
    assert edges[0] == 0.0
    assert np.allclose(centres, l137['pf'].values)
    assert np.all(np.diff(edges) > 0)
    assert np.all((centres > edges[:-1]) & (centres < edges[1:]))


def test_tick_and_layer_sets():
    for name in ('DEFAULT_PRESSURE_TICKS', 'DEFAULT_HEIGHT_TICKS',
                 'DEFAULT_LEVEL_TICKS'):
        ticks = getattr(pt, name)
        assert len(ticks) > 2 and list(ticks) == sorted(ticks)
    layers = pt.DEFAULT_RELIABILITY_LAYERS
    assert all(lo < hi for lo, hi in layers)
    assert all(a[1] == b[0] for a, b in zip(layers[:-1], layers[1:]))


def test_get_levels_returns_a_copy():
    levels = pt.get_levels('q_increment')
    assert levels == [200, 100, 70, 50, 30, 10]
    levels.append(1)
    levels[0] = -1
    assert pt.get_levels('q_increment') == [200, 100, 70, 50, 30, 10]
    layers = pt.get_levels('reliability_layers')
    assert layers == pt.DEFAULT_RELIABILITY_LAYERS
    layers.clear()
    assert len(pt.get_levels('reliability_layers')) == 7


def test_get_levels_unknown_name_lists_valid_names():
    with pytest.raises(KeyError) as err:
        pt.get_levels('no_such_set')
    msg = str(err.value)
    assert 'no_such_set' in msg and 'q_increment' in msg and 'uars_levels' in msg


def test_named_sets_match_the_defaults():
    assert pt.N_LEVELS == 137
    assert pt.get_levels('default_pressure_ticks') == pt.DEFAULT_PRESSURE_TICKS
    assert pt.get_levels('default_height_ticks') == pt.DEFAULT_HEIGHT_TICKS
    assert pt.get_levels('default_level_ticks') == pt.DEFAULT_LEVEL_TICKS
    assert pt.get_levels('mls_pressure_ticks') == [
        0.1, 0.3, 1, 3, 10, 30, 50, 70, 100, 200] == list(pt.MLS_PRESSURE_TICKS)
    assert pt.get_levels('q_increment_pressure_ticks') == [
        1, 2, 5, 10, 30, 50, 70, 100, 200]
    assert pt.get_levels('q_increment_short') == [100, 50, 30, 10]
    assert pt.get_levels('timeseries_pressures') == [1, 5, 10, 50, 100]
    assert pt.get_levels('stratosphere_pressures') == [
        0.01, 0.1, 0.3, 1, 3, 10, 30, 100]
    assert pt.get_levels('all_model_levels') == list(range(1, 138))
    uars = np.array(pt.get_levels('uars_levels'))
    assert np.allclose(uars, 1000 * 10 ** (-np.arange(6, 18) / 6))
    assert uars[0] == pytest.approx(100.0) and uars[-1] == pytest.approx(1.4678, abs=1e-4)


def test_list_level_sets():
    table = pt.list_level_sets()
    assert table.index.name == 'name'
    assert list(table.columns) == ['kind', 'unit', 'n', 'description']
    assert set(table.index) == set(pt.LEVEL_SETS)
    assert all(table['description'].str.len() > 10)
    for name, row in table.iterrows():
        assert row['n'] == len(pt.get_levels(name))
    assert table.loc['reliability_layers', 'kind'] == 'pressure_layers'
    assert table.loc['q_increment', 'unit'] == 'hPa'


# --------------------------------------------------------------- regions
def test_get_regions():
    standard = pt.get_regions()
    assert standard == pt.get_regions('standard') == pt.DEFAULT_REGIONS
    standard.append(('x', 0, 1))
    standard[0] = None
    assert pt.get_regions('standard')[0] == ('Global', -90, 90)
    rel = pt.get_regions('reliability')
    assert rel == pt.DEFAULT_RELIABILITY_REGIONS
    assert rel == [r for r in pt.get_regions('standard') if r[0] != 'Global']
    hist = pt.get_regions('nn_historical')
    assert [r[0] for r in hist] == ['Global', 'NH', 'SH', 'Tropics',
                                    'SH pole (90-60S)', 'NH pole (60-90N)']
    assert hist[-2:] == [('SH pole (90-60S)', -90, -60), ('NH pole (60-90N)', 60, 90)]
    uars = pt.get_regions('uars_bands')
    assert [(lo, hi) for _, lo, hi in uars] == [
        (-80, -60), (-60, -30), (-30, 30), (30, 60), (60, 80)]
    assert uars[0][0] == '-80\N{DEGREE SIGN} to -60\N{DEGREE SIGN}'
    for name in pt.REGION_SETS:
        assert all(lo < hi for _, lo, hi in pt.get_regions(name))


def test_get_regions_unknown_name_lists_valid_names():
    with pytest.raises(KeyError) as err:
        pt.get_regions('nope')
    assert 'nope' in str(err.value) and 'standard' in str(err.value)


def test_list_region_sets():
    table = pt.list_region_sets()
    assert set(table.index) == set(pt.REGION_SETS)
    assert table.loc['standard', 'regions'] == 'Global, NH, SH, Tropics'
    assert table.loc['standard', 'n'] == 4
    assert all(table['description'].str.len() > 10)


def test_default_regions():
    names = [r[0] for r in pt.DEFAULT_REGIONS]
    assert names == ['Global', 'NH', 'SH', 'Tropics']
    assert all(lo < hi for _, lo, hi in pt.DEFAULT_REGIONS)
    assert [r[0] for r in pt.DEFAULT_RELIABILITY_REGIONS] == ['NH', 'SH', 'Tropics']


def test_area_mean(t_datasets):
    ds = t_datasets['0001']
    m = pt.area_mean(ds, 't', -90, 90)
    assert m.dims == ('time', 'hybrid')
    assert m.shape == (4, 64)
    assert np.isfinite(m.values).all()
    # a constant field has that constant as its (cos-lat weighted) mean
    const = ds.assign(t=ds['t'] * 0 + 280.0)
    assert np.allclose(pt.area_mean(const, 't', 23.5, 90).values, 280.0)
    # the warmest levels are not at the model top
    assert m.isel(time=0).argmax('hybrid') > 5


def test_compute_region_means(t_datasets):
    means = pt.compute_region_means(t_datasets, 't')
    assert list(means) == ['0001', '6112']
    for per_region in means.values():
        assert list(per_region) == ['Global', 'NH', 'SH', 'Tropics']
        for da in per_region.values():
            assert da.dims == ('time', 'hybrid') and da.shape == (4, 64)
    one = pt.compute_region_means(t_datasets, 't', regions=[('NH', 23.5, 90)])
    assert list(one['0001']) == ['NH']


# --------------------------------------------------------- interpolation
def test_ml_pressure_conversion(l137):
    p = pt.ml_to_pressure(np.array([30.0, 60.0]))
    assert p == pytest.approx([10.9703, 98.4164], rel=1e-4)
    assert pt.pressure_to_ml(np.array([10.0, 100.0])) == pytest.approx(
        [29.1657, 60.3047], rel=1e-4)
    levels = np.array([5.0, 40.0, 100.5])
    assert pt.pressure_to_ml(pt.ml_to_pressure(levels)) == pytest.approx(levels)
    # at a full level the table value comes back exactly
    assert pt.ml_to_pressure(np.array([61.0]), l137=l137)[0] == pytest.approx(
        l137.loc[l137['ml'] == 61, 'pf'].iloc[0])


def test_bin_pressure():
    edges = np.array([100.0, 300.0, 600.0, 1000.0])
    centres = np.array([200.0, 450.0, 800.0])
    p = np.array([50.0, 150.0, 599.0, 1020.0])
    assert pt.bin_pressure(p, edges, centres).tolist() == [200.0, 200.0, 450.0, 800.0]
    out = pt.bin_pressure(p, edges, centres, clip=False)
    assert np.isnan(out[0]) and np.isnan(out[3])
    assert out[1:3].tolist() == [200.0, 450.0]


def _q_pv(path):
    import eccodes
    with open(path, 'rb') as fh:
        handle = eccodes.codes_grib_new_from_file(fh)
        try:
            return eccodes.codes_get_array(handle, 'pv')
        finally:
            eccodes.codes_release(handle)


def test_l137_pressure_levels(q_paths):
    pv = _q_pv(q_paths['4v'])
    assert pv.size == 276                      # 138 half levels, A then B
    levels = pt.l137_pressure_levels(pv)
    assert levels.ndim == 1 and levels.size > 20
    assert np.all(np.diff(levels) > 0)         # ascending, no duplicates
    assert levels[0] >= 0.5 and levels[-1] <= 250.0
    assert {10.0, 30.0, 50.0, 100.0, 200.0} <= set(levels.tolist())
    # the default extra levels are the named set 'q_increment'
    same = pt.l137_pressure_levels(pv, extra=pt.get_levels('q_increment'))
    assert np.array_equal(levels, same)
    own = pt.l137_pressure_levels(pv, p_min=1, p_max=100, extra=[5])
    assert own[0] >= 1 and own[-1] <= 100 and 5.0 in own


# ------------------------------------------------------------ axes helpers
def _level_axes():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [1, 137])
    ax.set_ylim(137, 1)
    return fig, ax


def test_secondary_axes():
    for func in (pt.add_secondary_pl, pt.add_secondary_hl, pt.add_secondary_ml):
        _, ax = _level_axes()
        sec = func(ax)
        assert isinstance(sec, SecondaryAxis)
        assert sec.get_ylabel() != ''


def test_secondary_axes_with_given_table(l137):
    fig, ax = _level_axes()
    sec = pt.add_secondary_pl(ax, l137=l137, pressure_ticks=[1, 10, 100])
    assert isinstance(sec, SecondaryAxis)
    fig.canvas.draw()
    assert [t.get_text() for t in sec.yaxis.get_ticklabels() if t.get_text()] \
        == ['1', '10', '100']


def test_set_primary_pl():
    fig, ax = _level_axes()
    label = pt.set_primary_pl(ax, pressure_ticks=[1, 10, 100])
    assert label == 'Pressure [hPa]'
    fig.canvas.draw()
    assert [t.get_text() for t in ax.get_yticklabels() if t.get_text()] \
        == ['1', '10', '100']
    assert isinstance(pt.add_secondary_ml(ax), SecondaryAxis)
