"""Shared pytest setup: example-data paths, session loaders, Agg backend.

Only the files in ``examples/data`` are used (no MARS, no /perm).
"""
# eccodes and cfgrib are imported before anything calls ``ensure_codc``: with
# the eckit libraries preloaded by ``ensure_codc`` first, the process aborts at
# exit ("double free or corruption", rc 134). Importing them is not enough:
# ``codc_ready`` below also opens a GRIB file with cfgrib before it calls
# ``ensure_codc``.
import eccodes
import cfgrib

import os

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
import xarray as xr  # noqa: E402

import plotting_tools as pt  # noqa: E402

#: GRIB libraries that must be loaded (and used once) before ``ensure_codc``.
_GRIB_LIBRARIES = (eccodes, cfgrib)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        os.pardir, 'examples', 'data')
EXPVERS = ('0001', '6112')


def _data_path(name):
    path = os.path.normpath(os.path.join(DATA_DIR, name))
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path}: run examples/make_example_data.py')
    return path


def _open_t_grib(path):
    """T on model levels as a Dataset ``(time, hybrid, latitude, longitude)``."""
    ds = xr.open_dataset(path, engine='cfgrib',
                         backend_kwargs={'indexpath': ''}).load()
    ds = ds.drop_vars([v for v in ('valid_time', 'step') if v in ds.coords])
    return ds.assign_coords(hybrid=ds['hybrid'].astype(int))


@pytest.fixture(scope='session', autouse=True)
def codc_ready():
    """Make ``import codc`` work, after the GRIB libraries have been used."""
    _open_t_grib(_data_path('t_ml_0001.grib')).close()
    pt.ensure_codc()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


@pytest.fixture(scope='session')
def data_dir():
    return os.path.normpath(DATA_DIR)


@pytest.fixture(scope='session')
def t_paths():
    """``{expver: path}`` of the T model-level GRIB files (0001 and 6112)."""
    return {e: _data_path(f't_ml_{e}.grib') for e in EXPVERS}


@pytest.fixture(scope='session')
def rs_path():
    return _data_path('rs_2017.mfb')


@pytest.fixture(scope='session')
def mls_path():
    return _data_path('mls_6231_2006010221_5004.mfb')


@pytest.fixture(scope='session')
def q_paths():
    """``{'4v': path, 'fc': path}`` of the q + lnsp GRIB files (8 levels)."""
    return {k: _data_path(f'q_6231_2006010221_{k}.grib') for k in ('4v', 'fc')}


@pytest.fixture(scope='session')
def l137():
    return pt.load_l137()


@pytest.fixture(scope='session')
def t_datasets(t_paths):
    """``{expver: Dataset}`` with ``t`` on (time, hybrid, latitude, longitude)."""
    return {e: _open_t_grib(p) for e, p in t_paths.items()}


@pytest.fixture(scope='session')
def rs_dataset(rs_path):
    """Radiosonde departures, all ``RELIABILITY_ODB_COLUMNS``, varno 2."""
    return pt.odb_to_dataset(rs_path, columns=pt.RELIABILITY_ODB_COLUMNS,
                             varno=2)
