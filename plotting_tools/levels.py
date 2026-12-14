"""L137 model-level table, and named sets of pressure levels, ticks and layers.

Level definitions used by more than one function live here, in named sets, so
a script can reuse them instead of hard-coding the numbers::

    import plotting_tools as pt
    pt.list_level_sets()                  # names, kinds and descriptions
    levels = pt.get_levels('q_increment') # a copy: [200, 100, 70, 50, 30, 10]
"""

import copy
import os

import numpy as np
import pandas as pd

__all__ = [
    'N_LEVELS',
    'DEFAULT_L137_CSV',
    'DEFAULT_PRESSURE_TICKS',
    'DEFAULT_HEIGHT_TICKS',
    'DEFAULT_LEVEL_TICKS',
    'MLS_PRESSURE_TICKS',
    'DEFAULT_RELIABILITY_LAYERS',
    'LEVEL_SETS',
    'get_levels',
    'list_level_sets',
    'load_l137',
    'l137_bins',
    'l137_pressure_levels',
]


#: Number of model levels of the L137 vertical grid.
N_LEVELS = 137

# ``definitions/L137_def.csv`` at the repository root.
DEFAULT_L137_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'definitions', 'L137_def.csv')


#
# Named sets. Each entry is ``name: (kind, unit, description, values)``;
# ``kind`` says what the numbers are:
#
#   pressure_levels   pressures to evaluate or plot at
#   pressure_ticks    labelled tick positions of a pressure axis
#   height_ticks      labelled tick positions of a height axis
#   model_level_ticks labelled tick positions of a model-level axis
#   model_levels      model levels (1..N_LEVELS)
#   pressure_layers   (p_top, p_bottom) pairs
#
# A given instrument or plot may use a given set; the sets are only names for
# numbers that would otherwise be repeated.
#
LEVEL_SETS = {
    'default_pressure_ticks': (
        'pressure_ticks', 'hPa',
        'Default ticks of a pressure axis, 0.01 to 1000 hPa (decades).',
        [0.01, 0.1, 1, 10, 100, 1000]),
    'default_height_ticks': (
        'height_ticks', 'km',
        'Default ticks of a geometric-height axis, 0 to 70 km.',
        [0, 1, 2, 5, 10, 20, 30, 50, 70]),
    'default_level_ticks': (
        'model_level_ticks', 'model level',
        'Default ticks of a model-level axis, 1 to 137.',
        [1, 20, 40, 60, 80, 100, 120, 137]),
    'all_model_levels': (
        'model_levels', 'model level',
        'Every model level, 1 to N_LEVELS.',
        list(range(1, N_LEVELS + 1))),
    'mls_pressure_ticks': (
        'pressure_ticks', 'hPa',
        'Ticks of the log-pressure axes of the MLS figures, 0.1 to 200 hPa.',
        [0.1, 0.3, 1, 3, 10, 30, 50, 70, 100, 200]),
    'q_increment_pressure_ticks': (
        'pressure_ticks', 'hPa',
        'Ticks of the log-pressure axes of the humidity increment figures, '
        '1 to 200 hPa.',
        [1, 2, 5, 10, 30, 50, 70, 100, 200]),
    'stratosphere_pressure_ticks': (
        'pressure_ticks', 'hPa',
        'Ticks of a stratosphere / mesosphere axis, 0.01 to 100 hPa.',
        [0.01, 0.1, 0.3, 1, 3, 10, 30, 100]),
    'lower_stratosphere_pressure_ticks': (
        'pressure_ticks', 'hPa',
        'Ticks of a profile axis from 1 to 100 hPa.',
        [1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100]),
    'profile_pressure_ticks': (
        'pressure_ticks', 'hPa',
        'Ticks of a profile axis from 1 to 1000 hPa.',
        [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]),
    'q_increment': (
        'pressure_levels', 'hPa',
        'Levels of the humidity increment maps and summary, stratosphere '
        '200 to 10 hPa.',
        [200, 100, 70, 50, 30, 10]),
    'q_increment_short': (
        'pressure_levels', 'hPa',
        'Short list of stratospheric humidity increment levels, 100 to 10 hPa.',
        [100, 50, 30, 10]),
    'q_increment_maps': (
        'pressure_levels', 'hPa',
        'Levels of the humidity increment maps, 100 to 30 hPa.',
        [100, 50, 30]),
    'timeseries_pressures': (
        'pressure_levels', 'hPa',
        'Pressures of the region-mean timeseries, 1 to 100 hPa.',
        [1, 5, 10, 50, 100]),
    'stratosphere_pressures': (
        'pressure_levels', 'hPa',
        'Pressures covering the stratosphere and mesosphere, 0.01 to 100 hPa '
        '(half decades).',
        [0.01, 0.1, 0.3, 1, 3, 10, 30, 100]),
    'uars_levels': (
        'pressure_levels', 'hPa',
        'The UARS MLS grid, 1000 * 10 ** (-i / 6) for i = 6 ... 17 '
        '(100 to 1.47 hPa).',
        [float(p) for p in 1000 * 10 ** (-np.arange(6, 18) / 6)]),
    'uars_summary': (
        'pressure_levels', 'hPa',
        'Pressures of the UARS MLS summary tables.',
        [10, 3, 1]),
    'uars_pressure_ticks': (
        'pressure_ticks', 'hPa',
        'Ticks of the UARS MLS band plots, 100 to 0.5 hPa.',
        [100, 50, 30, 10, 3, 1, 0.5]),
    'reliability_layers': (
        'pressure_layers', 'hPa',
        'Pressure layers (p_top, p_bottom) of the reliability diagrams.',
        [(0, 3), (3, 30), (30, 100), (100, 300), (300, 600), (600, 900),
         (900, 1030)]),
}


def get_levels(name):
    """A named set of levels, ticks or layers, as a new list.

    Parameters
    ----------
    name : str
        A key of :data:`LEVEL_SETS`; see :func:`list_level_sets`.

    Returns
    -------
    list
        A copy: changing it leaves the set untouched. Layers are a list of
        ``(p_top, p_bottom)`` tuples, the others a list of numbers in the unit
        given by :func:`list_level_sets`.
    """
    try:
        values = LEVEL_SETS[name][3]
    except KeyError:
        raise KeyError('unknown level set %r, valid names: %s'
                       % (name, ', '.join(sorted(LEVEL_SETS)))) from None
    return copy.deepcopy(values)


def list_level_sets():
    """The named level sets as a :class:`pandas.DataFrame`.

    One row per set (index ``name``) with the columns ``kind`` (pressure levels,
    ticks of an axis, model levels or layers), ``unit``, ``n`` (number of
    values) and ``description``. Get the values with :func:`get_levels`.
    """
    rows = [{'name': name, 'kind': kind, 'unit': unit, 'n': len(values),
             'description': description}
            for name, (kind, unit, description, values) in LEVEL_SETS.items()]
    return pd.DataFrame(rows).set_index('name')


# Module constants that refer to the named sets.
DEFAULT_PRESSURE_TICKS = get_levels('default_pressure_ticks')     # hPa
DEFAULT_HEIGHT_TICKS = get_levels('default_height_ticks')         # km
DEFAULT_LEVEL_TICKS = get_levels('default_level_ticks')           # model level
MLS_PRESSURE_TICKS = get_levels('mls_pressure_ticks')             # hPa
#: Pressure layers [hPa] used by default for the reliability diagrams.
DEFAULT_RELIABILITY_LAYERS = get_levels('reliability_layers')

_L137_CACHE = {}


def load_l137(csv_path=DEFAULT_L137_CSV):
    """Load the L137 level definition table.

    Returns a :class:`pandas.DataFrame` with (at least) the columns
    ``ml`` (model/hybrid level, 1..137), ``ph`` (half-level pressure [hPa]),
    ``pf`` (full-level pressure [hPa]) and ``geom_alt_km`` (geometric altitude
    [km]). The result is cached per ``csv_path`` so repeated calls are cheap.
    """
    if csv_path in _L137_CACHE:
        return _L137_CACHE[csv_path]

    df = pd.read_csv(csv_path, sep=';', skipinitialspace=True)
    df.columns = df.columns.str.strip()

    # Drop the ml=0 half level (contains '-' placeholders) and coerce to float.
    df = df[df['ml'] >= 1].copy()
    df['ph'] = df['ph [hPa]'].astype(float)
    df['pf'] = df['pf [hPa]'].astype(float)
    df['geom_alt_km'] = df['geom. alt. [m]'].astype(float) / 1000.0
    df['geop_alt_km'] = df['geop. alt. [m]'].astype(float) / 1000.0

    _L137_CACHE[csv_path] = df
    return df


def l137_bins(l137=None, pressure_var='pf'):
    """Bin edges/centres of the L137 layers, in hPa.

    Returns ``(edges, centres)`` with 138 edges -- the half-level pressures,
    ``ph``, prefixed by the model top at 0 hPa -- and 137 centres, the
    ``pressure_var`` column (full-level pressure by default). Binning
    observations with these puts one bin on each model level, so the y axis of
    :func:`plot_level_timeseries` becomes the model level exactly rather than an
    interpolated position.
    """
    if l137 is None:
        l137 = load_l137()
    edges = np.concatenate([[0.0], l137['ph'].values])
    return edges, l137[pressure_var].values


def _full_level_pressure(pv, lnsp):
    """Full-level pressure [Pa], shape (137, ...) of ``lnsp`` (``ln(ps/Pa)``).

    Half levels are ``A + B ps`` from the GRIB ``pv`` array (A then B, 138
    values each); the full level is the mean of its two half levels.
    """
    pv = np.asarray(pv, dtype=np.float64)
    n = pv.size // 2
    a, b = pv[:n], pv[n:]
    ps = np.exp(np.asarray(lnsp, dtype=np.float64))
    p_half = a[:, None, None] + b[:, None, None] * ps[None]
    return 0.5 * (p_half[:-1] + p_half[1:])


def l137_pressure_levels(pv, p_min=0.5, p_max=250.0, extra=None, rtol=0.02):
    """Pressure levels [hPa] from the L137 model levels plus some chosen ones.

    The standard-atmosphere (ps = 1013.25 hPa) full-level pressures of the
    L137 model levels between ``p_min`` and ``p_max`` hPa, plus the ``extra``
    levels (model levels within ``rtol`` of one of those are dropped),
    ascending and rounded to 3 decimals.

    Parameters
    ----------
    pv : array
        Hybrid coefficient array of the GRIB files (A then B, 2 * 138 values).
    p_min, p_max : float
        Range [hPa] of the model levels kept; default 0.5 to 250.
    extra : sequence of float, optional
        Levels [hPa] added; default the named set ``'q_increment'``
        (200, 100, 70, 50, 30, 10).
    rtol : float
        Relative distance to an ``extra`` level inside which a model level is
        dropped.

    With the defaults this is the level set of the MLS / humidity increment
    comparisons.
    """
    if extra is None:
        extra = get_levels('q_increment')
    std = _full_level_pressure(pv, np.full((1, 1), np.log(101325.0)))[:, 0, 0] / 100.0
    std = std[(std >= p_min) & (std <= p_max)]
    extra = np.asarray(extra, dtype=float)
    keep = ~np.any(np.isclose(std[:, None], extra[None, :], rtol=rtol), axis=1)
    return np.unique(np.round(np.concatenate([std[keep], extra]), 3))
