"""Named latitude-band region sets and area means of gridded fields.

A region is a tuple ``(name, lat_min, lat_max)``; the sets are lists of them::

    import plotting_tools as pt
    pt.list_region_sets()               # names and descriptions
    regions = pt.get_regions('standard')  # a copy, safe to modify
"""

import copy

import numpy as np
import pandas as pd

__all__ = [
    'REGION_SETS',
    'get_regions',
    'list_region_sets',
    'DEFAULT_REGIONS',
    'area_mean',
    'compute_region_means',
    'DEFAULT_RELIABILITY_REGIONS',
]


def _lat_bands(bands):
    """Regions named ``'<lo> to <hi>'`` (degrees) from ``(lo, hi)`` pairs."""
    return [('%g\N{DEGREE SIGN} to %g\N{DEGREE SIGN}' % (lo, hi), lo, hi)
            for lo, hi in bands]


_STANDARD = [
    ('Global', -90, 90),
    ('NH', 23.5, 90),
    ('SH', -90, -23.5),
    ('Tropics', -23.5, 23.5),
]

#: Named region sets, ``name: (description, regions)``.
REGION_SETS = {
    'standard': (
        'Global, northern / southern extratropics (poleward of 23.5 degrees) '
        'and tropics.',
        _STANDARD),
    # No global column: extratropical and tropical spread behave too
    # differently, so the reliability diagrams use the standard bands only.
    'reliability': (
        "The 'standard' set without Global: NH, SH, Tropics (reliability "
        "diagrams).",
        [r for r in _STANDARD if r[0] != 'Global']),
    'extratropics': (
        "The 'standard' NH and SH bands.",
        [r for r in _STANDARD if r[0] in ('NH', 'SH')]),
    'nn_historical': (
        "The 'standard' set plus the polar caps, 90-60S and 60-90N.",
        _STANDARD + [('SH pole (90-60S)', -90, -60),
                     ('NH pole (60-90N)', 60, 90)]),
    'uars_bands': (
        'Five latitude bands of the UARS MLS comparisons, 80S to 80N.',
        _lat_bands([(-80, -60), (-60, -30), (-30, 30), (30, 60), (60, 80)])),
    'lat_bands': (
        'Five latitude bands, 90S to 90N, bounded at 60 and 30 degrees.',
        _lat_bands([(-90, -60), (-60, -30), (-30, 30), (30, 60), (60, 90)])),
}


def get_regions(name='standard'):
    """A named set of regions, as a new list of ``(name, lat_min, lat_max)``.

    Parameters
    ----------
    name : str
        A key of :data:`REGION_SETS`; see :func:`list_region_sets`.
    """
    try:
        regions = REGION_SETS[name][1]
    except KeyError:
        raise KeyError('unknown region set %r, valid names: %s'
                       % (name, ', '.join(sorted(REGION_SETS)))) from None
    return copy.deepcopy(regions)


def list_region_sets():
    """The named region sets as a :class:`pandas.DataFrame`.

    One row per set (index ``name``) with the columns ``regions`` (the region
    names, comma separated), ``n`` and ``description``.
    """
    rows = [{'name': name, 'regions': ', '.join(r[0] for r in regions),
             'n': len(regions), 'description': description}
            for name, (description, regions) in REGION_SETS.items()]
    return pd.DataFrame(rows).set_index('name')


# Module constants that refer to the named sets.
DEFAULT_REGIONS = get_regions('standard')


def area_mean(ds, var, lat_min, lat_max):
    """cos(lat)-weighted area mean over a latitude band.

    Handles both regular grids with separate ``latitude``/``longitude``
    dimensions and flattened grids with a single ``values`` dimension along
    which ``latitude`` varies. Returns an :class:`xarray.DataArray` with dims
    ``(time, hybrid)`` (coordinates preserved), so downstream differences
    auto-align on matching dates.
    """
    da = ds[var]
    lat = ds['latitude']
    mask = (lat >= lat_min) & (lat <= lat_max)
    weights = np.cos(np.radians(lat))

    # Reduce over the horizontal dimensions, keeping (time, hybrid).
    reduce_dims = [d for d in da.dims if d not in ('time', 'hybrid')]
    return da.where(mask).weighted(weights).mean(dim=reduce_dims)


def compute_region_means(datasets, var, regions=None):
    """Compute area means per dataset and region.

    ``datasets`` is a dict ``{label: xr.Dataset}`` (order preserved). Returns
    ``means[label][region_name]`` with arrays of shape ``(time, hybrid)``.
    """
    if regions is None:
        regions = DEFAULT_REGIONS
    means = {}
    for label, ds in datasets.items():
        means[label] = {}
        for rname, lat_min, lat_max in regions:
            means[label][rname] = area_mean(ds, var, lat_min, lat_max)
    return means


#: Latitude bands used by default for the reliability diagrams (no global
#: column: extratropical and tropical spread behave too differently).
DEFAULT_RELIABILITY_REGIONS = get_regions('reliability')
