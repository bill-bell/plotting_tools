"""GRIB readers: gridded fields as xarray objects, model-level fields with
lnsp and pv, and analysis-minus-first-guess increments on pressure levels.
"""

import json

import numpy as np
import pandas as pd
import xarray as xr

from ..interpolation import _interp_logp
from ..levels import N_LEVELS, get_levels, l137_pressure_levels

__all__ = [
    'grib_to_dataarray',
    'grib_ml_to_dataset',
    'read_ml_fields',
    'INCREMENT_METHODS',
    'increment_on_pressure',
    'Q_TO_PPMV',
]


def grib_to_dataarray(path, name=None):
    """Read a single-parameter GRIB file on a regular lat/lon (or regular
    Gaussian) grid into a ``DataArray`` with dims
    ``(number, time, latitude, longitude)``.

    ``number`` is the ensemble member; files without a ``number`` key get a
    single member 0. Uses ``earthkit.data`` fieldlists directly (not
    ``to_xarray``, which needs the eckit library). ``time`` is the GRIB valid
    datetime.
    """
    import earthkit.data as ekd
    fl = ekd.from_source('file', path).to_fieldlist()
    geo = fl[0].geography
    lat2d, lon2d = np.asarray(geo.latitudes()), np.asarray(geo.longitudes())
    if lat2d.ndim != 2:
        raise ValueError('grib_to_dataarray needs a regular (2D) lat/lon grid')
    times = np.asarray(pd.to_datetime(fl.metadata('valid_datetime')))
    try:
        numbers = np.asarray(fl.metadata('number'), dtype=int)
    except KeyError:
        numbers = np.zeros(len(fl), dtype=int)
    ut, un = np.unique(times), np.unique(numbers)
    data = np.full((len(un), len(ut)) + lat2d.shape, np.nan, dtype=np.float32)
    vals = fl.to_numpy()
    data[np.searchsorted(un, numbers), np.searchsorted(ut, times)] = vals
    return xr.DataArray(
        data,
        dims=('number', 'time', 'latitude', 'longitude'),
        coords={'number': un, 'time': ut,
                'latitude': lat2d[:, 0], 'longitude': lon2d[0, :]},
        name=name or fl[0].metadata('shortName'),
        attrs={'units': fl[0].metadata('units'), 'long_name': fl[0].metadata('name')},
    )


def grib_ml_to_dataset(path, number=0):
    """Read a model-level GRIB file (regular lat/lon or Gaussian grid) into a
    ``Dataset`` that :func:`plot_level_timeseries` accepts: one variable named
    after the GRIB ``shortName`` with dims ``(time, hybrid, latitude,
    longitude)``.

    ``number`` selects the ensemble member (default 0); files without a
    ``number`` key are taken as they are. Uses ``earthkit.data`` fieldlists
    directly (``to_xarray`` needs the eckit library).
    """
    import earthkit.data as ekd
    fl = ekd.from_source('file', path).to_fieldlist()
    try:
        nums = np.asarray(fl.metadata('number'), dtype=int)
        fl = fl[np.flatnonzero(nums == number).tolist()]
        if len(fl) == 0:
            raise KeyError(f'member {number} not in {path}')
    except KeyError as e:
        if 'member' in str(e):
            raise
    geo = fl[0].geography
    lat2d, lon2d = np.asarray(geo.latitudes()), np.asarray(geo.longitudes())
    times = np.asarray(pd.to_datetime(fl.metadata('valid_datetime')))
    levels = np.asarray(fl.metadata('level'), dtype=int)
    ut, ul = np.unique(times), np.unique(levels)
    data = np.full((len(ut), len(ul)) + lat2d.shape, np.nan, dtype=np.float32)
    data[np.searchsorted(ut, times), np.searchsorted(ul, levels)] = fl.to_numpy()
    name = fl[0].metadata('shortName')
    return xr.Dataset(
        {name: (('time', 'hybrid', 'latitude', 'longitude'), data,
                {'units': fl[0].metadata('units')})},
        coords={'time': ut, 'hybrid': ul,
                'latitude': lat2d[:, 0], 'longitude': lon2d[0, :]})


_REGULAR_GRIDS = ('regular_ll', 'regular_gg')


def _is_lnsp(spec):
    return spec == 'lnsp' or (not isinstance(spec, str) and spec == 152)


def read_ml_fields(path, params=('q',), with_lnsp=True, levels=None,
                   dtype=np.float64):
    """Read fields on model levels, with the surface pressure and the ``pv``.

    One GRIB file holding one time/step/member of any number of parameters on
    hybrid model levels (and, usually, ``lnsp`` on level 1), on a regular
    lat/lon or regular Gaussian grid (scanned west to east). The files of :func:`increment_on_pressure` are of this kind.
    The model levels present may be any subset of the vertical grid, but every
    parameter must have the same ones. Read with ``eccodes``.

    Parameters
    ----------
    path : str
        GRIB file.
    params : sequence of str or int
        ``shortName`` (``'q'``, ``'t'``, ...) or ``paramId`` (133, 130, ...)
        of the parameters to read; a single one may be given on its own.
    with_lnsp : bool
        Also read ``lnsp`` (``ln(ps / Pa)``, ``paramId`` 152) into the variable
        ``lnsp``; it is needed to get the pressure of the model levels.
        Raises an error if the file has none.
    levels : sequence of int, optional
        Model levels to read; default every level present. All of them have to
        be in the file.
    dtype : numpy dtype
        Dtype of the arrays; ``float64`` as the GRIB library delivers them.

    Returns
    -------
    xarray.Dataset with one variable per parameter, named after its
    ``shortName``, on ``(hybrid, latitude, longitude)`` (``hybrid`` = the model
    levels present, ascending; the first is the top of the atmosphere) and
    ``lnsp`` on ``(latitude, longitude)``. ``latitude`` is ascending (the
    fields are flipped if the file is north to south). The variables carry the
    ``units`` and ``long_name`` of the GRIB messages. ``ds.attrs['pv']`` is the
    ``pv`` array of the vertical coordinate (the hybrid ``A`` [Pa] of all half
    levels, then all ``B``; 2 * (number of model levels of the vertical grid +
    1) values; empty if the messages have none).
    """
    import eccodes

    if isinstance(params, (str, int, np.integer)):
        params = (params,)
    specs = [int(p) if isinstance(p, str) and p.isdigit() else p for p in params]
    want_lnsp = with_lnsp or any(_is_lnsp(p) for p in specs)
    specs = [p for p in specs if not _is_lnsp(p)]
    if not specs:
        raise ValueError('read_ml_fields needs at least one parameter besides lnsp')
    keep_levels = None if levels is None else {int(k) for k in levels}

    fields, meta, lnsp, lnsp_units, geo = {}, {}, None, None, None
    with open(path, 'rb') as fh:
        while True:
            h = eccodes.codes_grib_new_from_file(fh)
            if h is None:
                break
            try:
                name = eccodes.codes_get(h, 'shortName')
                param_id = eccodes.codes_get(h, 'paramId')
                is_lnsp = name == 'lnsp'
                level = eccodes.codes_get(h, 'level')
                if is_lnsp:
                    if not want_lnsp:
                        continue
                elif (not any(s == name or s == param_id for s in specs)
                        or (keep_levels is not None and level not in keep_levels)):
                    continue
                if geo is None:
                    if (eccodes.codes_get(h, 'gridType') not in _REGULAR_GRIDS
                            or eccodes.codes_get(h, 'iScansNegatively')
                            or eccodes.codes_get(h, 'jPointsAreConsecutive')):
                        raise ValueError(f'{path}: unsupported grid layout')
                    ni, nj = eccodes.codes_get(h, 'Ni'), eccodes.codes_get(h, 'Nj')
                    lat = eccodes.codes_get_array(h, 'latitudes').reshape(nj, ni)[:, 0]
                    lon = eccodes.codes_get_array(h, 'longitudes').reshape(nj, ni)[0, :]
                    try:
                        pv = eccodes.codes_get_array(h, 'pv')
                    except eccodes.CodesInternalError:   # no vertical coordinate
                        pv = np.empty(0)
                    geo = (nj, ni, lat, lon, pv)
                vals = eccodes.codes_get_values(h).reshape(geo[0], geo[1])
                vals = vals.astype(dtype, copy=False)
                units = eccodes.codes_get(h, 'units')
                if is_lnsp:
                    if lnsp is not None:
                        raise ValueError(f'{path}: more than one lnsp message')
                    lnsp, lnsp_units = vals, units
                else:
                    if level in fields.setdefault(name, {}):
                        raise ValueError(
                            f'{path}: {name} level {level} occurs more than '
                            'once (several times, steps or members?)')
                    fields[name][level] = vals
                    meta[name] = {'units': units,
                                  'long_name': eccodes.codes_get(h, 'name'),
                                  'paramId': param_id}
            finally:
                eccodes.codes_release(h)

    for s in specs:
        if not any(s == n or s == m['paramId'] for n, m in meta.items()):
            raise ValueError(f'{path}: no model-level field {s!r}'
                             + ('' if keep_levels is None
                                else f' on levels {sorted(keep_levels)}'))
    if want_lnsp and lnsp is None:
        raise ValueError(f'{path}: no lnsp field (use with_lnsp=False to read '
                         'the fields without it)')
    present = [sorted(v) for v in fields.values()]
    if any(p != present[0] for p in present):
        raise ValueError(f'{path}: the parameters {sorted(fields)} are on '
                         'different model levels')
    if keep_levels is not None and set(present[0]) != keep_levels:
        raise ValueError(f'{path}: model levels {sorted(keep_levels - set(present[0]))}'
                         ' not in the file')

    nj, ni, lat, lon, pv = geo
    flip = lat[0] > lat[-1]                  # north to south in the file

    def orient(a):
        return np.ascontiguousarray(a[..., ::-1, :] if flip else a)

    levels_present = present[0]
    dims = ('hybrid', 'latitude', 'longitude')
    data = {name: (dims, orient(np.stack([fields[name][k] for k in levels_present])),
                   {'units': meta[name]['units'], 'long_name': meta[name]['long_name']})
            for name in fields}
    if lnsp is not None:
        data['lnsp'] = (('latitude', 'longitude'), orient(lnsp),
                        {'units': lnsp_units})
    return xr.Dataset(
        data,
        coords={'hybrid': np.asarray(levels_present, dtype=int),
                'latitude': np.asarray(lat[::-1] if flip else lat),
                'longitude': np.asarray(lon)},
        attrs={'pv': np.asarray(pv)})


#: Ways :func:`increment_on_pressure` takes a model-level field to pressure.
INCREMENT_METHODS = ('interp', 'nearest')


def _ml_full_level_pressure(pv, lnsp, levels):
    """Full-level pressure [Pa] of the model ``levels`` (1-based), shape
    ``(len(levels), ...)`` of ``lnsp`` (``ln(ps/Pa)``).

    Level ``k`` lies between the half levels ``k - 1`` and ``k`` of ``pv``
    (A then B for every half level); its pressure is the mean of theirs. Only
    the levels asked for are computed, so the file may hold any subset of the
    vertical grid.
    """
    pv = np.asarray(pv, dtype=np.float64)
    n_half = pv.size // 2
    a, b = pv[:n_half], pv[n_half:]
    levels = np.asarray(levels, dtype=int)
    if n_half < 2 or levels.min() < 1 or levels.max() > n_half - 1:
        raise ValueError(f'the pv array ({pv.size} values) has no coefficients '
                         f'for model levels {levels.min()} to {levels.max()}')
    ps = np.exp(np.asarray(lnsp, dtype=np.float64))
    p_top = a[levels - 1][:, None, None] + b[levels - 1][:, None, None] * ps[None]
    p_bottom = a[levels][:, None, None] + b[levels][:, None, None] * ps[None]
    return 0.5 * (p_top + p_bottom)


def _nearest_logp(field, p_full, p_target):
    """The value of the model level nearest to each of ``p_target`` [Pa] in
    log p, per column; NaN where the target is above the first or below the
    last level (the same range as :func:`_interp_logp`, no extrapolation).
    """
    logp = np.log(p_full)
    out = np.full((len(p_target),) + field.shape[1:], np.nan)
    for i, p_t in enumerate(p_target):
        lt = np.log(p_t)
        nearest = np.abs(logp - lt).argmin(axis=0)
        value = np.take_along_axis(field, nearest[None], 0)[0]
        inside = (lt >= logp[0]) & (lt <= logp[-1])
        out[i] = np.where(inside, value, np.nan)
    return out


def _resolve_levels(levels, pv, hybrid):
    """The target pressures [hPa] of :func:`increment_on_pressure`."""
    if levels is None:
        if list(hybrid) == list(range(1, N_LEVELS + 1)):
            return l137_pressure_levels(pv)
        return np.asarray(sorted(get_levels('q_increment')), dtype=np.float64)
    if isinstance(levels, str):
        return np.asarray(get_levels(levels), dtype=np.float64)
    return np.atleast_1d(np.asarray(levels, dtype=np.float64))


#: Molar-mass ratio Md/Mw (28.9644 / 18.01528) times 1e6: q [kg/kg] -> ppmv.
#: Pass it as ``scale`` (with ``units='ppmv'``) to :func:`increment_on_pressure`.
Q_TO_PPMV = 1.0e6 * 28.9644 / 18.01528


def increment_on_pressure(paths, param='q', levels=None, scale=None, units=None,
                          method='interp', an_key='4v', fg_key='fc'):
    """Analysis, first guess and their difference on pressure levels.

    Reads the analysis and the first-guess GRIB files (``param`` on model
    levels plus ``lnsp``, see :func:`read_ml_fields`) and takes both to the
    target pressures. The full-level pressure of each field comes from the
    ``pv`` array and that field's own ``lnsp`` (analysis and first guess
    separately). The files may hold any subset of the model levels: only the
    levels present are used.

    Parameters
    ----------
    paths : dict
        ``{'4v': path, 'fc': path}``: analysis and first guess (the keys are
        ``an_key`` and ``fg_key``), on the same grid and model levels.
    param : str or int
        ``shortName`` or ``paramId`` of the field (default ``'q'``).
    levels : sequence of float or str, optional
        Target pressures [hPa], or the name of a level set of
        :func:`get_levels`. Default: :func:`l137_pressure_levels` if the files
        hold all 137 levels, else the named set ``'q_increment'`` (200 to
        10 hPa, ascending).
    scale : float, optional
        Factor applied to the values on reading (e.g. :data:`Q_TO_PPMV` for
        q [kg/kg] -> ppmv); default 1.
    units : str, optional
        Units of the result. Default the GRIB units if ``scale`` is None, else
        ``'<GRIB units> * <scale>'``.
    method : {'interp', 'nearest'}
        ``'interp'``: linear in log p between the two model levels around the
        target. ``'nearest'``: the model level nearest in log p. With both the
        result is NaN above the first and below the last model level present
        (no extrapolation; below the surface for the full set of levels).
        With few levels present ``'interp'`` also interpolates across large
        gaps; check the levels against the pressures asked for.

    Returns
    -------
    xarray.Dataset with, on ``(pressure, latitude, longitude)``, ``fg`` (first
    guess), ``an`` (analysis) and ``inc`` = ``an - fg``, scaled by ``scale``;
    and ``inc_ml``, the increment on the model levels present,
    ``(hybrid, latitude, longitude)`` (float32), to check where the analysis
    changes nothing (exactly 0 means identical fields). ``pressure`` is in hPa,
    as given; latitude is ascending. ``ds.attrs`` has the file ``paths``,
    ``param``, ``method`` and ``scale``.

    Memory is about 70 MB per 137-level field in float64, so process one
    experiment at a time.
    """
    if method not in INCREMENT_METHODS:
        raise ValueError(f'unknown method {method!r}, expected one of '
                         f'{INCREMENT_METHODS}')
    an = read_ml_fields(paths[an_key], (param,))
    fg = read_ml_fields(paths[fg_key], (param,))
    name = next(v for v in an.data_vars if v != 'lnsp')
    if name not in fg:
        raise ValueError(f'{param!r} is {name!r} in the analysis file but not '
                         'in the first-guess file')
    for coord in ('hybrid', 'latitude', 'longitude'):
        if (an[coord].shape != fg[coord].shape
                or not np.allclose(an[coord], fg[coord])):
            raise ValueError(f'analysis and first guess are not on the same '
                             f'{coord}s')
    hybrid = an['hybrid'].values
    target = _resolve_levels(levels, an.attrs['pv'], hybrid)
    p_target = target * 100.0
    factor = 1.0 if scale is None else float(scale)
    to_pressure = _interp_logp if method == 'interp' else _nearest_logp

    on_p = {}
    for kind, ds in (('an', an), ('fg', fg)):
        p_full = _ml_full_level_pressure(ds.attrs['pv'], ds['lnsp'].values, hybrid)
        on_p[kind] = to_pressure(ds[name].values, p_full, p_target) * factor
    inc_ml = ((an[name].values.astype(np.float32) - fg[name].values.astype(np.float32))
              .astype(np.float64) * factor).astype(np.float32)

    if units is None:
        grib_units = an[name].attrs.get('units', '')
        units = grib_units if scale is None else f'{grib_units} * {factor:g}'
    dims = ('pressure', 'latitude', 'longitude')
    attrs = {'units': units}
    return xr.Dataset(
        {'fg': (dims, on_p['fg'], attrs), 'an': (dims, on_p['an'], attrs),
         'inc': (dims, on_p['an'] - on_p['fg'], attrs),
         'inc_ml': (('hybrid', 'latitude', 'longitude'), inc_ml, attrs)},
        coords={'pressure': ('pressure', target, {'units': 'hPa'}),
                'hybrid': hybrid,
                'latitude': an['latitude'].values,
                'longitude': an['longitude'].values},
        attrs={'paths': json.dumps(dict(paths)), 'param': name,
               'method': method, 'scale': factor})
