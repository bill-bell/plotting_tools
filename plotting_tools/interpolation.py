"""Vertical interpolation and binning, and model-to-observation colocation.

* model level <-> pressure, log-p interpolation, pressure bins
  (:func:`pressure_to_ml`, :func:`ml_to_pressure`, :func:`bin_pressure`);
* colocation of a gridded model with observed profiles: great-circle
  distance, nearest grid point, nearest analysis time, interpolation in
  ln(p) (:func:`great_circle_km`, :func:`nearest_gridpoint`,
  :func:`nearest_time`, :func:`vertical_weights`, :func:`interp_columns`),
  put together by :func:`colocate_profiles`.
"""

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import interp1d

from .levels import N_LEVELS, load_l137, l137_bins

__all__ = [
    'pressure_to_ml',
    'ml_to_pressure',
    'bin_pressure',
    'EARTH_RADIUS_KM',
    'great_circle_km',
    'nearest_gridpoint',
    'nearest_time',
    'vertical_weights',
    'interp_columns',
    'colocate_profiles',
    'colocated_to_dataframe',
]

#: Earth radius [km] of the great-circle distances.
EARTH_RADIUS_KM = 6371.0


def _interp_funcs(x, y, log_y=False):
    """Build monotonic forward/inverse interpolators between ``x`` and ``y``.

    ``x`` is the primary-axis coordinate (model level, ascending). ``y`` is the
    secondary quantity (which may increase or decrease with ``x``). Returns
    ``(forward, inverse)`` callables suitable for ``ax.secondary_yaxis``.

    With ``log_y=True`` the interpolation is done in ``log10(y)`` rather than in
    ``y`` itself. That is what you want for pressure, which spans five orders of
    magnitude over the 137 levels and is close to log-linear in level.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if not log_y:
        forward = interp1d(x, y, fill_value='extrapolate')
        order = np.argsort(y)
        inverse = interp1d(y[order], x[order], fill_value='extrapolate')
        return forward, inverse

    ly = np.log10(y)
    _fwd = interp1d(x, ly, fill_value='extrapolate')
    order = np.argsort(ly)
    _inv = interp1d(ly[order], x[order], fill_value='extrapolate')

    def forward(v):
        return 10.0 ** _fwd(v)

    def inverse(v):
        # Guard against the non-positive values matplotlib probes the axis with.
        v = np.asarray(v, dtype=float)
        return _inv(np.log10(np.where(v > 0, v, np.nan)))

    return forward, inverse


def pressure_to_ml(pressure_hpa, l137=None, pressure_var='pf'):
    """Convert pressure [hPa] to a (fractional) L137 model level.

    Interpolates in log(pressure) using the standard-atmosphere L137 table, so
    e.g. 100 hPa maps onto a non-integer level in the low 70s. Values outside
    the table are extrapolated.

    ``pressure_var`` is the L137 column defining the relation: ``'pf'``
    (full-level, default) or ``'ph'`` (half-level). Use the same value here and
    in :func:`add_secondary_pl` so both y-axes of a panel stay consistent.
    """
    if l137 is None:
        l137 = load_l137()
    _, inverse = _interp_funcs(l137['ml'].values, l137[pressure_var].values,
                               log_y=True)
    return inverse(np.asarray(pressure_hpa, dtype=float))


def ml_to_pressure(ml, l137=None, pressure_var='pf'):
    """Convert a (fractional) L137 model level to pressure [hPa].

    The inverse of :func:`pressure_to_ml`, interpolating in log(pressure) with
    the same table and ``pressure_var``, so a level -> pressure -> level round
    trip is a no-op. Used to put pressure on the primary y-axis of the panel
    plots.
    """
    if l137 is None:
        l137 = load_l137()
    forward, _ = _interp_funcs(l137['ml'].values, l137[pressure_var].values,
                               log_y=True)
    return forward(np.asarray(ml, dtype=float))


def _resolve_bins(pressure_bins, l137=None, pressure_var='pf'):
    """Normalise the ``pressure_bins`` argument to ``(edges, centres)``.

    Accepts ``'l137'`` (the model layers), a 1-D array of ``n+1`` bin edges
    [hPa] (centres become the geometric mean of each pair, matching the
    log-pressure axis), or an explicit ``(edges, centres)`` pair.
    """
    if isinstance(pressure_bins, str):
        if pressure_bins != 'l137':
            raise ValueError("unknown pressure_bins %r, expected 'l137', an "
                             "array of edges, or an (edges, centres) pair"
                             % pressure_bins)
        return l137_bins(l137, pressure_var=pressure_var)

    if (isinstance(pressure_bins, tuple) and len(pressure_bins) == 2
            and np.ndim(pressure_bins[0]) == 1
            and len(pressure_bins[0]) == len(pressure_bins[1]) + 1):
        return (np.asarray(pressure_bins[0], dtype=float),
                np.asarray(pressure_bins[1], dtype=float))

    edges = np.asarray(pressure_bins, dtype=float)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError("pressure_bins must be at least two bin edges")
    return edges, np.sqrt(edges[:-1] * edges[1:])


def bin_pressure(pressure, edges, centres, clip=True):
    """Map pressures [hPa] onto bin centres.

    Values below the first / above the last edge are pulled into the outermost
    bin when ``clip`` is True (the default -- near-surface observations do go
    below the standard-atmosphere bottom level) and set to NaN otherwise.
    """
    p = np.asarray(pressure, dtype=float)
    idx = np.digitize(p, edges) - 1
    if clip:
        idx = np.clip(idx, 0, len(centres) - 1)
        return np.asarray(centres, dtype=float)[idx]
    inside = (idx >= 0) & (idx < len(centres))
    out = np.full(p.shape, np.nan)
    out[inside] = np.asarray(centres, dtype=float)[idx[inside]]
    return out


def _interp_logp(q, p_full, p_target):
    """Linear interpolation of ``q`` (137, ...) in log p to ``p_target`` [Pa].

    ``p_full`` has the shape of ``q`` and increases with the first axis.
    Returns (n_target, ...) with NaN above the first and below the last full
    level (no extrapolation).
    """
    logp = np.log(p_full)
    out = np.full((len(p_target),) + q.shape[1:], np.nan)
    for i, pt_ in enumerate(p_target):
        lt = np.log(pt_)
        hi = (logp < lt).sum(axis=0)                  # first level with p >= target
        ok = (hi > 0) & (hi < q.shape[0])
        hi_c = np.clip(hi, 1, q.shape[0] - 1)
        lo_c = hi_c - 1
        lp_lo = np.take_along_axis(logp, lo_c[None], 0)[0]
        lp_hi = np.take_along_axis(logp, hi_c[None], 0)[0]
        q_lo = np.take_along_axis(q, lo_c[None], 0)[0]
        q_hi = np.take_along_axis(q, hi_c[None], 0)[0]
        w = (lt - lp_lo) / (lp_hi - lp_lo)
        out[i] = np.where(ok, q_lo + w * (q_hi - q_lo), np.nan)
    return out


# ----------------------------------------------------------------------------
# Colocation of a gridded model with observed profiles
# ----------------------------------------------------------------------------
def great_circle_km(lat1, lon1, lat2, lon2):
    """Great-circle distance [km] between points (haversine).

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float or array
        Latitudes and longitudes [degrees]; the arguments broadcast.

    Returns
    -------
    float or numpy.ndarray
        Distance on a sphere of radius :data:`EARTH_RADIUS_KM`.
    """
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2) - np.radians(lon1)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def nearest_gridpoint(lat, lon, glat, glon):
    """Nearest point of a regular lat-lon grid, by great-circle distance.

    The grid is cyclic in longitude. The nearest point is one of the 4 corners
    of the grid cell that contains the position. The longitudes must be
    regular; the latitudes need not be (Gaussian latitudes are fine).

    Parameters
    ----------
    lat, lon : float or array
        Positions [degrees]; any longitude convention (e.g. -180..180 or
        0..360).
    glat, glon : array
        The grid axes [degrees]: ``glat`` strictly monotonic (ascending or
        descending), ``glon`` regular and covering 360 degrees (e.g. 0..358
        for 2 degrees).

    Returns
    -------
    (j, i, distance_km) : tuple of numpy.ndarray
        Indices into ``glat`` and ``glon``, and the distance [km] to that
        grid point.
    """
    lat = np.atleast_1d(np.asarray(lat, float))
    lon = np.atleast_1d(np.asarray(lon, float))
    glat = np.asarray(glat, float)
    glon = np.asarray(glon, float)
    if len(glat) < 2 or len(glon) < 2:
        raise ValueError('the grid needs at least 2 latitudes and 2 '
                         'longitudes')
    dlon = glon[1] - glon[0]
    if not np.allclose(np.diff(glon), dlon):
        raise ValueError('longitude axis is not regular')
    if not np.isclose(abs(dlon) * len(glon), 360.0):
        raise ValueError('longitude axis does not cover 360 degrees')
    descending = glat[1] < glat[0]
    glat_up = glat[::-1] if descending else glat
    if not (np.diff(glat_up) > 0).all():
        raise ValueError('latitude axis is not monotonic')
    # The cell holds the indices j0 and j0 + 1 of the given axis.
    j_up = np.clip(np.searchsorted(glat_up, lat, side='right') - 1,
                   0, len(glat) - 2)
    j0 = len(glat) - 2 - j_up if descending else j_up
    i0 = np.floor(((lon - glon[0]) % 360.0) / dlon).astype(int) % len(glon)
    best_d = np.full(lat.shape, np.inf)
    best_j = np.zeros(lat.shape, int)
    best_i = np.zeros(lat.shape, int)
    for dj in (0, 1):
        for di in (0, 1):
            j, i = j0 + dj, (i0 + di) % len(glon)
            d = great_circle_km(lat, lon, glat[j], glon[i])
            better = d < best_d
            best_d = np.where(better, d, best_d)
            best_j = np.where(better, j, best_j)
            best_i = np.where(better, i, best_i)
    return best_j, best_i, best_d


def nearest_time(t, avail):
    """Nearest *available* time.

    Parameters
    ----------
    t : datetime64 or array
        Times to match (e.g. profile times).
    avail : array of datetime64
        Available times (e.g. analysis times), sorted and unique.

    Returns
    -------
    (index, gap_min) : tuple of numpy.ndarray
        Index into ``avail`` and ``gap_min = avail[index] - t`` in minutes
        (positive when the available time is later).
    """
    t = np.atleast_1d(np.asarray(t)).astype('datetime64[ns]')
    avail = np.asarray(avail).astype('datetime64[ns]')
    if not (np.diff(avail) > np.timedelta64(0, 'ns')).all():
        raise ValueError('avail must be sorted and unique')
    pos = np.searchsorted(avail, t)
    lo = np.clip(pos - 1, 0, len(avail) - 1)
    hi = np.clip(pos, 0, len(avail) - 1)
    gap_lo, gap_hi = avail[lo] - t, avail[hi] - t
    use_hi = np.abs(gap_hi) < np.abs(gap_lo)
    idx = np.where(use_hi, hi, lo)
    gap = np.where(use_hi, gap_hi, gap_lo) / np.timedelta64(1, 'm')
    return idx, gap


def vertical_weights(p_target, p_model):
    """Weights of the linear interpolation in ln(p) to target pressures.

    Parameters
    ----------
    p_target : array
        Pressures to interpolate to, any shape [same unit as ``p_model``].
    p_model : array
        1-D pressures of the model levels, increasing with the index.

    Returns
    -------
    (m, w, ok) : tuple of numpy.ndarray
        Each of the shape of ``p_target``: ``m`` the index of the lower model
        level (the value at the target is ``(1 - w) * v[m] + w * v[m + 1]``),
        ``w`` the weight of the upper level and ``ok`` True where the target
        lies inside the model range (no extrapolation). See
        :func:`interp_columns`.
    """
    p_target = np.asarray(p_target, dtype=float)
    lm = np.log(np.asarray(p_model, dtype=float))
    if len(lm) < 2 or not (np.diff(lm) > 0).all():
        raise ValueError('model pressures must be at least 2 and increase '
                         'with level number')
    with np.errstate(invalid='ignore', divide='ignore'):
        lt = np.log(p_target)
        ok = (lt >= lm[0]) & (lt <= lm[-1])          # False for NaN, p <= 0
        m = np.clip(np.searchsorted(lm, lt, side='right') - 1, 0, len(lm) - 2)
        w = (lt - lm[m]) / (lm[m + 1] - lm[m])
    return m, w, ok


def interp_columns(col, m, w, ok):
    """Interpolate model columns with the weights of :func:`vertical_weights`.

    Parameters
    ----------
    col : array (n, n_model_levels)
        One model column per row.
    m, w, ok : array
        From :func:`vertical_weights`: shape ``(n_target,)`` for the same
        target levels in every row, or ``(n, n_target)`` for different ones.

    Returns
    -------
    numpy.ndarray (n, n_target)
        NaN outside the model range (no extrapolation).
    """
    col = np.asarray(col)
    m = np.asarray(m)
    w = np.asarray(w)
    with np.errstate(invalid='ignore'):            # NaN / inf weights, not ok
        if m.ndim == 1:
            out = (1 - w) * col[:, m] + w * col[:, m + 1]
        else:
            out = ((1 - w) * np.take_along_axis(col, m, axis=1)
                   + w * np.take_along_axis(col, m + 1, axis=1))
    return np.where(ok, out, np.nan)


_TIME_DIMS = ('time', 'valid_time')
_LEVEL_DIMS = ('hybrid', 'level', 'lev', 'model_level', 'isobaricInhPa',
               'plev')
_LAT_DIMS = ('latitude', 'lat')
_LON_DIMS = ('longitude', 'lon')
_PROFILE_PRESSURE = ('pressure', 'p', 'plev')


def _find_name(names, given, candidates, what, where):
    """``given`` if set (it must exist), else the first candidate present."""
    if given is not None:
        if given not in names:
            raise KeyError('%s %r not found in %s (has %s)'
                           % (what, given, where, sorted(names)))
        return given
    for c in candidates:
        if c in names:
            return c
    raise KeyError('no %s found in %s (looked for %s, has %s): give it '
                   'explicitly' % (what, where, ', '.join(candidates),
                                   sorted(names)))


def _max_gap_minutes(max_time_gap):
    if max_time_gap is None:
        return np.inf
    if isinstance(max_time_gap, (int, float, np.integer, np.floating)):
        return float(max_time_gap)
    return pd.Timedelta(max_time_gap) / pd.Timedelta(minutes=1)


def _model_pressure_hpa(da, level_dim, model_pressure):
    """Pressure [hPa] of the model levels of ``da``, as a 1-D array."""
    n = da.sizes[level_dim]
    if model_pressure is None:
        if level_dim not in da.coords:
            raise ValueError('level dimension %r has no coordinate: give '
                             'model_pressure' % level_dim)
        lev = np.asarray(da[level_dim].values, dtype=float)
        if (not np.allclose(lev, np.round(lev))
                or lev.min() < 1 or lev.max() > N_LEVELS):
            raise ValueError(
                'the %r values are not L137 model levels (1..%d): give '
                'model_pressure' % (level_dim, N_LEVELS))
        pf = load_l137().set_index('ml')['pf']
        return pf.loc[np.round(lev).astype(int)].values.astype(float)
    if isinstance(model_pressure, str):
        p = np.asarray(da[model_pressure].values, dtype=float)
    else:
        p = np.asarray(model_pressure, dtype=float)
    if p.shape != (n,):
        raise ValueError('model_pressure must be 1-D with one value per model '
                         'level (%d), got shape %s' % (n, p.shape))
    return p


def colocate_profiles(model, profiles, var=None, model_pressure=None,
                      max_time_gap=None, max_distance_km=None, keep=(),
                      name=None, time_dim=None, level_dim=None, lat_dim=None,
                      lon_dim=None, time_var=None, lat_var=None, lon_var=None,
                      pressure_var=None, chunk=24):
    """Model values at the positions, times and pressures of observed profiles.

    Each profile is matched to the nearest analysis time and the nearest grid
    point of the model; the model column there is interpolated linearly in
    ln(p) to the observed pressures (no extrapolation). Values are only
    extracted for profiles within ``max_time_gap`` and ``max_distance_km``.

    Parameters
    ----------
    model : xarray.DataArray or xarray.Dataset
        The gridded model with the dimensions time, level, latitude and
        longitude (any order), e.g. temperature on model levels from GRIB. The
        longitudes must be regular and global. The time axis must be
        unique; the latitude axis may be ascending or descending.
    profiles : xarray.Dataset or pandas.DataFrame
        The observations along one profile dimension (a DataFrame: one row per
        profile, or per observation). Needs time, latitude, longitude and
        pressure [hPa]. The pressure is along the levels (``(level,)``, the
        same for every profile, like UARS-MLS), along the profiles and levels
        (``(profile, level)``) or along the profile dimension only (one
        pressure per row, like radiosonde observations); the output has the
        same layout.
    var : str, optional
        Variable of ``model`` if it is a Dataset with several variables.
    model_pressure : None, str or array, optional
        Pressure [hPa] of the model levels, the same at every grid point. None
        (default): the nominal L137 full-level pressure (``pf`` of
        :func:`load_l137`), the level coordinate being the model level number.
        A string: a coordinate of ``model`` holding hPa (e.g. a pressure-level
        axis ``'isobaricInhPa'``). Or an array with one value per level. The
        levels may be in any order.
    max_time_gap : float or timedelta, optional
        Largest ``|model time - profile time|``: a number in minutes or
        anything :class:`pandas.Timedelta` accepts. Default no limit.
    max_distance_km : float, optional
        Largest distance [km] to the nearest grid point. Default no limit.
    keep : sequence of str
        Further variables of ``profiles`` to copy to the result (the time,
        latitude, longitude and pressure are always copied).
    name : str, optional
        Name of the model variable in the result. Default ``'model_<var>'``
        (``'model_value'`` for an unnamed DataArray).
    time_dim, level_dim, lat_dim, lon_dim : str, optional
        Dimensions of ``model``; found automatically from the usual names
        (``time``, ``hybrid``/``level``/..., ``latitude``/``lat``,
        ``longitude``/``lon``) by default.
    time_var, lat_var, lon_var, pressure_var : str, optional
        Variables of ``profiles``; found automatically (``time``,
        ``lat``/``latitude``, ``lon``/``longitude``, ``pressure``) by default.
    chunk : int
        At most this many model times are loaded at a time (limits the memory
        of lazily opened GRIB fields).

    Returns
    -------
    xarray.Dataset
        Along the profile dimension: the copied variables, ``time_gap_min``
        (model - profile time [min]), ``distance_km`` (to the grid point),
        ``match_lat``, ``match_lon`` (of the grid point, in the grid's
        convention), ``model_time`` and ``matched`` (within the limits and
        position and time known). On the profile (and level) dimensions the
        model values ``model_<var>`` and ``valid`` (matched, and a finite
        model value: False outside the vertical range of the model). Combine
        ``valid`` with an observation quality flag with ``&``. For
        several model experiments, call this once per experiment and
        compare the ``valid`` masks. :func:`colocated_to_dataframe` gives a
        tidy table.
    """
    # -- the model field ----------------------------------------------------
    if isinstance(model, xr.Dataset):
        if var is None:
            if len(model.data_vars) != 1:
                raise ValueError('model has several variables (%s): give var'
                                 % ', '.join(model.data_vars))
            var = list(model.data_vars)[0]
        da = model[var]
    else:
        da = model
        var = var if var is not None else da.name
    if name is None:
        name = 'model_%s' % (var if var is not None else 'value')
    dims = set(da.dims)
    where = 'the model'
    time_dim = _find_name(dims | set(da.coords), time_dim, _TIME_DIMS,
                          'time dimension', where)
    if time_dim not in da.dims:                    # a single analysis time
        da = da.expand_dims(time_dim)
    level_dim = _find_name(set(da.dims), level_dim, _LEVEL_DIMS,
                           'level dimension', where)
    lat_dim = _find_name(set(da.dims), lat_dim, _LAT_DIMS,
                         'latitude dimension', where)
    lon_dim = _find_name(set(da.dims), lon_dim, _LON_DIMS,
                         'longitude dimension', where)
    if set(da.dims) != {time_dim, level_dim, lat_dim, lon_dim}:
        raise ValueError('model dimensions %s are not (time, level, lat, lon)'
                         % (da.dims,))
    glat = np.asarray(da[lat_dim].values, dtype=float)
    glon = np.asarray(da[lon_dim].values, dtype=float)
    mtimes = np.asarray(da[time_dim].values).astype('datetime64[ns]')
    t_order = np.argsort(mtimes, kind='stable')

    p_model = _model_pressure_hpa(da, level_dim, model_pressure)
    p_order = np.argsort(p_model, kind='stable')
    p_sorted = p_model[p_order]

    # -- the profiles -------------------------------------------------------
    if isinstance(profiles, pd.DataFrame):
        profiles = (profiles.reset_index(drop=True).to_xarray()
                    .rename({'index': 'profile'}))
    names = set(profiles.variables)
    where = 'profiles'
    time_var = _find_name(names, time_var, ('time',), 'time variable', where)
    lat_var = _find_name(names, lat_var, _LAT_DIMS, 'latitude variable',
                         where)
    lon_var = _find_name(names, lon_var, _LON_DIMS, 'longitude variable',
                         where)
    pressure_var = _find_name(names, pressure_var, _PROFILE_PRESSURE,
                              'pressure variable', where)
    if profiles[time_var].ndim != 1:
        raise ValueError('the profile times must be 1-D (one per profile)')
    prof_dim = profiles[time_var].dims[0]
    for v in (lat_var, lon_var):
        if profiles[v].dims != (prof_dim,):
            raise ValueError('%r must be along %r' % (v, prof_dim))
    pda = profiles[pressure_var]
    if prof_dim in pda.dims:
        other = [d for d in pda.dims if d != prof_dim]
        if len(other) > 1:
            raise ValueError('pressure has too many dimensions: %s'
                             % (pda.dims,))
        out_dims = (prof_dim,) + tuple(other)
        p_obs = pda.transpose(*out_dims).values.astype(float)
        shared = False
    else:
        if pda.ndim != 1:
            raise ValueError('pressure must be (level,), (profile, level) or '
                             '(profile,), got dims %s' % (pda.dims,))
        out_dims = (prof_dim,) + pda.dims
        p_obs = pda.values.astype(float)
        shared = True
    nprof = profiles.sizes[prof_dim]
    flat = len(out_dims) == 1
    p2 = p_obs.reshape(nprof, 1) if flat else p_obs

    lat = np.asarray(profiles[lat_var].values, dtype=float)
    lon = np.asarray(profiles[lon_var].values, dtype=float)
    ptime = np.asarray(profiles[time_var].values).astype('datetime64[ns]')
    known = np.isfinite(lat) & np.isfinite(lon) & ~np.isnat(ptime)
    # Unknown positions / times are replaced for the search, never matched.
    lat_s = np.where(known, lat, glat[0])
    lon_s = np.where(known, lon, glon[0])
    t_s = np.where(known, ptime, mtimes[t_order[0]])

    # -- matching -----------------------------------------------------------
    ti_sorted, gap = nearest_time(t_s, mtimes[t_order])
    ti = t_order[ti_sorted]                       # index into the model times
    jj, ii, dist = nearest_gridpoint(lat_s, lon_s, glat, glon)
    matched = (known & (np.abs(gap) <= _max_gap_minutes(max_time_gap))
               & (dist <= (np.inf if max_distance_km is None
                           else max_distance_km)))

    # -- vertical weights and extraction ------------------------------------
    m, w, ok = vertical_weights(p2 if not shared else p_obs, p_sorted)
    dtype = da.dtype if np.issubdtype(da.dtype, np.floating) else np.float64
    values = np.full(p2.shape if not shared else (nprof,) + p_obs.shape,
                     np.nan, dtype=dtype)
    sel_all = np.flatnonzero(matched)
    steps = np.unique(ti[sel_all])
    for c0 in range(0, len(steps), chunk):
        chunk_steps = steps[c0:c0 + chunk]
        arr = (da.isel({time_dim: chunk_steps})
               .transpose(time_dim, level_dim, lat_dim, lon_dim).values)
        s = sel_all[np.isin(ti[sel_all], chunk_steps)]
        pos = np.searchsorted(chunk_steps, ti[s])
        col = arr[pos, :, jj[s], ii[s]].astype(float)[:, p_order]
        if shared:
            values[s] = interp_columns(col, m, w, ok)
        else:
            values[s] = interp_columns(col, m[s], w[s], ok[s])
        del arr
    if flat:
        values = values[:, 0]

    # -- the result ---------------------------------------------------------
    out = xr.Dataset()
    for v in dict.fromkeys([time_var, lat_var, lon_var, pressure_var,
                            *keep]):
        out[v] = (profiles[v].dims, profiles[v].values, profiles[v].attrs)
    out[name] = (out_dims, values,
                 dict(long_name='model %s interpolated in ln(p) to the '
                                'observed pressures' % (var or 'value'),
                      units=da.attrs.get('units', '')))
    out['valid'] = (out_dims, np.isfinite(values) & matched.reshape(
        (nprof,) + (1,) * (len(out_dims) - 1)),
        dict(long_name='matched profile and finite model value'))
    out['matched'] = (prof_dim, matched,
                      dict(long_name='within the time and distance limits'))
    out['time_gap_min'] = (prof_dim, gap.astype(np.float32),
                           dict(units='min',
                                long_name='model time - observation time'))
    out['distance_km'] = (prof_dim, dist.astype(np.float32),
                          dict(units='km', long_name='great-circle distance '
                                                     'to the grid point'))
    out['match_lat'] = (prof_dim, glat[jj],
                        dict(units='degrees_north',
                             long_name='latitude of the matched grid point'))
    out['match_lon'] = (prof_dim, glon[ii],
                        dict(units='degrees_east',
                             long_name='longitude of the matched grid point '
                                       '(grid convention)'))
    out['model_time'] = (prof_dim, mtimes[ti],
                         dict(long_name='time of the matched analysis'))
    out.attrs = dict(
        model_pressure=('nominal L137 full-level pressure' if
                        model_pressure is None else 'given'),
        max_time_gap_min=_max_gap_minutes(max_time_gap),
        max_distance_km=(np.inf if max_distance_km is None
                         else float(max_distance_km)))
    return out


def colocated_to_dataframe(colocated, valid_only=False):
    """A tidy table of the result of :func:`colocate_profiles`.

    Parameters
    ----------
    colocated : xarray.Dataset
        From :func:`colocate_profiles`.
    valid_only : bool
        Keep only the rows with ``valid`` True.

    Returns
    -------
    pandas.DataFrame
        One row per profile and level (per observation when the pressure is
        along the profile dimension only), one column per variable, with the
        profile-wise variables repeated on every level.
    """
    df = colocated.to_dataframe().reset_index()
    if valid_only:
        df = df[df['valid']].reset_index(drop=True)
    return df
