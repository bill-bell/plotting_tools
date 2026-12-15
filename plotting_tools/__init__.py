"""Plotting tools for model-level, observation-space and gridded diagnostics.

Reusable helpers to retrieve, read, analyse and plot IFS / EDA experiments:
level-vs-time panels, vertical profiles, latitude sections, track maps and
ensemble-reliability diagrams. Everything public is available as
``plotting_tools.<name>``::

    import plotting_tools as pt
    pt.plot_level_timeseries(datasets, ytype='ml')

Modules
-------
levels
    L137 table (``load_l137``), ``N_LEVELS``, named sets of pressure levels,
    ticks and layers (``get_levels``, ``list_level_sets``,
    ``l137_pressure_levels``).
regions
    Named latitude-band region sets (``get_regions``, ``list_region_sets``)
    and area means.
cycles
    Analysis-cycle helpers (``cycle_int``, ``time_to_cycle``) and the MLS / EDA
    cycle hours.
interpolation
    Model level <-> pressure, log-p interpolation, pressure binning and the
    colocation of model fields with observed profiles
    (``colocate_profiles``).
stats
    Observation statistics and profiles, range means, spread-skill,
    reliability modes, zonal / time means and differences between
    experiments, per-layer statistics (``layer_stats``) and increment
    summaries (``increment_summary``).
mars
    MARS retrievals (``retrieve_grib``, ``retrieve_odb``, ``retrieve_an_fg``,
    ``build_request``) with an on-disk cache and file checks.
readers.odb
    ODB / MARS ``.mfb`` files (earthkit.data / codc) as tidy observation
    frames or Datasets (``read_odb``, ``odb_to_dataset``); column lists such
    as ``MLS_ODB_COLUMNS``; ``ensure_codc``.
readers.eda
    Per-member EDA observation files, matched member-to-member on an exact
    observation key (cached per analysis cycle), and the control join.
readers.grib
    GRIB fields as xarray objects (``grib_to_dataarray``, ``read_ml_fields``);
    analysis, first-guess and increment on pressure levels
    (``increment_on_pressure``).
readers.external
    One-off sources: gzipped obstat ``USER.<obstype>.*`` departure files and
    UARS-MLS level 3 files.
readers.saber
    TIMED/SABER temperature: monthly files from the SABER data server
    (``download_saber``) read into ``(profile, level)`` Datasets, optionally
    interpolated to fixed pressures (``read_saber_months``).
readers.aura_mls
    Aura MLS Level 2 (L2GP, v6) profiles: download from NASA GES DISC with an
    Earthdata ``.netrc`` login (``download_aura_mls``) and screened reading
    into ``(profile, level)`` Datasets (``read_aura_mls_days``).
plotting.axes
    Secondary pressure / height / model-level y axes.
plotting.timeseries
    Level-vs-time panels, region-mean lines at selected levels, range means.
plotting.profiles
    Observation-departure profiles, spread-skill diagrams, per-layer
    statistics and RMS-increment profiles.
plotting.sections
    Hovmoeller diagrams and latitude-level sections of several experiments.
plotting.maps
    Maps of a field with observation tracks.

Main entry points
-----------------
Level-vs-time plots draw a grid of (time x level) pcolormesh panels -- one row
per dataset, one column per latitude region, with optional difference row(s)
at the bottom:

    plot_level_timeseries(datasets, ytype='ml')
        gridded fields on hybrid model levels
    plot_level_timeseries(datasets, ytype='pl')
        observation-space departures on pressure levels; the statistic is
        computed here and the pressure coordinate is mapped onto (fractional)
        model levels, so the panels can be compared directly with the ones
        produced with ``ytype='ml'``
    plot_level_range_timeseries(datasets, ytype=...)
        line plots of means over level ranges

All accept ``vlines=`` (dates, or ``{label: date}``) to mark e.g. the date
two experiments are joined with dashed vertical lines on every panel.

Line plots of area-mean timeseries at a few selected levels (one panel per
level and region, one line per dataset, optional difference rows):

    plot_region_level_timeseries(...)  -> levels given in hPa or model levels

Retrieving and reading data:

    retrieve_grib(...), retrieve_odb(...)  -> general MARS requests (cached)
    retrieve_an_fg(...)                    -> analysis and first-guess fields
    read_odb(path, columns=...)            -> one ODB file as a DataFrame
    odb_to_dataset(files)                  -> from ODB/MARS .mfb files (via
                                              earthkit.data)
    obstat_to_dataset(files)               -> from gzipped obstat files
    read_ml_fields(path, params=...)       -> model-level GRIB fields
    compute_obs_stats(...)                 -> mean/std/rms/count per
                                              (time, pressure, region)

Both observation readers return the same flat observation Dataset (one row
per obs, with ``time``/``latitude``/``pressure`` [hPa]/``fg_depar``/...), so
they feed :func:`plot_level_timeseries` interchangeably. ODB data (e.g.
radiosondes) is reported at arbitrary pressures rather than on a fixed set of
levels, so pass ``pressure_bins='l137'`` to bin it onto the L137 layers.

Increments and observation statistics per layer:

    increment_on_pressure(paths, param=..., levels=..., scale=...)
        analysis, first guess and increment on pressure levels
    increment_summary(incs)                -> area-weighted RMS increments
    layer_stats(df, value_columns, ...)    -> statistics per observed layer
    plot_track_map(fields, obs, levels)    -> field maps with obs tracks
    plot_latitude_section(datasets, ...)   -> zonal-mean sections (and
                                              differences)
    plot_rms_profile(incs), plot_layer_profiles(stats)

Ensemble reliability in observation space (spread vs. first-guess error,
binned by spread, one panel per pressure layer and latitude band):

    compute_spread_skill(...)  -> tidy table of binned spread / skill
    plot_spread_skill(...)     -> the reliability diagram itself

Read the departures with ``odb_to_dataset(files,
columns=RELIABILITY_ODB_COLUMNS, varno=2, datum_status=1)`` so the EDA spread
and observation error come along.

Per-member EDA observation files (ERA6 ``memberNNN_ccma.odb``), matched
member-to-member on an exact observation key (cached per analysis cycle):

    read_eda_members(root, start, end, ...) -> Dataset (obs, number) with
                                               obsvalue / fg_depar of every
                                               member
    odb_match_key(df, ...)                  -> the reusable key builder (also
                                               for a control ODB DataFrame)
    eda_match_stats(ds) / eda_match_summary(stats) -> matched / dropped counts

The secondary-axis helpers can also be used on their own:

    add_secondary_pl(ax)   -> pressure [hPa] on the right y-axis
    add_secondary_hl(ax)   -> geometric height [km] on the right y-axis

The L137 table is read from ``definitions/L137_def.csv`` at the repository
root (``DEFAULT_L137_CSV``).
"""

import importlib as _importlib

# Each module lists its public names in ``__all__``; re-export them all here.
# (A loop instead of ``from .x import *``: same effect, and pyflakes stays
# clean.) Add new modules to this tuple.
_MODULES = (
    'levels', 'regions', 'cycles', 'interpolation', 'stats', 'mars',
    'readers.odb', 'readers.eda', 'readers.grib', 'readers.external',
    'readers.saber',
    'readers.aura_mls',
    'plotting.axes', 'plotting.timeseries', 'plotting.profiles',
    'plotting.sections', 'plotting.maps',
)

__all__ = []
for _name in _MODULES:
    _module = _importlib.import_module('.' + _name, __name__)
    for _attr in _module.__all__:
        globals()[_attr] = getattr(_module, _attr)
    __all__.extend(_module.__all__)
del _name, _module, _attr
