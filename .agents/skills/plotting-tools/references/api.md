# plotting_tools: public API

Every name below is available as `pt.<name>` after `import plotting_tools as pt`.
Generated from the docstrings (first sentence); use `help(pt.<name>)` for the
parameters. Names in UPPER CASE are constants (tables, defaults, option tuples).

## `plotting_tools.levels`

L137 model-level table, and named sets of pressure levels, ticks and layers.

- `pt.get_levels` -- A named set of levels, ticks or layers, as a new list.
- `pt.list_level_sets` -- The named level sets as a :class:`pandas.DataFrame`.
- `pt.load_l137` -- Load the L137 level definition table.
- `pt.l137_bins` -- Bin edges/centres of the L137 layers, in hPa.
- `pt.l137_pressure_levels` -- Pressure levels [hPa] from the L137 model levels plus some chosen ones.

Constants: `pt.N_LEVELS`, `pt.DEFAULT_L137_CSV`, `pt.DEFAULT_PRESSURE_TICKS`, `pt.DEFAULT_HEIGHT_TICKS`, `pt.DEFAULT_LEVEL_TICKS`, `pt.MLS_PRESSURE_TICKS`, `pt.DEFAULT_RELIABILITY_LAYERS`, `pt.LEVEL_SETS`

## `plotting_tools.regions`

Named latitude-band region sets and area means of gridded fields.

- `pt.get_regions` -- A named set of regions, as a new list of ``(name, lat_min, lat_max)``.
- `pt.list_region_sets` -- The named region sets as a :class:`pandas.DataFrame`.
- `pt.area_mean` -- cos(lat)-weighted area mean over a latitude band.
- `pt.compute_region_means` -- Compute area means per dataset and region.

Constants: `pt.REGION_SETS`, `pt.DEFAULT_REGIONS`, `pt.DEFAULT_RELIABILITY_REGIONS`

## `plotting_tools.cycles`

Analysis cycles: the ``YYYYMMDDHH`` integer, and the named cycle hours.

- `pt.cycle_int` -- Analysis cycle ``YYYYMMDDHH`` of ODB ``andate`` / ``antime``.
- `pt.time_to_cycle` -- Analysis cycle ``YYYYMMDDHH`` (int64 array) of an array of datetimes.

Constants: `pt.MLS_CYCLE_HOURS`, `pt.EDA_CYCLE_HOURS`

## `plotting_tools.interpolation`

Vertical interpolation and binning, and model-to-observation colocation.

- `pt.pressure_to_ml` -- Convert pressure [hPa] to a (fractional) L137 model level.
- `pt.ml_to_pressure` -- Convert a (fractional) L137 model level to pressure [hPa].
- `pt.bin_pressure` -- Map pressures [hPa] onto bin centres.
- `pt.great_circle_km` -- Great-circle distance [km] between points (haversine).
- `pt.nearest_gridpoint` -- Nearest point of a regular lat-lon grid, by great-circle distance.
- `pt.nearest_time` -- Nearest *available* time.
- `pt.vertical_weights` -- Weights of the linear interpolation in ln(p) to target pressures.
- `pt.interp_columns` -- Interpolate model columns with the weights of :func:`vertical_weights`.
- `pt.colocate_profiles` -- Model values at the positions, times and pressures of observed profiles.
- `pt.colocated_to_dataframe` -- A tidy table of the result of :func:`colocate_profiles`.

Constants: `pt.EARTH_RADIUS_KM`

## `plotting_tools.stats`

Statistics: observation-space binning, profiles, range means, spread-skill, reliability modes, zonal means, layer statistics and increment summaries.

- `pt.compute_obs_stats` -- Statistics of an observation-space variable per (time, pressure level).
- `pt.compute_range_means` -- Mean of ``var`` over each specified vertical range.
- `pt.compute_obs_profile` -- Statistic of an observation-space variable per (dataset, region, level).
- `pt.compute_spread_skill` -- Binned spread vs. skill of an ensemble in observation space.
- `pt.spread_skill_summary` -- One row per (dataset, region, layer) of a :func:`compute_spread_skill` table: sample size, whole-layer spread and skill, and their ratio.
- `pt.eda_mode_dataset` -- Single-mode Dataset of a combined control + members Dataset.
- `pt.eda_reliability_datasets` -- ``{label: Dataset}`` of the reliability modes, for ``plot_spread_skill``.
- `pt.select_member` -- Select ensemble member ``number`` (drops the ``number`` dim).
- `pt.zonal_mean` -- Mean over longitude -> ``(time, latitude)``.
- `pt.common_times` -- Times present in every dataset, optionally inside a period.
- `pt.zonal_time_mean` -- Zonal mean and mean over time, sorted by latitude.
- `pt.section_differences` -- Differences of zonal-mean sections to a reference.
- `pt.select_pressure_range` -- Select the levels whose nominal pressure lies in a range.
- `pt.stratopause` -- Level and pressure of the warmest point of each column of a section.
- `pt.compute_obs_hovmoller` -- Bin a flat observation Dataset (see :func:`odb_to_dataset`) in (pressure, time, latitude) and reduce each bin with ``stat``.
- `pt.layer_stats` -- Statistics of observations per layer (or per level).
- `pt.increment_summary` -- Area-weighted size of an increment per level and experiment.

Constants: `pt.OBS_STATS`, `pt.OBS_PROFILE_ERRORS`, `pt.OBS_ERROR_MODES`, `pt.SPREAD_BINNINGS`, `pt.LAT_BOUNDS`, `pt.RELIABILITY_MODES`, `pt.LAYER_STATS`

## `plotting_tools.mars`

General MARS retrievals: request texts, GRIB and ODB files, with an on-disk cache, atomic writes, a timeout and checks of the retrieved files.

- `pt.MarsRetrievalError` -- A MARS retrieval failed, or returned a file that failed the checks.
- `pt.build_request` -- Text of one MARS request.
- `pt.cycle_times` -- Dates and times of the MARS retrievals that belong to one cycle.
- `pt.retrieve_an_fg` -- Retrieve the analysis and the first guess valid at one cycle.
- `pt.retrieve_grib` -- Retrieve GRIB fields from MARS into one file.
- `pt.retrieve_odb` -- Retrieve ODB data (e.g. feedback files, ``type='mfb'``) into one file.

Constants: `pt.MARS_TIMEOUT`

## `plotting_tools.readers.odb`

ODB (MARS feedback, ``.mfb``) readers: tidy observation datasets via earthkit / codc, and the codc loader workaround.

- `pt.read_odb` -- Read one ODB (.mfb) file into a tidy observation DataFrame.
- `pt.select_dates` -- Keep the observations of a flat ``obs`` Dataset inside ``date_range``.
- `pt.odb_to_dataset` -- Read one or more ODB files into one flat observation Dataset.
- `pt.ensure_codc` -- Make ``import codc`` work without setting ``LD_LIBRARY_PATH`` by hand.

Constants: `pt.ODB_COLUMNS`, `pt.ODB_DATE_COLUMNS`, `pt.ODB_FILTER_COLUMNS`, `pt.RELIABILITY_ODB_COLUMNS`, `pt.MLS_ODB_COLUMNS`

## `plotting_tools.readers.eda`

Per-member EDA observation files: matching members on an exact observation key, per-cycle caching and the control-member join.

- `pt.odb_match_key` -- Integer observation key of every row of an ODB DataFrame.
- `pt.match_member_frames` -- Match the observations of the EDA members of one analysis cycle.
- `pt.eda_match_summary` -- Sum the match statistics of several cycles and recompute the fractions.
- `pt.eda_match_stats` -- The per-cycle match statistics stored in the attributes of an EDA dataset.
- `pt.eda_dataset_match_key` -- The :func:`odb_match_key` key of every observation of an EDA dataset.
- `pt.read_eda_cycle` -- Read and match the member ODB files of one analysis cycle (no cache).
- `pt.eda_cycles` -- The 00 and 12 UTC analysis cycles from ``start`` to ``end``, inclusive.
- `pt.read_eda_members` -- Per-member EDA observations of a date range, matched across the members.
- `pt.eda_control_dataset` -- Tidy ``obs`` Dataset of a control ODB DataFrame (MARS feedback, degrees).
- `pt.read_eda_control` -- Read control (MARS ``type=mfb``) ODB file(s) into one tidy Dataset.
- `pt.eda_control_match_summary` -- Sum the control-join statistics of several cycles and recompute the fractions.
- `pt.eda_control_match_stats` -- The control-join statistics stored in the attributes of a joined dataset.
- `pt.match_eda_control` -- Join the control ODB to the matched EDA members, observation by observation.
- `pt.read_eda_with_control` -- Load the EDA members and the control ODB of a period, joined per observation.

Constants: `pt.EDA_CACHE_VERSION`, `pt.ODB_KEY_COLUMNS`, `pt.ODB_KEY_LATLON_DECIMALS`, `pt.ODB_KEY_LEVEL_DECIMALS`, `pt.EDA_MEMBER_COLUMNS`, `pt.EDA_DEFAULT_VARNO`, `pt.EDA_DECODE_THREADS`, `pt.EDA_CONTROL_TOL_LATLON`, `pt.EDA_CONTROL_TOL_PRESSURE`

## `plotting_tools.readers.grib`

GRIB readers: gridded fields as xarray objects, model-level fields with lnsp and pv, and analysis-minus-first-guess increments on pressure levels.

- `pt.grib_to_dataarray` -- Read a single-parameter GRIB file on a regular lat/lon (or regular Gaussian) grid into a ``DataArray`` with dims ``(number, time, latitude, longitude)``.
- `pt.grib_ml_to_dataset` -- Read a model-level GRIB file (regular lat/lon or Gaussian grid) into a ``Dataset`` that :func:`plot_level_timeseries` accepts: one variable named after the GRIB ...
- `pt.read_ml_fields` -- Read fields on model levels, with the surface pressure and the ``pv``.
- `pt.increment_on_pressure` -- Analysis, first guess and their difference on pressure levels.

Constants: `pt.INCREMENT_METHODS`, `pt.Q_TO_PPMV`

## `plotting_tools.readers.external`

Readers of one-off data sources.

- `pt.read_obstat_gz` -- Read one gzipped obstat file into a tidy observation DataFrame.
- `pt.obstat_to_dataset` -- Read a list of gzipped obstat files into one flat observation Dataset.
- `pt.uars_mls_level_pressure` -- Pressure [hPa] of UARS grid index ``i``: ``1000 * 10 ** (-i / 6)``.
- `pt.uars_mls_day_date` -- Calendar date (``datetime64[D]``) of a UARS-MLS day file.
- `pt.find_uars_mls_files` -- ``(stemp_path, sparam_path)`` of the UARS-MLS days in a folder.
- `pt.read_uars_mls_l3al` -- Read a UARS-MLS L3AL STEMP file (gzipped or plain) into numpy arrays.
- `pt.read_uars_mls_l3lp` -- Read a UARS-MLS L3LP SPARAM file (gzipped or plain) into numpy arrays.
- `pt.read_uars_mls_day` -- Read one UARS-MLS day into a screened Dataset ``(profile, level)``.
- `pt.read_uars_mls_days` -- Read several UARS-MLS days and concatenate them on ``profile``.
- `pt.flag_uars_mls_track_outliers` -- Flag UARS-MLS profiles whose position does not fit the satellite track.

Constants: `pt.OBSTAT_COLUMNS`, `pt.OBSTAT_MISSING`, `pt.UARS_MLS_FILL_LIMIT`, `pt.UARS_MLS_GOOD_MMAF_STAT`, `pt.UARS_MLS_GOOD_QUALITY_TEMP`, `pt.UARS_MLS_LEVEL_INDEX_RANGE`, `pt.UARS_MLS_DAY1`

## `plotting_tools.readers.saber`

TIMED/SABER temperature profiles: download the monthly files and read them.

- `pt.saber_file_name` -- File name of a monthly file, e.g. ``SABER_Temp_O3_H2O_May2010_v2.0.nc``.
- `pt.saber_file_url` -- Address of a monthly file on the SABER data server.
- `pt.download_saber` -- Download the monthly SABER files of the months from ``start`` to ``end``.
- `pt.check_saber_file` -- True if ``path`` is a netCDF file (classic or netCDF-4/HDF5).
- `pt.find_saber_files` -- Monthly SABER files below a folder (recursive), sorted by month.
- `pt.read_saber_month` -- Read the temperature profiles of a monthly SABER file.
- `pt.read_saber_months` -- Read several monthly files (see :func:`read_saber_month`) along ``profile``.

Constants: `pt.SABER_GATS_URL`, `pt.SABER_PRODUCT`, `pt.SABER_FILL`
## `plotting_tools.readers.aura_mls`

Aura MLS Level 2 (L2GP) profiles: download from NASA GES DISC and read.

- `pt.aura_mls_tai93_to_utc` -- Convert MLS TAI-93 times (s since 1993-01-01, with leap seconds) to UTC.
- `pt.aura_mls_file_date` -- Date (``datetime64[D]``) of an MLS L2 day file from its ``YYYYdDDD`` tag.
- `pt.aura_mls_file_urls` -- URLs of the MLS L2 day files between two dates (inclusive).
- `pt.download_aura_mls` -- Download the MLS L2 day files between two dates from GES DISC.
- `pt.check_aura_mls_file` -- True if ``path`` is an HDF5 file with the expected MLS swath.
- `pt.find_aura_mls_files` -- MLS L2 day files below a folder (recursive), sorted by date.
- `pt.read_aura_mls_day` -- Read one MLS L2GP day file into a screened Dataset ``(profile, level)``.
- `pt.read_aura_mls_days` -- Read several MLS L2GP day files and concatenate them on ``profile``.

Constants: `pt.AURA_MLS_GESDISC_URL`, `pt.AURA_MLS_PRODUCT`, `pt.AURA_MLS_VERSION`, `pt.AURA_MLS_FILL`, `pt.AURA_MLS_T_SCREENING`

## `plotting_tools.plotting.axes`

Secondary (pressure, height, model-level) and log-pressure y axes for model-level figures.

- `pt.add_secondary_pl` -- Add a pressure [hPa] scale on the right y-axis of ``ax``.
- `pt.add_secondary_hl` -- Add a geometric height [km] scale on the right y-axis of ``ax``.
- `pt.set_primary_pl` -- Label the primary y-axis of ``ax`` in pressure [hPa].
- `pt.add_secondary_ml` -- Add a model-level scale on the right y-axis of ``ax``.

## `plotting_tools.plotting.timeseries`

Timeseries figures: level-vs-time panels, region-mean lines at selected levels and range-mean lines.

- `pt.plot_level_timeseries` -- Plot (time x model-level) fields or statistics, one row per dataset.
- `pt.plot_region_level_timeseries` -- Line plots of area-mean timeseries at selected levels, per region.
- `pt.plot_level_range_timeseries` -- Draw timeseries of the mean over specified vertical ranges.

## `plotting_tools.plotting.profiles`

Profile figures: observation-departure profiles, spread-skill diagrams, layer statistics and RMS increment profiles.

- `pt.plot_obs_profile` -- Vertical profile of a departure statistic, one line per dataset.
- `pt.plot_spread_skill` -- Reliability (spread-skill) diagram, one line per dataset.
- `pt.plot_layer_profiles` -- Observation statistics per layer against pressure, one panel per experiment.
- `pt.plot_rms_profile` -- Global RMS of an increment (or difference) against pressure.

Constants: `pt.LAYER_PROFILE_STYLES`

## `plotting_tools.plotting.sections`

Section figures: latitude-time (Hovmoller) diagrams and latitude-level sections.

- `pt.plot_hovmoller` -- Latitude-time pcolormesh of the zonal-mean field, one row per dataset.
- `pt.plot_hovmoller_members` -- Latitude-time pcolormesh of the zonal-mean field for each ensemble member of one ``DataArray`` (dims ``number, time, latitude, longitude``), on a common colour scale.
- `pt.plot_obs_hovmoller` -- Latitude-time pcolormesh of binned observation values, one row per layer (``level_var``, formatted with ``level_fmt``) and one column per dataset (``{label: obs ...
- `pt.plot_latitude_section` -- Zonal-mean field: level (y) vs latitude (x), on a date or averaged over a period.

## `plotting_tools.plotting.maps`

Map figures: any gridded field with observation tracks drawn on top.

- `pt.plot_track_map` -- Maps of a field with observation tracks on top, rows = levels.

Constants: `pt.OBS_STYLES`
