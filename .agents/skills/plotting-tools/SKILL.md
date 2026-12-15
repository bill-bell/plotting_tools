---
name: plotting-tools
description: Use the `plotting_tools` Python package (import plotting_tools as pt) to read and plot IFS / EDA / ERA6 experiment diagnostics - model-level GRIB fields (zonal-mean sections, level-vs-time panels, region timeseries, experiment differences), ODB observation departures (profiles, spread-skill / reliability, EDA members), MLS-type layer statistics, humidity / temperature increments on pressure levels, track maps, colocation of model fields with observed profiles, UARS-MLS reading, TIMED/SABER temperature download and reading, and MARS retrievals. Use it when writing or running analysis notebooks or scripts on ECMWF experiment data, or when asked for these plots.
compatibility: Python 3.9+ with numpy, pandas, xarray, matplotlib; extras for GRIB (earthkit-data, eccodes, cfgrib), ODB (pyodc, pyarrow), maps (cartopy) and SABER (netCDF4 or scipy, requests). MARS retrievals need the ECMWF `mars` client.
---

# plotting_tools

Library for EDA / ERA6 experiment diagnostics. Every public function is
`pt.<name>`. The full list with one-line summaries is in
[references/api.md](references/api.md); read a function's docstring
(`help(pt.<name>)`) for its parameters. Do not guess argument names.

## Import

From a notebook in another folder with a symlink `plotting_tools -> <clone of the repo>`:

```python
import sys
sys.path.insert(0, 'plotting_tools')      # the symlink; resolves plotting_tools/plotting_tools/
import plotting_tools as pt
```

If the package was installed with `pip install -e .`, just `import plotting_tools as pt`.
From a script inside the repo: put the repo root on `sys.path`.

## Rules to follow

- **codc hazard.** Call `pt.ensure_codc()` (needed before reading ODB) only
  AFTER a GRIB file has been opened in the process (e.g. with
  `pt.grib_ml_to_dataset`, `pt.read_ml_fields` or cfgrib). Otherwise the process
  aborts at exit with "double free or corruption". Order: open a GRIB file, then
  `pt.ensure_codc()`, then `pt.odb_to_dataset` / `pt.read_odb`.
- Plot functions return figures and never save. Save with `fig.savefig(...)`.
- Most plot functions return `(fig, axes)`; with `return_data=True` they add the
  plotted data as a third item. `plot_obs_profile`, `plot_spread_skill` and
  `plot_rms_profile` always return `(fig, axes, table)` (a DataFrame).
- Several experiments are a dict `{label: Dataset}`; the labels are the legend
  and row names. Differences are `first - second` unless `diff_pair` says otherwise.
- Use the named sets instead of typing lists: `pt.get_levels(name)`,
  `pt.get_regions(name)`; list them with `pt.list_level_sets()` and
  `pt.list_region_sets()`. Regions are `(name, lat_min, lat_max)`.
- Model-level GRIB data are Datasets `(time, hybrid, latitude, longitude)`;
  observation data are flat Datasets with an `obs` dimension (`time`,
  `latitude`, `pressure` [hPa], `fg_depar`, ...).
- `ytype='ml'` means a model-level axis, `ytype='pl'` a pressure axis.
- MARS retrievals take time and need the `mars` client: do not run them in a
  test or by surprise; show the code and let the user run it.
- Use a non-interactive backend (`matplotlib.use('Agg')`) in scripts.

## Read data

```python
# T (or any param) on model levels from GRIB -> Dataset(time, hybrid, latitude, longitude)
exps = {e: pt.grib_ml_to_dataset(f'gribfiles/an_130_{e}.grib') for e in ('0001', '6112')}

pt.ensure_codc()                                   # only after a GRIB file was opened
rs = pt.odb_to_dataset('odbfiles/rs.mfb', columns=pt.RELIABILITY_ODB_COLUMNS, varno=2)
df = pt.read_odb('odbfiles/mls.mfb', columns=pt.MLS_ODB_COLUMNS, varno=9)   # DataFrame
```

## Zonal-mean sections and differences

```python
fig, axes = pt.plot_latitude_section(exps, var='t', ytype='ml', diff=True)       # ml axis
fig, axes, data = pt.plot_latitude_section(
    exps, var='t', ytype='ml', period=('1996-06-01', '1996-06-30'),
    reference='0001', stratopause=True, left_axis='pressure', right_axis='height',
    return_data=True)                                # differences to a reference experiment
level30 = {e: d['t'].sel(hybrid=30) for e, d in exps.items()}
fig, axes = pt.plot_hovmoller(level30, diff=True)            # latitude-time at one level
sec = pt.zonal_time_mean(exps['0001'], 't')          # the numbers behind a section
```

`pt.common_times`, `pt.section_differences`, `pt.select_pressure_range` and
`pt.stratopause` are the building blocks.

## Level timeseries (ml and pl), with differences

```python
# model fields on model levels
fig, axes = pt.plot_level_timeseries(exps, var='t', ytype='ml', diff=True,
                                     time_freq='1D', vlines={'join': '1996-06-02'})
# observation departures on pressure levels, binned onto the L137 layers
rs_pair = {'0001': rs_a, '6112': rs_b}
fig, axes = pt.plot_level_timeseries(rs_pair, var='fg_depar', ytype='pl',
                                     pressure_bins='l137', stat='rms', diff=True)
# means over level bands (model levels for 'ml', hPa for 'pl'); gridded input
# first needs an area mean, e.g. the global mean
glob = {e: pt.area_mean(d, 't', -90, 90).to_dataset() for e, d in exps.items()}
fig, axes = pt.plot_level_range_timeseries(glob, var='t', ytype='ml',
                                           ranges=[(1, 10), (10, 30)])
```

## Region timeseries at chosen levels

```python
fig, axes = pt.plot_region_level_timeseries(
    exps, var='t', pressures=pt.get_levels('timeseries_pressures'),   # or levels=[30, 60]
    regions=pt.get_regions('standard'), diff=True, diff_pair=('6112', '0001'))
```

## Observation profiles, spread-skill and reliability

```python
fig, axes, table = pt.plot_obs_profile({'rs': rs}, var='fg_depar', stat='rms',
                                       pressure_bins='l137')
fig, axes, table = pt.plot_spread_skill({'rs': rs}, spread_scale=0.95 / 0.707,
                                        layers=pt.get_levels('reliability_layers'),
                                        regions=pt.get_regions('reliability'))

# EDA members + control: the six reliability modes in one figure
eda = pt.read_eda_with_control(root, control_files, '20170101', '20170131')
fig, axes, table = pt.plot_spread_skill(pt.eda_reliability_datasets(eda),
                                        spread_scale=0.95 / 0.707)
summary = pt.spread_skill_summary(table)
```

`pt.read_eda_members(root, start, end)` reads only the members (cached per cycle).

## Track maps (needs cartopy)

```python
q = pt.increment_on_pressure({'4v': 'q_4v.grib', 'fc': 'q_fc.grib'}, 'q',
                             scale=pt.Q_TO_PPMV, units='ppmv')   # fg, an, inc on pressure
mls = pt.read_odb('mls.mfb', columns=pt.MLS_ODB_COLUMNS, varno=9,
                  pressure_columns=('p_top', 'p_bottom'),
                  status_flags=True, drop_unflagged=True, keep_time=False)
fig, axes = pt.plot_track_map({'6231': q}, obs={'6231': mls},
                              levels=[100, 50, 10], obs_label='MLS')
```

Any field works (e.g. `var='t', level_dim='hybrid'` for model levels); choose
which observations are drawn at a level with `obs_select`.

## Increments on pressure and layer statistics

```python
incs = {'6231': q}                                     # from increment_on_pressure
fig, ax, summary = pt.plot_rms_profile(incs, pmin=5, pmax=200)   # global RMS vs pressure
summary = pt.increment_summary(incs, levels=[100, 50, 30, 10])    # same table, chosen levels
fig, axes = pt.plot_latitude_section(incs, var='inc', ytype='pl', relative_to='fg',
                                     diff=False)       # zonal-mean increment in % of fg

# per-layer statistics of observations (MLS layers, any p_top / p_bottom table)
stats = pt.layer_stats(mls, {'obs': 'obsvalue', 'ob': 'fg_depar', 'oa': 'an_depar'},
                       stats={'obs': ('mean',), 'ob': ('mean', 'std'),
                              'oa': ('mean', 'std')},
                       relative_to='mean_obs', reduction=('std_oa', 'std_ob'))
fig, axes = pt.plot_layer_profiles({'6231': stats}, obs_name='MLS')
```

`increment_on_pressure` works on files holding only some model levels (pressure
from the GRIB `pv` and `lnsp`, log-p interpolation, no extrapolation).

## Colocation of model fields with observed profiles

```python
res = pt.colocate_profiles(exps['0001'], rs, var='t', max_time_gap=180)  # minutes
table = pt.colocated_to_dataframe(res, valid_only=True)    # obs and model_t side by side
```

The model is matched to the nearest time and grid point and interpolated in
ln(p) to the observed pressures (no extrapolation). Helpers: `pt.great_circle_km`,
`pt.nearest_gridpoint`, `pt.nearest_time`.

## UARS-MLS (data not in the repo)

```python
pairs = pt.find_uars_mls_files('/perm/ecm3692/data/202610_T_profiles/mlsfiles',
                               period=('1996-06-01', '1996-07-01'))
mls = pt.read_uars_mls_days(pairs)                         # Dataset(profile, level), screened
mls = pt.flag_uars_mls_track_outliers(mls)
res = pt.colocate_profiles(exps['0001'], mls, var='t')     # same layout as the profiles
```

The files need access to `/perm/ecm3692`. See `examples/uars_mls_example.ipynb`.

## TIMED/SABER temperature (monthly files from the SABER data server)

```python
# no login needed; about 800 MB per month
res = pt.download_saber('SABER_data', '2010-05', '2010-10')
# -> SABER_data/Temp_O3_H2O/v2.0/2010/SABER_Temp_O3_H2O_May2010_v2.0.nc (data version 2.07), resumable
files = pt.find_saber_files('SABER_data', period=('2010-05-06', '2010-06-04'))
saber = pt.read_saber_months(files, period=('2010-05-06', '2010-06-04'),
                             pressure=[10, 1, 0.1, 0.01])   # ln-p interpolation, no extrapolation
res = pt.colocate_profiles(model, saber, var='t')
```

Without `pressure=` the profiles stay on the native altitude grid with their own
pressure per point (`(profile, level)` pressure, also accepted by
`colocate_profiles`). Time and position are taken where a profile is nearest
`ref_pressure` (1 hPa). The files have no quality flags: `quality_ok` marks
temperatures between 100 and 400 K. SABER looks north or south (latitudes up to
83 degrees on one side, 51 on the other) and switches about every 60 days (yaw
manoeuvre). NASA SPDF holds copies of the same Level 2A data. Downloads are large:
do not run them in a test or by surprise. Command line:
`python -m plotting_tools.readers.saber --start YYYY-MM --end YYYY-MM --dest <folder>`.
See `examples/saber_example.ipynb`.
## Aura MLS v6 Level 2 (download from NASA GES DISC)

```python
# needs h5py and requests; login from the urs.earthdata.nasa.gov entry of ~/.netrc
res = pt.download_aura_mls('MLS_data', '2010-05-01', '2010-10-31')   # ML2T v006 by default
# -> MLS_data/ML2T.006/2010/MLS-Aura_L2GP-Temperature_v06-01-c01_2010dDDD.he5, resumable
files = pt.find_aura_mls_files('MLS_data', period=('2010-05-01', '2010-05-31'))
mls = pt.read_aura_mls_days(files)          # Dataset(profile, level), same names as UARS-MLS
good = mls['T'].where(mls['quality_ok'])    # v6 DQD 3.23.6 screening (pt.AURA_MLS_T_SCREENING)
res = pt.colocate_profiles(model, mls, var='t')
```

Downloads take minutes (about 2.4 MB per day): do not run them in a test or by
surprise. Command line: `python -m plotting_tools.readers.aura_mls --start
YYYY-MM-DD --end YYYY-MM-DD --dest <folder>`. An HTML page instead of HDF5
means the Earthdata account has not authorized "NASA GESDISC DATA ARCHIVE".
See `examples/aura_mls_example.ipynb`.

## MARS retrieval (not executed by default)

```python
# general requests; files are cached, written atomically and checked
pt.retrieve_grib('gribfiles/t.grib', expver='6112', date='19960601/to/19960604',
                 time='00', param='t', levtype='ml', levelist='1/to/64',
                 cls='e6', stream='lwda', grid='2.0/2.0')
# varno is only a check of the file; restrict the data with filter="select ... where varno@body==2"
pt.retrieve_odb('odbfiles/rs.mfb', expver='0001', date='20170101', time='00:00:00',
                reportype='16019/16022/16045/16046', varno=2, stream='oper', cls='ea')
paths = pt.retrieve_an_fg('gribfiles/q_6231', '6231', '2006010221', param=133,
                          levelist='1/to/137', cls='e6', stream='elda', number=0,
                          grid='1.0/1.0')               # {'4v': ..., 'fc': ...}
print(pt.build_request(param='t', levtype='ml'))        # inspect a request text
```

For long retrievals the Slurm scripts `get_grib.sh` and `get_odb.sh` in the repo
root run MARS as batch jobs (`sbatch get_grib.sh <DATE_START> <DATE_END> <EXPVER> [...]`).

## Examples

`examples/examples.ipynb` runs most workflows on the small files in
`examples/data` (see `examples/data/README.md`); `examples/make_example_data.py`
shows the exact MARS request of the q files.
