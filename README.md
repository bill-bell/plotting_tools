# plotting_tools

Python tools for diagnosing IFS / EDA / ERA6 experiments:

- model-level fields from GRIB: level-vs-time panels, region timeseries, zonal-mean
  sections and differences between experiments (model-level or pressure axis);
- observation-space departures from ODB (radiosondes, GNSS-RO, obstat files):
  profiles, level timeseries, Hovmoeller diagrams;
- EDA spread-skill / reliability diagrams, including per-member EDA files and
  a control run;
- MLS-type layer observations and humidity / temperature increments on
  pressure levels (statistics, profiles, zonal sections);
- track maps: any gridded field with observation tracks on top;
- colocation of model fields with observed profiles (radiosondes, UARS-MLS, Aura MLS, SABER);
- Aura MLS v6 Level 2 profiles: download from NASA GES DISC (Earthdata `.netrc`
  login) and screened reading;
- TIMED/SABER temperature: monthly files from the SABER data server, read and
  optionally interpolated to fixed pressure levels;
- MARS retrievals (GRIB and ODB) from Python, plus two Slurm scripts.

```python
import plotting_tools as pt

fig, axes = pt.plot_level_timeseries(datasets, var='t', ytype='ml', diff=True)
```

The plot functions return figures; they never save them.

## Examples

| notebook | content | data |
|---|---|---|
| `examples/examples.ipynb` | zonal-mean sections, level and region timeseries with differences, EDA reliability, track maps, colocation, MARS retrieval (shown, not executed) | `examples/data` (about 9 MB, in the repo) |
| `examples/aura_mls_example.ipynb` | Aura MLS v6 temperature, May-Oct 2010: download (shown), screening, profile maps, zonal-mean sections and band time series in the upper stratosphere and mesosphere | the downloaded `.he5` files (about 440 MB); the notebook names the folder, data not in the repo |
| `examples/uars_mls_example.ipynb` | UARS-MLS temperature profiles colocated with two experiments (ERA5 0001, ERA6 6112): profile and latitude-band differences | `/perm/ecm3692/data/202610_T_profiles/`; **needs access to `/perm/ecm3692`**, the data are not shared and not in the repo |
| `examples/saber_example.ipynb` | TIMED/SABER temperature, May-Oct 2010: download (shown), profiles on the native grid, the yaw cycle, zonal-mean temperature on pressure levels | the monthly `.nc` files (about 850 MB each); the notebook names the folder, data not in the repo |

`examples/data/README.md` describes the example files;
`examples/make_example_data.py` regenerates them.

## Install and import

The package needs numpy, pandas, xarray, matplotlib and scipy. Optional
libraries are imported only when a function needs them: GRIB (`earthkit-data`,
`eccodes`, `cfgrib`), ODB (`pyodc`, `pyarrow`), maps (`cartopy`), SABER
(`netCDF4` or `scipy`, `requests`), Aura MLS (`h5py`, `requests`).

**Option 1: symlink and `sys.path` (no installation).** The notebooks keep a
symlink to a clone of this repository next to them:

```bash
ln -s /perm/ecm3692/plotting_tools plotting_tools     # in the notebook folder
```

```python
import sys
sys.path.insert(0, 'plotting_tools')        # the symlink; finds plotting_tools/plotting_tools/
import plotting_tools as pt
```

**Option 2: editable install** (inside the repository):

```bash
pip install -e .                 # core dependencies
pip install -e '.[grib,odb,maps,mls,test]'    # with the extras
```

Extras: `grib`, `odb`, `maps`, `test`.

### The codc hazard

ODB files are read with `codc`; call `pt.ensure_codc()` once before
`pt.read_odb` / `pt.odb_to_dataset` to make `import codc` work. If it runs
**before** a GRIB file has been opened in the process (eccodes, cfgrib or
earthkit), the process aborts at exit with `double free or corruption`. Open a
GRIB file first, then call `pt.ensure_codc()`, then read ODB.
`tests/conftest.py` does this for the tests.

## Layout

| path | content |
|---|---|
| `plotting_tools/levels.py` | L137 table (`pt.load_l137`), named pressure-level / tick / layer sets (`pt.get_levels`, `pt.list_level_sets`) |
| `plotting_tools/regions.py` | named latitude-band sets (`pt.get_regions`, `pt.list_region_sets`), area means |
| `plotting_tools/cycles.py` | `YYYYMMDDHH` analysis-cycle helpers |
| `plotting_tools/interpolation.py` | model level <-> pressure, log-p interpolation, binning, colocation with observed profiles |
| `plotting_tools/stats.py` | observation statistics, profiles, spread-skill, zonal / time means and differences, layer statistics, increment summaries |
| `plotting_tools/mars.py` | MARS requests: `pt.build_request`, `pt.retrieve_grib`, `pt.retrieve_odb`, `pt.retrieve_an_fg` |
| `plotting_tools/readers/` | `odb.py` (ODB), `eda.py` (EDA members and control), `grib.py` (GRIB, increments), `external.py` (obstat, UARS-MLS), `aura_mls.py` (Aura MLS L2: GES DISC download, reader), `saber.py` (TIMED/SABER monthly files: download, reader) |
| `plotting_tools/plotting/` | `timeseries.py`, `profiles.py`, `sections.py`, `maps.py`, `axes.py` (secondary axes), `_common.py` |
| `definitions/` | ODB lookup tables and `L137_def.csv` |
| `tests/` | pytest smoke tests on the example data |
| `examples/` | notebooks, `make_example_data.py`, `data/` |
| `get_grib.sh`, `get_odb.sh` | Slurm + MARS retrieval scripts |
| `.agents/skills/plotting-tools/` | Agent Skill for using the library (see below) |
| `AGENTS.md` | guide for coding agents editing the repository (`CLAUDE.md` links to it) |

The complete list of public functions, one line each, is in
`.agents/skills/plotting-tools/references/api.md`; `help(pt)` shows the modules and
main entry points, `help(pt.<name>)` a function.

### Level and region sets

Standard lists live in one place and are used by name:

```python
pt.list_level_sets()                       # table of the named level / tick / layer sets
levels = pt.get_levels('timeseries_pressures')   # a new list each time
pt.list_region_sets()
regions = pt.get_regions('standard')       # [('Global', -90, 90), ('NH', 23.5, 90), ...]
```

## MARS retrieval

**From Python** (`plotting_tools/mars.py`): general requests with an on-disk cache,
atomic writes, a timeout and checks of the retrieved file. Needs the `mars`
client.

```python
pt.retrieve_grib('gribfiles/t.grib', expver='6112', date='19960601/to/19960604',
                 time='00', param='t', levtype='ml', levelist='1/to/64',
                 cls='e6', stream='lwda', grid='2.0/2.0')
pt.retrieve_odb('odbfiles/mls.mfb', expver='6231', date='20060103', time='00:00:00',
                reportype=5004, stream='elda', cls='e6', number=0, varno=9)
pt.retrieve_an_fg('gribfiles/q_6231', '6231', '2006010221', param=133,
                  levelist='1/to/137', cls='e6', stream='elda', number=0,
                  grid='1.0/1.0')           # analysis (4v) and first guess (fc) files
```

**Slurm scripts** for long retrievals of many days; run them from the folder
where `gribfiles/`, `odbfiles/` and `log/` should be created
(`sbatch script.sh <arguments>`):

```bash
sbatch get_grib.sh <DATE_START> <DATE_END> <EXPVER> [PARAM] [STREAM] [CLASS] [LEVTYPE] [LEVELIST] [NUMBER] [TIME] [TYPE] [GRID] [AREA]
#   defaults: PARAM=130 STREAM=enda CLASS=e6 LEVTYPE=ml LEVELIST=1/to/137 NUMBER=0 TIME=00:00:00 TYPE=an GRID=24
#   writes gribfiles/<TYPE>_<PARAM>_<EXPVER>_<CLASS>_<STREAM>_<DATE_START>-<DATE_END>[_<AREA>].grib

sbatch get_odb.sh <DATE_START> <DATE_END> <EXPVER> [CLASS] [STREAM] [TYPE] [REPTYPES] [NUMBER] [GET_MEMBERS] [FILTER] [CYCLE]
#   defaults: CLASS=e6 STREAM=enda TYPE=mfb REPTYPES=all NUMBER=0 GET_MEMBERS=false FILTER=false CYCLE=00:00:00/12:00:00
#   REPTYPES: all | gnssro | one report type number | (anything else: radiosondes)
#   FILTER: false | true | surf | a varno number
#   writes odbfiles/<EXPVER>_<CLASS>_<STREAM>_<DATE_START>-<DATE_END>_<REPTYPES>_<FILTER>.<TYPE>
```

Dates are `YYYYMMDD`. The usage header of each script has the details.

## Tests and checks

```bash
python3 -m pytest -q            # ~205 tests, ~30 s; example data only, no MARS, no /perm
pyflakes plotting_tools tests
```

The tests use the Agg backend and the files in `examples/data`.

## Agent skill

`.agents/skills/plotting-tools/` is an [Agent Skill](https://agentskills.io): a
`SKILL.md` with the import recipe, the codc hazard and short code for the common
workflows, plus `references/api.md`. Coding agents that read project skills
(Claude Code, opencode, Codex, Copilot, Cursor) find it automatically when
started **inside this repository** (`.claude/skills` is a symlink to
`.agents/skills`; `CLAUDE.md` is a symlink to `AGENTS.md`).

To make the skill available when you work in **other folders** (for example the
notebook folders), link it into your user-level skill folders once:

```bash
mkdir -p ~/.agents/skills ~/.claude/skills
ln -s /perm/ecm3692/plotting_tools/.agents/skills/plotting-tools ~/.agents/skills/plotting-tools
ln -s /perm/ecm3692/plotting_tools/.agents/skills/plotting-tools ~/.claude/skills/plotting-tools
```

`/perm/ecm3692/plotting_tools` is the clone the notebooks use; replace it with the
absolute path of your own clone. `~/.agents/skills` is read by opencode, Codex,
Copilot and Cursor, `~/.claude/skills` by Claude Code (and also by opencode,
Copilot and Cursor).
