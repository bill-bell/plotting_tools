# AGENTS.md

Guide for AI coding agents that edit this repository (`plotting_tools`:
diagnostics and plots for IFS / EDA / ERA6 experiments). To *use* the library in
an analysis notebook, read `.agents/skills/plotting-tools/SKILL.md` instead.
`CLAUDE.md` is a symlink to this file.

## Layout

```
plotting_tools/            the package (import plotting_tools as pt)
  __init__.py              re-exports every module's __all__ (the _MODULES tuple)
  levels.py                L137 table, named level / tick / layer sets (get_levels)
  regions.py               named region sets (get_regions), area means
  cycles.py                YYYYMMDDHH cycle helpers
  interpolation.py         ml <-> pressure, log-p interpolation, binning, colocation
  stats.py                 obs stats, profiles, spread-skill, zonal means, layer stats, increment summaries
  mars.py                  MARS request building, running, caching, file checks
  readers/                 odb.py, eda.py, grib.py, external.py (OBSTAT, UARS-MLS)
  plotting/                _common.py, axes.py, timeseries.py, profiles.py, sections.py, maps.py
definitions/               ODB lookup tables and L137_def.csv (read relative to the package)
tests/                     pytest smoke tests, one file per area
examples/                  examples.ipynb, uars_mls_example.ipynb, make_example_data.py, data/
get_grib.sh, get_odb.sh    stand-alone Slurm + MARS retrieval scripts
.agents/skills/plotting-tools/   the Agent Skill for users of the library (.claude/skills links to it)
```

`definitions/` stays at the repository root; a non-editable wheel install does
not ship it.

## Conventions

- Style of the code around you. numpy-style docstrings (Parameters / Returns),
  snake_case names, no type hints required. Private helpers start with `_`.
- Plot functions return figures (and axes, optionally the plotted data); they
  never call `savefig` or `plt.show`.
- Heavy or optional imports (codc, earthkit, eccodes, cfgrib, cartopy, pyarrow,
  subprocess) go inside the function that needs them, so `import plotting_tools`
  stays cheap and works without the extras.
- Every module defines `__all__` with its public names. A new function is added
  to that `__all__`; a NEW module must also be added to the `_MODULES` tuple in
  `plotting_tools/__init__.py`. Public names must be unique across modules.
- Level lists, ticks, layers and region sets are named sets in `levels.py` /
  `regions.py` (`get_levels`, `get_regions`). Do not hard-code them again in
  functions; add a named set.
- No personal paths (`/home/...`, `/perm/...`) in the package, tests or
  scripts. Paths are arguments. (Notebooks in `examples/` that need `/perm`
  data say so in their first cell.)
- `pt.ensure_codc()` must run only after a GRIB file was opened in the process,
  otherwise the process aborts at exit ("double free or corruption"). Tests
  do this in `tests/conftest.py`; keep that order in new fixtures.
- Backward-compatible aliases for renamed functions are not wanted: rename
  and update every caller, test and docstring.
- When a public name is added, renamed or removed, update the docs that list
  it: `README.md`, `.agents/skills/plotting-tools/SKILL.md` and
  `.agents/skills/plotting-tools/references/api.md` (regenerate the latter from the
  docstrings: one line per public function, grouped by module).

## Checks (run before reporting a change as done)

```bash
python3 -m pytest -q            # ~205 tests, ~30 s; uses only examples/data, no MARS, no /perm
pyflakes plotting_tools tests   # must be clean
```

Add or update a test for every behaviour change; tests use the Agg backend and
the files in `examples/data`. MARS calls are monkeypatched (`_mars_run`).

## Example data

`examples/data` holds small subsets of real GRIB / ODB files in their original
formats, at most 10 MB in total (`du -sh examples/data`). Regenerate them with
`python3 examples/make_example_data.py` (needs `/perm/ecm3692` and, for the q
files, MARS). `examples/data/README.md` records source, subsetting and size of
each file; update it with any change. The UARS-MLS data are not in the repo.

## Git

Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`),
short imperative subject. No AI attribution (no `Co-authored-by` or
"generated with" lines). Do not commit unless asked.
