# Example data

Small subsets (about 9.3 MB in total, limit 10 MB) of real data, in their
original formats (GRIB, ODB). They are used by the examples notebook and by the
tests. No UARS-MLS data is included (it stays in `/perm`).

Regenerate with `python3 examples/make_example_data.py` (needs read access to
`/perm/ecm3692` and, for the q files, a working `mars` client; `--skip-mars`
leaves the q files alone, they are also not retrieved again if they exist).
Check the files with `python3 -m pytest -q` from the repository root (the tests use only these files).

| file | bytes | content |
|---|---|---|
| `t_ml_0001.grib` | 2,692,096 | T (param 130), ERA5 (expver 0001), model levels 1-64, 2 deg grid of the source (regular Gaussian, 96 x 48), 00 UTC on 1, 2, 3 and 4 June 1996 (256 messages) |
| `t_ml_6112.grib` | 2,693,120 | the same for ERA6 (expver 6112) |
| `rs_2017.mfb` | 1,368,772 | radiosonde feedback (varno 2, reportypes 16019/16022/16045/16046), ERA5, analysis cycle 2017-01-01 00 UTC, 53,251 rows, the 14 columns of the source (all of `RELIABILITY_ODB_COLUMNS` plus `andate`, `antime`, `reportype`, `varno@body`, `datum_status@body`, `vertco_type@body`) |
| `mls_6231_2006010221_5004.mfb` | 908,195 | MLS feedback (reportype 5004, varno 9 = layer precipitable water) of experiment 6231, EDA cycle 2006-01-02 21 UTC (ODB `andate` 20060103, `antime` 0); every 2nd profile (777 of 1554), 26,413 rows, 15 columns: the ODB columns behind the output columns `pt.MLS_ODB_COLUMNS` (MLS layer values, errors, flags, `seqno@hdr`) plus `andate`, `antime`, `reportype`, `varno@body` |
| `q_6231_2006010221_4v.grib` | 838,080 | q (param 133) on model levels 29, 30, 40, 41, 48, 49, 60, 61 and lnsp (param 152, level 1); type 4v analysis valid 2006-01-02 21 UTC, 1 deg grid, member 0 (9 messages, `pv` array of 276 values for the 137 levels) |
| `q_6231_2006010221_fc.grib` | 763,080 | the same fields from the first-guess forecast (type fc, base 2006-01-02 18 UTC, step 3, valid 21 UTC) |

## Sources and subsetting

* **T**: `/perm/ecm3692/data/202610_T_profiles/gribfiles/an_130_0001_ea_oper_19960601-19960701.grib`
  and `an_130_6112_e6_lwda_19960601-19960701.grib` (20,951,040 bytes each, 31
  days at 00 UTC x 64 levels). The GRIB messages of 1-4 June 1996 are copied
  unchanged (same time steps in both files).
* **Radiosondes**: `/perm/ecm3692/data/202610_EDA_reliability/odbfiles/0001_20170101-20170201_rs_2.mfb`
  (109,566,620 bytes, 3,212,690 rows, 64 analysis cycles). Only the rows with
  `andate == 20170101` and `antime == 0` are kept; all columns of the source are
  kept. With the single cycle `plot_level_timeseries(..., ytype='pl')` has one time column.
* **MLS feedback**: `/perm/ecm3692/data/202612_MLS_q_assimilation/odbfiles/mls_6231_e6_elda_2006010221_5004_n0.mfb`
  (7,639,349 bytes, 104,067 rows: varno 9 and varno 206). Kept: varno 9 only,
  every 2nd profile (profile = one `seqno@hdr`), and the columns listed above.
  Reading the MLS columns on the subset gives the same columns and dtypes as on the
  source (24,216 used and 2,197 rejected layers).
* **q**: retrieved new from MARS (one MARS call, two requests per file; the
  exact text is built by `q_mars_requests` in `examples/make_example_data.py`).
  Same keywords as the former q-increment retrieval, now `pt.retrieve_an_fg` (class e6, stream elda, expver
  6231, number 0, grid 1.0/1.0), but only 8 model levels instead of 1/to/137:
  the two L137 levels whose full-level pressure (`pf [hPa]` of
  `definitions/L137_def.csv`) brackets each of 100, 50, 30 and 10 hPa.

  | pressure | levels (pf [hPa]) |
  |---|---|
  | 100 hPa | 60 (98.4), 61 (103.7) |
  | 50 hPa | 48 (49.6), 49 (52.9) |
  | 30 hPa | 40 (27.9), 41 (30.2) |
  | 10 hPa | 29 (9.8), 30 (11.0) |

  Request for the analysis (the second one, for the lnsp, has `levelist=1,
  param=152`; the forecast files uses `type=fc, anoffset=3, date=20060102,
  time=18, step=3`):

  ```
  retrieve, class=e6, stream=elda, expver=6231, type=4v, anoffset=12,
      date=20060102, time=21, step=0, levtype=ml, levelist=29/30/40/41/48/49/60/61,
      param=133, number=0, grid=1.0/1.0, target="..."
  ```

## Notes on the ODB files

* They are written with `pyodc`; the writer may order the columns differently
  from the source. Names, integer/float dtypes and values are identical to the
  source (checked when the files are written). Floating-point columns whose
  values are exactly float32 (all of them here) are stored as 4-byte ODB `REAL`
  to save space; they read back as float64 like the source.
* `pt.odb_to_dataset` of the radiosonde subset gives the same values as the
  source for the same rows. Its `pressure` is float32, while the full source
  file gives float64: this is not a property of the data, pandas switches the
  precision of `float32 / 100.0` for large arrays (here 3.2 million rows against
  53,251), apparently through numexpr.
* The q levels are chosen from the `pf` column of `L137_def.csv`, which is for a
  standard surface pressure. The levels at 10-50 hPa have `b = 0`, so their
  pressure does not depend on the surface pressure; at 60 and 61 (100 hPa) `b`
  is about 0.0003-0.0006, i.e. the pressure moves by well under 0.1 hPa for a
  50 hPa change of the surface pressure.
