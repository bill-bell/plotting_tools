#!/usr/bin/env python3
"""Regenerate the small example data files in ``examples/data``.

The files are subsets of the author's data on /perm (read only) plus one MARS
retrieval, kept small (the total must stay below 10 MB) and in their original
formats (GRIB, ODB). See ``examples/data/README.md`` for what each file is.

======================================  =====================================
file                                    source
======================================  =====================================
``t_ml_0001.grib``, ``t_ml_6112.grib``  T, model levels 1-64, 2 deg; 00 UTC of
                                        1-4 June 1996 (ERA5 0001, ERA6 6112)
``rs_2017.mfb``                         radiosonde (varno 2) feedback, EDA
                                        reliability columns, 1 Jan 2017 00 UTC
``mls_6231_2006010221_5004.mfb``        MLS (reportype 5004, varno 9) feedback
                                        of EDA cycle 2006010221, every 2nd
                                        profile, the columns the MLS readers
                                        need
``q_6231_2006010221_4v.grib``           q (8 model levels) + lnsp: 4v analysis
``q_6231_2006010221_fc.grib``           q (8 model levels) + lnsp: 3-h forecast
======================================  =====================================

Usage::

    python3 examples/make_example_data.py [--skip-mars] [--only NAME ...]

The MARS request (the only one) is built in :func:`q_mars_requests`; it needs a
working ``mars`` client and is skipped with ``--skip-mars`` or when its target
files exist (``--force-mars`` retrieves again). Nothing is written outside
``--outdir`` (default: ``examples/data`` next to this script), apart from the
MARS working files in a temporary directory.
"""
import argparse
import contextlib
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# --- sources on /perm (read only) -------------------------------------------
T_DIR = '/perm/ecm3692/data/202610_T_profiles/gribfiles'
T_SOURCES = {
    '0001': 'an_130_0001_ea_oper_19960601-19960701.grib',    # ERA5
    '6112': 'an_130_6112_e6_lwda_19960601-19960701.grib',    # ERA6
}
#: Analysis dates (00 UTC) kept from the T files: the same in both.
T_DATES = (19960601, 19960602, 19960603, 19960604)
T_PARAM = 130
T_LEVELS = tuple(range(1, 65))

RS_SOURCE = ('/perm/ecm3692/data/202610_EDA_reliability/odbfiles/'
             '0001_20170101-20170201_rs_2.mfb')
#: Keep the RS reports of these (andate, antime) analysis cycles.
RS_CYCLES = ((20170101, 0),)

MLS_EXPVER, MLS_CYCLE = '6231', '2006010221'
MLS_SOURCE = ('/perm/ecm3692/data/202612_MLS_q_assimilation/odbfiles/'
              f'mls_{MLS_EXPVER}_e6_elda_{MLS_CYCLE}_5004_n0.mfb')
MLS_VARNO = 9
#: Keep every n-th MLS profile (a profile = the rows of one ``seqno@hdr``).
MLS_PROFILE_STRIDE = 2
#: Columns kept of the MLS feedback: the ODB columns behind ``pt.MLS_ODB_COLUMNS``, plus the
#: ones ``read_odb`` uses to build the time and to filter.
MLS_COLUMNS = [
    'andate', 'antime', 'reportype', 'seqno@hdr', 'lat@hdr', 'lon@hdr',
    'varno@body', 'vertco_reference_1@body', 'vertco_reference_2@body',
    'obsvalue@body', 'fg_depar@body', 'an_depar@body', 'obs_error@errstat',
    'final_obs_error@errstat', 'fg_error@errstat', 'datum_status@body']

# --- the MARS request for the q fields ---------------------------------------
#: Pressures [hPa] the q increments are needed at; the two L137 model levels
#: whose full-level pressure (``pf [hPa]`` in definitions/L137_def.csv)
#: brackets each are retrieved.
Q_PRESSURES = (100, 50, 30, 10)
#: The levels found that way (kept here so the request is readable):
#: 100 hPa: 60 (98.4) / 61 (103.7);  50 hPa: 48 (49.6) / 49 (52.9);
#: 30 hPa: 40 (27.9) / 41 (30.2);  10 hPa: 29 (9.8) / 30 (11.0).
Q_LEVELS = (29, 30, 40, 41, 48, 49, 60, 61)
Q_KWARGS = dict(cls='e6', stream='elda', number=0, grid='1.0/1.0')
Q_TIMEOUT = 3600       # seconds


def _cycle_times(cycle):
    """Date/time of the 4v analysis and of the forecast it is checked against."""
    t0 = pd.Timestamp(f'{cycle[:4]}-{cycle[4:6]}-{cycle[6:8]} {cycle[8:10]}:00')
    fc = t0 - pd.Timedelta(hours=3)
    return {'4v': (t0.strftime('%Y%m%d'), t0.strftime('%H')),
            'fc': (fc.strftime('%Y%m%d'), fc.strftime('%H'))}


def q_mars_requests(expver, cycle, kind, target, cls='e6', stream='elda',
                    number=0, grid='1.0/1.0', levels=Q_LEVELS):
    """MARS request texts for the q (+ lnsp) example file of one cycle.

    Two requests (q on the model levels, lnsp on level 1) that append to the
    same ``target``; same keywords as the library's ``retrieve_an_fg``
    (formerly the q-increment retrieval; class e6, stream elda, number 0, 4v:
    ``anoffset=12, step=0``, fc: ``anoffset=3, step=3`` from 3 h earlier, grid
    1.0/1.0), only ``levelist`` is the short list ``levels`` instead of
    ``1/to/137``.
    """
    date, time = _cycle_times(cycle)[kind]
    anoffset, step = {'4v': (12, 0), 'fc': (3, 3)}[kind]
    out = []
    for param, levelist in ((133, '/'.join(str(lev) for lev in levels)),
                            (152, '1')):
        out.append(
            'retrieve,\n'
            f'    class={cls},\n    stream={stream},\n    expver={expver},\n'
            f'    type={kind},\n    anoffset={anoffset},\n'
            f'    date={date},\n    time={time},\n    step={step},\n'
            f'    levtype=ml,\n    levelist={levelist},\n    param={param},\n'
            f'    number={number},\n    grid={grid},\n    target="{target}"\n')
    return out


# --- helpers -----------------------------------------------------------------
def _size(path):
    return os.path.getsize(path)


def _grib_subset(src, dst, dates, levels, param):
    """Copy the messages of ``param`` on ``levels`` at 00 UTC of ``dates``."""
    import eccodes
    n = 0
    with open(src, 'rb') as fin, open(dst, 'wb') as fout:
        while True:
            h = eccodes.codes_grib_new_from_file(fin)
            if h is None:
                break
            try:
                if (eccodes.codes_get(h, 'paramId') == param
                        and eccodes.codes_get(h, 'dataDate') in dates
                        and eccodes.codes_get(h, 'dataTime') == 0
                        and eccodes.codes_get(h, 'level') in levels):
                    fout.write(eccodes.codes_get_message(h))
                    n += 1
            finally:
                eccodes.codes_release(h)
    expected = len(dates) * len(levels)
    if n != expected:
        raise RuntimeError(f'{src}: {n} messages found, expected {expected}')
    return n


def write_odb(df, path):
    """Write a DataFrame as an ODB file, keeping the column dtypes.

    Integer columns stay integer. Float columns are stored as ODB ``REAL``
    (4 bytes) when every value is exactly representable as float32, else as
    ``DOUBLE``: pyodc would turn integer-valued float columns into integers, so
    the type of every float column is given explicitly. Both read back as
    float64. The writer may reorder the columns; names, dtypes and values are
    checked after reading the file back.
    """
    import pyodc
    types = {}
    for col in df.columns:
        if df[col].dtype == np.float64:
            exact = np.array_equal(df[col].to_numpy().astype(np.float32),
                                   df[col].to_numpy(), equal_nan=True)
            types[col] = pyodc.REAL if exact else pyodc.DOUBLE
    with open(path, 'wb') as fh:
        pyodc.encode_odb(df.reset_index(drop=True), fh,
                         rows_per_frame=100000, types=types)
    back = pyodc.read_odb(path, single=True)
    # pyodc may reorder the columns; compare by name
    if not (set(back.columns) == set(df.columns)
            and all(back[c].dtype == df[c].dtype for c in df.columns)
            and all(np.array_equal(back[c].to_numpy(), df[c].to_numpy(),
                                   equal_nan=df[c].dtype.kind == 'f')
                    for c in df.columns)):
        raise RuntimeError(f'{path}: read-back differs from what was written')


def make_t(outdir):
    for expver, name in T_SOURCES.items():
        dst = os.path.join(outdir, f't_ml_{expver}.grib')
        n = _grib_subset(os.path.join(T_DIR, name), dst, T_DATES, T_LEVELS,
                         T_PARAM)
        print(f'{dst}: {n} messages, {_size(dst)} bytes')


def make_rs(outdir):
    import pyodc
    df = pyodc.read_odb(RS_SOURCE, single=True)
    keep = np.zeros(len(df), dtype=bool)
    for andate, antime in RS_CYCLES:
        keep |= ((df['andate'] == andate) & (df['antime'] == antime)).to_numpy()
    dst = os.path.join(outdir, 'rs_2017.mfb')
    write_odb(df[keep], dst)
    print(f'{dst}: {keep.sum()} rows, {_size(dst)} bytes')


def make_mls(outdir):
    import pyodc
    df = pyodc.read_odb(MLS_SOURCE, single=True)
    df = df[df['varno@body'] == MLS_VARNO]
    seqno = np.sort(df['seqno@hdr'].unique())
    df = df[df['seqno@hdr'].isin(seqno[::MLS_PROFILE_STRIDE])]
    dst = os.path.join(outdir, f'mls_{MLS_EXPVER}_{MLS_CYCLE}_5004.mfb')
    write_odb(df[MLS_COLUMNS].drop(columns='seqno@hdr'), dst)
    print(f'{dst}: {len(df)} rows ({len(seqno[::MLS_PROFILE_STRIDE])} profiles), '
          f'{_size(dst)} bytes')


def make_q(outdir, force=False):
    """One MARS call (request file) that retrieves both q files."""
    mars = shutil.which('mars') or '/usr/local/bin/mars'
    dsts = {kind: os.path.join(outdir, f'q_{MLS_EXPVER}_{MLS_CYCLE}_{kind}.grib')
            for kind in ('4v', 'fc')}
    if all(os.path.exists(p) for p in dsts.values()) and not force:
        print('q files exist; not retrieved again (--force-mars)')
        return
    with tempfile.TemporaryDirectory(prefix='mars_example_') as tmp:
        targets = {kind: os.path.join(tmp, f'{kind}.grib') for kind in dsts}
        text = '\n'.join(
            '\n'.join(q_mars_requests(MLS_EXPVER, MLS_CYCLE, kind, targets[kind],
                                      **Q_KWARGS))
            for kind in dsts)
        req = os.path.join(tmp, 'request.req')
        with open(req, 'w') as fh:
            fh.write(text)
        print(f'retrieving the q files ...\n{text}')
        proc = subprocess.run([mars, req], capture_output=True, text=True,
                              timeout=Q_TIMEOUT, cwd=tmp)
        print(proc.stdout[-2000:], proc.stderr[-2000:])
        if proc.returncode != 0 or not all(os.path.exists(t)
                                           for t in targets.values()):
            raise RuntimeError(f'mars failed ({proc.returncode})')
        for kind, dst in dsts.items():
            shutil.move(targets[kind], dst)
    for dst in dsts.values():
        print(f'{dst}: {_size(dst)} bytes')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--outdir', default=os.path.join(HERE, 'data'),
                        help='output directory (default: examples/data)')
    parser.add_argument('--only', nargs='+', choices=('t', 'rs', 'mls', 'q'),
                        help='make only these files (default: all)')
    parser.add_argument('--skip-mars', action='store_true',
                        help='do not retrieve the q files from MARS')
    parser.add_argument('--force-mars', action='store_true',
                        help='retrieve the q files again even if they exist')
    args = parser.parse_args(argv)
    todo = set(args.only or ('t', 'rs', 'mls', 'q'))
    if args.skip_mars:
        todo.discard('q')
    os.makedirs(args.outdir, exist_ok=True)
    if 't' in todo:
        make_t(args.outdir)
    if 'rs' in todo:
        make_rs(args.outdir)
    if 'mls' in todo:
        make_mls(args.outdir)
    if 'q' in todo:
        make_q(args.outdir, force=args.force_mars)
    return 0


if __name__ == '__main__':
    with contextlib.suppress(BrokenPipeError):
        sys.exit(main())
