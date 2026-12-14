"""General MARS retrievals: request texts, GRIB and ODB files, with an on-disk
cache, atomic writes, a timeout and checks of the retrieved files.

The pieces:

``build_request(verb='retrieve', **keywords)``
    The text of one MARS request (stable keyword order, lists joined with
    ``/``, the target quoted).
``retrieve_grib(target, expver, date, time, param, ...)``
    GRIB fields (any ``type``, ``stream``, ``levtype``, grid or area) into one
    file; several requests can go into the same file.
``retrieve_odb(target, expver, date, time, reportype, ...)``
    ODB (e.g. ``type=mfb`` feedback) into one file.
``retrieve_an_fg(target_prefix, expver, cycle, param, levelist, ...)``
    The analysis and the first guess valid at one cycle, as two GRIB files.
``cycle_times(cycle, offset_hours=3)``
    The dates and times of the retrievals that belong to one analysis cycle.

All retrievals write to a temporary file next to the target and rename it
only after MARS returned 0 and the content check passed. An existing target is
reused if it passes the same check. The checks validate what was requested
(parameters, levels, validity time, expver, number, type, step, grid for GRIB;
date, time, reportype, varno for ODB). Nothing here needs MARS until a
``retrieve_*`` function actually runs, and the ``mars`` client is looked up
only then.

The stand-alone Slurm scripts ``get_grib.sh`` and ``get_odb.sh`` at the top of
the repository retrieve many days in a batch job; these functions are for
interactive and scripted use.
"""

import contextlib
import datetime
import os

__all__ = [
    'MARS_TIMEOUT',
    'MarsRetrievalError',
    'build_request',
    'cycle_times',
    'retrieve_an_fg',
    'retrieve_grib',
    'retrieve_odb',
]

#: Seconds before a MARS call is given up.
MARS_TIMEOUT = 3600

#: Order of the keywords in a request; others follow in the given order and
#: ``target`` always comes last.
_KEYWORD_ORDER = (
    'class', 'stream', 'expver', 'type', 'anoffset', 'date', 'time', 'step',
    'levtype', 'levelist', 'param', 'reportype', 'number', 'grid', 'area',
    'filter',
)

#: Placeholder of the target in a request text; replaced by the temporary file.
_TARGET = '{target}'


class MarsRetrievalError(RuntimeError):
    """A MARS retrieval failed, or returned a file that failed the checks."""


# ------------------------------------------------------------------ requests
def _format_value(value):
    """MARS text of a keyword value: lists joined with ``/``."""
    if isinstance(value, (list, tuple)):
        return '/'.join(_format_value(v) for v in value)
    return str(value)


def build_request(verb='retrieve', **keywords):
    """Text of one MARS request.

    Parameters
    ----------
    verb : str
        The MARS verb, normally ``'retrieve'``.
    **keywords
        MARS keywords. ``None`` values are left out; a list or tuple becomes
        ``a/b/c``; ``cls`` is written ``class``. The common keywords come in
        a fixed order (class, stream, expver, type, anoffset, date, time,
        step, levtype, levelist, param, reportype, number, grid, area,
        filter), other keywords follow in the given order, and ``target``
        comes last, in double quotes. Use ``**{'class': 'od'}`` or ``cls``
        for the keyword that is a Python reserved word.

    Returns
    -------
    str
        One keyword per line, indented by four spaces, ending with a newline::

            retrieve,
                class=od,
                ...
                target="out.grib"
    """
    kw = {}
    for key, value in keywords.items():
        key = 'class' if key == 'cls' else str(key).lower()
        if key in kw:
            raise ValueError(f'MARS keyword {key!r} given twice')
        if value is not None:
            kw[key] = value
    target = kw.pop('target', None)
    ordered = [k for k in _KEYWORD_ORDER if k in kw]
    ordered += [k for k in kw if k not in _KEYWORD_ORDER]
    lines = [f'{k}={_format_value(kw[k])}' for k in ordered]
    if target is not None:
        target = str(target)
        if '"' in target:
            raise ValueError(f'target must not contain a double quote: {target!r}')
        lines.append(f'target="{target}"')
    if not lines:
        return f'{verb}\n'
    return f'{verb},\n' + ',\n'.join('    ' + line for line in lines) + '\n'


def _merge_requests(common, requests):
    """Keyword dicts of the common keywords and the per-request overrides.

    Every request carries all keywords (MARS would inherit missing ones from
    the previous request). ``requests`` is ``None`` for a single request, or a
    list of dicts of keywords that replace the common ones (a ``None`` value
    removes the keyword). ``None`` values are dropped, and ``cls`` is renamed
    ``class``.
    """
    def normal(kw):
        return {('class' if k == 'cls' else k): v for k, v in kw.items()}

    overrides = [{}] if requests is None else [normal(r) for r in requests]
    if not overrides:
        raise ValueError('requests is empty')
    return [{k: v for k, v in {**normal(common), **r}.items() if v is not None}
            for r in overrides]


def _request_texts(merged):
    """Request texts (writing to the placeholder target) of keyword dicts."""
    return [build_request('retrieve', **m, target=_TARGET) for m in merged]


def cycle_times(cycle, offset_hours=3, hours=None):
    """Dates and times of the MARS retrievals that belong to one cycle.

    Parameters
    ----------
    cycle : str or int
        Valid time of the analysis, ``'YYYYMMDDHH'``.
    offset_hours : int
        Hours between the first-guess forecast and the cycle (the forecast
        starts this long before and is valid at the cycle at this step), and
        between the cycle and the analysis date/time of the feedback (MFB)
        file.
    hours : sequence of int, optional
        Allowed hours of day of the cycle (e.g. ``pt.MLS_CYCLE_HOURS`` for
        the 12-h EDA windows 21-09 and 09-21 UTC); ``None`` allows any hour.

    Returns
    -------
    dict
        All dates are ``'YYYYMMDD'`` strings, all times ``'HH'`` strings:

        ``cycle``      the key, ``'YYYYMMDDHH'``
        ``4v_date``, ``4v_time``    the analysis (= the cycle key)
        ``fc_date``, ``fc_time``    base of the first-guess forecast,
                                    ``offset_hours`` before the cycle
        ``fc_step``    ``offset_hours`` (the forecast is valid at the cycle)
        ``mfb_andate``, ``mfb_antime``  analysis date/time of the feedback
                                    (MFB) file, ``offset_hours`` after the
                                    cycle

    The day, month and year rollovers are handled with :mod:`datetime`.
    """
    text = str(cycle).strip()
    if len(text) != 10 or not text.isdigit():
        raise ValueError(f"cycle must be 'YYYYMMDDHH', got {cycle!r}")
    try:
        t0 = datetime.datetime.strptime(text, '%Y%m%d%H')
    except ValueError as exc:
        raise ValueError(f"cycle {cycle!r} is not a valid 'YYYYMMDDHH' time") from exc
    if hours is not None and t0.hour not in tuple(hours):
        raise ValueError(f'cycle hour must be one of {tuple(hours)} UTC, '
                         f'got {t0.hour:02d} in {cycle!r}')
    offset = datetime.timedelta(hours=offset_hours)
    fc, mfb = t0 - offset, t0 + offset
    return {
        'cycle': text,
        '4v_date': t0.strftime('%Y%m%d'), '4v_time': t0.strftime('%H'),
        'fc_date': fc.strftime('%Y%m%d'), 'fc_time': fc.strftime('%H'),
        'fc_step': offset_hours,
        'mfb_andate': mfb.strftime('%Y%m%d'), 'mfb_antime': mfb.strftime('%H'),
    }


# ------------------------------------------------------------ running MARS
def _mars_run(request, workdir, timeout=None):
    """Run ``mars`` on a request text; return ``(returncode, output_text)``."""
    import shutil
    import subprocess
    import tempfile
    timeout = MARS_TIMEOUT if timeout is None else timeout
    mars = shutil.which('mars') or '/usr/local/bin/mars'
    fd, req_path = tempfile.mkstemp(suffix='.req', prefix='mars_', dir=workdir)
    try:
        with os.fdopen(fd, 'w') as fh:
            fh.write(request)
        try:
            proc = subprocess.run([mars, req_path], capture_output=True,
                                  text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout or ''
            if isinstance(out, bytes):
                out = out.decode(errors='replace')
            return -1, out + f'\nmars timed out after {timeout} s'
        return proc.returncode, (proc.stdout or '') + (proc.stderr or '')
    finally:
        with contextlib.suppress(OSError):
            os.remove(req_path)


def _mars_to_file(requests, path, check, what, timeout=None):
    """Retrieve into ``path`` through a temporary file, with a check.

    ``requests`` is a list of complete MARS request texts, each writing to the
    placeholder ``{target}``; they run in one MARS call and append to the same
    file. The temporary
    file is renamed to ``path`` only if every MARS call returns 0 and
    ``check(tmp_path)`` returns no problems (a list of strings); otherwise it
    is deleted and :class:`MarsRetrievalError` is raised with the end of the
    MARS log. An existing ``path`` is left untouched on failure.
    """
    outdir = os.path.dirname(os.path.abspath(path))
    os.makedirs(outdir, exist_ok=True)
    tmp = f'{path}.part{os.getpid()}'
    with contextlib.suppress(OSError):
        os.remove(tmp)
    log = ''
    try:
        # One MARS run, one request file: the retrieves append to the target.
        text = '\n'.join(r.replace(_TARGET, tmp) for r in requests)
        if timeout is None:
            rc, log = _mars_run(text, outdir)
        else:
            rc, log = _mars_run(text, outdir, timeout=timeout)
        if rc != 0:
            raise MarsRetrievalError(
                f'MARS failed for {what} (exit code {rc}). Last log lines:\n'
                + '\n'.join(log.strip().splitlines()[-15:]))
        if not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
            raise MarsRetrievalError(
                f'MARS returned no data for {what}. Last log lines:\n'
                + '\n'.join(log.strip().splitlines()[-15:]))
        problems = check(tmp)
        if problems:
            raise MarsRetrievalError(
                f'MARS data for {what} failed the checks: ' + '; '.join(problems)
                + '\nLast log lines:\n' + '\n'.join(log.strip().splitlines()[-8:]))
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            os.remove(tmp)
    return path


def _use_cached(path, check, overwrite, what):
    """True if ``path`` exists, ``overwrite`` is off, and ``check`` passes."""
    if overwrite or not os.path.exists(path):
        return False
    problems = check(path)
    if problems:
        print(f'cached {what} {path} rejected ({"; ".join(problems)}); retrieving again')
        return False
    print(f'reusing cached {what} {path}')
    return True


def _make_check(check, default):
    """The check function: ``default`` for ``True``, a non-empty-file check
    for ``False``, or ``check`` itself if callable."""
    if callable(check):
        return check
    if check:
        return default

    def non_empty(path):
        return [] if os.path.getsize(path) > 0 else ['file is empty']
    return non_empty


def _retrieve(target, texts, check, what, overwrite, timeout):
    """Cache, MARS call, check and atomic rename shared by the retrievals."""
    if _use_cached(target, check, overwrite, what):
        return target
    print(f'retrieving {what} ...')
    return _mars_to_file(texts, target, check, what, timeout)


# -------------------------------------------- expanding request keywords
def _tokens(value):
    """The ``/``-separated items of a keyword value, as strings."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in _tokens(v)]
    return [t.strip() for t in str(value).split('/') if t.strip()]


def _expand(value, parse=int, advance=lambda x, by: x + by):
    """List of the values of ``a/b/c`` or ``a/to/b[/by/n]``; ``None`` if the
    value is missing or cannot be expanded (names, relative dates, ...)."""
    tokens = _tokens(value)
    if not tokens:
        return None
    out, i = [], 0
    try:
        while i < len(tokens):
            first = parse(tokens[i])
            if i + 2 < len(tokens) and tokens[i + 1].lower() == 'to':
                last, by, i = parse(tokens[i + 2]), 1, i + 3
                if i + 1 < len(tokens) and tokens[i].lower() == 'by':
                    by, i = int(tokens[i + 1]), i + 2
                if by <= 0:
                    return None
                cur = first
                while cur <= last:
                    out.append(cur)
                    cur = advance(cur, by)
            else:
                out.append(first)
                i += 1
    except (ValueError, TypeError):
        return None
    return out


def _parse_date(token):
    if len(token) != 8 or not token.isdigit():
        raise ValueError(token)
    return datetime.datetime.strptime(token, '%Y%m%d')


def _expand_dates(value):
    """List of ``datetime`` (midnight) of a date keyword, or ``None``."""
    return _expand(value, _parse_date,
                   lambda d, by: d + datetime.timedelta(days=by))


def _parse_time(token):
    """``(hour, minute)`` of ``HH``, ``HHMM``, ``HHMMSS`` or ``HH:MM:SS``."""
    token = str(token).strip()
    if ':' in token:
        parts = [int(p) for p in token.split(':')]
        return parts[0], parts[1] if len(parts) > 1 else 0
    if not token.isdigit() or len(token) not in (1, 2, 4, 6):
        raise ValueError(token)
    return (int(token), 0) if len(token) <= 2 else (int(token[:2]), int(token[2:4]))


def _expand_times(value):
    """List of ``(hour, minute)`` of a time keyword, or ``None``."""
    tokens = _tokens(value)
    if not tokens or any(t.lower() in ('to', 'by') for t in tokens):
        return None
    try:
        return [_parse_time(t) for t in tokens]
    except ValueError:
        return None


def _levels_text(levels):
    """``'1..137'`` for consecutive levels, else the sorted list."""
    levels = sorted(levels)
    if levels and levels == list(range(levels[0], levels[-1] + 1)):
        return f'{levels[0]}..{levels[-1]}'
    return str(levels)


def _norm_expver(value):
    text = str(value).strip()
    return text.zfill(4) if text.isdigit() else text


def _parse_param(token):
    """``('id', paramId)`` for ``133``, ``133.128``, ``1.228``; else
    ``('name', shortName)``."""
    if token.replace('.', '', 1).isdigit():
        number, _, table = token.partition('.')
        table = int(table) if table else 128
        return 'id', int(number) + (0 if table == 128 else table * 1000)
    return 'name', token


def _parse_grid(grid):
    """``(dlon, dlat)`` in degrees of ``'1.0/1.0'`` or ``'1.0'``; else ``None``
    (e.g. a Gaussian grid ``'O1280'``)."""
    try:
        values = [float(t) for t in _tokens(grid)]
    except ValueError:
        return None
    if len(values) == 1:
        values *= 2
    return tuple(values) if len(values) == 2 and min(values) > 0 else None


# ------------------------------------------------------------ file checks
def _grib_expectations(requests):
    """What the keywords of the ``requests`` (list of dicts) say a GRIB file
    must contain.

    Returns a dict: ``fields`` (``{(kind, key): {'levels': Counter or None,
    'exact': bool, 'idents': Counter, 'presence': bool}}`` per requested
    parameter; ``idents`` counts the expected ``(validity, step, number,
    level)`` identities, ``presence`` means the number of fields per
    identity is open), and ``valid`` (set of
    ``(validityDate, validityTime)``), ``expver``, ``number``, ``type``,
    ``step`` (sets) and ``grid`` (list of ``(dlon, dlat, has_area)``), each
    ``None`` when not every request gives the keyword in a checkable form.
    """
    from collections import Counter
    exp = {'fields': {}, 'valid': set(), 'expver': set(), 'number': set(),
           'type': set(), 'step': set(), 'grid': []}
    unchecked = set()
    for req in requests:
        dates = _expand_dates(req.get('date'))
        times = _expand_times(req.get('time'))
        steps = [0] if req.get('step') is None else _expand(req.get('step'))
        numbers = [None] if req.get('number') is None else _expand(req.get('number'))
        reps = (len(dates) * len(times) * len(steps) * len(numbers)
                if None not in (dates, times, steps, numbers) else None)
        levels = None
        surface = str(req.get('levtype', '')).lower() == 'sfc'
        if not surface and req.get('levelist') is not None:
            levels = _expand(req['levelist'])
        # one entry per requested (validity, step, member), None if not given
        combos = []
        if reps is not None:
            for d in dates:
                for hour, minute in times:
                    for step in steps:
                        t = d + datetime.timedelta(hours=hour + step, minutes=minute)
                        for number in numbers:
                            combos.append((
                                (int(t.strftime('%Y%m%d')), int(t.strftime('%H%M'))),
                                None if req.get('step') is None else step, number))
        for token in _tokens(req.get('param')):
            field = exp['fields'].setdefault(
                _parse_param(token), {'levels': Counter(), 'exact': True,
                                      'idents': Counter(), 'presence': False})
            if levels is None:
                field['levels'] = None
                if not surface:
                    field['presence'] = True      # open levels: no field count
            elif field['levels'] is not None:
                for lev in levels:
                    field['levels'][lev] += reps or 1
            if reps is None:
                field['exact'] = False
            else:
                for valid, step, number in combos:
                    for lev in (levels or [None]):
                        field['idents'][(valid, step, number, lev)] += 1
        if None in (dates, times, steps):
            unchecked.add('valid')
        else:
            for d in dates:
                for hour, minute in times:
                    for step in steps:
                        t = d + datetime.timedelta(hours=hour + step, minutes=minute)
                        exp['valid'].add((int(t.strftime('%Y%m%d')),
                                          int(t.strftime('%H%M'))))
        for key, values in (
                ('expver', [_norm_expver(t) for t in _tokens(req.get('expver'))] or None),
                ('number', None if req.get('number') is None else numbers),
                ('type', [t.lower() for t in _tokens(req.get('type'))] or None),
                ('step', None if req.get('step') is None else steps)):
            if values is None:
                unchecked.add(key)
            else:
                exp[key].update(values)
        grid = _parse_grid(req.get('grid'))
        if grid is None:
            unchecked.add('grid')
        else:
            exp['grid'].append((*grid, req.get('area') is not None))
    for key in unchecked:
        exp[key] = None
    return exp


def _check_grib_message(handle, exp, found):
    """Problems (set of str) of one GRIB message; its field identity
    ``(validity, step, number, level)`` goes into ``found``."""
    import eccodes

    def get(key):
        try:
            return eccodes.codes_get(handle, key)
        except eccodes.CodesInternalError:
            return None

    problems = set()
    name, pid, level = get('shortName'), get('paramId'), get('level')
    if exp['fields']:
        hits = [spec for (kind, key), spec in exp['fields'].items()
                if (pid == key if kind == 'id' else name == key)]
        if not hits:
            problems.add(f'unexpected field {name}')
        for spec in hits:
            found.setdefault(id(spec), []).append((
                (get('validityDate'), get('validityTime')), get('step'),
                get('number'), level))
    if exp['valid'] is not None and (
            get('validityDate'), get('validityTime')) not in exp['valid']:
        problems.add('validity date/time is not the requested one')
    if exp['number'] is not None and get('number') not in exp['number']:
        problems.add(f"number {get('number')} is not in {sorted(exp['number'])}")
    if exp['expver'] is not None and _norm_expver(get('expver')) not in exp['expver']:
        problems.add(f"expver is not {'/'.join(sorted(exp['expver']))}")
    if exp['type'] is not None and str(get('type')).lower() not in exp['type']:
        problems.add(f"type is not {'/'.join(sorted(exp['type']))}")
    if exp['step'] is not None and get('step') not in exp['step']:
        problems.add(f"step is not {'/'.join(str(s) for s in sorted(exp['step']))}")
    if exp['grid']:
        def matches(dlon, dlat, has_area):
            if get('gridType') != 'regular_ll':
                return False
            if (abs(get('iDirectionIncrementInDegrees') - dlon) > 1e-6
                    or abs(get('jDirectionIncrementInDegrees') - dlat) > 1e-6):
                return False
            return has_area or (get('Ni') == int(round(360 / dlon))
                                and get('Nj') == int(round(180 / dlat)) + 1)
        if not any(matches(*g) for g in exp['grid']):
            problems.add('grid is not the requested regular lat/lon grid')
    if get('typeOfLevel') == 'hybrid' and (
            not get('PVPresent') or (get('numberOfVerticalCoordinateValues') or 0) < 2):
        problems.add('no pv array (vertical coordinate values)')
    return problems


def _check_grib(path, requests):
    """Problems (list of str, empty if fine) found in a retrieved GRIB file.

    ``requests`` is the list of keyword dicts that were sent to MARS (all
    into this file). The file must hold, for every requested ``param`` (a
    GRIB ``shortName`` or a numeric ``paramId`` such as ``133`` or ``130.128``)
    and every requested ``levelist`` (not ``levtype=sfc``) the levels exactly
    once per date/time/step/number combination, and nothing else: the file's
    field identities (validity, step, number, param, level) are compared, with
    their multiplicities, to the requested ones, so a duplicated cycle cannot
    stand in for a missing one (missing and duplicated fields are reported
    per validity). Every
    message must have a validity date/time = ``date`` + ``time`` + ``step``,
    and the requested ``expver``, ``number``, ``type`` and ``step``, a regular
    lat/lon grid of the requested ``grid`` degrees (global unless ``area`` is
    given), and the vertical coordinate array (``pv``) on hybrid levels. A
    check that cannot be derived from the keywords (``grid=O1280``, a name that
    is not a ``shortName``, ...) is skipped.
    """
    import eccodes
    exp = _grib_expectations(requests)
    found, problems, n_msg = {}, set(), 0
    try:
        with open(path, 'rb') as fh:
            while True:
                handle = eccodes.codes_grib_new_from_file(fh)
                if handle is None:
                    break
                n_msg += 1
                try:
                    problems |= _check_grib_message(handle, exp, found)
                finally:
                    eccodes.codes_release(handle)
    except Exception as exc:               # corrupt / truncated GRIB
        return [f'GRIB not readable: {type(exc).__name__}: {exc}']
    if n_msg == 0:
        return ['GRIB is empty']
    for (_, key), spec in exp['fields'].items():
        got = found.get(id(spec), [])
        if not got:
            problems.add(f'no {key} fields')
            continue
        levels = [item[3] for item in got]
        if spec['levels'] is None:
            pass
        elif spec['exact']:
            if sorted(levels) != sorted(spec['levels'].elements()):
                problems.add(f'{key} levels are not '
                             f'{_levels_text(spec["levels"])} as requested '
                             f'({len(got)} fields)')
        elif (set(levels) != set(spec['levels'])
              or len({levels.count(lev) for lev in set(levels)}) != 1):
            problems.add(f'{key} levels are not {_levels_text(spec["levels"])} '
                         f'with equal counts ({len(got)} fields)')
        if spec['exact']:
            problems |= _check_grib_identities(key, spec, got, exp)
    return sorted(problems)


def _check_grib_identities(key, spec, got, exp, max_groups=5):
    """Problems (set of str) of the field identities of one parameter: every
    requested ``(validity, step, number, level)`` combination must be in the
    file as often as requested (once per request), whatever the other
    combinations. ``got`` are the identities found in the file. Missing and
    duplicated/unexpected fields are summarised per validity (and step /
    member if several were requested). Components that cannot be derived from
    the keywords (see ``_grib_expectations``) are left out."""
    from collections import Counter
    parts = [name for name, known in (
        ('valid', exp['valid'] is not None), ('step', exp['step'] is not None),
        ('number', exp['number'] is not None),
        ('level', spec['levels'] is not None)) if known]
    index = {name: i for i, name in enumerate(('valid', 'step', 'number', 'level'))}

    def project(item):
        return tuple(item[index[name]] for name in parts)

    expected = Counter()
    for item, n in spec['idents'].items():
        expected[project(item)] += n
    have = Counter(project(item) for item in got)
    if spec['presence']:                      # open levels: not counted
        expected = Counter(dict.fromkeys(expected, 1))
        have = Counter(dict.fromkeys(have, 1))

    def describe(group):
        texts = []
        for name, value in zip([p for p in parts if p != 'level'], group):
            if name == 'valid':
                hour, minute = divmod(value[1] or 0, 100)
                texts.append(f'{value[0]} {hour:02d}'
                             + (f':{minute:02d}' if minute else '') + ' UTC')
            elif name == 'step' and len(exp['step']) > 1:
                texts.append(f'step {value}')
            elif name == 'number' and len(exp['number']) > 1:
                texts.append(f'member {value}')
        return ' for ' + ', '.join(texts) if texts else ''

    def summarise(counter, what):
        groups = Counter()
        for item, n in counter.items():
            groups[item[:len(parts) - ('level' in parts)]] += n
        lines = [f'{key}: {what} {n} fields{describe(group)}'
                 for group, n in sorted(groups.items(), key=repr)]
        if len(lines) > max_groups:
            lines[max_groups:] = [f'{key}: {what} fields in '
                                  f'{len(lines) - max_groups} more groups']
        return lines

    out = set(summarise(expected - have, 'missing'))
    if not spec['presence']:
        out |= set(summarise(have - expected, 'duplicated or unexpected'))
    return out


def _check_odb(path, date=None, time=None, reportype=None, varno=None):
    """Problems (list of str, empty if fine) found in a retrieved ODB file.

    The file must be readable and non-empty. In addition, if given (as in the
    request: scalars, lists or ``a/to/b``) and if the columns exist in the
    file:

    * ``date`` / ``time``: every row has an ``andate`` / ``antime`` hour of
      the requested combinations (with a single combination, all rows have
      exactly it);
    * ``reportype``: at least one of the requested report types is present
      and no other one;
    * ``varno``: at least one row has one of these ``varno@body``.

    Values that cannot be expanded (``reportype=conventional``) are skipped.
    """
    import earthkit.data as ekd
    dates = None if date is None else _expand_dates(date)
    times = None if time is None else _expand_times(time)
    reportypes = None if reportype is None else _expand(reportype)
    varnos = None if varno is None else _expand(varno)
    cols = []
    if dates is not None and times is not None:
        cols += ['andate', 'antime']
    if reportypes is not None:
        cols.append('reportype')
    if varnos is not None:
        cols.append('varno@body')
    try:
        raw = ekd.from_source('file', path).to_pandas(
            **({'odc_read_odb_kwargs': {'columns': tuple(cols)}} if cols else {}))
    except Exception:                      # e.g. a column the filter dropped
        try:
            raw = ekd.from_source('file', path).to_pandas()
        except Exception as exc:           # unreadable / truncated ODB
            return [f'ODB not readable: {type(exc).__name__}: {exc}']
    if len(raw) == 0:
        return ['ODB is empty']
    problems = []
    if dates is not None and times is not None and {'andate', 'antime'} <= set(raw.columns):
        got = set(zip(raw['andate'].astype(int).tolist(),
                      (raw['antime'].astype(int) // 10000).tolist()))
        want = {(int(d.strftime('%Y%m%d')), h) for d in dates for h, _ in times}
        if (got != want) if len(want) == 1 else not got <= want:
            problems.append(f'andate/antime(hour) {sorted(got)}, expected {sorted(want)}')
    if reportypes is not None and 'reportype' in raw.columns:
        got = set(raw['reportype'].astype(int).unique().tolist())
        if not got & set(reportypes):
            problems.append(f'no reportype {"/".join(str(r) for r in reportypes)}')
        elif got - set(reportypes):
            problems.append(f'unexpected reportype {sorted(got - set(reportypes))}')
    if varnos is not None and 'varno@body' in raw.columns:
        if not raw['varno@body'].isin(varnos).any():
            problems.append(f'no varno {"/".join(str(v) for v in varnos)} rows')
    return problems


# -------------------------------------------------------------- retrievals
def retrieve_grib(target, expver, date, time, param=None, levtype='ml',
                  levelist=None, type='an', stream='oper', cls='od',
                  number=None, step=None, anoffset=None, grid=None, area=None,
                  extra=None, requests=None, overwrite=False, timeout=None,
                  check=True):
    """Retrieve GRIB fields from MARS into one file.

    Parameters
    ----------
    target : str
        Output file (the directory is created). A valid existing file is
        reused unless ``overwrite``.
    expver : str or int
        Experiment version, e.g. ``'0001'`` or ``6284``.
    date, time
        MARS ``date`` and ``time``: ``'YYYYMMDD'`` (or ``'a/to/b'``) and
        ``'HH'`` or ``'HH:MM:SS'``; lists are joined with ``/``.
    param : str, int or list, optional
        MARS ``param``: numbers (``133``, ``'130.128'``) or short names
        (``'q'``). Required unless every dict of ``requests`` gives it. The
        file check compares names with the GRIB ``shortName``; pass
        ``check=False`` or a function for other names.
    levtype : str
        ``'ml'``, ``'pl'``, ``'sfc'``, ...
    levelist : str, int or list, optional
        E.g. ``'1/to/137'``, ``[100, 500]``; not used for ``levtype='sfc'``.
    type, stream, cls : str
        MARS ``type`` (``'an'``, ``'fc'``, ``'4v'``, ...), ``stream`` and
        ``class``.
    number : int or str, optional
        Ensemble member(s).
    step, anoffset : int or str, optional
        Forecast step (hours) and ``anoffset`` of 4D-Var / EDA analyses.
    grid, area : str, optional
        Output grid (``'1.0/1.0'``, ``'O1280'``) and area ``'N/W/S/E'``.
    extra : dict, optional
        Further keywords, written after the known ones (``paramtype``,
        ``timespan``, ``iteration``, ...).
    requests : list of dict, optional
        Several requests into the one file: each dict replaces keywords of
        the common ones above (e.g. ``[{'param': 133, 'levelist': '1/to/137'},
        {'param': 152, 'levelist': 1}]``; a ``None`` value drops the keyword).
        All requests run in one MARS call and append to the target; every
        request carries all keywords.
    overwrite : bool
        Retrieve again even if a valid cached file exists.
    timeout : float, optional
        Seconds before the MARS call is given up (default
        :data:`MARS_TIMEOUT`).
    check : bool or callable
        ``True``: validate the file against the request (see
        :func:`_check_grib`); ``False``: only require a non-empty file; a
        function ``f(path) -> list of problem strings``: use it instead.

    Returns
    -------
    str
        ``target``. The data are written under a temporary name and renamed
        only after MARS returned 0 and the check passed; a failure raises
        :class:`MarsRetrievalError` with the tail of the MARS log and leaves an
        existing ``target`` untouched.
    """
    common = {'class': cls, 'stream': stream, 'expver': expver, 'type': type,
              'anoffset': anoffset, 'date': date, 'time': time, 'step': step,
              'levtype': levtype, 'levelist': levelist, 'param': param,
              'number': number, 'grid': grid, 'area': area, **(extra or {})}
    merged = _merge_requests(common, requests)
    for req in merged:
        if req.get('param') is None:
            raise ValueError('param is required (in the arguments or in every '
                             'dict of requests)')
        if str(req.get('levtype', '')).lower() == 'sfc':
            req.pop('levelist', None)
    check = _make_check(check, lambda p: _check_grib(p, merged))
    what = f'GRIB {os.path.basename(str(target))}'
    return _retrieve(str(target), _request_texts(merged), check, what,
                     overwrite, timeout)


def retrieve_odb(target, expver, date, time, reportype=None, type='mfb',
                 stream='oper', cls='od', number=None, varno=None,
                 filter=None, extra=None, requests=None, overwrite=False,
                 timeout=None, check=True):
    """Retrieve ODB data (e.g. feedback files, ``type='mfb'``) into one file.

    Parameters
    ----------
    target : str
        Output file (the directory is created). A valid existing file is
        reused unless ``overwrite``.
    expver : str or int
        Experiment version.
    date, time
        MARS ``date`` (``'YYYYMMDD'`` or ``'a/to/b'``) and ``time``
        (``'HH:MM:SS'``). For an MFB file these are the analysis date/time of
        the window.
    reportype : int, str or list, optional
        MARS ``reportype`` (e.g. ``5004`` for MLS).
    type, stream, cls : str
        MARS ``type``, ``stream`` and ``class``.
    number : int or str, optional
        Ensemble member(s).
    varno : int or list, optional
        NOT a request keyword: the file check requires rows with one of these
        ``varno@body`` values (e.g. 9 for MLS layers). Restrict the data with
        ``filter``.
    filter : str, optional
        ODB ``filter`` text, e.g. ``'select ... where varno@body==2'``; put in
        single quotes if not quoted already. The file check skips the columns
        the filter dropped.
    extra, requests, overwrite, timeout, check
        As in :func:`retrieve_grib`; ``check=True`` validates date, time,
        reportype and varno as described in :func:`_check_odb`.

    Returns
    -------
    str
        ``target``; see :func:`retrieve_grib` for caching, atomic writes and
        errors.
    """
    if filter is not None and not str(filter).lstrip().startswith(("'", '"')):
        filter = f"'{filter}'"
    common = {'class': cls, 'stream': stream, 'expver': expver, 'type': type,
              'date': date, 'time': time, 'reportype': reportype,
              'number': number, 'filter': filter, **(extra or {})}
    merged = _merge_requests(common, requests)

    def expected(key):
        # All requests go into one file: their values are combined; a request
        # without the keyword leaves it unchecked.
        values = [req.get(key) for req in merged]
        return None if None in values else values

    def default_check(path):
        return _check_odb(path, expected('date'), expected('time'),
                          expected('reportype'), varno)

    check = _make_check(check, default_check)
    what = f'ODB {os.path.basename(str(target))}'
    return _retrieve(str(target), _request_texts(merged), check, what,
                     overwrite, timeout)


def retrieve_an_fg(target_prefix, expver, cycle, param, levelist=None,
                   levtype='ml', with_lnsp=None, cls='od', stream='oper',
                   number=None, grid=None, area=None, fg_hours=3,
                   an_anoffset=12, fg_anoffset=3, extra=None,
                   overwrite=False, timeout=None, check=True):
    """Retrieve the analysis and the first guess valid at one cycle.

    Two GRIB files, both valid at ``cycle``:

    * ``'4v'``: the analysis (``type=4v``, ``anoffset=an_anoffset``,
      ``step=0``, date/time = the cycle);
    * ``'fc'``: the first guess, the forecast from ``fg_hours`` earlier
      (``type=fc``, ``anoffset=fg_anoffset``, ``step=fg_hours``).

    The increment is then ``an - fg``. With model levels each file also holds
    ``lnsp`` (param 152, level 1) as a second request, for the pressure of its
    levels.

    Parameters
    ----------
    target_prefix : str
        The files are ``<target_prefix>_4v.grib`` and ``<target_prefix>_fc.grib``.
    expver : str or int
        Experiment version.
    cycle : str
        Valid time ``'YYYYMMDDHH'`` (see :func:`cycle_times`).
    param, levelist, levtype
        As in :func:`retrieve_grib`.
    with_lnsp : bool, optional
        Add the ``lnsp`` request; default: ``True`` for ``levtype='ml'``.
    cls, stream, number, grid, area, extra, overwrite, timeout, check
        As in :func:`retrieve_grib`.
    fg_hours, an_anoffset, fg_anoffset : int
        Forecast length of the first guess and the ``anoffset`` of the two
        types.

    Returns
    -------
    dict
        ``{'4v': path, 'fc': path}``.
    """
    t = cycle_times(cycle, offset_hours=fg_hours)
    if with_lnsp is None:
        with_lnsp = str(levtype).lower() == 'ml'
    requests = [{'param': param, 'levelist': levelist}]
    if with_lnsp:
        requests.append({'param': 152, 'levelist': 1})
    kinds = {
        '4v': dict(type='4v', anoffset=an_anoffset, date=t['4v_date'],
                   time=t['4v_time'], step=0),
        'fc': dict(type='fc', anoffset=fg_anoffset, date=t['fc_date'],
                   time=t['fc_time'], step=t['fc_step']),
    }
    paths = {}
    for kind, k in kinds.items():
        paths[kind] = retrieve_grib(
            f'{target_prefix}_{kind}.grib', expver, levtype=levtype, cls=cls,
            stream=stream, number=number, grid=grid, area=area, extra=extra,
            requests=requests, overwrite=overwrite, timeout=timeout,
            check=check, **k)
    return paths
