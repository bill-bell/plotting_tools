"""MARS requests: the request texts are built and checked, MARS is never called.

``_mars_run`` (the function that would start the ``mars`` client) is replaced
by a fake that records the request and writes the target file. The tests of
the retrieval functions also replace the GRIB / ODB content checks by ones that
accept anything; the checks themselves are tested on the example files.
"""
import os
import re
import shutil

import pytest

import plotting_tools as pt
import plotting_tools.mars as mars

# The request texts of the MLS feedback and humidity increment retrievals that
# the general functions replaced (the old function names are gone).
OLD_MLS_REQUEST = (
    'retrieve,\n'
    '    class=e6,\n    stream=elda,\n    expver=6231,\n'
    '    type=mfb,\n    date=20060103,\n    time=00:00:00,\n'
    '    reportype=5004,\n    number=0,\n    target="{target}"\n')

OLD_Q_REQUEST = (
    'retrieve,\n'
    '    class=e6,\n    stream=elda,\n    expver=6231,\n'
    '    type={type},\n    anoffset={anoffset},\n'
    '    date=20060102,\n    time={time},\n'
    '    step={step},\n    levtype=ml,\n'
    '    levelist={levelist},\n    param={param},\n'
    '    number=0,\n    grid=1.0/1.0,\n    target="{{target}}"\n')

OLD_Q_REQUESTS = {
    '4v': '\n'.join(
        OLD_Q_REQUEST.format(type='4v', anoffset=12, time=21, step=0,
                             levelist=lev, param=par)
        for par, lev in ((133, '1/to/137'), (152, 1))),
    'fc': '\n'.join(
        OLD_Q_REQUEST.format(type='fc', anoffset=3, time=18, step=3,
                             levelist=lev, param=par)
        for par, lev in ((133, '1/to/137'), (152, 1))),
}

Q_REQUESTS = [{'param': 133, 'levelist': '1/to/137'},
              {'param': 152, 'levelist': 1}]

# The 8 levels of the q example files.
EXAMPLE_LEVELS = '29/30/40/41/48/49/60/61'


def target_as_placeholder(request):
    """The request text as the old functions had it: ``target="{target}"``."""
    return re.sub(r'target="[^"]+"', 'target="{target}"', request)


@pytest.fixture
def fake_mars(monkeypatch):
    """Record the calls of ``_mars_run``; no MARS, no content checks."""
    calls = []

    def run(request, workdir, timeout=None):
        calls.append({'request': request, 'workdir': workdir, 'timeout': timeout})
        for target in re.findall(r'target="([^"]+)"', request):
            with open(target, 'ab') as fh:
                fh.write(b'data')
        return 0, 'fake mars: ok'

    monkeypatch.setattr(mars, '_mars_run', run)
    monkeypatch.setattr(mars, '_check_odb', lambda *a, **k: [])
    monkeypatch.setattr(mars, '_check_grib', lambda *a, **k: [])
    return calls


# ---------------------------------------------------------- build_request
def test_build_request_text():
    text = mars.build_request(
        'retrieve', cls='od', stream='oper', expver='0001', type='an',
        date=20200101, time=[0, 12], levtype='ml', levelist=[1, 2, 3],
        param='130', target='out.grib')
    assert text == (
        'retrieve,\n    class=od,\n    stream=oper,\n    expver=0001,\n'
        '    type=an,\n    date=20200101,\n    time=0/12,\n    levtype=ml,\n'
        '    levelist=1/2/3,\n    param=130,\n    target="out.grib"\n')


def test_build_request_order_is_stable_and_target_last():
    a = mars.build_request(target='t', param=130, date=1, paramtype='base',
                           **{'class': 'e6'}, expver=1, timespan='none')
    b = mars.build_request(expver=1, cls='e6', paramtype='base', date=1,
                           timespan='none', param=130, target='t')
    assert a == b          # known keywords in a fixed order, others as given
    lines = [line.strip().rstrip(',') for line in a.splitlines()[1:]]
    assert lines == ['class=e6', 'expver=1', 'date=1', 'param=130',
                     'paramtype=base', 'timespan=none', 'target="t"']


def test_build_request_drops_none_and_handles_no_keywords():
    assert mars.build_request(param=None, grid=None) == 'retrieve\n'
    assert mars.build_request('list', date=1) == 'list,\n    date=1\n'
    assert mars.build_request(date=1, target=None) == 'retrieve,\n    date=1\n'


def test_build_request_rejects_bad_input():
    with pytest.raises(ValueError, match='twice'):
        mars.build_request(cls='od', **{'class': 'e6'})
    with pytest.raises(ValueError, match='double quote'):
        mars.build_request(target='a"b')


# ----------------------------------------------------------- cycle times
def test_cycle_times():
    t = pt.cycle_times('2006010221')
    assert t == {
        'cycle': '2006010221',
        '4v_date': '20060102', '4v_time': '21',
        'fc_date': '20060102', 'fc_time': '18', 'fc_step': 3,
        'mfb_andate': '20060103', 'mfb_antime': '00',
    }
    t = pt.cycle_times(2006123109)
    assert (t['fc_date'], t['fc_time']) == ('20061231', '06')
    assert (t['mfb_andate'], t['mfb_antime']) == ('20061231', '12')
    t = pt.cycle_times('2005123121')                           # year rollover
    assert (t['mfb_andate'], t['mfb_antime']) == ('20060101', '00')
    t = pt.cycle_times('2006030100')                           # month rollover
    assert (t['fc_date'], t['fc_time']) == ('20060228', '21')
    t = pt.cycle_times('2008030100')                           # leap year
    assert (t['fc_date'], t['fc_time']) == ('20080229', '21')
    assert pt.MLS_CYCLE_HOURS == (9, 21)


def test_cycle_times_offset_and_hours():
    t = pt.cycle_times('2006010102', offset_hours=6)
    assert (t['fc_date'], t['fc_time'], t['fc_step']) == ('20051231', '20', 6)
    assert (t['mfb_andate'], t['mfb_antime']) == ('20060101', '08')
    assert pt.cycle_times('2006010215')['4v_time'] == '15'     # any hour
    with pytest.raises(ValueError, match='cycle hour'):
        pt.cycle_times('2006010215', hours=pt.MLS_CYCLE_HOURS)
    assert pt.cycle_times('2006010221', hours=pt.MLS_CYCLE_HOURS)


@pytest.mark.parametrize('cycle', ['20060102', '2006023021', 'abcdefghij',
                                   2006010221.5])
def test_cycle_times_rejects_bad_cycles(cycle):
    with pytest.raises(ValueError):
        pt.cycle_times(cycle)


# --------------------------------------------- the old request texts, general
def test_old_names_are_gone():
    for name in ('mls_cycle_times', 'retrieve_mls_feedback',
                 'retrieve_q_increment_fields'):
        assert not hasattr(pt, name)
        assert not hasattr(mars, name)
    assert {'build_request', 'retrieve_grib', 'retrieve_odb', 'retrieve_an_fg',
            'cycle_times'} <= set(mars.__all__)


def test_retrieve_odb_reproduces_the_mls_feedback_request(tmp_path, fake_mars):
    t = pt.cycle_times('2006010221')
    path = str(tmp_path / 'mls.mfb')
    out = pt.retrieve_odb(path, '6231', t['mfb_andate'], f"{t['mfb_antime']}:00:00",
                          reportype=5004, type='mfb', stream='elda', cls='e6',
                          number=0, varno=9)
    assert out == path
    assert os.path.getsize(path) > 0
    assert len(fake_mars) == 1
    assert target_as_placeholder(fake_mars[0]['request']) == OLD_MLS_REQUEST
    assert os.listdir(tmp_path) == ['mls.mfb']      # temporary file renamed


def test_retrieve_grib_reproduces_the_q_requests(tmp_path, fake_mars):
    t = pt.cycle_times('2006010221')
    common = dict(expver='6231', levtype='ml', stream='elda', cls='e6',
                  number=0, grid='1.0/1.0', requests=Q_REQUESTS)
    pt.retrieve_grib(str(tmp_path / '4v.grib'), type='4v', anoffset=12,
                     date=t['4v_date'], time=t['4v_time'], step=0, **common)
    pt.retrieve_grib(str(tmp_path / 'fc.grib'), type='fc', anoffset=3,
                     date=t['fc_date'], time=t['fc_time'], step=t['fc_step'],
                     **common)
    assert len(fake_mars) == 2                       # one MARS call per file
    assert target_as_placeholder(fake_mars[0]['request']) == OLD_Q_REQUESTS['4v']
    assert target_as_placeholder(fake_mars[1]['request']) == OLD_Q_REQUESTS['fc']
    assert all(os.path.getsize(tmp_path / f) > 0 for f in ('4v.grib', 'fc.grib'))


def test_retrieve_an_fg_reproduces_the_q_requests(tmp_path, fake_mars):
    prefix = str(tmp_path / 'q_6231_e6_elda_2006010221')
    paths = pt.retrieve_an_fg(prefix, '6231', '2006010221', param=133,
                              levelist='1/to/137', cls='e6', stream='elda',
                              number=0, grid='1.0/1.0')
    assert paths == {'4v': prefix + '_4v.grib', 'fc': prefix + '_fc.grib'}
    assert all(os.path.getsize(p) > 0 for p in paths.values())
    assert len(fake_mars) == 2
    assert target_as_placeholder(fake_mars[0]['request']) == OLD_Q_REQUESTS['4v']
    assert target_as_placeholder(fake_mars[1]['request']) == OLD_Q_REQUESTS['fc']
    for call, path in zip(fake_mars, paths.values()):
        targets = re.findall(r'target="([^"]+)"', call['request'])
        assert len(targets) == 2 and len(set(targets)) == 1   # one file, two requests
        assert targets[0].startswith(path + '.part') and targets[0] != path
        assert not os.path.exists(targets[0])                 # renamed afterwards


def test_retrieve_an_fg_without_lnsp_and_other_offsets(tmp_path, fake_mars):
    pt.retrieve_an_fg(str(tmp_path / 't'), '0001', '2006010115', param='t',
                      levtype='pl', levelist=[100, 500], fg_hours=6,
                      fg_anoffset=6, with_lnsp=None)
    four_v, fc = (c['request'] for c in fake_mars)
    assert 'param=152' not in four_v + fc            # lnsp only with levtype=ml
    assert four_v.count('retrieve,') == fc.count('retrieve,') == 1
    assert 'date=20060101,\n    time=15,' in four_v
    assert 'date=20060101,\n    time=09,\n    step=6,' in fc
    assert 'anoffset=12' in four_v and 'anoffset=6' in fc
    assert 'levelist=100/500' in four_v and 'levtype=pl' in fc


# ------------------------------------------------------- general requests
def test_retrieve_grib_keywords(tmp_path, fake_mars):
    pt.retrieve_grib(str(tmp_path / 'x.grib'), 1, '20200101/to/20200103', '00',
                     param=['130', 'q'], levtype='pl', levelist=[100, 500],
                     area='90/-180/-90/180', grid='0.5/0.5',
                     extra={'paramtype': 'base', 'timespan': 'none'})
    assert target_as_placeholder(fake_mars[0]['request']) == (
        'retrieve,\n    class=od,\n    stream=oper,\n    expver=1,\n    type=an,\n'
        '    date=20200101/to/20200103,\n    time=00,\n    levtype=pl,\n'
        '    levelist=100/500,\n    param=130/q,\n    grid=0.5/0.5,\n'
        '    area=90/-180/-90/180,\n    paramtype=base,\n    timespan=none,\n'
        '    target="{target}"\n')


def test_retrieve_grib_surface_has_no_levelist(tmp_path, fake_mars):
    pt.retrieve_grib(str(tmp_path / 'x.grib'), '0001', 20200101, 12, param='2t',
                     levtype='sfc', levelist='1/to/137')
    assert 'levelist' not in fake_mars[0]['request']


def test_retrieve_grib_needs_param(tmp_path, fake_mars):
    with pytest.raises(ValueError, match='param'):
        pt.retrieve_grib(str(tmp_path / 'x.grib'), '0001', 20200101, 12)
    with pytest.raises(ValueError, match='param'):
        pt.retrieve_grib(str(tmp_path / 'x.grib'), '0001', 20200101, 12,
                         requests=[{'param': 130}, {'levelist': 1}])
    with pytest.raises(ValueError, match='empty'):
        pt.retrieve_grib(str(tmp_path / 'x.grib'), '0001', 20200101, 12,
                         param=130, requests=[])
    assert fake_mars == []


def test_retrieve_odb_keywords(tmp_path, fake_mars):
    pt.retrieve_odb(str(tmp_path / 'x.odb'), 6284, '20200101/to/20200102',
                    '00:00:00/12:00:00', reportype=[16045, 16046], number=3,
                    filter='select andate where varno@body==2', cls='e6',
                    stream='enda', extra={'obstype': 1})
    assert target_as_placeholder(fake_mars[0]['request']) == (
        'retrieve,\n    class=e6,\n    stream=enda,\n    expver=6284,\n'
        '    type=mfb,\n    date=20200101/to/20200102,\n'
        '    time=00:00:00/12:00:00,\n    reportype=16045/16046,\n    number=3,\n'
        "    filter='select andate where varno@body==2',\n    obstype=1,\n"
        '    target="{target}"\n')


def test_retrieve_odb_filter_already_quoted(tmp_path, fake_mars):
    pt.retrieve_odb(str(tmp_path / 'x.odb'), '0001', 20200101, '00:00:00',
                    filter='"select a"')
    assert 'filter="select a"' in fake_mars[0]['request']


def test_timeout_is_passed_on(tmp_path, fake_mars):
    pt.retrieve_odb(str(tmp_path / 'a.odb'), '0001', 20200101, '00:00:00',
                    timeout=12)
    pt.retrieve_odb(str(tmp_path / 'b.odb'), '0001', 20200101, '00:00:00')
    assert fake_mars[0]['timeout'] == 12
    assert fake_mars[1]['timeout'] is None           # _mars_run uses MARS_TIMEOUT


def test_mars_run_uses_the_timeout(monkeypatch, tmp_path):
    import subprocess
    seen = {}

    def run(cmd, **kwargs):
        seen.update(kwargs)
        raise subprocess.TimeoutExpired(cmd, kwargs['timeout'], output=b'partial')

    monkeypatch.setattr(subprocess, 'run', run)
    rc, log = mars._mars_run('retrieve\n', str(tmp_path), timeout=5)
    assert rc == -1 and seen['timeout'] == 5
    assert 'partial' in log and 'timed out after 5 s' in log
    rc, log = mars._mars_run('retrieve\n', str(tmp_path))
    assert seen['timeout'] == mars.MARS_TIMEOUT and 'timed out' in log
    assert os.listdir(tmp_path) == []                # request file removed


# ------------------------------------------------- caching and failures
def test_cached_file_is_reused(tmp_path, fake_mars):
    args = (str(tmp_path / 'a.odb'), '6231', '20060103', '00:00:00', 5004)
    pt.retrieve_odb(*args)
    pt.retrieve_odb(*args)
    assert len(fake_mars) == 1                       # second call: cache hit
    pt.retrieve_odb(*args, overwrite=True)
    assert len(fake_mars) == 2


def test_cached_grib_is_reused(tmp_path, fake_mars):
    args = (str(tmp_path / 'a.grib'), '6231', '20060102', '21', 'q')
    pt.retrieve_grib(*args)
    pt.retrieve_grib(*args)
    assert len(fake_mars) == 1
    pt.retrieve_grib(*args, overwrite=True)
    assert len(fake_mars) == 2


def test_cached_file_failing_the_check_is_retrieved_again(tmp_path, fake_mars,
                                                          monkeypatch):
    args = (str(tmp_path / 'a.odb'), '6231', '20060103', '00:00:00', 5004)
    path = pt.retrieve_odb(*args)
    assert len(fake_mars) == 1
    monkeypatch.setattr(mars, '_check_odb', lambda *a, **k: ['broken'])
    with pytest.raises(pt.MarsRetrievalError, match='failed the checks'):
        pt.retrieve_odb(*args)
    assert len(fake_mars) == 2                       # not reused
    assert os.path.exists(path)                      # the old file is untouched


def test_mars_failure_raises_and_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(mars, '_mars_run',
                        lambda request, workdir, timeout=None: (1, 'boom\nfailed'))
    with pytest.raises(pt.MarsRetrievalError, match='exit code 1'):
        pt.retrieve_odb(str(tmp_path / 'a.odb'), '6231', '20060103', '00:00:00')
    assert os.listdir(tmp_path) == []


def test_mars_no_data_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(mars, '_mars_run',
                        lambda request, workdir, timeout=None: (0, 'no data'))
    with pytest.raises(pt.MarsRetrievalError, match='no data'):
        pt.retrieve_grib(str(tmp_path / 'a.grib'), '6231', '20060102', '21', 'q')
    assert os.listdir(tmp_path) == []


def test_mars_checks_reject_the_file(tmp_path, fake_mars, monkeypatch):
    monkeypatch.setattr(mars, '_check_grib', lambda *a, **k: ['q levels wrong'])
    with pytest.raises(pt.MarsRetrievalError, match='q levels wrong'):
        pt.retrieve_grib(str(tmp_path / 'a.grib'), '6231', '20060102', '21', 'q')
    assert os.listdir(tmp_path) == []                # the temporary file is removed


def test_check_false_and_custom_check(tmp_path, fake_mars, monkeypatch):
    monkeypatch.setattr(mars, '_check_grib', lambda *a, **k: ['never used'])
    pt.retrieve_grib(str(tmp_path / 'a.grib'), '1', 20200101, 0, 'q', check=False)
    assert os.path.getsize(tmp_path / 'a.grib') > 0
    with pytest.raises(pt.MarsRetrievalError, match='mine'):
        pt.retrieve_grib(str(tmp_path / 'b.grib'), '1', 20200101, 0, 'q',
                         check=lambda path: ['mine'])
    assert os.listdir(tmp_path) == ['a.grib']


# -------------------------------------- end to end with the real checks
def _copy_example(path_to_copy):
    """A fake MARS that 'retrieves' a copy of an example file."""
    def run(request, workdir, timeout=None):
        target = re.findall(r'target="([^"]+)"', request)[0]
        shutil.copy(path_to_copy, target)
        return 0, 'ok'
    return run


def test_retrieve_grib_with_the_real_check(tmp_path, monkeypatch, q_paths):
    monkeypatch.setattr(mars, '_mars_run', _copy_example(q_paths['4v']))
    path = str(tmp_path / 'q_4v.grib')
    out = pt.retrieve_grib(path, '6231', '20060102', '21', 133, type='4v',
                           anoffset=12, step=0, levelist=EXAMPLE_LEVELS,
                           cls='e6', stream='elda', number=0, grid='1.0/1.0',
                           requests=[{}, {'param': 152, 'levelist': 1}])
    assert out == path and os.path.exists(path)
    # The same file is not a valid first guess: type fc, step 3, 18 UTC.
    with pytest.raises(pt.MarsRetrievalError, match='step is not 3'):
        pt.retrieve_grib(str(tmp_path / 'q_fc.grib'), '6231', '20060102', '18',
                         133, type='fc', anoffset=3, step=3,
                         levelist=EXAMPLE_LEVELS, cls='e6', stream='elda',
                         number=0, grid='1.0/1.0',
                         requests=[{}, {'param': 152, 'levelist': 1}])
    assert os.listdir(tmp_path) == ['q_4v.grib']


def test_retrieve_an_fg_pair_with_real_checks(tmp_path, monkeypatch, q_paths):
    def run(request, workdir, timeout=None):
        kind = '4v' if 'type=4v' in request else 'fc'
        return _copy_example(q_paths[kind])(request, workdir, timeout)

    monkeypatch.setattr(mars, '_mars_run', run)
    paths = pt.retrieve_an_fg(str(tmp_path / 'q'), '6231', '2006010221',
                              param=133, levelist=EXAMPLE_LEVELS, cls='e6',
                              stream='elda', number=0, grid='1.0/1.0')
    assert sorted(os.listdir(tmp_path)) == ['q_4v.grib', 'q_fc.grib']
    assert set(paths) == {'4v', 'fc'}


def test_retrieve_grib_real_check_rejects_wrong_levels(tmp_path, monkeypatch,
                                                       q_paths):
    monkeypatch.setattr(mars, '_mars_run', _copy_example(q_paths['4v']))
    with pytest.raises(pt.MarsRetrievalError, match='133 levels are not 1..137'):
        pt.retrieve_an_fg(str(tmp_path / 'q'), '6231', '2006010221', param=133,
                          levelist='1/to/137', cls='e6', stream='elda',
                          number=0, grid='1.0/1.0')
    assert os.listdir(tmp_path) == []


# ------------------------------------------------------------ _check_grib
def _example_requests(kind='4v', **changes):
    """The keyword dicts that would retrieve the q example files."""
    base = dict(
        expver='6231', levtype='ml', number=0, grid='1.0/1.0',
        type=kind, date='20060102', time='21' if kind == '4v' else '18',
        step=0 if kind == '4v' else 3)
    base.update(changes)
    return [dict(base, param=133, levelist=EXAMPLE_LEVELS),
            dict(base, param=152, levelist=1)]


@pytest.mark.parametrize('kind', ['4v', 'fc'])
def test_check_grib_accepts_the_matching_request(q_paths, kind):
    assert mars._check_grib(q_paths[kind], _example_requests(kind)) == []


def test_example_grib_fails_the_137_level_check(q_paths):
    """The 8-level example files are not full retrievals: the check says so."""
    requests = _example_requests('4v')
    requests[0]['levelist'] = '1/to/137'
    problems = mars._check_grib(q_paths['4v'], requests)
    assert any('133 levels are not 1..137' in p for p in problems)
    assert not any('step' in p or 'type' in p or 'grid' in p or 'expver' in p
                   for p in problems)


@pytest.mark.parametrize('changes, text', [
    (dict(step=3), 'step is not 3'),
    (dict(type='fc'), 'type is not fc'),
    (dict(expver='6232'), 'expver is not 6232'),
    (dict(number=1), 'number 0 is not in [1]'),
    (dict(grid='2.0/2.0'), 'grid is not'),
    (dict(date='20060103'), 'validity date/time'),
    (dict(time='12'), 'validity date/time'),
])
def test_check_grib_flags_each_wrong_keyword(q_paths, changes, text):
    problems = mars._check_grib(q_paths['4v'], _example_requests('4v', **changes))
    assert any(text in p for p in problems), problems


def test_check_grib_validity_is_date_plus_step(q_paths):
    # the first guess: base 18 UTC + 3 h = 21 UTC, the validity of the 4v file
    requests = _example_requests('fc', time='18', step=3)
    assert mars._check_grib(q_paths['4v'], requests)         # step/type differ
    ok = [dict(r, type='4v', step=0, time='21') for r in requests]
    assert mars._check_grib(q_paths['4v'], ok) == []
    odd = [dict(r, type='4v', step=0, time='18') for r in requests]
    assert any('validity' in p for p in mars._check_grib(q_paths['4v'], odd))


def test_check_grib_missing_and_unexpected_params(q_paths):
    only_q = _example_requests('4v')[:1]
    assert any('unexpected field lnsp' in p
               for p in mars._check_grib(q_paths['4v'], only_q))
    with_t = _example_requests('4v') + [dict(_example_requests('4v')[0], param='t')]
    assert any('no t fields' in p for p in mars._check_grib(q_paths['4v'], with_t))
    by_name = [dict(r, param={133: 'q', 152: 'lnsp'}[r['param']])
               for r in _example_requests('4v')]
    assert mars._check_grib(q_paths['4v'], by_name) == []


def test_check_grib_skips_what_it_cannot_derive(q_paths):
    requests = [dict(r, grid='O1280', step=None, number=None, expver=None,
                     type='4v/an') for r in _example_requests('4v')]
    problems = mars._check_grib(q_paths['4v'], requests)
    assert not any('grid' in p or 'step' in p or 'expver' in p or 'number' in p
                   for p in problems)
    # no levelist for q: any levels are accepted
    open_levels = [dict(r, levelist=None) for r in _example_requests('4v')]
    assert mars._check_grib(q_paths['4v'], open_levels) == []


def test_check_grib_with_area_skips_the_global_size(q_paths):
    requests = [dict(r, area='90/0/-90/359') for r in _example_requests('4v')]
    assert mars._check_grib(q_paths['4v'], requests) == []
    requests = [dict(r, area='90/0/-90/359', grid='2.0/2.0')
                for r in _example_requests('4v')]
    assert any('grid' in p for p in mars._check_grib(q_paths['4v'], requests))


def test_check_grib_repeated_levels(q_paths):
    """Two dates requested but one date in the file: levels are counted."""
    requests = _example_requests('4v', date='20060102/to/20060103')
    problems = mars._check_grib(q_paths['4v'], requests)
    assert any('levels are not' in p for p in problems)


def _write_cycles(source, path, dates):
    """GRIB file with the messages of ``source`` once per ``dataDate`` of
    ``dates`` (each a copy with that date)."""
    import eccodes
    handles = []
    with open(source, 'rb') as fh:
        while True:
            handle = eccodes.codes_grib_new_from_file(fh)
            if handle is None:
                break
            handles.append(handle)
    try:
        with open(path, 'wb') as out:
            for date in dates:
                for handle in handles:
                    copy = eccodes.codes_clone(handle)
                    try:
                        eccodes.codes_set(copy, 'dataDate', date)
                        eccodes.codes_write(copy, out)
                    finally:
                        eccodes.codes_release(copy)
    finally:
        for handle in handles:
            eccodes.codes_release(handle)
    return str(path)


def test_check_grib_two_cycles_valid(tmp_path, q_paths):
    path = _write_cycles(q_paths['4v'], tmp_path / 'two.grib',
                         [20060102, 20060103])
    requests = _example_requests('4v', date='20060102/to/20060103')
    assert mars._check_grib(path, requests) == []
    listed = _example_requests('4v', date='20060102/20060103')
    assert mars._check_grib(path, listed) == []


def test_check_grib_duplicated_cycle_cannot_replace_a_missing_one(tmp_path,
                                                                  q_paths):
    """Two copies of 2 January for a 2-3 January request: right number of
    fields and levels, but 3 January is missing."""
    path = _write_cycles(q_paths['4v'], tmp_path / 'dup.grib',
                         [20060102, 20060102])
    requests = _example_requests('4v', date='20060102/to/20060103')
    problems = mars._check_grib(path, requests)
    assert any('133: missing 8 fields for 20060103 21 UTC' in p
               for p in problems), problems
    assert any('152: missing 1 fields for 20060103 21 UTC' in p
               for p in problems), problems
    assert any('133: duplicated or unexpected 8 fields for 20060102 21 UTC' in p
               for p in problems), problems


def test_check_grib_duplicated_fields_in_a_single_cycle(tmp_path, q_paths):
    path = _write_cycles(q_paths['4v'], tmp_path / 'dup1.grib',
                         [20060102, 20060102])
    problems = mars._check_grib(path, _example_requests('4v'))
    assert any('duplicated or unexpected' in p for p in problems), problems
    assert not any('missing' in p for p in problems), problems


def test_check_grib_steps_and_members_are_part_of_the_identity(tmp_path,
                                                               q_paths):
    path = _write_cycles(q_paths['4v'], tmp_path / 'one.grib', [20060102])
    # member 0 is in the file, member 1 is not: reported per member
    requests = _example_requests('4v', number='0/1')
    problems = mars._check_grib(path, requests)
    assert any('133: missing 8 fields for 20060102 21 UTC, member 1' in p
               for p in problems), problems
    assert not any('member 0' in p for p in problems), problems


def test_check_grib_unreadable_and_empty(tmp_path):
    bad = tmp_path / 'bad.grib'
    bad.write_bytes(b'GRIB' + b'\x00' * 20)
    assert mars._check_grib(str(bad), _example_requests('4v'))
    empty = tmp_path / 'empty.grib'
    empty.write_bytes(b'')
    assert mars._check_grib(str(empty), _example_requests('4v')) == ['GRIB is empty']


# ------------------------------------------------------------- _check_odb
def test_example_odb_passes_the_check(mls_path):
    assert mars._check_odb(mls_path, '20060103', '00:00:00', 5004, 9) == []
    assert mars._check_odb(mls_path, '20060103', 0) == []
    assert mars._check_odb(mls_path) == []                  # nothing requested
    assert mars._check_odb(mls_path, '20060103/to/20060105', '00:00:00/12:00:00',
                           [5004, 5005], [9, 2]) == []      # combined values
    assert mars._check_odb(mls_path, ['20060103', '20060104'], ['0', '12']) == []


def test_odb_check_flags_each_wrong_keyword(mls_path):
    assert mars._check_odb(mls_path, '20060104', 0) != []   # date
    assert mars._check_odb(mls_path, '20060103', 12) != []  # time
    assert any('reportype' in p
               for p in mars._check_odb(mls_path, reportype=5005))
    assert any('varno' in p for p in mars._check_odb(mls_path, varno=2))
    assert mars._check_odb(mls_path, reportype='conventional') == []  # skipped


def test_odb_check_unreadable(tmp_path):
    bad = tmp_path / 'bad.mfb'
    bad.write_bytes(b'not an odb file')
    problems = mars._check_odb(str(bad), '20060103', 0)
    assert problems and 'not readable' in problems[0]


def test_retrieve_odb_with_the_real_check(tmp_path, monkeypatch, mls_path):
    monkeypatch.setattr(mars, '_mars_run', _copy_example(mls_path))
    out = pt.retrieve_odb(str(tmp_path / 'a.mfb'), '6231', '20060103',
                          '00:00:00', reportype=5004, stream='elda', cls='e6',
                          number=0, varno=9)
    assert os.path.exists(out)
    with pytest.raises(pt.MarsRetrievalError, match='andate'):
        pt.retrieve_odb(str(tmp_path / 'b.mfb'), '6231', '20060104',
                        '00:00:00', reportype=5004)
    assert os.listdir(tmp_path) == ['a.mfb']


def test_retrieve_odb_several_requests_in_one_file(tmp_path, monkeypatch, mls_path):
    monkeypatch.setattr(mars, '_mars_run', _copy_example(mls_path))
    # The example holds 2006-01-03 00 UTC only: requests for it and for a day
    # without data are accepted together (the dates are combined).
    out = pt.retrieve_odb(str(tmp_path / 'a.mfb'), '6231', '20060103',
                          '00:00:00', reportype=5004,
                          requests=[{}, {'date': '20060104'}])
    assert os.path.exists(out)


# ------------------------------------------------------- keyword expansion
def test_expand_helpers():
    assert mars._expand('1/to/5') == [1, 2, 3, 4, 5]
    assert mars._expand('1/to/10/by/4/20') == [1, 5, 9, 20]
    assert mars._expand([3, 5]) == [3, 5]
    assert mars._expand('all') is None and mars._expand(None) is None
    assert mars._expand('1/to/5/by/0') is None
    assert [d.strftime('%Y%m%d') for d in mars._expand_dates('20200228/to/20200301')] \
        == ['20200228', '20200229', '20200301']
    assert mars._expand_dates('-1') is None
    assert mars._expand_times('00:00:00/12') == [(0, 0), (12, 0)]
    assert mars._expand_times('0600') == [(6, 0)]
    assert mars._expand_times('00/to/12') is None
    assert mars._parse_grid('1.0/1.0') == (1.0, 1.0)
    assert mars._parse_grid(2) == (2.0, 2.0)
    assert mars._parse_grid('O1280') is None
    assert mars._parse_param('130.128') == ('id', 130)
    assert mars._parse_param('1.228') == ('id', 228001)
    assert mars._parse_param('q') == ('name', 'q')
