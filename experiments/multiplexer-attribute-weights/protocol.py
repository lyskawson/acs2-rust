import json
from pathlib import Path
from statistics import median
from math import inf, isfinite
from collections import defaultdict

HERE = Path(__file__).resolve().parent
REG = json.loads((HERE / 'registration.json').read_text())
PILOT = REG['pilot']
MAIN = REG['registered']
M = 1000000


def key(r):
    return '{part}_{k}_{encoding}_{arm}_{seed}'.format(**r)


def cell(k, enc):
    return f'{k}_{enc}'


def spec(k):
    return REG['sizes'][str(k)]


def run(part, k, enc, arm, seed, places=(), **kw):
    d = spec(k)
    params = {name: v for name, v in REG['defaults'].items() if name not in ('base', 'ga', 'variant')}
    params.update(mode='study', part=part, k=k, encoding=enc, arm=arm, seed=seed, u=d.get('u'),
                  places=list(places), quota=arm == 'quota', shuffled=arm.startswith('shuffled'),
                  grid=d['grid'], late_grid=d['late_grid'], max_trials=M*d['weighted_m' if places else 'plain_m'])
    return dict(params, **kw)


def changes(mapping):
    for name, values in mapping.items():
        for v in values:
            yield f'{name}_{v}', {name: v}


def settings(k, enc):
    a = PILOT['A']
    d = spec(k)
    if k < 135:
        yield 'default', {}
        for offset in a['small_u_offsets']:
            u = d['a'] + offset
            if u != d['u']:
                yield f'u{u}', dict(u=u)
        yield from changes(a['one_change'])
    elif enc == 'outcome':
        for u in a['outcome135']:
            yield ('default' if u == d['u'] else f'u{u}'), dict(u=u)
    else:
        f = a['flip135']
        for u in f['u']:
            yield f'eps1_u{u}', dict(u=u, epsilon=f['epsilon'], max_trials=f['cap_m']*M)


def pilot():
    start, last = PILOT['seeds']
    for enc in REG['encodings']:
        for k in (37, 70, 135, 264):
            end = PILOT['B']['end_seed264'] if k == 264 else last
            for offset in PILOT['B']['u_offsets']:
                u = spec(k)['a'] + offset
                for seed in range(start, end+1):
                    yield run('B', k, enc, f'full_u{u}', seed, REG['places'], u=u)
        c = PILOT['C']
        for arm in c['subsets']:
            places = REG['places'] if arm == 'shuffled' else arm.split()
            for seed in range(start, last+1):
                yield run('C', c['k'], enc, arm.replace(' ', '_'), seed, places, u='B')
        for k in (37, 70, 135):
            end = PILOT['A']['flip135']['end_seed'] if k == 135 and enc == 'flip' else last
            for arm, params in settings(k, enc):
                for seed in range(start, end+1):
                    yield run('A', k, enc, arm, seed, **params)
        d = PILOT['D']
        for seed in d['seeds264']:
            for u in d[enc]:
                yield run('D', 264, enc, f'plain_u{u}', seed, u=u)
            for arm in d['other264']:
                yield run('D', 264, enc, arm, seed, ['choice'] if arm == 'shuffled_choice' else [])
        if d['quota70']:
            for seed in range(start, last+1):
                yield run('D', 70, enc, 'quota', seed)
    cont = PILOT['D']['continuation']
    yield run('D', 264, cont['encoding'], 'plain_continued', cont['seed'], u=cont['u'],
              grid=cont['grid'], late_grid=cont['grid'], max_trials=cont['cap_m']*M,
              input='/lustre/pd03/hpc-alelys2099-1784823245/mpx_snapshots/'+cont['snapshot'])
    e = PILOT['E']
    for arm, params in changes(e['changes']):
        for seed in range(start, last+1):
            yield run('E', e['k'], e['encoding'], arm, seed, REG['places'], u='B', **params)


def ranked(rows, metric):
    return median(r[metric] if r[metric] is not None else inf for r in rows)


def select(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        part, k, enc = row['part'], row['k'], row['encoding']
        if part not in ('A','B') or not PILOT['seeds'][0] <= row['seed'] <= PILOT['seeds'][1]:
            raise ValueError('ineligible selection row')
        groups[part, k, enc][row['arm']].append(row)
    result = {'A':{},'B':{}}
    for (part, k, enc), arms in groups.items():
        def hits(arm):
            return sum(r['TK'] is not None for r in arms[arm])
        clock = 'TK' if any(2*hits(x) >= len(y) for x,y in arms.items()) else 'T99'
        def score(arm):
            return (ranked(arms[arm], clock), arm != 'default', arms[arm][0]['u'], arm)
        best = min(arms, key=score)
        value = score(best)[0]
        result[part][cell(k,enc)] = dict(arm=best, u=arms[best][0]['u'], metric=clock,
            median=value if isfinite(value) else None, TK=hits(best), n=len(arms[best]))
    return result


def proceed(choices):
    return any(2*r['TK']>=r['n'] for r in (choices['B'][cell(135,e)] for e in REG['encodings']))


def registered(choices):
    if not proceed(choices):
        return
    start, last = MAIN['seeds']
    for arm in ('plain','tuned','choice','full'):
        for k in MAIN[arm]:
            for enc in REG['encodings']:
                label = cell(k,enc)
                if arm=='plain' and label in MAIN['plain_skip']:
                    continue
                params, places, end = {}, [], last
                if arm=='tuned':
                    params = dict(settings(k,enc))[choices['A'][label]['arm']]
                    if label=='135_flip':
                        end = MAIN['flip135_tuned_last']
                if arm=='choice':
                    places = ['choice']
                if arm=='full':
                    params = {'u':choices['B'][label]['u']}
                    places = REG['places']
                for seed in range(start,end+1):
                    yield run('registered', k, enc, arm, seed, places, **params)
    for k in MAIN['if_C2']:
        u = spec(k)['a'] + choices['B']['264_flip']['u'] - spec(264)['a']
        for seed in range(start, MAIN['gated_last']+1):
            yield run('C2', k, 'flip', 'full', seed, REG['places'], u=u, cpu_cap=MAIN['cpu_cap'])


def endpoints(points):
    out = dict(TK=None,T99=None,W=None)
    streak = {'T99':[], 'W':[]}
    for row in points:
        if row['knowledge']==1 and out['TK'] is None:
            out['TK']=row['trial']
        for name, field, threshold in [('T99','accuracy',.99),('W','knowledge',.01)]:
            if row[field] >= threshold:
                streak[name].append(row['trial'])
            else:
                streak[name].clear()
            if len(streak[name])==3 and out[name] is None:
                out[name]=streak[name][0]
    return out
