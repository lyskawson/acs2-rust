import csv
import hashlib
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import sys

from family import genealogy

HERE = Path(__file__).resolve().parent
COUNTERS = ('cover','expected','unexpected','genetic','subsumer','identical','quality','deletion','micro','empty','duplicate')
BANDS = ('all','0','1','2','3-5','6-20','21-100','101+')


def three(points, key, threshold):
    start, count = None, 0
    for p in points:
        v = key(p)
        if v is None or v < threshold:
            start, count = None, 0
            continue
        if not count:
            start = p['trial']
        count += 1
        if count == 3:
            return start


def events(rows):
    measured = [r for r in rows if r['knowledge'] is not None]
    def first(key, bound):
        return next((r['trial'] for r in measured if r[key] > bound), None)
    a = {name:three(rows,lambda r:r['E'],x) for name,x in [('T15',1.5),('T2',2),('T3',3)]}
    last = rows[-1]
    a.update(peak_t=last['peak'][1], fifty=last['fifty'], first_acc=first('accuracy',.55),
             first_K=first('knowledge',0), T99=three(measured,lambda r:r['accuracy'],.99),
             TK=next((r['trial'] for r in measured if r['knowledge']==1.),None),
             r20=three(rows,lambda r:r['stats'][0]['r'],.2))
    order = defaultdict(list)
    for k in ('T2','peak_t','fifty','first_acc','first_K'):
        if a[k] is not None:
            order[a[k]].append(k)
    a['order'] = ' < '.join(' = '.join(order[t]) for t in sorted(order))
    return a


def concordance(runs, other):
    counts = dict(same=0, reversed=0, tie_T2=0, tie_other=0, tie_both=0, missing=0)
    for x, y in combinations(runs, 2):
        a,b,c,d=x['T2'],y['T2'],x[other],y[other]
        if None in (a,b,c,d):
            label='missing'
        elif a==b or c==d:
            label='tie_both' if a==b and c==d else 'tie_T2' if a==b else 'tie_other'
        else:
            label='same' if (a-b)*(c-d)>0 else 'reversed'
        counts[label]+=1
    return dict(other=other, **counts)


def phases(rows, clocks):
    intervals=defaultdict(list)
    for r in rows:
        phase='+'.join(key for key in ('T2','T99') if clocks[key] is not None and r['trial']>clocks[key]) or 'initial'
        intervals[phase].append(r['turnover'])
    for phase, entries in intervals.items():
        dt=sum(x['trials'] for x in entries)
        c=dict(zip(COUNTERS,map(sum,zip(*(x['counts'] for x in entries)))))
        n=c['quality']+c['deletion']
        apps=sum(sum(x['applications']) for x in entries)
        hist=[0]*101
        for turn in entries:
            for bins in turn['death_hist']:
                for i,v in enumerate(bins):
                    hist[i]+=v
        if sum(hist)!=n:
            raise ValueError('bad death count')
        half=next((i for i in range(len(hist)) if n and 2*sum(hist[:i+1])>=n),None)
        yield dict(phase=phase, trials=dt, deaths=n, applications=apps, mean=apps/n if n else None,
                   lower_median_bin=half, zero=hist[0]/n if n else None,
                   at_most_two=sum(hist[:3])/n if n else None,
                   **c, **{key+'_rate':v/dt for key,v in c.items()})


def archive(k, enc, seed, rows, expected):
    if not expected:
        return None
    if k==37:
        name='mpx_m2b_reach37.log'
    elif k==135:
        name=f'slurm_mpx135_s{seed}_outcome_u11.out'
    else:
        suffix='_outcome' if enc=='outcome' else '_addr' if seed==42 else ''
        name=f'slurm_mpx70_s{seed}{suffix}.out'
    source=(HERE.parents[1]/'reports'/name).read_text()
    if k==37:
        source=source.split('########## REACH butz')[0]
    matches=re.findall(r'repeat (\d+): SUCCESS trials=(\d+) .*?reliable=(\d+) spec=([\d.]+)/\d+ peak_macro=(\d+)',source)
    if not matches:
        raise ValueError(f'no archived success in {name}')
    _, tk, reliable, spec, peak=matches[seed-42 if k==37 else 0]
    traj=re.findall(r'traj: trials=(\d+) .*?knowledge=([\d.]+) reliable=(\d+) spec=([\d.]+) pop=(\d+)',source)
    grid=int(traj[0][0]) if traj else None
    by_t={r['trial']:r for r in rows}
    for idx, (t,knowledge,n,_,pop) in enumerate(traj,1):
        r=by_t[int(t)]
        if (int(t)!=idx*grid or r['rules']!=int(pop) or r['reliable']!=int(n)
                or abs(float(knowledge)-r['knowledge'])>.000050000001):
            raise ValueError(f'learning state diverged at {t} in {name}')
    if int(tk)!=expected or int(tk)!=rows[-1]['trial'] or int(reliable)!=rows[-1]['reliable'] or rows[-1]['knowledge']!=1.:
        raise ValueError(f'endpoint mismatch {name}')
    return dict(source=name, archived_grid=grid, comparable_points=len(traj), TK=int(tk),
                final_reliable=int(reliable), archived_spec_with_validation=spec, archived_peak_500=int(peak))


def save(tables, directory):
    directory.mkdir(exist_ok=True,parents=True)
    for name,rows in tables.items():
        if not rows:
            continue
        with (directory/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def analyze(root, out):
    plan=json.loads((root/'plan.json').read_text())
    tables=defaultdict(list)
    by_group=defaultdict(list)
    for name,g in plan['groups'].items():
        if name.startswith('verify'):
            continue
        for task in g['tasks']:
            for opt in task:
                k,enc,seed=opt['k'],opt['encoding'],opt['seed']
                run=f'{k}_{enc}_{seed}'
                d=root/run
                key=dict(k=k,encoding=enc,seed=seed)
                info=json.loads((d/'result.json').read_text())
                rows=[json.loads(line) for line in (d/'census.jsonl').open()]
                end=rows[-1]['trial']
                expected=set(range(opt['grid'],end+1,opt['grid']))|{end}|{t for t in opt['snapshots'] if t<=end}
                if k==70:
                    expected.update(range(30000,min(end,1020000)+1,30000))
                if sorted(expected)!=[r['trial'] for r in rows] or end!=info['trials']:
                    raise ValueError('grid mismatch '+run)
                for r in rows:
                    due=r['trial']%opt['grid']==0
                    if any((r[x] is not None)!=due for x in ('knowledge','accuracy')):
                        raise ValueError('evaluation mismatch '+run)
                    if any(sum(h)!=r['rules'] for h in r['hist'].values()):
                        raise ValueError('histogram mismatch '+run)
                    if r['removable'] is not None:
                        for tier,record in zip('abcd',r['removable']):
                            tables['coverage'].append(dict(**key,trial=r['trial'],rules=r['rules'],tier=tier,**record))
                    for band,stat in zip(BANDS,r['stats']):
                        tables['correlations'].append(dict(**key,trial=r['trial'],band=band,**stat))
                clocks=events(rows)
                if info['success']!=(clocks['TK']==end) or (not info['success'] and end!=opt['max_trials']):
                    raise ValueError('verdict mismatch '+run)
                record=dict(**key,**clocks,end=end,peak=rows[-1]['peak'][0],rules=rows[-1]['rules'],
                            hours=info['total']/3600,train=info['train'],evaluation=info['eval'],rss=info['rss'])
                tables['clocks'].append(record)
                by_group[k,enc].append(record)
                tables['turnover'].extend(dict(**key,**p) for p in phases(rows,clocks))
                ar=archive(k,enc,seed,rows,opt['expected'])
                if ar:
                    tables['archives'].append(dict(**key,**ar))
                if opt['lineage']:
                    with (root.parent/'families'/(run+'.csv')).open() as f:
                        for table,values in genealogy(f,end).items():
                            tables[table].extend(dict(**key,**item) for item in values)
    for (k,enc),runs in by_group.items():
        for other in ('T99','TK'):
            tables['orders'].append(dict(k=k,encoding=enc,**concordance(runs,other)))
    save(tables,out)


if __name__=='__main__':
    analyze(Path(sys.argv[1]),Path(sys.argv[2]))
