import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from protocol import REG, HERE, pilot, registered, select, ranked, key, cell, spec, proceed, endpoints


def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def table(path,rows):
    rows=list(rows)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    return json.loads(path.read_text())


def continuation_panel(directory,options,accounting):
    allocation=read(directory/'allocation.json')
    if options['arm']!='plain_continued' or options['part']!='D' or allocation['options']!=options:
        raise ValueError('only the specified continuation can use the panel')
    with accounting.open() as f:
        states=[v['State'] for v in csv.DictReader(f,delimiter='|')
                if v['JobIDRaw']==allocation['job'] and v['JobName']=='mpx-w-continuation']
    if states!=['TIMEOUT']:
        raise ValueError('missing continuation timeout')
    begin=103370000
    with (directory/'panel.jsonl').open() as f:
        points=list(map(json.loads,f))
    for i,point in enumerate(points,1):
        if point['trial']!=begin+i*options['grid'] or point['trial']>options['max_trials']:
            raise ValueError('continuation grid')
    last=points[-1]
    return dict(options,**endpoints(points),begin=begin,trials=last['trial'],last_grid=last['trial'],
                train_cpu=last['train_cpu'],eval_cpu=last['eval_cpu'],rules=last['rules'],E=last['E'],
                peak=[None,None],rank=None,reliable=None,imperfect_reliable=None,archive=False,
                verdict='TIMEOUT_PANEL',success=False)


def load(base, expected):
    for r in expected:
        p=base/'runs'/key(r)
        if not (p/'complete.json').exists():
            if r['arm']=='plain_continued':
                yield continuation_panel(p,r,base.parent/'accounting.psv')
                continue
            raise ValueError(f'not complete {p}')
        row=read(p/'row.json')
        if any(row[k]!=v for k,v in r.items() if v!='B'):
            raise ValueError('assignment drift')
        with (p/'panel.jsonl').open() as f:
            if any(row[k]!=v for k,v in endpoints(map(json.loads,f)).items()):
                raise ValueError('endpoint drift')
        yield dict(row,archive=True)


def verify_pilot(root,include_d=True):
    rows=list(load(root,(r for r in pilot() if include_d or r['part']!='D')))
    chosen=select([r for r in rows if r['part'] in ('A','B')])
    for r in rows:
        if r['part'] in ('C','E') and r['u']!=chosen['B'][cell(r['k'],r['encoding'])]['u']:
            raise ValueError('C or E differs from B')
    return rows,chosen


def finite(x):
    return x if math.isfinite(x) else None


def summary(rows,field):
    events=[r[field] for r in rows if r[field] is not None]
    bound=median(r['trials'] if r[field] is None else r[field] for r in rows)
    return dict(events=len(events),censored=len(rows)-len(events),median=finite(ranked(rows,field)),
                lower_bound=bound,event_min=min(events,default=None),event_max=max(events,default=None))


def by_arm(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['part'],r['k'],r['encoding'],r['arm']].append(r)
    for (part,k,enc,arm),group in sorted(groups.items()):
        minimum=2**(spec(k)['a']+2)
        out=dict(part=part,k=k,encoding=enc,arm=arm,u=group[0]['u'],n=len(group),minimum=minimum)
        for field in ['T99','TK','W','rank']:
            if field=='rank' and not group[0]['places']:
                continue
            out.update({field+'_'+name:v for name,v in summary(group,field).items()})
        for field in ['trials','train_cpu','eval_cpu','peak_rules','rules','excess','E','reliable','imperfect_reliable']:
            values=[r[field] for r in group if r[field] is not None]
            for label,op in [('min',min),('median',median),('max',max)]:
                out[field+'_'+label]=op(values) if values else None
        out['train_cpu_sum']=sum(r['train_cpu'] for r in group)
        out['eval_cpu_sum']=sum(r['eval_cpu'] for r in group)
        yield out


def paired(rows):
    reference={(r['k'],r['encoding'],r['seed']):r for r in rows if r['arm']=='tuned'}
    for r in rows:
        t=reference.get((r['k'],r['encoding'],r['seed']))
        if r['arm']=='tuned' or not t:
            continue
        out={f:r[f] for f in ('k','encoding','arm','seed')}
        for field in ('T99','TK','train_cpu','peak_rules','rules'):
            a,b=r[field],t[field]
            out[field]=a
            out[field+'_tuned']=b
            out[field+'_over_tuned']=a/b if a is not None and b else None
            if field in ('T99','TK'):
                out[field+'_relation']='=' if a and b else '<' if a else '>' if b else 'unknown'
                out[field+'_bound']=(a or r['trials'])/(b or t['trials']) if a or b else None
        yield out


def criterion(rows,choices):
    def group(part,k,enc,arm,n):
        selected=[r for r in rows if (r['part'],r['k'],r['encoding'],r['arm'])==(part,k,enc,arm)]
        if len(selected)!=n or len({r['seed'] for r in selected})!=n:
            raise ValueError(f'incomplete group {part} {k} {enc} {arm}')
        return selected
    def times(fast,slow,field):
        a,b=summary(fast,field),summary(slow,field)
        bound=b['median'] if b['median'] is not None else b['lower_bound']
        return dict(fast=a,slow=b,factor_at_least=bound/a['median'] if a['median'] else None,
                    met=bool(a['median'] and bound>=10*a['median']))
    result={}
    c1={}
    for k,n in [(70,30),(135,10)]:
        fast=group('registered',k,'flip','full',30)
        slow=group('registered',k,'flip','tuned',n)
        c1[k]=times(fast,slow,'TK')
        c1[k]['met'] &= c1[k]['fast']['events']>=27
    result['C1']=dict(met=all(v['met'] for v in c1.values()),details=c1)
    full=group('registered',264,'flip','full',30)
    n=sum(0<(r['TK'] or math.inf)<=20000000 for r in full)
    result['C2']=dict(met=n>=27,successes=n)
    counts={}
    c4={}
    for enc in REG['encodings']:
        choice=group('registered',264,enc,'choice',30)
        counts[enc]=sum(r['u']==12 and 0<(r['T99'] or math.inf)<=20000000 for r in choice)
        control=group('C',135,enc,'shuffled',10)
        pair=group('B',135,enc,choices['B'][cell(135,enc)]['arm'],10)
        c4[enc]=times(pair,control,'T99')
    plain=[r for r in rows if r['part']=='D' and r['k']==264 and r['arm'].startswith('plain')]
    if len(plain)!=13:
        raise ValueError('incomplete plain D')
    starts={key(r):r['W'] for r in plain if r['W'] is not None}
    result['C3']=dict(met=min(counts.values())>=27 and not starts,counts=counts,plain_n=len(plain),starts=starts)
    result['C4']=dict(met=all(x['met'] for x in c4.values()),details=c4)
    return result


def enrich(r):
    return dict(r,peak_rules=r['peak'][0],peak_trial=r['peak'][1],excess=r['rules']-2**(spec(r['k'])['a']+2))


def export(rows,dest):
    rows=list(map(enrich,rows))
    table(dest/'runs.csv',rows)
    summary_rows=list(by_arm(rows))
    table(dest/'arms.csv',summary_rows)
    table(dest/'growth.csv',[{k:r[k] for k in ['encoding','arm','k','u','n','T99_events','T99_median','TK_events','TK_median']}
          for r in sorted(summary_rows,key=lambda x:(x['encoding'],x['arm'],x['k'])) if r['part'] in ('registered','C2')])
    table(dest/'paired.csv',paired(rows))


def additional(raw,dest):
    plan=read(raw/'extra/plan.json')
    reference=read(raw/'registered/plan.json')
    if any(plan[k]!=reference[k] for k in ('binary','commit')):
        raise ValueError('executable mismatch')
    expected=[dict(r,seed=r['seed']+5) for r in read(HERE/'runs.json') if r['part']=='C2']
    if plan['groups']['extra']['tasks']!=[[r] for r in expected]:
        raise ValueError('additional grid drift')
    extra=[enrich(dict(r,part='additional')) for r in load(raw/'extra',expected)]
    table(dest/'additional_runs.csv',extra)
    table(dest/'additional_arms.csv',by_arm(extra))


def main(raw,dest,mode):
    dest.mkdir(exist_ok=True)
    pilot_rows,choices=verify_pilot(raw/'pilot',mode!='freeze')
    if mode=='freeze':
        save(HERE/'choices.json',choices)
        expanded=[json.dumps(r,separators=(',',':')) for r in registered(choices)]
        (HERE/'runs.json').write_text('[\n'+',\n'.join(expanded)+'\n]\n')
        plan=read(raw/'pilot/plan.json')
        save(HERE/'implementation.json',dict(pilot_commit=plan['commit'],musl_sha256=plan['binary'],
             rustflags='-C target-cpu=x86-64-v3',target='x86_64-unknown-linux-musl'))
        export(pilot_rows,dest)
        print(json.dumps(choices,indent=2),proceed(choices))
        return
    if mode!='report' or choices!=read(HERE/'choices.json'):
        raise ValueError('unfrozen choices')
    expected=list(registered(choices))
    rows=pilot_rows+list(load(raw/'registered',[r for r in expected if r['part']=='registered']))
    result=criterion(rows,choices)
    if result['C2']['met']:
        rows+=list(load(raw/'registered',[r for r in expected if r['part']=='C2']))
    export(rows,dest)
    save(dest/'criteria.json',result)
    if (raw/'extra/plan.json').exists():
        additional(raw,dest)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
