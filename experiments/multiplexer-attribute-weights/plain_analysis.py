import math
import sys
from pathlib import Path
from statistics import median

from analysis import load, read, summary, table
from protocol import HERE, cell, endpoints, key, ranked


def panel(path):
    import json
    with path.open() as f:
        return list(map(json.loads,f))


def windows(points):
    end=points[-1]['trial']
    recent=[p for p in points if p['trial']>end-10000000]
    first=[p for p in recent if p['trial']<=end-5000000]
    second=[p for p in recent if p['trial']>end-5000000]
    result={}
    for metric in ('knowledge','E'):
        result[metric+'_last']=points[-1][metric]
        result[metric+'_peak']=max(p[metric] for p in points)
        if len(first)==len(second)==100:
            result[metric+'_previous_5M']=median(p[metric] for p in first)
            result[metric+'_last_5M']=median(p[metric] for p in second)
        if len(points)>200:
            result[metric+'_10M_ago']=points[-201][metric]
    return result


def joined(prefix,tail):
    points=prefix+tail
    if not tail or any(p['trial']!=50000*i for i,p in enumerate(points,1)):
        raise ValueError('broken 264 grid')
    return points


def compare(group,reference,full):
    if not group or any(sorted(r['seed'] for r in other)!=sorted(r['seed'] for r in group)
                        for other in (reference,full)):
        raise ValueError('unpaired reference')
    out=dict(part=group[0]['part'],k=group[0]['k'],arm=group[0]['arm'],chosen=reference[0]['arm'],
             full=full[0]['arm'],first_seed=min(r['seed'] for r in group),
             last_seed=max(r['seed'] for r in group),n=len(group))
    for metric in ('TK','T99'):
        for label,rows in [('new',group),('chosen',reference),('full',full)]:
            out.update({f'{metric}_{label}_{field}':v for field,v in summary(rows,metric).items()})
        new=ranked(group,metric)
        old=ranked(reference,metric)
        fast=ranked(full,metric)
        out[metric+'_chosen_over_full']=old/fast
        out[metric+'_new_over_full']=new/fast if math.isfinite(new) else None
        out[metric+'_chosen_over_new']=old/new if math.isfinite(new) else None
        out[metric+'_new_over_full_lower_bound']=out[metric+'_new_lower_bound']/fast
        out[metric+'_reduction_from_chosen_pct']=100*(1-new/old) if math.isfinite(new) else None
    return out


def reference(raw,k,seeds,part):
    name=read(HERE/'choices.json')[part][cell(k,'flip')]['arm']
    return [read(raw/'pilot/runs'/f'{part}_{k}_flip_{name}_{seed}'/'row.json') for seed in seeds]


def main(raw,dest):
    dest.mkdir(exist_ok=True)
    data=list(load(raw/'plain',read(HERE/'plain_limits.json')))
    samples=[]
    groups={}
    for r in data:
        if r['k']!=264:
            groups.setdefault((r['part'],r['arm']),[]).append(r)
            continue
        prefix=panel(raw/'pilot/runs'/r['source']/'panel.jsonl') if 'source' in r else []
        if r['begin']!=len(prefix)*50000:
            raise ValueError('start mismatch')
        points=joined(prefix,panel(raw/'plain/runs'/key(r)/'panel.jsonl'))
        r.update(endpoints(points))
        r.update(windows(points))
        for p in points:
            if p['trial']%10000000==0 or p is points[-1]:
                samples.append(dict(run=key(r),trial=p['trial'],source='D' if p['trial']<=r['begin'] else r['part'],
                    knowledge=p['knowledge'],E=p['E'],accuracy=p['accuracy'],rules=p['rules']))
    results=[]
    for group in groups.values():
        k=group[0]['k']
        seeds=[x['seed'] for x in group]
        results.append(compare(group,reference(raw,k,seeds,'A'),reference(raw,k,seeds,'B')))
    table(dest/'plain_runs.csv',data)
    table(dest/'plain_trajectory.csv',samples)
    table(dest/'plain_comparisons.csv',results)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
