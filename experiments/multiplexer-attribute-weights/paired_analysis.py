import csv
import json
import sys
from pathlib import Path
from statistics import median

from analysis import load, read, table
from protocol import HERE, key

METRICS = ('W', 'T99', 'TK')
SEEDS = list(range(100, 110))
FIELDS = ('knowledge', 'accuracy', 'E')


def estimate(rows, metric):
    if sorted(r['seed'] for r in rows) != SEEDS:
        raise ValueError('incomplete or duplicated seed pairing')
    times = sorted(r['trials'] if r[metric] is None else r[metric] for r in rows)
    limits = [r['trials'] for r in rows if r[metric] is None]
    bounded = bool(limits and min(limits) <= times[5])
    return dict(events=10-len(limits), median=median(times), relation='>=' if bounded else '=',
                lower_middle=times[4], upper_middle=times[5], earliest_censor=min(limits, default=None))


def ratio(a, b):
    if a['relation'] == b['relation'] == '>=':
        return 'unidentified', None
    relation = '<=' if b['relation'] == '>=' else a['relation']
    return relation, a['median']/b['median']


def comparisons(rows):
    for enc in ('outcome', 'flip'):
        group = [r for r in rows if r['encoding']==enc]
        for metric in METRICS:
            arms = {arm: estimate([r for r in group if r['arm']==arm], metric)
                    for arm in ('plain', 'full', 'choice')}
            for arm, result in arms.items():
                out = dict(encoding=enc, metric=metric, arm=arm, n=10, **result)
                if arm != 'plain':
                    out['plain_over_arm_relation'], out['plain_over_arm'] = ratio(arms['plain'], result)
                    out['arm_over_plain_relation'], out['arm_over_plain'] = ratio(result, arms['plain'])
                yield out


def describe(row, points):
    if (row['begin'] or not points or points[-1]['trial'] != row['last_grid']
            or not 0 <= row['trials']-row['last_grid'] < 50000
            or any(p['trial']!=i*50000 for i,p in enumerate(points,1))):
        raise ValueError('wrong paired grid or last point')
    end = points[-1]
    result = dict(row, last_rules=end['rules'], last_accuracy=end['accuracy'], last_knowledge=end['knowledge'])
    if len(points)>200:
        start = points[-201]
        result['trial_10M_ago'] = start['trial']
        for field in FIELDS:
            result[field+'_10M_ago'] = start[field]
            if start[field] is not None and end[field] is not None:
                result[field+'_change_10M'] = end[field]-start[field]
                result[field+'_rose'] = end[field]>start[field]
                result[field+'_previous_5M'] = median(p[field] for p in points[-200:-100])
                result[field+'_last_5M'] = median(p[field] for p in points[-100:])
    if row['W'] is None:
        result['start_status'] = f"no start within {row['trials']} trials"
    else:
        result['start_status'] = 'observed'
    result['W_by_100M'] = row['W'] is not None and row['W']<=100000000
    result['W_by_360M'] = row['W'] is not None and row['W']<=360000000
    samples = []
    isolated = []
    for i, p in enumerate(points):
        sample = dict(run=key(row), trial=p['trial'], knowledge=p['knowledge'], accuracy=p['accuracy'],
                      E=p['E'], rules=p['rules'])
        if p['trial']%50000000 == 0 or i == len(points)-1:
            samples.append(sample)
        if (p['knowledge']>0 and (i==0 or points[i-1]['knowledge']==0)
                and i+1<len(points) and points[i+1]['knowledge']==0):
            isolated.append(dict(sample, next_trial=points[i+1]['trial'], next_knowledge=0))
    result['isolated_readings'] = len(isolated)
    return result, samples, isolated


def main(raw, dest):
    dest.mkdir(exist_ok=True, parents=True)
    ref = [r for r in read(HERE/'runs.json') if r['k']==264 and r['seed'] in SEEDS and r['arm'] in ('full','choice')]
    matched = list(load(raw/'registered', ref))
    rows, trajectory, jumps = [], [], []
    for row in load(raw/'paired', read(HERE/'paired_plain.json')):
        with (raw/'paired/runs'/key(row)/'panel.jsonl').open() as panel:
            summary, samples, isolated = describe(row, list(map(json.loads, panel)))
        rows.append(summary)
        trajectory.extend(samples)
        jumps.extend(isolated)
    results = list(comparisons(rows+matched))
    table(dest/'paired_plain_runs.csv', rows)
    table(dest/'paired_plain_trajectory.csv', trajectory)
    with (dest/'paired_plain_isolated.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['run','trial','knowledge','accuracy','E','rules','next_trial','next_knowledge'])
        writer.writeheader()
        writer.writerows(jumps)
    table(dest/'paired_plain_medians.csv', results)
    table(dest/'paired_plain_events.csv', ({k:r[k] for k in ('encoding','arm','seed','W','T99','TK','trials','last_grid')}
                                           for r in rows+matched))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
