import csv
import json
from itertools import groupby
from pathlib import Path
import statistics
import sys


def settings(base):
    for value in (base-1,base+1):
        yield 'u_max', value, max(1,2**(value-base))
    yield 'variant','butz-checked',1
    for name,lo,hi in [('theta_ga',50,200),('theta_as',10,40),('beta',0.025,0.1)]:
        yield name,lo,1
        yield name,hi,2 if name=='theta_as' else 1


def forecast(clocks, check):
    rows=[]
    def group(r):
        return int(r['k']),r['encoding']
    for (k,enc),sample in groupby(sorted(clocks,key=group),key=group):
        runs=list(sample)
        hours=[float(r['hours']) for r in runs]
        rss=max(int(r['rss']) for r in runs)/1e9
        peak=max(int(r['peak']) for r in runs)
        for setting,value,factor in settings({70:8,135:11}.get(k,7)):
            if k not in (70,135):
                continue
            rows.append(dict(k=k,encoding=enc,parameter=setting,value=value,reference_n=len(runs),
                             reference_median_h=statistics.median(hours),reference_max_h=max(hours),
                             reference_peak=peak,reference_GB=rss,population_factor=factor,
                             scenario_peak=peak*factor,scenario_h=max(hours)*factor,
                             scenario_GB=rss*factor,stop='TK or 100M' if k==70 else 'TK'))
    speed=20000/check['compact']['train']
    rss=check['compact']['rss']/1e9
    for u in range(13,17):
        factor=2**(u-12)
        rows.append(dict(k=264,encoding='outcome',parameter='u_max',value=u,reference_n=1,
                        reference_median_h=None,reference_max_h=None,reference_peak=check['population'],
                        reference_GB=rss,population_factor=factor,scenario_peak=check['population']*factor,
                        scenario_h=20_000_000/speed/3600*factor,scenario_GB=rss*factor,stop='confirmed T2 or 20M'))
    return rows


if __name__=='__main__':
    tables=Path(sys.argv[1])
    check=json.loads((Path(sys.argv[2])/'verify264/comparison.json').read_text())
    with (tables/'clocks.csv').open() as f:
        data=forecast(list(csv.DictReader(f)),check)
    with (tables/'forecast.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
