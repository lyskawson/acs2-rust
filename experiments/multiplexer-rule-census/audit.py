import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def task(root, history):
    plan = json.loads((root/'plan.json').read_text())
    assignments = [task for k, g in plan['groups'].items() if k.isnumeric() for task in g['tasks']]
    i = int(os.environ['SLURM_ARRAY_TASK_ID'])
    folder = root.parent/'families'
    if (len(assignments) != int(os.environ['SLURM_ARRAY_TASK_COUNT']) or
            os.environ['SLURM_JOB_PARTITION'] != 'lem-cpu-normal' or int(os.environ['SLURM_CPUS_PER_TASK']) != 1):
        raise ValueError('wrong allocation')
    for opt in assignments[i]:
        if (root/'STOP').exists() or (folder/'STOP').exists():
            raise ValueError('STOP')
        label = '{k}_{encoding}_{seed}'.format(**opt)
        d = root/label
        comp = json.loads((d/'complete.json').read_text())
        for name, value in comp.items():
            if digest(d/name) != value:
                raise ValueError('bad artifact '+label+'/'+name)
        with (d/'census.jsonl').open() as f:
            points = [json.loads(line) for line in f]
        args = [history, d/'turnover.zst', ','.join(str(p['trial']) for p in points)]
        totals = [json.loads(s) for s in subprocess.check_output(args, text=True).splitlines()]
        expected = [[p['trial'], p['turnover']['counts'], p['turnover']['applications']] for p in points]
        if totals != expected:
            raise ValueError('per-trial stream differs from intervals')
        summary = dict(run=label, points=len(points), trials=points[-1]['trial'], verified=len(comp))
        if opt['lineage']:
            with (folder/(label+'.csv')).open('x') as out:
                data = subprocess.run([history, d/'lineage.zst'], stdout=out, stderr=subprocess.PIPE, text=True, check=True)
            counts = json.loads(data.stderr.strip().splitlines()[-1])
            sums = list(map(sum, zip(*(item[1] for item in totals))))
            for j in (0,1,2,3,4,5,6,7,9,10):
                if counts[j] != sums[j]:
                    raise ValueError('lineage differs from turnover')
            if counts[13]-counts[6]-counts[7] != points[-1]['rules'] or counts[12] != 50:
                raise ValueError('lineage population or reliability mismatch')
            summary.update(lineage=counts)
        (folder/(label+'.json')).write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    try:
        task(root, Path(sys.argv[2]))
    except BaseException as e:
        (root.parent/'families/STOP').write_text(repr(e) + str(getattr(e, 'stderr', '')))
        raise
