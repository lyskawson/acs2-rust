import getpass
import os
import hashlib
import itertools
import json
from pathlib import Path
import re
import resource
import shutil
import subprocess
import time

CHECKS = {80618000: (131237, 15.02, .471, 1.03, 2.65, .608, .353, .0861, 1, [15562, 92, 0, 0]),
          103370000: (134506, 15.15, .476, 1.04, 2.64, .612, .350, .0880, 5, [15815, 153, 0, 0])}


def normalized(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for i, line in enumerate(stream):
            if line.startswith(b'sha256 '):
                if line != b'sha256 ' + digest.hexdigest().encode() + b'\n' or stream.read(1):
                    raise ValueError(f'bad checksum or trailing data {path}')
                return
            digest.update(line)
            if i == 2:
                line, n = re.subn(rb' (?:peak_rss=\d+|wall=[0-9a-f]{16})(?= )', b'', line)
                if n != 2 or not line.startswith(b'run '):
                    raise ValueError('bad run fields')
            yield line
    raise ValueError('unsealed checkpoint')


def compare(old, new):
    digest = hashlib.sha256()
    for i, (a, b) in enumerate(itertools.zip_longest(normalized(old), normalized(new)), 1):
        if a != b:
            raise ValueError(f'difference at line {i}: {a!r}, {b!r}')
        digest.update(a)
    return digest.hexdigest()


def inspect(binary, options, t):
    row = json.loads(subprocess.check_output([binary, json.dumps(dict(options, mode='inspect'))]))
    Path(f'inspect-{t}.json').write_text(json.dumps(row, indent=2))
    got = [row[name] for name in ('rules', 'specificity', 'address', 'E', 'exp', 'exp_le2', 'marked')]
    got += [row['stats'][0]['r'], row['ge60'], [r['n'] for r in row['removable']]]
    if row['trial'] != t or [round(x, n) for x, n in zip(got, [0, 2, 3, 2, 2, 3, 3, 4])] + got[8:] != list(CHECKS[t]):
        raise ValueError(f'snapshot difference at {t}: {got}')


def reference(options, t):
    old = Path('reference.ckpt')
    shutil.copyfile(options['input'], old)
    args = [Path.home() / 'mpx_bin/mpx_reach_9c737da', '--n-exp', '1', '--sizes', str(options['k']),
            '--seed', '42', '--encoding', 'outcome', '--do-ga', 'true', '--epsilon', '0.8',
            '--u-max', str(options['u']), '--eval-interval', str(options['grid']),
            '--rss-cap-gb', '13', '--time-cap-secs', '13500', '--checkpoint-path', old, '--checkpoint-every', '20000']
    start = time.monotonic()
    with Path('reference.log').open('x') as out, subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT) as proc:
        try:
            while proc.poll() is None:
                if old.exists():
                    with old.open('rb') as f:
                        f.readline()
                        f.readline()
                        if f.readline().startswith(f'run trials={t} '.encode()):
                            break
                time.sleep(.1)
            else:
                raise RuntimeError(f'reference exited early {proc.returncode}')
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
    return time.monotonic() - start, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024


def solo():
    node = os.environ['SLURMD_NODENAME']
    jobs = subprocess.check_output(['squeue', '--array', '-h', '-u', getpass.getuser(),
                                    '-w', node, '-t', 'RUNNING', '-o', '%i'], text=True).split()
    if len(jobs) != 1:
        raise ValueError(f'shared benchmark node {node} {jobs}')
    return node


def benchmark(root, binary, k):
    source = root.parent.parent / 'mpx_snapshots'
    t = 103370000 if k == 264 else 1500000
    if k == 135:
        z = root / '135_outcome_42' / f'{t}.ckpt.zst'
        with Path('input.ckpt').open('xb') as f:
            subprocess.run(['zstd', '-dc', z], stdout=f, check=True)
        path = Path('input.ckpt').resolve()
    else:
        path = source / f'k264_s42_{t}.ckpt'
    with path.open() as f:
        header = [next(f) for _ in range(6)]
    population = int(header[-1].split()[1])
    if population <= 60000:
        raise ValueError(header)
    options = dict(mode='resume', k=k, seed=42, u=12 if k == 264 else 11, grid=5000 if k == 264 else 120000,
                   encoding='outcome', input=str(path), max_trials=t + 20000)
    Path('options.json').write_text(json.dumps(options))
    node = solo()
    wall, rss = reference(options, t + 20000)
    solo()
    fast = json.loads(subprocess.check_output([binary, json.dumps(options)]))
    solo()
    old, new = Path('reference.ckpt'), Path(f'{t + 20000}.ckpt')
    result = dict(k=k, start=t, end=t + 20000, node=node, population=population, reference_s=wall,
                  reference_rss=rss, compact=fast, speedup=wall/fast['total'], memory_ratio=fast['rss']/rss,
                  normalized_sha256=compare(old, new))
    Path('comparison.json').write_text(json.dumps(result, indent=2))
    for f in (new, old, Path('reference.ckpt.prev'), Path('input.ckpt')):
        if f.exists():
            subprocess.run(['zstd', '-q', '--single-thread', '--rm', f], check=True)
    if k == 264:
        for t in CHECKS:
            inspect(binary, dict(options, input=str(source / f'k264_s42_{t}.ckpt')), t)
