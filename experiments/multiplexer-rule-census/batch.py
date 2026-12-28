import getpass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from checks import benchmark

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BIN = REPO / 'target/x86_64-unknown-linux-musl/release/mpx_census'
sys.path.insert(0, str(HERE.parent / 'grid'))
from grid_protocol import atomic_json, load_plan, require_budget, stop_phase
from submit import execute, shared_reservation, submission_command


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def groups(reg):
    result = {'verify264': dict(hours=4, tasks=[[dict(k=264)]], after=[])}
    for g in reg['groups']:
        k = g['k']
        tasks = []
        for enc in g['encodings']:
            archive = reg['archived_TK'].get(f'{k}_{enc}', [])
            batch = []
            for i, seed in enumerate(g['seeds']):
                batch.append(dict(k=k, seed=seed, encoding=enc, mode='baseline', u=g['u'], grid=g['grid'],
                                  max_trials=g['max_trials'], lineage=seed in g['lineage'],
                                  snapshots=reg['snapshots'] if seed in g['save'] else [],
                                  expected=archive[i] if i < len(archive) else None))
            tasks.extend(batch[i:i+g['pack']] for i in range(0, len(batch), g['pack']))
        result[str(k)] = dict(hours=g['hours'], tasks=tasks, after=['verify264'])
    result['verify135'] = dict(hours=4, tasks=[[dict(k=135)]], after=['37', '70', '135'])
    return result


def plan():
    if execute(['/usr/bin/git', '-C', str(REPO), 'status', '--porcelain']).strip():
        raise ValueError('dirty source')
    reg = json.loads((HERE / 'registration.json').read_text())
    return dict(commit=execute(['/usr/bin/git', '-C', str(REPO), 'rev-parse', 'HEAD']).strip(),
                binary_sha256=sha(BIN), registration=reg, groups=groups(reg))


def test_only(command):
    for i in range(3):
        try:
            return execute(command[:1] + ['--test-only'] + command[1:])
        except subprocess.CalledProcessError:
            if i == 2:
                raise
            time.sleep(60)


def submit(root):
    root.mkdir(exist_ok=False)
    (root / 'logs').mkdir()
    p = plan()
    atomic_json(root / 'plan.json', p)
    digest = sha(root / 'plan.json')
    history, ids = [], {}
    total = sum(g['hours'] * len(g['tasks']) for name, g in p['groups'].items() if not name.startswith('verify'))
    require_budget(0, dict(spent_seconds=0, reserved_seconds=0), total*3600, p['registration']['experiment_cpu_hours'])
    if sum(len(g['tasks']) for g in p['groups'].values()) > 60:
        raise ValueError('too many tasks')
    for name, g in p['groups'].items():
        if plan() != load_plan(root / 'plan.json', digest) or (root / 'STOP').exists():
            raise ValueError('changed plan or failed task')
        count = len(g['tasks'])
        command = submission_command(root, name, 60*g['hours'], count, count, 12288 if name.startswith('verify') else 4096,
                                     [ids[d] for d in g['after']], 'mpx-census-' + name)[:-4]
        command.extend(['--kill-on-invalid-dep=yes', '--chdir=' + str(REPO), str(HERE / 'job.sh'), str(root), name, digest])
        user = getpass.getuser()
        queue = execute(['squeue', '--array', '-h', '-u', user, '-o', '%i|%j|%t|%L|%C'])
        usage = int(execute(['sshare', '-U', '-u', user, '-o', 'RawUsage', '-n']).strip())
        if len(queue.splitlines()) + count > 484 or usage + shared_reservation(queue) + (total+8)*3600 > 20000*3600:
            raise ValueError('grant or queue bound exceeded')
        history.append(dict(name=name, queue=queue, usage=usage, command=command, test=test_only(command),
                            tasks=count, hours_per_task=g['hours'], submitted_at=time.time()))
        atomic_json(root / 'ledger.json', history)
        reply = execute(command).strip()
        job_id = reply.split(';')[0]
        if not job_id.isdigit():
            raise ValueError(reply)
        ids[name] = job_id
        history[-1].update(array_id=job_id, reply=reply)
        atomic_json(root / 'ledger.json', history)
        print(name, job_id, count, usage, flush=True)


def baseline(options):
    with Path('result.json').open('x') as out:
        subprocess.run([BIN, json.dumps(options)], stdout=out, check=True)
    data = json.loads(Path('result.json').read_text())
    if options['expected'] and (not data['success'] or options['expected'] != data['trials']):
        raise ValueError('archived endpoint mismatch')
    if not data['success'] and data['trials'] != options['max_trials']:
        raise ValueError('missing endpoint')
    saved = {int(f.name.split('.')[0]) for f in Path('.').glob('*.ckpt.zst')}
    if saved != {x for x in options['snapshots'] if x < data['trials']} | {data['trials']}:
        raise ValueError('incomplete snapshots')
    if options['lineage'] != Path('lineage.zst').exists():
        raise ValueError('wrong lineage setting')
    prev, pop = 0, 0
    with Path('census.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            turn = row['turnover']
            counts = turn['counts']
            pop += sum(counts[:4])-sum(counts[4:8])-sum(counts[9:11])
            if pop != row['rules'] or row['trial']-prev != turn['trials']:
                raise ValueError('broken turnover balance')
            prev = row['trial']
    if prev != data['trials']:
        raise ValueError('missing census')


def node(root, name, digest):
    env = os.environ
    try:
        p = load_plan(root / 'plan.json', digest)
        g = p['groups'][name]
        task = int(env['SLURM_ARRAY_TASK_ID'])
        if (env['SLURM_JOB_PARTITION'] != 'lem-cpu-normal' or int(env['SLURM_CPUS_PER_TASK']) != 1
                or int(env['SLURM_ARRAY_TASK_COUNT']) != len(g['tasks']) or plan() != p):
            raise ValueError('allocation or code mismatch')
        for options in g['tasks'][task]:
            if (root / 'STOP').exists():
                raise ValueError('STOP')
            verify = name.startswith('verify')
            directory = root / (name if verify else '{k}_{encoding}_{seed}'.format(**options))
            directory.mkdir()
            os.chdir(directory)
            cpu = next(l.strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
            atomic_json(Path('allocation.json'), dict(job=env['SLURM_JOB_ID'], task=task, cpu=cpu,
                      host=env['SLURMD_NODENAME'], options=options, plan_sha256=digest))
            if verify:
                benchmark(root, BIN, options['k'])
            else:
                baseline(options)
            atomic_json(Path('complete.json'), {f.name: sha(f) for f in Path('.').iterdir() if f.is_file()})
    except BaseException as e:
        stop_phase(root / 'STOP', dict(job=env.get('SLURM_JOB_ID'), reason=str(e)))
        raise


if __name__ == '__main__':
    dest = Path(sys.argv[2]).resolve()
    if sys.argv[1] == 'submit':
        submit(dest)
    elif sys.argv[1] == 'node':
        node(dest, *sys.argv[3:])
    else:
        raise ValueError('unknown command')
