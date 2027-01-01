import os
import sys
import time

from grid import (BIN, HERE, REPO, atomic_json, balance, execute, key, load_plan, measured, read,
                  require_budget, sha, shared_reservation, stop_phase, submission_command, test_only)
from plain_grid import ROOT, check_run
from protocol import run

DEST = ROOT / 'paired'
SETTINGS = {'outcome': (.8, 28), 'flip': (1., 20)}


def groups(rows):
    expected = [run('paired', 264, enc, 'plain', seed, u=13, epsilon=epsilon,
                    max_trials=3000000000, cpu_cap=hours*3600)
                for enc, (epsilon, hours) in SETTINGS.items() for seed in range(100, 110)]
    if rows != expected:
        raise ValueError('paired list differs from the design')
    return {enc: dict(minutes=hours*60+50, rows=[r for r in rows if r['encoding']==enc])
            for enc, (_, hours) in SETTINGS.items()}


def plan():
    git = ['/usr/bin/git', '-C', str(REPO)]
    if execute(git + ['status', '--porcelain']).strip():
        raise ValueError('dirty checkout')
    binary = sha(BIN)
    if binary != read(HERE/'implementation.json')['musl_sha256'] or binary != read(ROOT/'registered/plan.json')['binary']:
        raise ValueError('executable changed')
    return dict(commit=execute(git + ['rev-parse', 'HEAD']).strip(), binary=binary,
                registration=sha(HERE/'paired_plain.json'), rules=sha(HERE/'paired_plain.md'),
                groups=groups(read(HERE/'paired_plain.json')))


def reservation(prior, assignments):
    seconds = sum(g['minutes']*60*len(g['rows']) for g in assignments.values())
    empty = dict(spent_seconds=0, reserved_seconds=0)
    require_budget(0, empty, seconds, 500)
    require_budget(prior, empty, seconds, 740)
    return seconds


def submit():
    p = plan()
    prior = balance(ROOT)
    reserve = reservation(prior, p['groups'])
    DEST.mkdir()
    (DEST/'logs').mkdir()
    (DEST/'runs').mkdir()
    atomic_json(DEST/'plan.json', p)
    digest = sha(DEST/'plan.json')
    history = []
    remaining = reserve
    for enc, g in p['groups'].items():
        if plan() != load_plan(DEST/'plan.json', digest) or (DEST/'STOP').exists():
            raise ValueError('plan mismatch or STOP')
        count = len(g['rows'])
        command = submission_command(DEST, enc, g['minutes'], count, count, 8192, [], 'mpx-paired-'+enc)[:-4]
        command.extend(['--kill-on-invalid-dep=yes', '--chdir='+str(REPO), str(HERE/'paired_job.sh'), enc, digest])
        queue = execute(['squeue', '--array', '-u', 'alelys2099', '-h', '-o', '%i|%j|%t|%L|%C'])
        usage = int(execute(['sshare', '-U', '-u', 'alelys2099', '-o', 'RawUsage', '-n']))
        if len(queue.splitlines())+count > 484 or usage+shared_reservation(queue)+remaining > 72000000:
            raise ValueError('grant or queue unavailable')
        record = dict(name=enc, usage=usage, queue=queue, command=command, count=count, minutes=g['minutes'],
                      previous_bound=prior, reserve=reserve, test=test_only(command), time=time.time())
        atomic_json(DEST/'submission.json', record)
        if (DEST/'STOP').exists():
            raise ValueError('STOP')
        job = execute(command).strip().split(';')[0]
        if not job.isdigit():
            raise ValueError(job)
        history.append(dict(record, id=job))
        atomic_json(DEST/'jobs.json', history)
        remaining -= count*g['minutes']*60
        print(enc, job, count, prior, reserve, flush=True)


def node(enc, digest):
    env = os.environ
    try:
        p = load_plan(DEST/'plan.json', digest)
        rows = p['groups'][enc]['rows']
        idx = int(env['SLURM_ARRAY_TASK_ID'])
        if (plan() != p or env['SLURM_JOB_PARTITION'] != 'lem-cpu-normal' or int(env['SLURM_CPUS_PER_TASK']) != 1
                or int(env['SLURM_ARRAY_TASK_COUNT']) != len(rows) or not 0 <= idx < len(rows)
                or (DEST/'STOP').exists()):
            raise ValueError('allocation, plan or STOP')
        r = rows[idx]
        directory = DEST/'runs'/key(r)
        directory.mkdir()
        atomic_json(directory/'allocation.json', dict(job=env['SLURM_JOB_ID'], task=idx,
                    host=env['SLURMD_NODENAME'], options=r, plan_sha256=digest))
        measured(directory, r)
        check_run(directory, r)
        atomic_json(directory/'complete.json', {f.name: sha(f) for f in directory.iterdir()})
    except BaseException as e:
        stop_phase(DEST/'STOP', dict(job=env.get('SLURM_JOB_ID'), reason=str(e)))
        raise


if __name__ == '__main__':
    if sys.argv[1:] == ['submit']:
        submit()
    elif sys.argv[1:2] == ['node']:
        node(*sys.argv[2:])
    else:
        raise ValueError('unknown command')
