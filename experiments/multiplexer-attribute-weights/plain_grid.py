import json
import os
import subprocess
import sys
import time
from pathlib import Path

from grid import (HERE, REPO, BIN, REG, atomic_json, balance, execute, key, load_plan, measured, read,
                  require_budget, sha, shared_reservation, stop_phase, submission_command, test_only)

ROOT = Path('/lustre/pd03/hpc-alelys2099-1784823245/mpx_weights')
DEST = ROOT / 'plain'


def groups(rows):
    result = {}
    for part, minutes, pack, count in [('P1',990,1,4), ('P2',510,1,4), ('P3',165,1,10), ('P4',90,2,10)]:
        subset = [r for r in rows if r['part']==part]
        if len(subset)!=count or any(r.get('cpu_cap',0)>=minutes*60 or r['places'] or r['quota'] for r in subset):
            raise ValueError('unexpected settings')
        result[part] = dict(minutes=minutes,tasks=[subset[i:i+pack] for i in range(0,count,pack)])
    if len(set(map(key,rows)))!=len(rows) or len(rows)!=28:
        raise ValueError('duplicate or unknown runs')
    return result


def source(r):
    return ROOT/'pilot/runs'/r['source']/'30000000.ckpt.zst'


def verify_source(r):
    path=source(r)
    old=read(path.parent/'row.json')
    if sha(path)!=r['source_sha256'] or old['trials']!=30000000 or old['last_grid']!=30000000:
        raise ValueError('wrong starting state')
    for field in ('k','seed','encoding','u','beta','epsilon','theta_as','theta_ga','grid','places','quota'):
        if r[field]!=old[field]:
            raise ValueError(f'changed {field}')


def plan():
    git=['/usr/bin/git','-C',str(REPO)]
    if execute(git+['status','--porcelain']).strip():
        raise ValueError('dirty checkout')
    binary=sha(BIN)
    if binary!=read(HERE/'implementation.json')['musl_sha256'] or binary!=read(ROOT/'registered/plan.json')['binary']:
        raise ValueError('executable mismatch')
    return dict(commit=execute(git+['rev-parse','HEAD']).strip(),binary=binary,
                registration=sha(HERE/'plain_limits.json'),rules=sha(HERE/'plain_limits.md'),
                groups=groups(read(HERE/'plain_limits.json')))


def submit():
    p=plan()
    for task in p['groups']['P1']['tasks']:
        verify_source(task[0])
    prior=balance(ROOT)
    new=sum(g['minutes']*60*len(g['tasks']) for g in p['groups'].values())
    empty=dict(spent_seconds=0,reserved_seconds=0)
    require_budget(0,empty,new,140)
    require_budget(prior,empty,new,REG['experiment_cpu_hours'])
    DEST.mkdir()
    for sub in ('logs','runs'):
        (DEST/sub).mkdir()
    atomic_json(DEST/'plan.json',p)
    dg=sha(DEST/'plan.json')
    jobs=[]
    for part,g in p['groups'].items():
        if plan()!=load_plan(DEST/'plan.json',dg) or (DEST/'STOP').exists():
            raise ValueError('plan mismatch or STOP')
        count=len(g['tasks'])
        command=submission_command(DEST,part,g['minutes'],count,count,8192,[],'mpx-plain-'+part)[:-4]
        command.extend(['--kill-on-invalid-dep=yes','--chdir='+str(REPO),str(HERE/'plain_job.sh'),part,dg])
        queue=execute(['squeue','--array','-u','alelys2099','-h','-o','%i|%j|%t|%L|%C'])
        usage=int(execute(['sshare','-U','-u','alelys2099','-o','RawUsage','-n']))
        if len(queue.splitlines())+count>484 or usage+shared_reservation(queue)+new>72000000:
            raise ValueError('grant or queue unavailable')
        record=dict(name=part,usage=usage,queue=queue,command=command,count=count,minutes=g['minutes'],
                    previous_bound=prior,reserve=new,test=test_only(command),time=time.time())
        atomic_json(DEST/'submission.json',record)
        if (DEST/'STOP').exists():
            raise ValueError('STOP')
        job=execute(command).strip().split(';')[0]
        if not job.isdigit():
            raise ValueError(job)
        jobs.append(dict(record,id=job))
        atomic_json(DEST/'jobs.json',jobs)
        print(part,job,count,prior,new,flush=True)


def check_run(directory,r):
    row=read(directory/'row.json')
    with (directory/'panel.jsonl').open() as panel:
        first=json.loads(next(panel))
    start=30000000 if r['part']=='P1' else 0
    if row['begin']!=start or first['trial']!=start+r['grid']:
        raise ValueError('incorrect resume point')
    subprocess.run(['zstd','-qt',directory/f"{row['trials']}.ckpt.zst"],check=True)


def node(part,digest):
    env=os.environ
    try:
        p=load_plan(DEST/'plan.json',digest)
        tasks=p['groups'][part]['tasks']
        idx=int(env['SLURM_ARRAY_TASK_ID'])
        if (plan()!=p or env['SLURM_JOB_PARTITION']!='lem-cpu-normal' or int(env['SLURM_CPUS_PER_TASK'])!=1
                or int(env['SLURM_ARRAY_TASK_COUNT'])!=len(tasks) or not 0<=idx<len(tasks)):
            raise ValueError('allocation or plan')
        for r in tasks[idx]:
            if (DEST/'STOP').exists():
                raise ValueError('STOP')
            d=DEST/'runs'/key(r)
            d.mkdir()
            atomic_json(d/'allocation.json',dict(job=env['SLURM_JOB_ID'],task=idx,host=env['SLURMD_NODENAME'],
                                                options=r,plan_sha256=digest))
            if part=='P1':
                verify_source(r)
                with (d/r['input']).open('xb') as f:
                    subprocess.run(['zstd','-dc',source(r)],stdout=f,check=True)
            measured(d,r)
            check_run(d,r)
            if part=='P1':
                (d/r['input']).unlink()
            atomic_json(d/'complete.json',{f.name:sha(f) for f in d.iterdir()})
    except BaseException as e:
        stop_phase(DEST/'STOP',dict(job=env.get('SLURM_JOB_ID'),reason=str(e)))
        raise


if __name__=='__main__':
    if sys.argv[1:] == ['submit']:
        submit()
    elif sys.argv[1]=='node':
        node(*sys.argv[2:])
    else:
        raise ValueError('unknown command')
