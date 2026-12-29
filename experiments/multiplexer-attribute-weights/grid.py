import getpass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import Counter

from protocol import HERE, REG, pilot, registered, key, select, cell, endpoints, proceed
REPO = HERE.parents[1]
BIN = REPO/'target/x86_64-unknown-linux-musl/release/mpx_census'
sys.path.insert(0,str(HERE.parent/'grid'))
from grid_protocol import atomic_json, load_plan, require_budget, stop_phase
from submit import execute, shared_reservation, submission_command


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(p):
    return json.loads(p.read_text())


def allocate(rows, count, minutes, after=()):
    tasks=[rows[i::count] for i in range(count)]
    if not all(tasks):
        raise ValueError('empty worker')
    return dict(tasks=tasks,minutes=minutes,after=list(after))


def pilot_groups():
    runs=list(pilot())
    def match(part, k=None, enc=None, u=None):
        return [r for r in runs if r['part'] in part and (not k or r['k']==k)
                and (not enc or r['encoding']==enc) and (not u or r['u']==u)]
    interventions=match('C',enc='flip')+list(reversed(match('C',enc='outcome')))+match('E')
    groups={'weights':allocate(match('B'),20,24),
            'interventions':allocate(interventions,20,45,['weights']),
            'continuation':allocate([r for r in runs if 'input' in r],1,1200)}
    for u, minutes in [(12,100),(13,170),(14,300),(15,480)]:
        rows=[r for r in match('D',264,u=u) if 'input' not in r]
        groups[f'rivals{u}']=allocate(rows,len(rows),minutes)
    groups['quota']=allocate(match('D',70),4,90)
    for k,count,minutes in [(37,10,18),(70,40,78)]:
        groups[f'tuning{k}']=allocate(match('A',k),count,minutes,['interventions'])
    groups['outcome']=allocate(match('A',135,'outcome'),10,240,['interventions'])
    for u,minutes in [(11,240),(12,340),(13,520)]:
        groups[f'flip{u}']=allocate(match('A',135,'flip',u),5,minutes,['interventions'])
    check_assignments(groups,runs)
    return groups


def registered_groups(choices):
    rows=list(registered(choices))
    def gate(r):
        return r['k']==264 and r['encoding']=='flip' and r['arm']=='full'
    groups={'criterion':allocate([r for r in rows if gate(r)],3,15),
            'comparison':allocate([r for r in rows if r['part']=='registered' and not gate(r)],10,390)}
    for k in REG['registered']['if_C2']:
        groups[f'large{k}']=allocate([r for r in rows if r['k']==k],5,605,['criterion'])
    check_assignments(groups,rows)
    return groups


def check_assignments(groups,runs):
    rows=[r for g in groups.values() for task in g['tasks'] for r in task]
    if Counter(map(key,rows))!=Counter(map(key,runs)) or len(set(map(key,rows)))!=len(runs):
        raise ValueError('incomplete or duplicated grid')
    if sum(len(g['tasks']) for g in groups.values())>149:
        raise ValueError('concurrency')


def manifest(stage):
    git=['/usr/bin/git','-C',str(REPO)]
    if execute(git+['status','--porcelain']).strip():
        raise ValueError('dirty checkout')
    if stage=='pilot':
        groups=pilot_groups()
    elif stage=='registered':
        choices=read(HERE/'choices.json')
        if sha(BIN)!=read(HERE/'implementation.json')['musl_sha256']:
            raise ValueError('learning executable differs from pilot')
        if not proceed(choices) or list(registered(choices))!=read(HERE/'runs.json'):
            raise ValueError('unregistered runs')
        groups=registered_groups(choices)
    else:
        raise ValueError(stage)
    return dict(registration=REG,commit=execute(git+['rev-parse','HEAD']).strip(),
                binary=sha(BIN),stage=stage,groups=groups)


def test_only(command):
    for attempt in range(3):
        try:
            return execute(command[:1]+['--test-only']+command[1:])
        except subprocess.CalledProcessError as e:
            print(e.output,flush=True)
            if attempt==2:
                raise
            time.sleep(60)


def balance(base):
    cost=0
    for ledger in sorted(base.glob('*/jobs.json')):
        for job in read(ledger):
            report=execute(['sacct','--array','-X','-n','-P','-j',job['id'],'-o','JobID,State,CPUTimeRAW,AllocCPUS'])
            rows=[line.split('|') for line in report.splitlines()]
            if len(rows)!=job['count'] or any(int(r[3] or 0)>1 for r in rows):
                raise ValueError('reconcile allocations')
            cost+=sum(int(r[2]) if r[1].split()[0] in ('COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL')
                      else job['minutes']*60 for r in rows)
    return cost


def submit(root,stage,prior=()):
    plan=manifest(stage)
    if stage=='registered':
        rows=collect(root.parent/'pilot',[r for r in pilot() if r['part'] in ('A','B')])
        if select(rows)!=read(HERE/'choices.json'):
            raise ValueError('selection differs from pilot')
    bound=balance(root.parent)
    reserve=sum(g['minutes']*60*len(g['tasks']) for g in plan['groups'].values())
    require_budget(bound,dict(spent_seconds=0,reserved_seconds=0),reserve,REG['experiment_cpu_hours'])
    root.mkdir()
    (root/'logs').mkdir()
    (root/'runs').mkdir()
    atomic_json(root/'plan.json',plan)
    digest=sha(root/'plan.json')
    history,ids=[],{}
    for name,g in plan['groups'].items():
        if manifest(stage)!=load_plan(root/'plan.json',digest) or (root/'STOP').exists():
            raise ValueError('plan changed or STOP')
        count=len(g['tasks'])
        deps=[ids[d] for d in g['after']] or list(prior)
        memory=8192 if name.startswith('large') else 4096
        command=submission_command(root,name,g['minutes'],count,count,memory,deps,'mpx-w-'+name)[:-4]
        command.extend(['--kill-on-invalid-dep=yes','--chdir='+str(REPO),str(HERE/'job.sh'),str(root),name,digest])
        user=getpass.getuser()
        queue=execute(['squeue','--array','-h','-u',user,'-o','%i|%j|%t|%L|%C'])
        usage=int(execute(['sshare','-U','-u',user,'-o','RawUsage','-n']).strip())
        if len(queue.splitlines())+count>484 or usage+shared_reservation(queue)+reserve>72000000:
            raise ValueError('grant or queue bound exceeded')
        record=dict(name=name,usage=usage,queue=queue,command=command,count=count,minutes=g['minutes'],
                    previous_bound=bound,reserve=reserve,test=test_only(command),time=time.time())
        if (root/'STOP').exists():
            raise ValueError('STOP')
        atomic_json(root/'submission.json',record)
        reply=execute(command).strip()
        job=reply.split(';')[0]
        if not job.isdigit():
            raise ValueError(reply)
        ids[name]=job
        history.append(dict(record,id=job))
        atomic_json(root/'jobs.json',history)
        print(name,job,count,bound,reserve,flush=True)


def collect(root,runs):
    for r in runs:
        directory=root/'runs'/key(r)
        if not (directory/'complete.json').exists():
            raise ValueError(f'missing result {key(r)}')
        row=read(directory/'row.json')
        if any(row[k]!=v for k,v in r.items() if v!='B'):
            raise ValueError('wrong arm')
        yield row


def measured(directory,r):
    with (directory/'result.json').open('x') as out:
        subprocess.run([BIN,json.dumps(r)],cwd=directory,stdout=out,check=True)
    stats=read(directory/'result.json')
    t=stats['trials']
    archive=directory/f'{t}.ckpt.zst'
    if t>r['max_trials'] or not archive.stat().st_size:
        raise ValueError('invalid population or duration')
    if not stats['success'] and t!=r['max_trials'] and not (r.get('cpu_cap') and stats['verdict']=='TIME-LIMITED'):
        raise ValueError('incomplete run')
    last=stats['begin']
    final=None
    with (directory/'panel.jsonl').open() as f:
        def points():
            nonlocal last,final
            for line in f:
                p=json.loads(line)
                last+=r['grid'] if last<REG['grid_change'] else r['late_grid']
                if last!=p['trial'] or last>t or not 0<=p['knowledge']<=1 or not 0<=p['accuracy']<=1:
                    raise ValueError('measurement grid')
                final=p
                yield p
        times=endpoints(points())
    stride=r['grid'] if last<REG['grid_change'] else r['late_grid']
    if not final or t-last>=stride or (t if stats['success'] else None)!=times['TK']:
        raise ValueError('endpoint mismatch')
    atomic_json(directory/'row.json',dict(r,**stats,**times,E=final['E'],last_grid=last))


def gate_passed(rows):
    if len(rows)!=30 or {r['seed'] for r in rows}!=set(range(100,130)):
        raise ValueError('incomplete C2')
    return sum(r['TK'] is not None and r['TK']<=20000000 for r in rows)>=27


def node(root,name,digest):
    env=os.environ
    try:
        p=load_plan(root/'plan.json',digest)
        g=p['groups'][name]
        task=int(env['SLURM_ARRAY_TASK_ID'])
        if (env['SLURM_JOB_PARTITION']!='lem-cpu-normal' or int(env['SLURM_CPUS_PER_TASK'])!=1
            or int(env['SLURM_ARRAY_TASK_COUNT'])!=len(g['tasks']) or manifest(p['stage'])!=p):
            raise ValueError('allocation or code mismatch')
        if p['stage']=='registered' and name.startswith('large'):
            rows=list(collect(root,[r for r in read(HERE/'runs.json') if r['k']==264 and r['encoding']=='flip' and r['arm']=='full']))
            if not gate_passed(rows):
                atomic_json(root/f'{name}-{task}-skipped.json',{'C2':False})
                return
        if name=='interventions':
            b=select(collect(root,[r for r in pilot() if r['part']=='B']))['B']
        for run in g['tasks'][task]:
            if (root/'STOP').exists():
                raise ValueError('STOP')
            r=dict(run)
            if r['u']=='B':
                r['u']=b[cell(r['k'],r['encoding'])]['u']
            directory=root/'runs'/key(r)
            directory.mkdir()
            cpu=next(l for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
            atomic_json(directory/'allocation.json',dict(job=env['SLURM_JOB_ID'],task=task,host=env['SLURMD_NODENAME'],
                cpu=cpu,options=r,plan_sha256=digest))
            measured(directory,r)
            atomic_json(directory/'complete.json',{f.name:sha(f) for f in directory.iterdir()})
    except BaseException as e:
        stop_phase(root/'STOP',dict(job=env.get('SLURM_JOB_ID'),reason=str(e)))
        raise


if __name__=='__main__':
    dest=Path(sys.argv[2]).resolve()
    if sys.argv[1]=='submit':
        submit(dest,sys.argv[3],sys.argv[4:])
    elif sys.argv[1]=='node':
        node(dest,*sys.argv[3:])
    else:
        raise ValueError('unknown command')
