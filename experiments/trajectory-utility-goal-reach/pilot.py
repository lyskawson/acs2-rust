import argparse
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
import time

from reach_registration import (
    AMENDMENT, HERE, REPO, STUDY, configuration, digest, pilot_runs, read, registered, verify_dose_sources,
)
import collect
from grid_launch import allocation_fields
from grid_protocol import TERMINAL, allocation_rows, atomic_json, load_plan, require_budget, seconds, stop_phase
import pair_schema
from schema import per_pair_enabled
from submit import execute, shared_reservation
from validate_reach import cumulative, validate_row

HOME = Path.home()
CLONE = (HOME / 'acs2-tu').resolve()
STUDY_ROOT = (HOME / 'tu_runs' / STUDY).resolve()
ROOT = STUDY_ROOT / 'dose-control'
BINARY = REPO / 'target/x86_64-unknown-linux-musl/release/acs2-measure'
BUILD = HERE.parent / 'trajectory-utility-measures/build.sh'
SCRIPT = HERE / 'measure.sh'
PARTITION = 'lem-cpu-normal'
MEMORY = 2048
BUILD_LIMIT = 600
CPU = 'AMD EPYC 9554 64-Core Processor'


def pinned(commit):
    git = ['/usr/bin/git', '-C', str(REPO)]
    if (REPO != CLONE or execute(git + ['rev-parse', 'HEAD']).strip() != commit
            or execute(git + ['status', '--porcelain']).strip()):
        raise ValueError('pilot requires the pinned clean TU clone')


def grant(unsubmitted_seconds):
    used = int(execute(['sshare', '-U', '-u', 'alelys2099', '-o', 'RawUsage', '-n']).strip())
    qos = execute(['sacctmgr', '-nP', 'show', 'qos', 'hpc-alelys2099-1784823245',
                   'format=Name,GrpTRESMins']).strip()
    limit = int(qos.split('|')[1].split('cpu=')[1].split(',')[0]) * 60
    queue = execute(['squeue', '--array', '-u', 'alelys2099', '-h', '-o', '%i|%j|%t|%L|%C'])
    reserved = shared_reservation(queue)
    if used + reserved + unsubmitted_seconds > limit:
        raise ValueError('shared grant cannot cover remaining reservations')
    return dict(used_cpu_seconds=used, queue=queue, queue_reserved_cpu_seconds=reserved,
                grant_limit_cpu_seconds=limit, proposed_cpu_seconds=unsubmitted_seconds)


def submit(command, file, remaining, assignment):
    if file.exists():
        raise ValueError('unresolved or previously submitted pilot allocation')
    evidence = dict(command=command, assignment=assignment, grant=grant(remaining), array_id=None)
    evidence['test_only'] = execute(command[:1] + ['--test-only'] + command[1:])
    atomic_json(file, evidence)
    response = execute(command).strip()
    job = int(response.split(';')[0])
    atomic_json(file, dict(evidence, array_id=job, response=response))
    print(file.name, job, flush=True)
    return job


def base_command(limit, memory):
    return ['sbatch', '--parsable', '--partition=' + PARTITION, '--cpus-per-task=1',
            f'--mem={memory}M', f'--time={limit // 60}', '--no-requeue']


def historical_usage(plan, root):
    charge = 0
    for name, checksum in plan['pilot']['historical_accounting_sha256'].items():
        path = root / name
        if digest(path) != checksum:
            raise ValueError(f'earlier accounting changed: {name}')
        rows = allocation_rows(path.read_text())
        if len(rows) != 37 or any(row['State'].split()[0].split('+')[0] not in TERMINAL for row in rows):
            raise ValueError(f'earlier accounting is incomplete: {name}')
        charge += sum(int(row['CPUTimeRAW']) for row in rows)
    if charge != plan['pilot']['historical_spent_seconds']:
        raise ValueError('earlier CPU charge differs from the amendment')
    return charge


def batches(runs, maximum):
    groups = defaultdict(list)
    for run in runs:
        groups[run['limit_seconds']].append(run)
    slots = {limit: len(group) for limit, group in groups.items()}
    for limit in sorted(slots, key=lambda limit: (-slots[limit], limit)):
        cut = min(slots[limit] - 1, max(0, sum(slots.values()) - maximum))
        slots[limit] -= cut
    if sum(slots.values()) > maximum:
        raise ValueError('amended pilot arrays exceed their concurrency limit')
    return [(limit, groups[limit], slots[limit]) for limit in sorted(groups)]


def start(commit):
    pinned(commit)
    plan, _, _ = registered()
    spent = historical_usage(plan, STUDY_ROOT)
    verify_dose_sources(STUDY_ROOT, plan)
    jobs = batches(pilot_runs(), plan['pilot']['max_running_jobs'])
    remaining = BUILD_LIMIT + sum(limit * len(runs) for limit, runs, _ in jobs)
    require_budget(0, dict(spent_seconds=spent, reserved_seconds=0), remaining,
                   plan['pilot']['cpu_hour_limit_including_reservations'])
    grant(remaining)
    ROOT.mkdir(parents=True, exist_ok=False)
    for directory in ('build', 'logs', 'assignments', 'submissions', 'attempts'):
        (ROOT / directory).mkdir()
    atomic_json(ROOT / 'earlier-usage.json', dict(allocation_cpu_seconds=spent))
    registration_sha256 = digest(HERE / 'plan.json')
    amendment_sha256 = digest(AMENDMENT)
    build_sha256 = digest(BUILD)
    build = submit(base_command(BUILD_LIMIT, 8192) + ['--job-name=tu-reach-build',
        '--output=' + str(ROOT / 'build/stdout.txt'), '--error=' + str(ROOT / 'build/stderr.txt'),
        str(BUILD), str(CLONE), commit], ROOT / 'submissions/build.json', remaining,
        dict(limit_seconds=BUILD_LIMIT, commit=commit, registration_sha256=registration_sha256,
             amendment_sha256=amendment_sha256,
             build_script_sha256=build_sha256))
    remaining -= BUILD_LIMIT
    for limit, runs, concurrency in jobs:
        assignment = ROOT / 'assignments' / f'{limit}.json'
        atomic_json(assignment, dict(commit=commit, registration_sha256=registration_sha256,
                    amendment_sha256=amendment_sha256, concurrency=concurrency,
                    launcher_sha256=digest(SCRIPT), limit_seconds=limit, runs=runs, build_id=build))
        command = base_command(limit, MEMORY) + [f'--array=0-{len(runs)-1}%{concurrency}',
                    f'--dependency=afterok:{build}', '--kill-on-invalid-dep=yes', '--job-name=tu-reach-pilot',
                    '--output=' + str(ROOT / 'logs/%A_%a.out'), '--error=' + str(ROOT / 'logs/%A_%a.err'),
                    str(HERE / 'job.sh'), str(HERE / 'pilot.py'), str(assignment), digest(assignment)]
        submit(command, ROOT / 'submissions' / assignment.name, remaining, str(assignment))
        remaining -= limit * len(runs)


def allocation(array_id, task_id):
    selector = f'{array_id}_{task_id}'
    for attempt in range(3):
        try:
            details = execute(['scontrol', 'show', 'job', '-o', selector])
            return details, allocation_fields(details, os.environ['SLURM_JOB_ID'], array_id, task_id)
        except subprocess.CalledProcessError as error:
            if 'Socket timed out' not in error.output or attempt == 2:
                raise
            time.sleep(2 ** attempt)


def worker(path, sha):
    stop = ROOT / 'STOP.json'
    if stop.exists():
        raise RuntimeError('pilot stopped')
    try:
        if path.parent != ROOT / 'assignments':
            raise ValueError('assignment is outside the pilot')
        assignment = load_plan(path, sha)
        commit = assignment['commit']
        limit = assignment['limit_seconds']
        pinned(commit)
        groups = {seconds: (runs, concurrent) for seconds, runs, concurrent
                  in batches(pilot_runs(), registered()[0]['pilot']['max_running_jobs'])}
        expected, concurrency = groups[limit]
        if (assignment['runs'] != expected or assignment['concurrency'] != concurrency
                or assignment['registration_sha256'] != digest(HERE / 'plan.json')
                or assignment['amendment_sha256'] != digest(AMENDMENT)
                or assignment['launcher_sha256'] != digest(SCRIPT)):
            raise ValueError('node assignment differs from the registration')
        build = read(ROOT / 'submissions/build.json')
        binary_sha = digest(BINARY)
        if (build['array_id'] != assignment['build_id'] or build['assignment']['commit'] != commit
                or build['assignment']['amendment_sha256'] != assignment['amendment_sha256']
                or binary_sha not in (ROOT / 'build/stdout.txt').read_text()):
            raise ValueError('node build does not match the pilot binary')
        array_id, task_id = (os.environ[var] for var in ('SLURM_ARRAY_JOB_ID', 'SLURM_ARRAY_TASK_ID'))
        run = expected[int(task_id)]
        details, fields = allocation(array_id, task_id)
        timeout = int(limit - seconds(fields['RunTime']) - 30)
        if (fields['Partition'] != PARTITION or fields['NumCPUs'] != '1'
                or os.environ['SLURM_JOB_PARTITION'] != PARTITION or timeout < 60
                or seconds(fields['TimeLimit']) != limit
                or os.environ.get('SLURM_MEM_PER_NODE') != str(MEMORY)):
            raise ValueError('node allocation differs from the registered pilot')
        config = configuration(run)
        agent = run['arm']['agent']
        seed = run['seed']
        attempt = ROOT / 'attempts' / f"{run['task']}_{run['arm']['label']}_s{seed}"
        attempt.mkdir(exist_ok=False)
        atomic_json(attempt / 'allocation-start.json', dict(fields=fields, response=details))
        manifest = attempt / 'manifest.json'
        atomic_json(manifest, dict(configuration=config, agent=agent, seed=seed, stop_path=str(stop),
                    expected_binary_sha256=assignment['launcher_sha256'], actual_binary_sha256=binary_sha,
                    actual_binary=str(BINARY), expected_preset=registered()[1], expected_cpu_model=CPU,
                    measurement_commit=commit, process_timeout_seconds=timeout, allocation_limit_seconds=limit,
                    first_row_timeout_seconds=60))
        subprocess.run([sys.executable, '-B', str(HERE / 'pilot.py'), 'collect',
                        str(manifest), commit, str(attempt)], check=True)
        rows, incomplete = collect.complete_rows(result_rows(attempt))
        if incomplete or [row['nominal_step'] for row in rows] != config['targets']:
            raise ValueError('pilot rows do not cover the registered checkpoints')
        cumulative(rows)
    except BaseException as error:
        stop_phase(stop, dict(assignment=str(path), error=str(error), job=os.environ.get('SLURM_JOB_ID')))
        raise


def result_rows(attempt):
    manifest = read(attempt / 'manifest.json')
    return attempt / f"{manifest['configuration']['id']}_{manifest['agent']}_s{manifest['seed']}" / 'rows.jsonl'


def run_collector(manifest, commit, attempt):
    config = read(Path(manifest))['configuration']
    variable = 'ACS2_TU_DOSE_FALLBACK'
    os.environ.pop(variable, None)
    probability = config['trajectory_utility'].get('dose_fallback_probability')
    if probability is not None:
        os.environ[variable] = repr(probability)
    pair_schema.enabled = per_pair_enabled
    collect.validate_row = validate_row
    collect.run(argparse.Namespace(manifest=manifest, binary=str(SCRIPT), commit=commit,
                                   output=attempt, index=0, sample_interval=0.2))


if __name__ == '__main__':
    action, *arguments = sys.argv[1:]
    if action == 'submit':
        start(*arguments)
    elif action == 'worker':
        worker(Path(arguments[0]), arguments[1])
    elif action == 'collect':
        run_collector(*arguments)
    else:
        raise ValueError('unknown pilot action')
