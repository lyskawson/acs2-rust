import argparse
import csv
import io
import json
from collections import defaultdict
from datetime import datetime
import os
from pathlib import Path
import signal
from shutil import copy2
from uuid import uuid4
import subprocess
import sys
import time

from study import (ADAPTIVE, archive_identity_rows, compare_identity, HERE, REPO, SCHEDULED, STUDY, calibrate, digest, pilot_runs,
                   read, registration, run_key, training_record, validate_run)
from grid_protocol import (TERMINAL, allocation_rows, atomic_json, load_plan, require_budget,
                           seconds, stop_phase)
from submit import shared_reservation
from slurm_commands import Slurm, SlurmFailure, SubmissionAbsent, command_failed

PARTITION = 'lem-cpu-normal'
ROOT = Path.home() / 'tu_runs' / STUDY
CLONE = Path.home() / 'acs2-tu'
BINARY = ROOT / 'build' / 'acs2-measure'
USER = 'alelys2099'
QOS = 'hpc-alelys2099-1784823245'
SCHEDULE = ROOT / 'scheduled-calibration.json'
DRAFT = HERE / 'plan.json'
JOB = HERE / 'job.sh'
BUILD = HERE.parent / 'trajectory-utility-measures/build.sh'
LUSTRE = "/lustre/pd03"
EXPECTED_CPU = 'AMD EPYC 9554 64-Core Processor'


def call(command):
    return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT)


def slurm():
    return Slurm(ROOT / 'slurm-commands')


def guard():
    if (ROOT / 'STOP.json').exists():
        raise ValueError('study STOP prevents launch')


def disk(path):
    resolved = ROOT.resolve(strict=True)
    if not resolved.is_relative_to(Path(LUSTRE)):
        raise ValueError('study output must resolve to Lustre')
    project = call(['lfs', 'project', '-d', str(resolved)]).split()[0]
    atomic_json(path, dict(path=str(resolved), df=call(['df', '-h', str(resolved)]),
                           home=call(['quota', '-s']),
                           quota=call(['lfs', 'quota', '-p', project, LUSTRE])))


def pin(commit):
    git = ['/usr/bin/git', '-C', str(REPO)]
    if (REPO != CLONE or Path.cwd().resolve() != REPO or call(git + ['rev-parse', 'HEAD']).strip() != commit
            or call(git + ['status', '--porcelain']).strip()):
        raise ValueError('pilot requires the clean pinned TU clone')


def batches(runs, concurrency):
    by_limit = defaultdict(list)
    for run in runs:
        by_limit[run['limit']].append(run)
    if len(by_limit) > concurrency:
        raise ValueError('pilot batches exceed the concurrency limit')
    slots = {limit: 1 for limit in by_limit}
    for _ in range(concurrency - len(slots)):
        eligible = [limit for limit in by_limit if slots[limit] < len(by_limit[limit])]
        if not eligible:
            break
        limit = max(eligible, key=lambda value: value * len(by_limit[value]) / (slots[value] + 1))
        slots[limit] += 1
    return [(limit, slots[limit], by_limit[limit]) for limit in sorted(by_limit, reverse=True)]


def reservation(manifest):
    return manifest['limit'] * (len(manifest['runs']) or 1)


def terminal_array_rows(raw):
    groups = {}
    for row in csv.DictReader(io.StringIO(raw), delimiter='|'):
        id, separator, bounds = row['JobID'].partition('_[')
        if not separator or row['State'].split()[0].split('+')[0] != 'CANCELLED':
            continue
        if row['Start'] not in ('None', 'Unknown') or int(row['CPUTimeRAW'] or 0) != 0:
            raise ValueError(f'compressed allocation has a CPU charge: {row["JobID"]}')
        indices = bounds.removesuffix(']').split('%', 1)[0]
        for part in indices.split(','):
            first, _, last = part.partition('-')
            for index in range(int(first), int(last or first) + 1):
                groups[f'{id}_{index}'] = row
    return groups


def account(submissions=None, scheduler=None):
    if submissions is None:
        submissions = ROOT / 'submissions'
    if scheduler is None:
        scheduler = slurm()
    ledger = [entry for path in sorted(submissions.glob('*.json'))
              if (entry := read(path)).get('submission_state') != 'not_accepted']
    if not ledger:
        return dict(spent_seconds=0, reserved_seconds=0, records=[], pending=[], failed=[], raw='')
    if any(entry['job'] is None for entry in ledger) or len({entry['job'] for entry in ledger}) != len(ledger):
        raise ValueError('unresolved or duplicate submission intent')
    job_ids = ','.join(str(entry['job']) for entry in ledger)
    raw = scheduler.query(['sacct', '-X', '-P', '-j', job_ids, '-o',
                           'JobID,JobIDRaw,State,ExitCode,CPUTimeRAW,ElapsedRaw,Start,End,NodeList'])
    rows = terminal_array_rows(raw) | {row['JobID']: row for row in allocation_rows(raw)}
    allocations = {row['JobIDRaw']: row['JobID'] for row in rows.values() if '[' not in row['JobID']}
    if len(allocations) != sum('[' not in row['JobID'] for row in rows.values()):
        raise ValueError('duplicate raw allocation ID')
    spent = reserved = 0
    pending = []
    failed = []
    records = []
    for entry in ledger:
        job = str(entry['job'])
        runs = entry['manifest']['runs']
        limit = entry['manifest']['limit']
        for index in range(len(runs) or 1):
            id = f'{job}_{index}' if runs else job
            row = rows.get(id)
            if row is None:
                pending.append(id)
                reserved += limit
                continue
            records.append(row)
            charge = int(row['CPUTimeRAW'] or 0)
            spent += charge
            state = row['State'].split()[0].split('+')[0]
            if state not in TERMINAL:
                pending.append(id)
                reserved += max(0, limit - charge)
            elif state != 'COMPLETED' or row['ExitCode'] != '0:0':
                failed.append(row)
    return dict(spent_seconds=spent, reserved_seconds=reserved, records=records,
                pending=pending, failed=failed, raw=raw)


def grant(new_seconds, new_tasks, scheduler=None):
    if scheduler is None:
        scheduler = slurm()
    used = int(scheduler.query(['sshare', '-U', '-u', USER, '-o', 'RawUsage', '-n']).strip())
    quota = scheduler.query(['sacctmgr', '-nP', 'show', 'qos', QOS, 'format=Name,GrpTRESMins']).strip()
    name, resources = quota.split('|')
    assert name == QOS
    limit = int(dict(item.split('=') for item in resources.split(','))['cpu']) * 60
    queue = scheduler.query(['squeue', '--array', '-u', USER, '-h', '-o', '%i|%j|%t|%L|%C'])
    tasks = len(queue.splitlines())
    current = shared_reservation(queue)
    if used + current + new_seconds > limit or tasks + new_tasks > 500:
        raise ValueError('grant or account job limit would be exceeded')
    return dict(used_seconds=used, existing_seconds=current, new_seconds=new_seconds,
                grant_limit_seconds=limit, account_tasks=tasks, proposed_tasks=new_tasks, queue=queue)


def submit_one(name, manifest, dependencies, pilot):
    guard()
    count = len(manifest['runs'])
    charge = reservation(manifest)
    limit = manifest['limit']
    memory = pilot['memory_mib'] if count else 8192
    assignment = ROOT / 'assignments' / f'{name}.json'
    submission = ROOT / 'submissions' / assignment.name
    if submission.exists() or assignment.exists():
        raise ValueError(f'previous submission exists: {name}')
    atomic_json(assignment, manifest)
    job_name = 'tu-greedy-' + name + '-' + uuid4().hex[:8]
    command = ['sbatch', '--parsable', '--partition=' + PARTITION, '--cpus-per-task=1',
               f'--mem={memory}M', f'--time={limit // 60}', '--no-requeue',
               '--job-name=' + job_name, '--chdir=' + str(REPO),
               '--output=' + str(ROOT / 'logs/%A_%a.out'), '--error=' + str(ROOT / 'logs/%A_%a.err')]
    if manifest['phase'] == 'build':
        command.append('--hold')
    if count:
        command.append(f"--array=0-{count - 1}%{manifest['slots']}")
    if dependencies:
        afterok = ':'.join(map(str, dependencies))
        command.extend([f'--dependency=afterok:{afterok}', '--kill-on-invalid-dep=yes'])
    command.extend([str(JOB), str(Path(__file__)), str(assignment), digest(assignment)])
    state = account()
    if state['failed']:
        raise ValueError('a prior pilot allocation failed')
    committed = require_budget(earlier_charge(), state, charge, pilot['cpu_hour_limit_including_reservations'])
    evidence = dict(command=command, tested=None, committed_cpu_seconds=committed,
                    manifest=manifest, job=None, job_name=job_name, grant=grant(charge, count or 1))
    scheduler = slurm()
    evidence['tested'] = scheduler.action(command[:1] + ['--test-only'] + command[1:])
    if command_failed(evidence['tested']):
        raise SlurmFailure([evidence['tested']])
    atomic_json(submission, evidence)
    guard()
    try:
        job, response = scheduler.submit(command, USER, job_name)
    except SubmissionAbsent as error:
        evidence['absent_response'] = error.records[-1]
        atomic_json(submission, dict(evidence, submission_state='not_accepted'))
        if not any(detail in str(error).lower() for detail in ('timed out', 'broken pipe')):
            raise
        guard()
        evidence['grant_recheck'] = grant(charge, count or 1)
        evidence['retested'] = scheduler.action(command[:1] + ['--test-only'] + command[1:])
        if command_failed(evidence['retested']):
            raise SlurmFailure([evidence['retested']])
        atomic_json(submission, evidence)
        guard()
        try:
            job, response = scheduler.submit(command, USER, job_name)
        except SubmissionAbsent:
            atomic_json(submission, dict(evidence, submission_state='not_accepted'))
            raise
    atomic_json(submission, dict(evidence, job=job, response=response))
    print(name, job, count, limit, manifest['slots'], flush=True)
    return job


def verify_schedule(plan, configs):
    schedule = read(SCHEDULE)
    source = ROOT / 'adaptive-training.json'
    checkpoints = {task: row['targets'] for task, row in configs.items()}
    expected = calibrate(read(source), checkpoints, plan['pilot']['adaptive_seeds'])
    if schedule != dict(study=STUDY, pilot_training_sha256=digest(source), mazes=expected):
        raise ValueError('registered schedule differs from the training records')
    return schedule


def earlier_charge():
    return sum(read(path)['spent_seconds'] for path in (ROOT / 'prior-attempts').glob('*/accounting.json'))


def reconcile_submissions():
    scheduler = slurm()
    for path in sorted((ROOT / 'submissions').glob('*.json')):
        entry = read(path)
        if entry['job'] is not None or entry.get('submission_state') == 'not_accepted':
            continue
        name = next(arg.split('=', 1)[1] for arg in entry['command'] if arg.startswith('--job-name='))
        job = scheduler.find_submission(USER, name)
        if job is None:
            scheduler.wait(60)
            job = scheduler.find_submission(USER, name)
        atomic_json(path, dict(entry, job=job, submission_state='accepted' if job else 'not_accepted'))


def preserve_stopped_attempt():
    stopped = ROOT / 'STOP.json'
    if not stopped.is_file():
        raise ValueError('restart requires an existing STOP')
    if any(read(path).get('operation') == 'archive identity'
           for path in [stopped, *ROOT.glob('STOP-event-*.json')]):
        raise ValueError('archive identity STOP requires review')
    reconcile_submissions()
    state = account()
    if not stopped.is_file() or state['pending'] or state['reserved_seconds'] or not state['failed']:
        raise ValueError('restart requires an accounted, stopped prior attempt')
    build = read(ROOT / 'submissions/build.json')
    previous = ROOT / 'prior-attempts' / str(build['job'])
    prior_files = ('build', 'logs', 'assignments', 'submissions', 'attempts', 'accounting.json', 'STOP.json',
                   'adaptive-training.json', 'scheduled-calibration.json', 'calibration.json', 'slurm-commands', 'disk-pilot.json')
    atomic_json(ROOT / 'accounting.json', state)
    previous.mkdir(parents=True, exist_ok=False)
    for path in [*(ROOT / name for name in prior_files), *ROOT.glob('STOP-event-*.json')]:
        if path.exists():
            path.rename(previous / path.name)
    return previous


def retained_binary(prior, measurement):
    binary = prior / 'build' / 'acs2-measure'
    metadata = read(binary.parent / 'binary.json')
    if metadata != dict(commit=measurement, sha256=digest(binary)):
        raise ValueError('prior binary differs from the measured commit or saved checksum')
    return binary, metadata


def submit(measurement, operations, retry=False, reuse_binary=False):
    pin(operations)
    plan, configs, _ = registration()
    pilot = plan['pilot']
    if (HERE / 'schedule.json').exists() or (reuse_binary and not retry):
        raise ValueError('invalid pilot submission or retained-binary scope')
    if operations != measurement:
        changed = call(['/usr/bin/git', '-C', str(REPO), 'diff', '--name-only', measurement, operations]).splitlines()
        if not reuse_binary or any(not (
                path.startswith(f'experiments/{STUDY}/') or path == 'acs2-measure/tests/trajectory_utility.rs')
                for path in changed):
            raise ValueError('retained binary requires unchanged measurement source')
    if retry:
        prior = preserve_stopped_attempt()
    else:
        ROOT.mkdir(parents=True, exist_ok=False)
    for directory in ('build', 'logs', 'assignments', 'submissions', 'attempts'):
        (ROOT / directory).mkdir()
    if reuse_binary:
        source, metadata = retained_binary(prior, measurement)
        copy2(source, BINARY)
        atomic_json(ROOT / 'build/binary.json', metadata)
    jobs = {phase: batches(pilot_runs(phase, plan, configs), pilot['max_running_jobs'])
            for phase in ('adaptive', 'scheduled')}
    entire_pilot = (6 * sum(pilot['full_budget_limit_seconds'].values())
                    + sum(pilot['identity_limit_seconds'].values()) + pilot['build_limit_seconds']
                    + pilot['calibration_limit_seconds'])
    task_count = sum(len(runs) for phase in jobs.values() for _, _, runs in phase) + 2
    require_budget(earlier_charge(), {'spent_seconds': 0, 'reserved_seconds': 0},
                   entire_pilot, pilot['cpu_hour_limit_including_reservations'])
    grant(entire_pilot, task_count)
    disk(ROOT / 'disk-pilot.json')
    common = dict(measurement=measurement, operations=operations, draft_sha256=digest(DRAFT),
                  job_sha256=digest(JOB), launcher_sha256=digest(Path(__file__)))
    try:
        build = dict(common, phase='build', limit=pilot['build_limit_seconds'], slots=1, runs=[],
                     build_sha256=digest(BUILD), reused_binary=reuse_binary)
        build_id = submit_one('build', build, [], pilot)
        dependencies = []
        for limit, slots, runs in jobs['adaptive']:
            manifest = dict(common, phase='adaptive', limit=limit, slots=slots, runs=runs)
            dependencies.append(submit_one(f'adaptive-{limit}', manifest, [build_id], pilot))
        calibration = dict(common, phase='calibration', limit=pilot['calibration_limit_seconds'],
                           slots=1, runs=[], adaptive_jobs=dependencies)
        calibration_id = submit_one('calibration', calibration, dependencies, pilot)
        for limit, slots, runs in jobs['scheduled']:
            manifest = dict(common, phase='scheduled', limit=limit, slots=slots, runs=runs,
                            calibration_id=calibration_id)
            submit_one(f'scheduled-{limit}', manifest, [calibration_id], pilot)
        guard()
        slurm().release(build_id, USER)
    except BaseException as error:
        stop_phase(ROOT / 'STOP.json', dict(error=str(error), operation='submit pilot'))
        raise


def process(command, attempt, limit, stop_path=None, cwd=None):
    stop_path = stop_path if stop_path is not None else ROOT / 'STOP.json'
    if stop_path.exists():
        raise ValueError('study STOP prevents measurement launch')
    with (attempt / 'stdout.txt').open('wb') as stdout, (attempt / 'stderr.txt').open('wb') as stderr:
        started = time.monotonic()
        with subprocess.Popen(command, stdout=stdout, stderr=stderr, start_new_session=True, cwd=cwd) as child:
            try:
                while True:
                    pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                    if pid:
                        child.returncode = os.waitstatus_to_exitcode(status)
                        if child.returncode:
                            raise ValueError(f'measurement exited {child.returncode}')
                        return dict(user_cpu_seconds=usage.ru_utime, system_cpu_seconds=usage.ru_stime,
                                    elapsed_seconds=time.monotonic()-started, peak_rss=usage.ru_maxrss,
                                    peak_rss_unit='kib' if sys.platform.startswith('linux') else 'bytes')
                    if stop_path.exists():
                        raise ValueError('study stopped while process was running')
                    if time.monotonic() - started >= limit:
                        raise TimeoutError('measurement exceeded its internal wall limit')
                    time.sleep(0.2)
            finally:
                if child.returncode is None:
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


def command(run, cfg, out, schedule_path=None):
    arm = ADAPTIVE if 'lambda_constant' in run else run['arm']
    args = [str(BINARY), '--task', run['task'], '--agents', arm, '--seeds', str(run['seed']),
            '--encoding', cfg['encoding'], '--cap', str(cfg['cap']), '--pool', cfg['pool'],
            '--protocol', cfg['protocol'], '--targets', ','.join(map(str, run['targets'])),
            '--per-start', '--second-test-cap', '100', '--out', str(out)]
    if 'lambda_constant' in run:
        args.extend(['--tu-constant-share', str(run['lambda_constant']), '--no-tu-write-distances'])
    elif run['arm'] == SCHEDULED:
        args.extend(['--tu-share-schedule', str(schedule_path if schedule_path is not None else SCHEDULE)])
    return args


def verify_allocation(manifest, count, memory, scheduler=None):
    if scheduler is None:
        scheduler = slurm()
    job = os.environ['SLURM_JOB_ID']
    if count:
        array = os.environ['SLURM_ARRAY_JOB_ID']
        index = os.environ['SLURM_ARRAY_TASK_ID']
        selector = f'{array}_{index}'
    else:
        selector = job
        index = '0'
    detail = scheduler.query(['scontrol', 'show', 'job', '-o', selector])
    fields = dict(field.split('=', 1) for field in detail.split() if '=' in field)
    if (fields['JobId'] != job or fields['Partition'] != PARTITION or fields['NumCPUs'] != '1'
            or seconds(fields['TimeLimit']) != manifest['limit']
            or int(os.environ['SLURM_MEM_PER_NODE']) != memory
            or (count and (fields['ArrayJobId'], fields['ArrayTaskId']) != (array, index))):
        raise ValueError('node allocation differs from assignment')
    if not 0 <= int(index) < max(1, count):
        raise ValueError('array index outside assignment')
    return int(index), detail, manifest['limit'] - seconds(fields['RunTime']) - 15


def worker(path, checksum):
    stop = ROOT / 'STOP.json'
    guard()
    try:
        if path.parent != ROOT / 'assignments':
            raise ValueError('assignment is outside the pilot')
        manifest = load_plan(path, checksum)
        pin(manifest['operations'])
        plan, configs, preset = registration()
        pilot = plan['pilot']
        if (manifest['draft_sha256'], manifest['job_sha256'], manifest['launcher_sha256']) != (
                digest(DRAFT), digest(JOB), digest(Path(__file__))):
            raise ValueError('registered measurement or launcher differs')
        runs = manifest['runs']
        if not runs:
            phase = manifest['phase']
            memory = 8192
            if phase == 'build':
                if (manifest['limit'], manifest['build_sha256']) != (pilot['build_limit_seconds'], digest(BUILD)):
                    raise ValueError('build assignment differs')
                verify_allocation(manifest, 0, memory)
                guard()
                if manifest['reused_binary']:
                    retained_binary(ROOT, manifest['measurement'])
                else:
                    subprocess.run(['bash', str(BUILD), str(REPO), manifest['measurement']], check=True)
                    subprocess.run(['cp', str(REPO / 'target/x86_64-unknown-linux-musl/release/acs2-measure'), str(BINARY)], check=True)
                    atomic_json(ROOT / 'build/binary.json', dict(commit=manifest['measurement'], sha256=digest(BINARY)))
            elif phase == 'calibration':
                if manifest['limit'] != pilot['calibration_limit_seconds']:
                    raise ValueError('calibration allocation differs')
                verify_allocation(manifest, 0, memory)
                calibrate_job(manifest, plan, configs)
            else:
                raise ValueError('invalid single-job assignment')
            return
        job = manifest['limit'], manifest['slots'], runs
        if job not in batches(pilot_runs(manifest['phase'], plan, configs), pilot['max_running_jobs']):
            raise ValueError('node assignment differs from the registration')
        index, allocation, remaining = verify_allocation(manifest, len(runs), pilot['memory_mib'])
        binary = read(ROOT / 'build/binary.json')
        if binary != dict(commit=manifest['measurement'], sha256=digest(BINARY)):
            raise ValueError('retained binary differs')
        schedule = None
        if manifest['phase'] == 'scheduled':
            proof = read(ROOT / 'calibration.json')
            if proof != dict(job=manifest['calibration_id'], sha256=digest(SCHEDULE)):
                raise ValueError('schedule file differs from its calibration job')
            schedule = verify_schedule(plan, configs)
        run = runs[index]
        attempt = ROOT / 'attempts' / run_key(run)
        attempt.mkdir(exist_ok=False)
        out = attempt / 'rows.jsonl'
        cfg = configs[run['task']]
        args = command(run, cfg, out)
        atomic_json(attempt / 'run.json', dict(run=run, allocation=allocation, command=args,
                                              job=os.environ['SLURM_JOB_ID'], manifest=manifest))
        atomic_json(attempt / 'process-resources.json', process(args, attempt, remaining))
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        training = validate_run(rows, run, cfg, preset, manifest['measurement'], schedule)
        if any(row['cpu_model'] != EXPECTED_CPU for row in rows):
            raise ValueError('pilot node CPU differs')
        if 'lambda_constant' in run:
            reference = plan['pilot']['identity'][run['task']]
            try:
                original = archive_identity_rows(ROOT.parent, reference, run['targets'], cluster=True)
                result = compare_identity(rows, original, run)
            except ValueError as error:
                stop_phase(stop, dict(error=str(error), task=run['task'], operation='archive identity'))
                raise
            atomic_json(attempt / 'identity.json', result)
        else:
            atomic_json(attempt / 'training.json', [training_record(row) for row in training])
        atomic_json(attempt / 'completion.json', dict(rows_sha256=digest(out), checkpoints=run['targets']))
    except BaseException as error:
        stop_phase(stop, dict(assignment=str(path), error=str(error), job=os.environ.get('SLURM_JOB_ID')))
        raise


def training_records(phase, root, plan, configs):
    records = []
    arm = ADAPTIVE if phase == 'adaptive' else SCHEDULED
    for run in pilot_runs(phase, plan, configs):
        if run['arm'] == arm:
            attempt = root / 'attempts' / run_key(run)
            if not (attempt / 'completion.json').is_file():
                raise ValueError(f'incomplete pilot run {attempt.name}')
            records.extend(read(attempt / 'training.json'))
    return records


def calibrate_job(manifest, plan, configs):
    batches_by_limit = batches(pilot_runs('adaptive', plan, configs), plan['pilot']['max_running_jobs'])
    adaptive_jobs = [read(ROOT / 'submissions' / f'adaptive-{limit}.json')['job']
                     for limit, _, _ in batches_by_limit]
    if manifest['adaptive_jobs'] != adaptive_jobs or SCHEDULE.exists():
        raise ValueError('calibration dependencies differ or a schedule already exists')
    records = training_records('adaptive', ROOT, plan, configs)
    source = ROOT / 'adaptive-training.json'
    atomic_json(source, records)
    mazes = calibrate(records, {task: config['targets'] for task, config in configs.items()},
                      plan['pilot']['adaptive_seeds'])
    atomic_json(SCHEDULE, dict(study=STUDY, pilot_training_sha256=digest(source), mazes=mazes))
    atomic_json(ROOT / 'calibration.json', dict(job=int(os.environ['SLURM_JOB_ID']), sha256=digest(SCHEDULE)))


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='action', required=True)
    submit_action = actions.add_parser('submit')
    submit_action.add_argument('measurement')
    submit_action.add_argument('operations')
    submit_action.add_argument('--retry-stopped', action='store_true')
    submit_action.add_argument('--reuse-binary', action='store_true')
    worker_action = actions.add_parser('worker')
    worker_action.add_argument('assignment', type=Path)
    worker_action.add_argument('sha256')
    actions.add_parser('status')
    options = parser.parse_args()
    if options.action == 'submit':
        submit(options.measurement, options.operations, options.retry_stopped, options.reuse_binary)
    elif options.action == 'worker':
        worker(options.assignment, options.sha256)
    else:
        state = account()
        atomic_json(ROOT / 'accounting.json', dict(state, earlier_cpu_seconds=earlier_charge(),
                                                  captured=datetime.now().astimezone().isoformat()))
        print({key: value for key, value in state.items() if key not in ('raw', 'records', 'pending')},
              'pending', len(state['pending']))


if __name__ == '__main__':
    main()
