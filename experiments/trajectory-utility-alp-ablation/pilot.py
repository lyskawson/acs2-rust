import argparse
from collections import defaultdict
import os
from pathlib import Path
import shutil
import signal
import subprocess
from time import monotonic, sleep

from study import (ARCHIVE, EXPERIMENTS, FULL, HERE, REPO, command, compare_original, digest,
                   pilot_runs, read, reference_cells, registration, rows, run_key, validate_row)
from grid_protocol import (TERMINAL, allocation_rows, atomic_json, load_plan, require_budget,
                           seconds, stop_phase)
from submit import shared_reservation

CLONE = Path.home() / 'acs2-tu'
ROOT = Path.home() / 'tu_runs' / HERE.name
LUSTRE = Path('/lustre/pd03')
CPU = 'AMD EPYC 9554 64-Core Processor'
PROJECT = '755'
QOS = 'hpc-alelys2099-1784823245'
USER = 'alelys2099'
BINARY = ROOT / 'build/acs2-measure'
BUILD = EXPERIMENTS / 'trajectory-utility-measures/build.sh'
JOB = HERE / 'job.sh'


def call(args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)


def pin(commit):
    git = ['/usr/bin/git', '-C', str(REPO)]
    if (REPO != CLONE or call(git + ['rev-parse', 'HEAD']).strip() != commit
            or call(git + ['status', '--porcelain']).strip() or not ROOT.resolve().is_relative_to(LUSTRE)):
        raise ValueError('requires the clean pinned TU clone and pilot outputs on Lustre')


def batches(runs, slots):
    groups = defaultdict(list)
    for run in runs:
        groups[run['limit']].append(run)
    if len(groups) > slots:
        raise ValueError('too few available concurrent slots')
    counts = dict.fromkeys(groups, 1)
    for _ in range(slots - len(groups)):
        eligible = [limit for limit in groups if counts[limit] < len(groups[limit])]
        if not eligible:
            break
        limit = max(eligible, key=lambda value: value * len(groups[value]) / (counts[value] + 1))
        counts[limit] += 1
    return [(limit, counts[limit], groups[limit]) for limit in sorted(groups, reverse=True)]


def missions(plan, configs):
    pilot = plan['pilot']
    all_runs = pilot_runs(plan, configs)
    result = {'build': dict(limit=pilot['build_limit_seconds'], slots=1, runs=[])}
    for phase in ('full', 'new'):
        runs = [run for run in all_runs if (run['arm'] == FULL) == (phase == 'full')]
        for index, (limit, slots, cells) in enumerate(batches(runs, pilot['max_running_jobs'])):
            result[f'{phase}-{index:02}'] = dict(limit=limit, slots=slots, runs=cells)
    return result


def accounting(ledger, raw):
    allocated = {}
    placeholders = {}
    for row in allocation_rows(raw):
        state = row['State'].split()[0].split('+')[0]
        if state in ('PENDING', 'CANCELLED') and int(row['CPUTimeRAW'] or 0) == 0:
            placeholders[row['JobID']] = row
            continue
        ident = row['JobIDRaw']
        if ident in allocated and allocated[ident] != row:
            raise ValueError(f'conflicting accounting for allocated job {ident}')
        allocated[ident] = row
    indexed = defaultdict(list)
    for row in allocated.values():
        indexed[row['JobID']].append(row)
    for task, row in placeholders.items():
        if not indexed[task]:
            indexed[task].append(row)
    result = dict(spent_seconds=0, reserved_seconds=0, pending=[], failed=[], records=[])
    for receipt in ledger:
        if receipt['job'] is None:
            raise ValueError('submission intent needs reconciliation')
        job, run = str(receipt['job']), receipt['manifest']
        limit = run['limit']
        tasks = [f'{job}_{task}' for task in range(len(run['runs']))] if run['runs'] else [job]
        for task in tasks:
            attempts = indexed[task]
            spent = sum(int(row['CPUTimeRAW'] or 0) for row in attempts)
            result['spent_seconds'] += spent
            result['records'].extend(attempts)
            terminal = attempts and all(row['State'].split()[0].split('+')[0] in TERMINAL for row in attempts)
            if not terminal:
                result['pending'].append(task)
                result['reserved_seconds'] += limit
            elif not any(row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0' for row in attempts):
                result['failed'].append(task)
    return result


def earlier_seconds():
    return sum(read(path)['spent_seconds'] for path in (ROOT / 'prior-attempts').glob('*/accounting.json'))


def account():
    ledger = [read(path) for path in sorted((ROOT / 'submissions').glob('*.json'))]
    raw = call(['sacct', '-X', '--array', '--duplicates', '-n', '-P',
                '-j', ','.join(str(row['job']) for row in ledger),
                '-o', 'JobID,JobIDRaw,State,ExitCode,CPUTimeRAW,ElapsedRaw,Start,End,NodeList']) if ledger else ''
    header = 'JobID|JobIDRaw|State|ExitCode|CPUTimeRAW|ElapsedRaw|Start|End|NodeList\n'
    state = accounting(ledger, header + raw)
    return dict(state, raw=header + raw,
                total_spent_seconds=state['spent_seconds'] + earlier_seconds())


def preserve_failed_submission():
    stop = ROOT / 'STOP.json'
    reason = read(stop)
    if reason.get('action') != 'submit' and reason['error'] != "[Errno 2] No such file or directory: '/usr/bin/time'":
        raise ValueError('this recovery is limited to the recorded infrastructure failures')
    state = account()
    if state['pending'] or state['reserved_seconds']:
        raise ValueError('stopped pilot allocations are still in SLURM')
    if list((ROOT / 'attempts').glob('*/completion.json')):
        raise ValueError('recovery requires preserving successful measurements and their binary')
    build = read(ROOT / 'submissions/build.json')
    built = BINARY.is_file()
    if built:
        proof = read(BINARY.with_suffix('.json'))
        build_job = str(build['job'])
        if (proof['commit'] != build['manifest']['commit'] or proof['sha256'] != digest(BINARY)
                or not any(row['JobID'] == build_job and row['State'] == 'COMPLETED'
                           and row['ExitCode'] == '0:0' for row in state['records'])):
            raise ValueError('stopped pilot binary lacks a successful pinned build')
    prior = ROOT / 'prior-attempts' / str(build['job'])
    prior.mkdir(parents=True, exist_ok=False)
    atomic_json(prior / 'accounting.json', state)
    for name in ('assignments', 'submissions', 'attempts', 'build', 'logs', 'STOP.json'):
        (ROOT / name).rename(prior / name)
    for event in ROOT.glob('STOP-event-*.json'):
        event.rename(prior / event.name)
    return prior / 'build' / BINARY.name if built else None


def grant(reservation, tasks, maximum, query=None):
    query = call if query is None else query
    used = int(query(['sshare', '-U', '-u', USER, '-o', 'RawUsage', '-n']).strip())
    name, resources = query(['sacctmgr', '-nP', 'show', 'qos', QOS,
                            'format=Name,GrpTRESMins']).strip().split('|')
    if name != QOS:
        raise ValueError('unexpected WCSS grant')
    limit = int(dict(item.split('=') for item in resources.split(','))['cpu']) * 60
    queue = query(['squeue', '-a', '-r', '-u', USER, '-h', '-o', '%i|%j|%t|%L|%C'])
    outstanding = shared_reservation(queue)
    count = len(queue.splitlines())
    if count + tasks > maximum or used + outstanding + reservation > limit:
        raise ValueError('grant or account job limit would be exceeded')
    return dict(used=used, outstanding=outstanding, limit=limit, count=count, queue=queue)


def disk(phase):
    usage = shutil.disk_usage(ROOT)
    project = call(['lfs', 'quota', '-p', PROJECT, str(LUSTRE)])
    columns = next(line.split() for line in project.splitlines()
                   if line.split() and line.split()[0] == str(LUSTRE))
    if usage.free < 2**30 or int(columns[3]) - int(columns[1].removesuffix('*')) < 2**20:
        raise ValueError('less than 1 GiB free on the output filesystem or its project quota')
    atomic_json(ROOT / 'assignments' / f'disk-{phase}.json', dict(
        path=str(ROOT.resolve()), free=usage.free, project_quota=project,
        home_quota=call(['quota', '-s']), filesystems=call(['df', '-h', str(ROOT), str(Path.home())]),
    ))


def submit(commit, retry=False):
    pin(commit)
    plan, configs, _ = registration()
    pilot = plan['pilot']
    work = missions(plan, configs)
    reused = preserve_failed_submission() if retry else None
    measurement_commit = commit
    if reused is not None:
        work.pop('build')
        measurement_commit = read(reused.with_suffix('.json'))['commit']
    reserve = sum(m['limit'] * (len(m['runs']) or 1) for m in work.values())
    require_budget(earlier_seconds(), dict(spent_seconds=0, reserved_seconds=0), reserve,
                   pilot['cpu_hour_limit_including_reservations'])
    grant(reserve, sum(len(m['runs']) or 1 for m in work.values()), pilot['max_submitted_jobs_including_mpx'])
    refs = reference_cells(plan, configs)
    for key, source in refs.items():
        remote = source['wcss']
        if digest(ROOT.parent / ARCHIVE / remote) != source['sha256']:
            raise ValueError(f'changed original 6a archive input {key}')
    for name in ('assignments', 'submissions', 'attempts', 'build', 'logs'):
        (ROOT / name).mkdir(exist_ok=False)
    if reused is not None:
        shutil.copy2(reused, BINARY)
        shutil.copy2(reused.with_suffix('.json'), BINARY.with_suffix('.json'))
    accepted = defaultdict(list)
    previous = None
    for name, allocation in work.items():
        phase = name.split('-')[0]
        if phase != previous:
            disk(phase)
            previous = phase
        if (ROOT / 'STOP.json').exists():
            raise ValueError('pilot stopped')
        manifest = dict(allocation, commit=measurement_commit, operations=commit, name=name,
                        registration=digest(HERE / 'plan.json'), original_index=digest(HERE / 'reference-cells.json'))
        assignment = ROOT / 'assignments' / f'{name}.json'
        receipt = ROOT / 'submissions' / assignment.name
        atomic_json(assignment, manifest)
        count = len(allocation['runs'])
        memory = pilot['memory_mib'] if count else 8192
        args = ['sbatch', '--parsable', '--partition=' + pilot['partition'], '--cpus-per-task=1',
                f'--mem={memory}M', f"--time={allocation['limit'] // 60}", '--no-requeue',
                '--job-name=tu-alp-' + name, '--chdir=' + str(REPO),
                '--output=' + str(ROOT / 'logs/%A_%a.out'), '--error=' + str(ROOT / 'logs/%A_%a.err')]
        if count:
            args.append(f"--array=0-{count - 1}%{allocation['slots']}")
        if phase != 'build':
            after = accepted['build'] if phase == 'full' else accepted['full']
            if after:
                args.extend(['--dependency=afterok:' + ':'.join(map(str, after)), '--kill-on-invalid-dep=yes'])
        args += [str(JOB), str(HERE / 'pilot.py'), str(assignment), digest(assignment)]
        charge = manifest['limit'] * (count or 1)
        balance = account()
        if balance['failed']:
            raise ValueError('prior pilot allocation failed')
        committed = require_budget(earlier_seconds(), balance, charge, pilot['cpu_hour_limit_including_reservations'])
        evidence = grant(charge, count or 1, pilot['max_submitted_jobs_including_mpx'])
        tested = call(args[:1] + ['--test-only'] + args[1:])
        intent = dict(manifest=manifest, command=args, test_only=tested, committed=committed,
                      grant=evidence, job=None)
        atomic_json(receipt, intent)
        response = call(args)
        ident = int(response.strip().split(';')[0])
        atomic_json(receipt, dict(intent, job=ident, response=response))
        accepted[phase].append(ident)
        print(name, ident, count, charge, flush=True)


def allocation(manifest, partition, memory, query=None):
    query = call if query is None else query
    job = os.environ['SLURM_JOB_ID']
    index = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))
    array = os.environ.get('SLURM_ARRAY_JOB_ID')
    selector = f'{array}_{index}' if manifest['runs'] else job
    detail = query(['scontrol', 'show', 'job', '-o', selector])
    fields = dict(part.split('=', 1) for part in detail.split() if '=' in part)
    if (fields['JobId'] != job or fields['Partition'] != partition or fields['NumCPUs'] != '1'
            or seconds(fields['TimeLimit']) != manifest['limit']
            or int(os.environ['SLURM_MEM_PER_NODE']) != memory
            or (manifest['runs'] and (fields['ArrayJobId'], fields['ArrayTaskId']) != (array, str(index)))
            or not 0 <= index < max(1, len(manifest['runs']))):
        raise ValueError('node allocation differs from assignment')
    return index, detail, manifest['limit'] - seconds(fields['RunTime']) - 15


def measure(args, available, stop):
    started = monotonic()
    process = subprocess.Popen(args, start_new_session=True)
    try:
        while True:
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                process.returncode = os.waitstatus_to_exitcode(status)
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, args)
                return dict(cpu_seconds=usage.ru_utime + usage.ru_stime,
                            elapsed_seconds=monotonic() - started, peak_rss_kib=usage.ru_maxrss)
            if stop.exists():
                raise ValueError('another allocation stopped the pilot')
            remaining = available - (monotonic() - started)
            if remaining <= 0:
                raise TimeoutError('measurement exceeded its allocation')
            sleep(min(0.25, remaining))
    finally:
        if process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def worker(path, checksum):
    stop = ROOT / 'STOP.json'
    if stop.exists():
        raise SystemExit('pilot stopped before launch')
    try:
        if path.parent != ROOT / 'assignments':
            raise ValueError('assignment is outside pilot')
        manifest = load_plan(path, checksum)
        pin(manifest['operations'])
        plan, configs, preset = registration()
        pilot = plan['pilot']
        name = manifest['name']
        if ({key: manifest[key] for key in ('limit', 'slots', 'runs')} != missions(plan, configs)[name]
                or manifest['registration'] != digest(HERE / 'plan.json')):
            raise ValueError('worker manifest differs from registration')
        count = len(manifest['runs'])
        memory = pilot['memory_mib'] if count else 8192
        index, detail, available = allocation(manifest, pilot['partition'], memory)
        refs = reference_cells(plan, configs)
        if manifest['original_index'] != digest(HERE / 'reference-cells.json'):
            raise ValueError('original archive index differs')
        if not count:
            subprocess.run(['bash', str(BUILD), str(REPO), manifest['commit']], check=True, timeout=available)
            shutil.copy2(REPO / 'target/x86_64-unknown-linux-musl/release/acs2-measure', BINARY)
            atomic_json(BINARY.with_suffix('.json'), dict(commit=manifest['commit'], sha256=digest(BINARY)))
            return
        binary = read(BINARY.with_suffix('.json'))
        if binary != dict(commit=manifest['commit'], sha256=digest(BINARY)):
            raise ValueError('pinned pilot binary differs')
        run = manifest['runs'][index]
        cfg = configs[run['task']]
        key = run_key(run)
        run_path = ROOT / 'attempts' / key
        run_path.mkdir(exist_ok=False)
        out = run_path / 'rows.jsonl'
        args = command(BINARY, run, cfg, out)
        atomic_json(run_path / 'run.json', dict(run=run, command=args, allocation=detail,
                                               job=os.environ['SLURM_JOB_ID'], manifest=manifest))
        atomic_json(run_path / 'process-resources.json', measure(args, available, stop))
        measured = rows(out)
        if len(measured) != len(run['targets']):
            raise ValueError('measurement is missing checkpoint rows')
        for row, point in zip(measured, run['targets']):
            validate_row(row, run, cfg, preset, manifest['commit'], point)
            if row['cpu_model'] != CPU:
                raise ValueError('pilot node CPU differs')
        if run['arm'] == FULL:
            reference = ROOT.parent / ARCHIVE / refs[key]['wcss']
            proof = compare_original(out, reference, run, refs[key]['sha256'])
            atomic_json(run_path / 'identity.json', proof)
        atomic_json(run_path / 'completion.json', dict(rows_sha256=digest(out), checkpoints=run['targets']))
    except BaseException as error:
        stop_phase(stop, dict(assignment=str(path), error=str(error), job=os.environ.get('SLURM_JOB_ID')))
        raise


def status():
    state = account()
    if state['failed'] and not (ROOT / 'STOP.json').exists():
        stop_phase(ROOT / 'STOP.json', dict(error='terminal pilot allocation failed', jobs=state['failed']))
    print({k: (len(v) if isinstance(v, list) else v) for k, v in state.items() if k != 'raw'})
    if not state['pending']:
        atomic_json(ROOT / 'accounting.json', state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['submit', 'retry-infrastructure', 'status', 'worker'])
    parser.add_argument('args', nargs='*')
    parsed = parser.parse_args()
    if parsed.action in ('submit', 'retry-infrastructure'):
        try:
            submit(*parsed.args, retry=parsed.action == 'retry-infrastructure')
        except BaseException as error:
            if (ROOT / 'submissions').is_dir():
                stop_phase(ROOT / 'STOP.json', dict(error=str(error), action=parsed.action))
            raise
    elif parsed.action == 'status':
        status()
    else:
        worker(Path(parsed.args[0]), parsed.args[1])
