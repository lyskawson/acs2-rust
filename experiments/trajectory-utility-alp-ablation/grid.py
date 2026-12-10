import argparse
from contextlib import contextmanager
import csv
import fcntl
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import signal
import time
from uuid import uuid4

from finalize import wave_cells
from pilot import BINARY, CPU, JOB, LUSTRE, PROJECT, ROOT, USER, allocation, accounting, batches, call, grant, measure, pin
from study import HERE, NEW, REPO, atomic_json, command, digest, read, registration, rows, run_key, validate_row
from grid_protocol import load_plan, require_budget, stop_phase
from slurm_commands import Slurm, SlurmFailure, command_failed

GRID = ROOT / 'grid'
DRIVER = HERE / 'grid.py'
FINAL = HERE / 'final-plan.json'
LIMIT_HOURS = 1200
ACCOUNT_LIMIT = 500
RUNNING_LIMIT = 40
ACCOUNT_FIELDS = 'JobID,JobIDRaw,State,ExitCode,CPUTimeRAW,ElapsedRaw,Start,End,NodeList'


def slots(spec):
    return len(spec['runs']) or 1


def reservation(spec):
    return slots(spec) * spec['limit']


def settings(pilot_accounting):
    draft, configs, preset = registration()
    final = read(FINAL)
    if (final['draft_sha256'] != digest(HERE / 'plan.json')
            or final['pilot_accounting_sha256'] != digest(pilot_accounting)
            or final['pilot_spent_cpu_seconds'] != read(pilot_accounting)['total_spent_seconds']):
        raise ValueError('final plan differs from the draft or pilot accounting')
    wave_plan = final['wave_plan']
    if (wave_plan['limit_account_including_mpx'], wave_plan['limit_running']) != (ACCOUNT_LIMIT, RUNNING_LIMIT):
        raise ValueError('unregistered scheduler capacity')
    seeds = [seed for seed in draft['protocol']['seeds'] if seed not in draft['pilot']['new_arm_seeds']]
    limits = final['limits']
    keys = [(row['task'], row['arm']) for row in limits]
    if (len(set(keys)) != len(keys) or set(keys) != {(task, arm) for task in configs for arm in NEW}
            or any(type(row['limit_seconds']) is not int or row['limit_seconds'] < 180 or row['limit_seconds'] % 60
                   for row in limits)):
        raise ValueError('invalid registered maze-arm limits')
    registered = wave_plan['waves']
    cells = wave_cells([dict(row, runs=len(seeds)) for row in limits], seeds, len(registered))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=cells[0])
    writer.writeheader()
    writer.writerows(cells)
    if (sha256(stream.getvalue().encode()).hexdigest() != wave_plan['cells_sha256']
            or len(cells) != final['remaining_runs']):
        raise ValueError('wave assignment differs from the final plan')
    waves = []
    for index, expected in enumerate(registered, 1):
        runs = [dict(task=cell['task'], arm=cell['arm'], seed=cell['seed'],
                     targets=configs[cell['task']]['targets'], limit=cell['limit_seconds'])
                for cell in cells if cell['wave'] == index]
        specs = [
            dict(name=f'w{index}-{number:02}', wave=index, limit=limit, slots=throttle, runs=group)
            for number, (limit, throttle, group) in enumerate(batches(runs, RUNNING_LIMIT), 1)
        ]
        gate = expected['gate_limit_seconds']
        if gate:
            specs.append(dict(name=f'w{index}-gate', wave=index, limit=gate, slots=1, runs=[]))
        if (expected['wave'] != index or len(runs) != expected['runs']
                or gate != (180 if index < len(registered) else 0)
                or sum(map(reservation, specs)) != expected['reservation_cpu_seconds']):
            raise ValueError('wave reservations differ from the final plan')
        waves.append(specs)
    if (len(waves) != 5 or sum(reservation(spec) for wave in waves for spec in wave) != final['reservation_cpu_seconds']):
        raise ValueError('grid reservation differs from the final plan')
    require_budget(final['pilot_spent_cpu_seconds'], dict(spent_seconds=0, reserved_seconds=0),
                   final['reservation_cpu_seconds'], LIMIT_HOURS)
    return draft, final, configs, preset, waves


def admit_wave(queue, specs, previous):
    arrays = [spec for spec in specs if spec['runs']]
    gates = [spec for spec in specs if not spec['runs']]
    if (not arrays or len(gates) > 1 or any(not 1 <= spec['slots'] <= slots(spec) for spec in arrays)
            or sum(spec['slots'] for spec in arrays) > RUNNING_LIMIT):
        raise ValueError('invalid concurrency for a wave')
    if previous is not None and not queue.held(previous):
        raise ValueError('previous dependency gate is not held')
    if queue.account_jobs() + sum(map(slots, specs)) > ACCOUNT_LIMIT:
        return None
    queue.preflight(specs)
    after = [] if previous is None else [previous]
    jobs = [queue.launch(spec, after, False) for spec in arrays]
    gate = queue.launch(gates[0], jobs, True) if gates else None
    receipt = dict(arrays=jobs, gate=gate, predecessor=previous)
    queue.accept_wave(specs[0]['wave'], receipt)
    if previous is not None:
        queue.release(previous)
    return receipt


def read_ledger(grid):
    return {path.stem: read(path) for path in sorted((grid / 'submissions').glob('*.json'))}


def slurm_account(entries, slurm, report_unresolved=False):
    known = [receipt for receipt in entries.values() if receipt['job'] is not None]
    unknown = [name for name, receipt in entries.items() if receipt['job'] is None]
    if unknown and not report_unresolved:
        raise ValueError(f'Slurm submission intents need reconciliation: {unknown}')
    ids = ','.join(str(receipt['job']) for receipt in known)
    raw = slurm.query(['sacct', '-X', '--array', '--duplicates', '-n', '-P', '-j', ids,
                       '-o', ACCOUNT_FIELDS]) if ids else ''
    raw = ACCOUNT_FIELDS.replace(',', '|') + '\n' + raw
    state = accounting(known, raw)
    return dict(state, raw=raw, unresolved=unknown)


def stopped_attempts(root):
    allocated = set()
    for archive in sorted((root / 'prior-grid-attempts').glob('*/')):
        evidence = read(archive / 'accounting.json')
        entries = read_ledger(archive)
        if (not entries or not (archive / 'STOP.json').is_file()
                or not ((archive / 'cancellation.json').is_file() or (archive / 'recovered.json').is_file())):
            raise ValueError(f'invalid stopped grid archive: {archive.name}')
        state = accounting(list(entries.values()), evidence['raw'])
        if (state['pending'] or state['reserved_seconds'] or evidence['unresolved']
                or any(state[name] != evidence[name] for name in state)):
            raise ValueError(f'archived accounting does not reconcile: {archive.name}')
        charged = {row['JobIDRaw'] for row in state['records'] if int(row['CPUTimeRAW'] or 0)}
        if allocated & charged:
            raise ValueError('repeated charged JobIDRaw across archived grid attempts')
        allocated.update(charged)
        yield archive, entries, state


def prior_grid_spent(root):
    return sum(state['spent_seconds'] for _, _, state in stopped_attempts(root))


def grid_outputs(directory, receipts, records, waves):
    registered = {spec['name']: spec for wave in waves for spec in wave}
    final_sha256 = digest(FINAL)
    checksums = {}
    paths = {}
    passed = {r['JobID']: r for r in records if r['State'] == 'COMPLETED' and r['ExitCode'] == '0:0'}
    if len(passed) != sum(r['State'] == 'COMPLETED' and r['ExitCode'] == '0:0' for r in records):
        raise ValueError('repeated successful grid allocation')
    for name, receipt in receipts.items():
        manifest = receipt['manifest']
        spec = registered[name]
        runs = manifest['runs']
        if (runs != [run for run in spec['runs'] if run in runs] or bool(runs) != bool(spec['runs'])
                or any(manifest[field] != spec[field] for field in ('name', 'wave', 'limit'))
                or manifest['final_plan_sha256'] != final_sha256):
            raise ValueError(f'unregistered archived assignment: {name}')
        for index, run in enumerate(runs):
            allocation = passed.get(f"{receipt['job']}_{index}")
            if allocation is None:
                continue
            key = run_key(run)
            path = directory / 'attempts' / key
            recorded = read(path / 'run.json')
            completion = read(path / 'completion.json')
            charge = int(allocation['CPUTimeRAW'])
            if (key in paths or recorded['run'] != run or recorded['manifest'] != manifest
                    or recorded['job'] != allocation['JobIDRaw'] or not 0 <= charge <= run['limit']
                    or completion['checkpoints'] != run['targets']):
                raise ValueError(f'completed grid output does not match allocation: {key}')
            paths[key] = (path, charge, 'grid')
            checksums[key] = completion['rows_sha256']
    if set(paths) != {p.parent.name for p in (directory / 'attempts').glob('*/completion.json')}:
        raise ValueError('completion receipts differ from the successful grid allocations')
    return paths, checksums


def recovered_outputs(root, waves):
    outputs = {}
    spent = 0
    for archive, entries, state in stopped_attempts(root):
        spent += state['spent_seconds']
        if (archive / 'recovered.json').exists():
            paths, checksums = grid_outputs(archive, entries, state['records'], waves)
            if read(archive / 'recovered.json') != dict(accounting=digest(archive / 'accounting.json'),
                                                       rows=checksums) or outputs.keys() & paths.keys():
                raise ValueError(f'archived result index differs or overlaps: {archive.name}')
            outputs.update(paths)
        elif list((archive / 'attempts').glob('*/completion.json')):
            raise ValueError(f'unindexed results in stopped attempt: {archive.name}')
    return outputs, spent


def remaining_waves(waves, completed):
    if not set(completed) <= {run_key(run) for wave in waves for spec in wave for run in spec['runs']}:
        raise ValueError('recovered runs differ from the registration')
    remaining = []
    for wave in waves:
        arrays = []
        gates = [spec for spec in wave if not spec['runs']]
        for spec in wave:
            runs = [run for run in spec['runs'] if run_key(run) not in completed]
            if runs:
                arrays.append(dict(spec, runs=runs, slots=min(spec['slots'], len(runs))))
        if arrays:
            remaining.append(arrays + gates)
    if remaining and not remaining[-1][-1]['runs']:
        remaining[-1].pop()
    return remaining


def record_progress(message):
    with (GRID / 'advance.log').open('a') as stream:
        print(message, file=stream)


def scheduler_fields(slurm, job):
    detail = slurm.query(['scontrol', 'show', 'job', '-o', str(job)])
    return dict(part.split('=', 1) for part in detail.split() if '=' in part)


def pending_ids(slurm, jobs):
    if not jobs:
        return set()
    result = slurm.query(['squeue', '--array', '--jobs=' + ','.join(sorted(jobs)),
                          '--states=PENDING', '-h', '-o', '%i'])
    return set(result.splitlines()) & jobs


def error_detail(error):
    detail = dict(error=str(error))
    if isinstance(error, SlurmFailure):
        detail['slurm_commands'] = error.records
    return detail


def stop_grid(grid, entries, detail, slurm):
    stop = grid / 'STOP.json'
    if not stop.exists():
        stop_phase(stop, detail)
    candidates = {str(receipt['job']) for receipt in entries.values()
                  if receipt['job'] is not None and receipt['hold']}
    try:
        for job in sorted(pending_ids(slurm, candidates)):
            path = grid / 'waves' / f'cancel-{job}.json'
            args = ['scancel', '--state=PENDING', job]
            try:
                with path.open('x') as stream:
                    json.dump(dict(job=job, command=args, status='intent'), stream)
            except FileExistsError:
                continue
            record = slurm.action(args)
            evidence = dict(job=job, slurm_commands=[record])
            atomic_json(path, evidence)
            if command_failed(record):
                start = len(slurm.records)
                try:
                    pending = pending_ids(slurm, {job})
                finally:
                    evidence['slurm_commands'].extend(slurm.records[start:])
                    atomic_json(path, evidence)
                if job in pending:
                    stop_phase(stop, dict(error='gate remains pending after scancel failed', **evidence))
    except SlurmFailure as error:
        stop_phase(stop, dict(action='stop cleanup', **error_detail(error)))


class SlurmQueue:
    def __init__(self, settings, operations, slurm, prior_seconds, recovery_sha256=None):
        self.draft, self.final, _, _, self.waves = settings
        self.slurm = slurm
        self.earlier_seconds = self.final['pilot_spent_cpu_seconds'] + prior_seconds
        self.identity = dict(operations=operations, final_plan_sha256=digest(FINAL), driver_sha256=digest(DRIVER),
                             launcher_sha256=digest(JOB))
        if recovery_sha256 is not None:
            self.identity['recovery_sha256'] = recovery_sha256
        self.specs = {spec['name']: spec for wave in self.waves for spec in wave}
        self.entries = read_ledger(GRID)
        for name, receipt in self.entries.items():
            if name not in self.specs or receipt['manifest'] != dict(self.specs[name], **self.identity):
                raise ValueError('existing submission ledger differs from registered assignments')

    def account_jobs(self):
        return len(self.slurm.query(['squeue', '-a', '-r', '-u', USER, '-h', '-o', '%i']).splitlines())

    def held(self, job):
        fields = scheduler_fields(self.slurm, job)
        return fields.get('Priority') == '0' and fields.get('JobState') == 'PENDING'

    def release(self, job):
        ensure_running(GRID / 'STOP.json')
        path = GRID / 'waves' / f'released-{job}.json'
        receipt = read(path) if path.is_file() else None
        if receipt and receipt['released']:
            return
        start = len(self.slurm.records)
        if receipt is None:
            if not self.held(job):
                raise ValueError('the predecessor gate is no longer held')
            args = ['scontrol', 'release', str(job)]
            receipt = dict(job=job, released=False, command=args, slurm_commands=self.slurm.records[start:])
            atomic_json(path, receipt)
            result = self.slurm.action(args)
            receipt['slurm_commands'] = self.slurm.records[start:]
            atomic_json(path, receipt)
            if not command_failed(result):
                atomic_json(path, dict(receipt, released=True))
                return
            start = len(self.slurm.records)
        try:
            fields = scheduler_fields(self.slurm, job)
        finally:
            receipt['slurm_commands'].extend(self.slurm.records[start:])
            atomic_json(path, receipt)
        state = fields.get('JobState')
        if not (state in ('RUNNING', 'COMPLETING', 'COMPLETED')
                or (state == 'PENDING' and fields.get('Priority', '0') != '0')):
            raise ValueError('Slurm did not confirm release of the predecessor gate')
        atomic_json(path, dict(receipt, released=True, reconciled=True))

    def accept_wave(self, wave, receipt):
        atomic_json(GRID / 'waves' / f'{wave}.json', receipt)

    def preflight(self, specs):
        path = GRID / 'waves' / f"{specs[0]['wave']}-disk.json"
        project = call(['lfs', 'quota', '-p', PROJECT, str(LUSTRE)])
        home_quota = call(['quota', '-s'])
        filesystems = call(['df', '-h', str(Path.home())])
        free = shutil.disk_usage(GRID).free
        atomic_json(path, dict(path=str(GRID.resolve()), free=free, project_quota=project,
                               home_quota=home_quota, filesystems=filesystems))
        columns = next(line.split() for line in project.splitlines()
                       if line.split() and line.split()[0] == str(LUSTRE))
        if free < 2**30 or int(columns[3]) - int(columns[1].removesuffix('*')) < 2**20:
            raise OSError('less than 1 GiB free on the output filesystem or its project quota')
        start = len(self.slurm.records)
        try:
            evidence = grant(sum(map(reservation, specs)), sum(map(slots, specs)), ACCOUNT_LIMIT, self.slurm.query)
            atomic_json(path, dict(read(path), grant=evidence))
        finally:
            atomic_json(path, dict(read(path), slurm_commands=self.slurm.records[start:]))

    def launch(self, spec, after, hold):
        ensure_running(GRID / 'STOP.json')
        name = spec['name']
        if spec != self.specs.get(name) or name in self.entries:
            raise ValueError('unregistered or duplicate submission')
        start = len(self.slurm.records)
        state = slurm_account(self.entries, self.slurm)
        if state['failed']:
            raise ValueError(f"prior grid allocations have failed: {state['failed']}")
        unsubmitted = sum(reservation(s) for key, s in self.specs.items() if key not in self.entries)
        committed = require_budget(self.earlier_seconds, state, unsubmitted, LIMIT_HOURS)
        evidence = grant(unsubmitted, slots(spec), ACCOUNT_LIMIT, self.slurm.query)
        manifest = dict(spec, **self.identity)
        assignment = GRID / 'assignments' / f'{name}.json'
        receipt_path = GRID / 'submissions' / assignment.name
        atomic_json(assignment, manifest)
        token = 'tu-alp-grid-' + uuid4().hex
        args = submission_command(self.draft, spec, assignment, after, hold, token)
        tested = self.slurm.action(args[:1] + ['--test-only'] + args[1:])
        if command_failed(tested):
            raise SlurmFailure([tested])
        ensure_running(GRID / 'STOP.json')
        test_output = '\n'.join(part.strip() for part in (tested['output'], tested['stderr']) if part.strip())
        receipt = dict(manifest=manifest, command=args, test_only=test_output, afterok=after, hold=hold,
                       committed=committed, grant=evidence, job=None, intent_unix=time.time(), token=token,
                       slurm_commands=self.slurm.records[start:])
        atomic_json(receipt_path, receipt)
        result = self.slurm.action(args)
        receipt['slurm_commands'] = self.slurm.records[start:]
        atomic_json(receipt_path, receipt)
        response = result['output'].strip()
        candidate = response.split(';')[0]
        if not command_failed(result) and candidate.isdecimal():
            receipt.update(job=int(candidate), response=response)
        else:
            try:
                matches = submission_candidates(self.slurm, token, name)
                receipt['reconciliation_candidates'] = matches
                if len(matches) == 1:
                    verify_submission_job(self.slurm, matches[0], receipt)
                    receipt.update(job=matches[0], response=response, reconciled=True)
            finally:
                receipt['slurm_commands'] = self.slurm.records[start:]
                atomic_json(receipt_path, receipt)
            if command_failed(result):
                raise SlurmFailure([result])
            raise ValueError('unexpected sbatch job ID; submission was reconciled where possible')
        atomic_json(receipt_path, receipt)
        self.entries[name] = receipt
        record_progress(f"{name} {receipt['job']} {slots(spec)} {spec['slots']}")
        return receipt['job']


def submission_candidates(slurm, token, name):
    lines = slurm.query(['squeue', '-a', '-u', USER, '-h', '-o', '%i|%j|%k']).splitlines()
    matches = set()
    expected = f'tu-alp-grid-{name}'
    for line in lines:
        ident, job_name, comment = line.split('|', 2)
        if job_name == expected and comment == token:
            matches.add(int(ident.split('_', 1)[0]))
    return sorted(matches)


def verify_submission_job(slurm, job, receipt):
    detail = scheduler_fields(slurm, job)
    name = receipt['manifest']['name']
    if (detail.get('JobName') != f'tu-alp-grid-{name}' or detail.get('WorkDir') != str(REPO)
            or detail.get('Command') != str(JOB) or detail.get('Comment') != receipt['token']):
        raise ValueError('job does not match the recorded intent')


def submission_command(draft, spec, assignment, after, hold, token):
    pilot = draft['pilot']
    memory = pilot['memory_mib'] if spec['runs'] else 256
    args = ['sbatch', '--parsable', '--partition=' + pilot['partition'], '--cpus-per-task=1',
            f'--mem={memory}M', f"--time={spec['limit'] // 60}", '--no-requeue', f'--comment={token}',
            '--job-name=tu-alp-grid-' + spec['name'], '--chdir=' + str(REPO),
            '--output=' + str(GRID / 'logs/%A_%a.out'), '--error=' + str(GRID / 'logs/%A_%a.err')]
    if spec['runs']:
        args.append(f"--array=0-{len(spec['runs']) - 1}%{spec['slots']}")
    if after:
        args += ['--dependency=afterok:' + ':'.join(map(str, after)), '--kill-on-invalid-dep=yes']
    if hold:
        args.append('--hold')
    return args + [str(JOB), str(DRIVER), str(assignment), digest(assignment)]


def ensure_running(stop):
    if stop.exists():
        raise ValueError(f'grid has stopped: {stop}')


def verify_binary(final):
    expected = dict(commit=final['measurement_commit'], sha256=final['binary_sha256'])
    if read(BINARY.with_suffix('.json')) != expected or digest(BINARY) != expected['sha256']:
        raise ValueError('grid requires the pinned pilot binary')


@contextmanager
def grid_lock():
    with (ROOT / 'grid-admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def recover(operations, attempt):
    pin(operations)
    with grid_lock():
        _, final, configs, preset, waves = settings(ROOT / 'accounting.json')
        verify_binary(final)
        destination = ROOT / 'prior-grid-attempts' / attempt
        evidence = read(GRID / 'accounting.json')
        receipts = read_ledger(GRID)
        if (not receipts or any(r['job'] is None for r in receipts.values())
                or str(min(r['job'] for r in receipts.values())) != attempt
                or destination.exists() or not (GRID / 'STOP.json').is_file()):
            raise ValueError('recovery requires the identified stopped grid and an unused archive path')
        state = accounting(list(receipts.values()), evidence['raw'])
        if (state['pending'] or state['reserved_seconds'] or evidence['unresolved']
                or any(state[name] != evidence[name] for name in state)):
            raise ValueError('recovery requires reconciled terminal allocations')
        paths, checksums = grid_outputs(GRID, receipts, state['records'], waves)
        if len(paths) != evidence['complete_runs'] - evidence.get('recovered_runs', 0):
            raise ValueError('recovery disagrees with the number of completed outputs')
        for key, (path, _, _) in paths.items():
            run = read(path / 'run.json')['run']
            output = path / 'rows.jsonl'
            measured = rows(output)
            if digest(output) != checksums[key] or len(measured) != len(run['targets']):
                raise ValueError(f'completed rows are missing or changed: {key}')
            for point, row in zip(run['targets'], measured):
                validate_row(row, run, configs[run['task']], preset, final['measurement_commit'], point)
                if row['cpu_model'] != CPU:
                    raise ValueError(f'grid node CPU differs from the pilot: {key}')
        atomic_json(GRID / 'recovered.json', dict(accounting=digest(GRID / 'accounting.json'), rows=checksums))
        GRID.rename(destination)


def advance(operations, slurm):
    pin(operations)
    with grid_lock():
        advance_waves(operations, slurm)


def advance_waves(operations, slurm):
    draft, final, configs, preset, registered = settings(ROOT / 'accounting.json')
    verify_binary(final)
    for name in ('assignments', 'submissions', 'attempts', 'logs', 'waves'):
        (GRID / name).mkdir(parents=True, exist_ok=True)
    ensure_running(GRID / 'STOP.json')
    if not list((ROOT / 'prior-grid-attempts').glob('*/accounting.json')):
        raise ValueError('the authorized retry requires archived accounting for the stopped attempt')
    recovered, spent = recovered_outputs(ROOT, registered)
    progress = dict(retained=sorted(recovered))
    recovery = GRID / 'recovery.json'
    if not recovery.exists():
        atomic_json(recovery, progress)
    elif read(recovery) != progress:
        raise ValueError('recovered cells differ from the admission record')
    waves = remaining_waves(registered, recovered)
    queue = SlurmQueue((draft, final, configs, preset, waves), operations, slurm, spent, digest(recovery))
    prefix = []
    for index, wave in enumerate(queue.waves, 1):
        path = GRID / 'waves' / f"{wave[0]['wave']}.json"
        entries = [spec['name'] for spec in wave if spec['name'] in queue.entries]
        if path.exists():
            if len(entries) != len(wave) or index != len(prefix) + 1:
                raise ValueError('nonconsecutive or incomplete wave receipts')
            prefix.append(read(path))
        elif entries:
            raise ValueError('incomplete wave requires submission reconciliation')
    state = slurm_account(queue.entries, slurm)
    if state['failed']:
        raise ValueError(f"prior grid allocations have failed: {state['failed']}")
    unsubmitted = sum(reservation(spec) for name, spec in queue.specs.items() if name not in queue.entries)
    require_budget(queue.earlier_seconds, state, unsubmitted, LIMIT_HOURS)
    if prefix and prefix[-1]['predecessor'] is not None:
        queue.release(prefix[-1]['predecessor'])
    for wave in queue.waves[len(prefix):]:
        previous = prefix[-1]['gate'] if prefix else None
        receipt = admit_wave(queue, wave, previous)
        if receipt is None:
            record_progress(f"wave {wave[0]['wave']} awaits account capacity")
            return
        prefix.append(receipt)


def worker(path, checksum, slurm):
    stop = GRID / 'STOP.json'
    ensure_running(stop)
    if path.parent != GRID / 'assignments':
        raise ValueError('assignment is outside the grid')
    manifest = load_plan(path, checksum)
    pin(manifest['operations'])
    draft, final, configs, preset, registered = settings(ROOT / 'accounting.json')
    recovery = GRID / 'recovery.json'
    waves = remaining_waves(registered, read(recovery)['retained'])
    spec, = [spec for wave in waves for spec in wave if spec['name'] == manifest['name']]
    identity = dict(operations=manifest['operations'], final_plan_sha256=digest(FINAL),
                    driver_sha256=digest(DRIVER), launcher_sha256=digest(JOB), recovery_sha256=digest(recovery))
    if manifest != dict(spec, **identity):
        raise ValueError('worker manifest differs from the registered wave')
    memory = draft['pilot']['memory_mib'] if spec['runs'] else 256
    index, detail, available = allocation(spec, draft['pilot']['partition'], memory, slurm.query)
    if not spec['runs']:
        ensure_running(stop)
        return
    verify_binary(final)
    run = spec['runs'][index]
    outdir = GRID / 'attempts' / run_key(run)
    outdir.mkdir(exist_ok=False)
    out = outdir / 'rows.jsonl'
    cfg = configs[run['task']]
    args = command(BINARY, run, cfg, out)
    atomic_json(outdir / 'run.json', dict(run=run, command=args, allocation=detail,
                                         job=os.environ['SLURM_JOB_ID'], manifest=manifest, slurm_commands=slurm.records))
    for name in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[name] = str(outdir)
    ensure_running(stop)
    atomic_json(outdir / 'process-resources.json', measure(args, available, stop))
    measured = rows(out)
    if len(measured) != len(run['targets']):
        raise ValueError('measurement is missing checkpoint rows')
    for row, point in zip(measured, run['targets']):
        validate_row(row, run, cfg, preset, final['measurement_commit'], point)
        if row['cpu_model'] != CPU:
            raise ValueError('grid node CPU differs from the pilot')
    atomic_json(outdir / 'completion.json', dict(rows_sha256=digest(out), checkpoints=run['targets']))


def status(slurm):
    entries = read_ledger(GRID)
    state = slurm_account(entries, slurm, report_unresolved=True)
    final = read(FINAL)
    state['prior_grid_spent_seconds'] = prior_grid_spent(ROOT)
    state['total_spent_seconds'] = (state['spent_seconds'] + final['pilot_spent_cpu_seconds']
                                    + state['prior_grid_spent_seconds'])
    state['submitted_waves'] = len(list((GRID / 'waves').glob('[1-5].json')))
    recovery = GRID / 'recovery.json'
    state['recovered_runs'] = len(read(recovery)['retained']) if recovery.is_file() else 0
    state['complete_runs'] = state['recovered_runs'] + len(list((GRID / 'attempts').glob('*/completion.json')))
    if state['failed'] or (GRID / 'STOP.json').exists():
        stop_grid(GRID, entries, dict(error='grid allocation failed', jobs=state['failed'],
                                     slurm_commands=list(slurm.records)), slurm)
    state['stopped'] = (GRID / 'STOP.json').exists()
    if not state['pending']:
        atomic_json(GRID / 'accounting.json', dict(state, slurm_commands=slurm.records))
    print({k: (len(v) if isinstance(v, list) else v) for k, v in state.items() if k != 'raw'}, flush=True)


def reconcile(name, job, slurm):
    receipt_path = GRID / 'submissions' / f'{name}.json'
    if not name.startswith('w') or '/' in name or not (GRID / 'STOP.json').is_file():
        raise ValueError('reconciliation requires a stopped grid and an existing intent')
    receipt = read(receipt_path)
    if receipt['job'] is not None:
        raise ValueError('submission already has a job ID')
    verify_submission_job(slurm, job, receipt)
    atomic_json(receipt_path, dict(receipt, job=int(job), reconciled=True,
                                   slurm_commands=receipt['slurm_commands'] + slurm.records))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['advance', 'status', 'worker', 'reconcile', 'recover'])
    parser.add_argument('args', nargs='*')
    parsed = parser.parse_args()
    action = parsed.action
    if Path.cwd() != REPO:
        raise ValueError('run the grid driver from the repository root')
    if action == 'advance':
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    slurm = Slurm(GRID / 'slurm')
    try:
        if action == 'advance':
            advance(*parsed.args, slurm)
        elif action == 'worker':
            worker(Path(parsed.args[0]), parsed.args[1], slurm)
        elif action == 'status':
            status(slurm)
        elif action == 'recover':
            recover(*parsed.args)
        else:
            reconcile(*parsed.args, slurm)
    except Exception as error:
        if GRID.is_dir() and (action in ('worker', 'advance') or isinstance(error, SlurmFailure)):
            detail = dict(error_detail(error), action=action, job=os.environ.get('SLURM_JOB_ID'),
                          assignment=parsed.args[0] if parsed.args else None)
            failures = [record for record in slurm.records if command_failed(record)]
            if failures and 'slurm_commands' not in detail:
                detail['slurm_commands'] = failures
            if not (GRID / 'STOP.json').exists():
                stop_grid(GRID, read_ledger(GRID), detail, slurm)
        raise


if __name__ == '__main__':
    main()
