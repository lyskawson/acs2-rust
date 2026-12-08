import argparse
import csv
from hashlib import sha256
import io
import os
from pathlib import Path
import shutil
import time

from finalize import wave_cells
from pilot import BINARY, CPU, JOB, LUSTRE, PROJECT, ROOT, USER, allocation, accounting, batches, call, grant, measure, pin
from study import HERE, NEW, REPO, atomic_json, command, digest, read, registration, rows, run_key, validate_row
from grid_protocol import load_plan, require_budget, stop_phase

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


def slurm_account(entries, report_unresolved=False):
    known = [receipt for receipt in entries.values() if receipt['job'] is not None]
    unknown = [name for name, receipt in entries.items() if receipt['job'] is None]
    if unknown and not report_unresolved:
        raise ValueError(f'Slurm submission intents need reconciliation: {unknown}')
    ids = ','.join(str(receipt['job']) for receipt in known)
    raw = call(['sacct', '-X', '--array', '--duplicates', '-n', '-P', '-j', ids,
                '-o', ACCOUNT_FIELDS]) if ids else ''
    raw = ACCOUNT_FIELDS.replace(',', '|') + '\n' + raw
    state = accounting(known, raw)
    return dict(state, raw=raw, unresolved=unknown)


def scheduler_fields(job):
    detail = call(['scontrol', 'show', 'job', '-o', str(job)])
    return dict(part.split('=', 1) for part in detail.split() if '=' in part)


def stop_grid(grid, entries, detail):
    stop = grid / 'STOP.json'
    if not stop.exists():
        stop_phase(stop, detail)
    candidates = {str(receipt['job']) for receipt in entries.values()
                  if receipt['job'] is not None and receipt['hold']}
    queued = set(call(['squeue', '-a', '-r', '-u', USER, '-h', '-t', 'PENDING',
                       '-o', '%i']).splitlines())
    for job in sorted(candidates & queued):
        call(['scancel', job])


class SlurmQueue:
    def __init__(self, settings, operations):
        self.draft, self.final, _, _, self.waves = settings
        self.identity = dict(operations=operations, final_plan_sha256=digest(FINAL), driver_sha256=digest(DRIVER),
                             launcher_sha256=digest(JOB))
        self.specs = {spec['name']: spec for wave in self.waves for spec in wave}
        self.entries = read_ledger(GRID)
        for name, receipt in self.entries.items():
            if name not in self.specs or receipt['manifest'] != dict(self.specs[name], **self.identity):
                raise ValueError('existing submission ledger differs from registered assignments')

    def account_jobs(self):
        return len(call(['squeue', '-a', '-r', '-u', USER, '-h', '-o', '%i']).splitlines())

    def held(self, job):
        fields = scheduler_fields(job)
        return fields.get('Priority') == '0' and fields.get('JobState') == 'PENDING'

    def release(self, job):
        ensure_running(GRID / 'STOP.json')
        receipt = GRID / 'waves' / f'released-{job}.json'
        if receipt.is_file():
            return
        if not self.held(job):
            raise ValueError('the predecessor gate is no longer held')
        call(['scontrol', 'release', str(job)])
        atomic_json(receipt, dict(job=job))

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
        grant(sum(map(reservation, specs)), sum(map(slots, specs)), ACCOUNT_LIMIT)

    def launch(self, spec, after, hold):
        ensure_running(GRID / 'STOP.json')
        name = spec['name']
        if spec != self.specs.get(name) or name in self.entries:
            raise ValueError('unregistered or duplicate submission')
        state = slurm_account(self.entries)
        if state['failed']:
            raise ValueError(f"prior grid allocations have failed: {state['failed']}")
        unsubmitted = sum(reservation(s) for key, s in self.specs.items() if key not in self.entries)
        committed = require_budget(self.final['pilot_spent_cpu_seconds'], state, unsubmitted, LIMIT_HOURS)
        evidence = grant(unsubmitted, slots(spec), ACCOUNT_LIMIT)
        manifest = dict(spec, **self.identity)
        assignment = GRID / 'assignments' / f'{name}.json'
        receipt_path = GRID / 'submissions' / assignment.name
        atomic_json(assignment, manifest)
        args = submission_command(self.draft, spec, assignment, after, hold)
        tested = call(args[:1] + ['--test-only'] + args[1:])
        ensure_running(GRID / 'STOP.json')
        receipt = dict(manifest=manifest, command=args, test_only=tested, afterok=after, hold=hold,
                       committed=committed, grant=evidence, job=None, intent_unix=time.time())
        atomic_json(receipt_path, receipt)
        response = call(args).strip()
        job = int(response.split(';')[0])
        atomic_json(receipt_path, dict(receipt, job=job, response=response))
        self.entries[name] = dict(receipt, job=job, response=response)
        print(name, job, slots(spec), spec['slots'], flush=True)
        return job


def submission_command(draft, spec, assignment, after, hold):
    pilot = draft['pilot']
    memory = pilot['memory_mib'] if spec['runs'] else 256
    args = ['sbatch', '--parsable', '--partition=' + pilot['partition'], '--cpus-per-task=1',
            f'--mem={memory}M', f"--time={spec['limit'] // 60}", '--no-requeue',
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


def advance(operations):
    pin(operations)
    settings_ = settings(ROOT / 'accounting.json')
    verify_binary(settings_[1])
    for name in ('assignments', 'submissions', 'attempts', 'logs', 'waves'):
        (GRID / name).mkdir(parents=True, exist_ok=True)
    ensure_running(GRID / 'STOP.json')
    queue = SlurmQueue(settings_, operations)
    prefix = []
    for index, wave in enumerate(queue.waves, 1):
        path = GRID / 'waves' / f'{index}.json'
        entries = [spec['name'] for spec in wave if spec['name'] in queue.entries]
        if path.exists():
            if len(entries) != len(wave) or index != len(prefix) + 1:
                raise ValueError('nonconsecutive or incomplete wave receipts')
            prefix.append(read(path))
        elif entries:
            raise ValueError('incomplete wave requires submission reconciliation')
    state = slurm_account(queue.entries)
    if state['failed']:
        raise ValueError(f"prior grid allocations have failed: {state['failed']}")
    if prefix and prefix[-1]['predecessor'] is not None:
        queue.release(prefix[-1]['predecessor'])
    for wave in queue.waves[len(prefix):]:
        previous = prefix[-1]['gate'] if prefix else None
        receipt = admit_wave(queue, wave, previous)
        if receipt is None:
            print(f"wave {wave[0]['wave']} awaits account capacity", flush=True)
            return
        prefix.append(receipt)


def worker(path, checksum):
    stop = GRID / 'STOP.json'
    ensure_running(stop)
    if path.parent != GRID / 'assignments':
        raise ValueError('assignment is outside the grid')
    manifest = load_plan(path, checksum)
    pin(manifest['operations'])
    draft, final, configs, preset, waves = settings(ROOT / 'accounting.json')
    spec, = [spec for wave in waves for spec in wave if spec['name'] == manifest['name']]
    identity = dict(operations=manifest['operations'], final_plan_sha256=digest(FINAL),
                    driver_sha256=digest(DRIVER), launcher_sha256=digest(JOB))
    if manifest != dict(spec, **identity):
        raise ValueError('worker manifest differs from the registered wave')
    memory = draft['pilot']['memory_mib'] if spec['runs'] else 256
    index, detail, available = allocation(spec, draft['pilot']['partition'], memory)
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
                                         job=os.environ['SLURM_JOB_ID'], manifest=manifest))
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


def status():
    state = slurm_account(read_ledger(GRID), report_unresolved=True)
    final = read(FINAL)
    state['total_spent_seconds'] = state['spent_seconds'] + final['pilot_spent_cpu_seconds']
    state['submitted_waves'] = len(list((GRID / 'waves').glob('[1-5].json')))
    state['complete_runs'] = len(list((GRID / 'attempts').glob('*/completion.json')))
    if state['failed'] or (GRID / 'STOP.json').exists():
        stop_grid(GRID, read_ledger(GRID), dict(error='grid allocation failed', jobs=state['failed']))
    state['stopped'] = (GRID / 'STOP.json').exists()
    if not state['pending']:
        atomic_json(GRID / 'accounting.json', state)
    print({k: (len(v) if isinstance(v, list) else v) for k, v in state.items() if k != 'raw'}, flush=True)


def reconcile(name, job):
    receipt_path = GRID / 'submissions' / f'{name}.json'
    if not name.startswith('w') or '/' in name or not (GRID / 'STOP.json').is_file():
        raise ValueError('reconciliation requires a stopped grid and an existing intent')
    receipt = read(receipt_path)
    if receipt['job'] is not None:
        raise ValueError('submission already has a job ID')
    detail = scheduler_fields(job)
    if (detail.get('JobName') != f'tu-alp-grid-{name}' or detail.get('WorkDir') != str(REPO)
            or detail.get('Command') != str(JOB)):
        raise ValueError('job does not match the recorded intent')
    atomic_json(receipt_path, dict(receipt, job=int(job), reconciled=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['advance', 'status', 'worker', 'reconcile'])
    parser.add_argument('args', nargs='*')
    parsed = parser.parse_args()
    action = parsed.action
    try:
        if action == 'advance':
            advance(*parsed.args)
        elif action == 'worker':
            worker(Path(parsed.args[0]), parsed.args[1])
        elif action == 'status':
            status()
        else:
            reconcile(*parsed.args)
    except Exception as error:
        if action in ('worker', 'advance') and GRID.is_dir():
            detail = dict(error=str(error), action=action, job=os.environ.get('SLURM_JOB_ID'),
                          assignment=parsed.args[0])
            if action == 'worker':
                if not (GRID / 'STOP.json').exists():
                    stop_grid(GRID, read_ledger(GRID), detail)
            else:
                stop_grid(GRID, read_ledger(GRID), detail)
        raise


if __name__ == '__main__':
    main()
