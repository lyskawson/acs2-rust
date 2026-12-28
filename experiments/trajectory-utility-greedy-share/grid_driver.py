import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
from uuid import uuid4

import pilot
from pilot import BINARY, EXPECTED_CPU, JOB, PARTITION, ROOT, USER
from slurm_commands import Slurm, SlurmFailure, SubmissionAbsent, command_failed
from study import ADAPTIVE, HERE, REPO, SCHEDULED, STUDY, atomic_json, digest, read, registration, run_key, validate_run
from grid_identity import field_bits
from grid_protocol import load_plan, require_budget, stop_phase
from waves import ADMISSION_LIMIT, GATE_LIMIT, RUNNING_LIMIT, admit

GRID = ROOT / 'grid'
FINAL = HERE / 'final-plan.json'
SCHEDULE = HERE / 'schedule.json'
WAVES = HERE / 'grid-waves.json'
AUTHORIZATION = HERE / 'grid-authorization.json'


def registered_grid():
    draft, configs, preset = registration()
    registration_plan = read(FINAL)
    authorization = read(AUTHORIZATION)
    checksums = (('draft', HERE / 'plan.json'), ('schedule', SCHEDULE), ('grid_waves', WAVES))
    if (registration_plan['study'] != STUDY
            or registration_plan['stage'] != 'grid_pending_approval'
            or any(registration_plan[key + '_sha256'] != digest(path) for key, path in checksums)
            or authorization != dict(study=STUDY, final_plan_sha256=digest(FINAL),
                                     cpu_hour_limit=authorization['cpu_hour_limit'])
            or type(authorization['cpu_hour_limit']) not in (int, float)
            or not 0 < authorization['cpu_hour_limit'] < float('inf')):
        raise ValueError('grid requires a registered plan and a pinned CPU-hour approval')
    binary = registration_plan['measurement']
    if read(ROOT / 'build/binary.json') != binary or digest(BINARY) != binary['sha256']:
        raise ValueError('grid must use the pilot binary')
    schedule = read(SCHEDULE)
    if schedule != pilot.verify_schedule(draft, configs):
        raise ValueError('the tracked schedule differs from the pilot calibration')
    approved_waves = read(WAVES)
    expected = {(task, arm, seed) for task in configs for arm in (ADAPTIVE, SCHEDULED)
                for seed in draft['seeds'] if seed not in draft['pilot'][
                    'adaptive_seeds' if arm == ADAPTIVE else 'scheduled_seeds']}
    keys = [(row['task'], row['arm'], row['seed']) for wave in approved_waves for row in wave['runs']]
    if set(keys) != expected or len(keys) != len(expected):
        raise ValueError('grid cells differ from the 952 registered remaining runs')
    if any(wave['wave'] != number or wave['tasks'] != len(wave['runs'])
           or sum(row['limit_seconds'] for row in wave['runs']) != wave['reserved_cpu_seconds']
           or any(type(row['limit_seconds']) is not int or row['limit_seconds'] < 60
                  or row['limit_seconds'] % 60 for row in wave['runs'])
           for number, wave in enumerate(approved_waves, 1)):
        raise ValueError('invalid registered wave allocation')
    return registration_plan, authorization, approved_waves, schedule, configs, preset


def assignments(wave, configs):
    runs = [dict(task=row['task'], arm=row['arm'], seed=row['seed'],
                 targets=configs[row['task']]['targets'], limit=row['limit_seconds']) for row in wave['runs']]
    return [dict(limit=limit, slots=slots, runs=cells)
            for limit, slots, cells in pilot.batches(runs, RUNNING_LIMIT)]


def archived_grid_seconds():
    charges = []
    for path in sorted((GRID / 'restarts').glob('*/accounting.json')):
        account = read(path)
        if account['reserved_seconds'] or account['pending']:
            raise ValueError(f'archived grid allocation is not terminal: {path}')
        charges.append(account['spent_seconds'])
    return sum(charges)


def is_restart_entry(wave):
    marker = GRID / f'restart-entry-{wave:02}.json'
    if not marker.is_file():
        return False
    stop_hash = read(marker)['stop_sha256']
    if len(stop_hash) != 64 or any(char not in '0123456789abcdef' for char in stop_hash):
        raise ValueError('invalid archived STOP hash for the restart entry')
    recovery = GRID / 'restarts' / stop_hash
    return (read(recovery / 'approval.json')['first_wave'] == wave
            and digest(recovery / 'STOP.json') == stop_hash)


def prefix_fields(row):
    row = deepcopy(row)
    for key in ('cpu_model', 'host', 'wall_seconds_train', 'wall_seconds_eval', 'wall_seconds_total'):
        row.pop(key, None)
    row['greedy_probe'].pop('cpu_seconds', None)
    row['test_caps']['extended'].pop('cumulative_cpu_seconds', None)
    cost = row['trajectory_utility']['cost']
    row['trajectory_utility']['cost'] = {key: value for key, value in cost.items() if not key.endswith('cpu_seconds')}
    return field_bits(row)


def verify_restart_prefixes(run, rows, grid_path=None):
    grid_path = GRID if grid_path is None else grid_path
    proofs = []
    for path in sorted((grid_path / 'restarts').glob(f'*/attempts/{run_key(run)}/rows.jsonl')):
        lines = path.read_bytes().splitlines(keepends=True)
        prefix = [json.loads(line) for line in lines if line.endswith(b'\n')]
        if len(prefix) > len(rows) or any(prefix_fields(old) != prefix_fields(new) for old, new in zip(prefix, rows)):
            raise ValueError(f'completed rows differ from an archived restart prefix: {path}')
        proofs.append(dict(archive=str(path.relative_to(grid_path)), sha256=digest(path), rows=len(prefix)))
    return proofs


class Queue:
    def __init__(self, budget, committed_pilot_seconds, commit, measurement, prior_grid_seconds=0):
        self.budget = budget
        self.committed_pilot_seconds = committed_pilot_seconds
        self.commit = commit
        self.measurement = measurement
        self.prior_grid_seconds = prior_grid_seconds
        self.scheduler = Slurm(GRID / 'slurm-commands')

    def guard(self):
        pilot.guard()

    def account_jobs(self):
        state = pilot.account(GRID / 'submissions', self.scheduler)
        if state['failed']:
            raise ValueError(f"grid allocation failed: {state['failed'][0]}")
        return len(self.scheduler.query(['squeue', '--array', '-u', USER, '-h', '-o', '%i|%j']).splitlines())

    def held(self, job):
        detail = self.scheduler.query(['scontrol', 'show', 'job', '-o', str(job)])
        fields = dict(token.split('=', 1) for token in detail.split() if '=' in token)
        return fields['JobId'] == str(job) and fields['Priority'] == '0' and fields['JobState'] == 'PENDING'

    def disk(self, wave):
        pilot.disk(GRID / f'disk-wave-{wave:02}.json')

    def release(self, job):
        self.guard()
        if not self.held(job):
            raise ValueError('gate disappeared before release')
        return self.scheduler.release(job, USER)

    def launch_gate(self, wave, dependencies):
        array = dict(limit=GATE_LIMIT, slots=1, runs=[])
        return self.launch(wave, 'gate' if dependencies else 'entry', array, dependencies)

    def launch(self, wave, index, array, dependencies):
        self.guard()
        gate = index in ('gate', 'entry')
        count = len(array['runs']) or 1
        limit = array['limit']
        memory = registration()[0]['pilot']['memory_mib']
        name = f'w{wave:02}-{index}'
        path = GRID / 'assignments' / f'{name}.json'
        receipt = GRID / 'submissions' / path.name
        if path.exists() or receipt.exists():
            raise ValueError(f'previous submission exists: {name}')
        manifest = dict(array, stage='grid', wave=wave, index=index,
                        operations=self.commit, measurement=self.measurement,
                        final_plan_sha256=digest(FINAL), approval_sha256=digest(AUTHORIZATION))
        atomic_json(path, manifest)
        label = f'tu-greedy-{name}-{uuid4().hex[:8]}'
        command = ['sbatch', '--parsable', '--partition=' + PARTITION, '--cpus-per-task=1',
                   f'--mem={memory}M', f'--time={limit // 60}', '--no-requeue',
                   '--job-name=' + label, '--chdir=' + str(REPO),
                   '--output=' + str(GRID / 'logs/%A_%a.out'), '--error=' + str(GRID / 'logs/%A_%a.err')]
        if gate:
            command.append('--hold')
        else:
            command.append(f"--array=0-{count - 1}%{array['slots']}")
        if dependencies:
            command.extend(['--dependency=afterok:' + ':'.join(map(str, dependencies)), '--kill-on-invalid-dep=yes'])
        command.extend([str(JOB), str(Path(__file__)), str(path), digest(path)])
        state = pilot.account(GRID / 'submissions', self.scheduler)
        if state['failed']:
            raise ValueError('a prior grid allocation failed')
        committed = require_budget(self.committed_pilot_seconds + self.prior_grid_seconds,
                                   state, count * limit, self.budget)
        grant = pilot.grant(count * limit, count, self.scheduler)
        test = self.scheduler.action(command[:1] + ['--test-only'] + command[1:])
        if command_failed(test):
            raise SlurmFailure([test])
        evidence = dict(manifest=manifest, command=command, test=test, grant=grant,
                        committed_cpu_seconds=committed, job=None)
        atomic_json(receipt, evidence)
        self.guard()
        try:
            job, response = self.scheduler.submit(command, USER, label)
        except SubmissionAbsent:
            atomic_json(receipt, dict(evidence, submission_state='not_accepted'))
            raise
        atomic_json(receipt, dict(evidence, job=job, response=response))
        return job


def wait_for_capacity(queue, wait_key, gate, attempt):
    started = None
    notice = None
    while True:
        queue.guard()
        count = queue.account_jobs()
        receipt = attempt(count)
        if receipt is not None:
            return receipt
        if gate is not None and not queue.held(gate):
            raise ValueError('held gate was lost while waiting for account capacity')
        now = time.time()
        if started is None:
            started = time.monotonic()
            notice = dict(wait=wait_key, started=now, account_jobs=count, gate=gate)
            atomic_json(GRID / f'wait-{wait_key}.json', notice)
            print(f'Waiting for {wait_key} with {count} account jobs', flush=True)
        elif 'reported_over_12_hours' not in notice and time.monotonic() - started > 12 * 3600:
            notice['reported_over_12_hours'] = now
            atomic_json(GRID / f'wait-{wait_key}.json', notice)
            print(f'{wait_key} has waited for over 12 hours with {count} account jobs', flush=True)
        time.sleep(60)


def entry_gate(queue, count, wave=1):
    if count + 1 > ADMISSION_LIMIT:
        return None
    queue.disk(wave)
    return queue.launch_gate(wave, [])


def submit(commit):
    pilot.guard()
    pilot.pin(commit)
    plan, approval, waves, _, configs, _ = registered_grid()
    GRID.mkdir(exist_ok=False)
    for folder in ('assignments', 'submissions', 'logs', 'attempts'):
        (GRID / folder).mkdir()
    scheduler = Slurm(GRID / 'slurm-commands')
    try:
        pilot_cost = pilot.account(scheduler=scheduler)
        spent = pilot_cost['spent_seconds'] + pilot.earlier_charge()
        if (pilot_cost['pending'] or pilot_cost['failed'] or pilot_cost['reserved_seconds']
                or spent != plan['pilot']['charged_cpu_seconds']):
            raise ValueError('pilot accounting differs from the final plan')
        reserved = sum(wave['reserved_cpu_seconds'] for wave in waves) + GATE_LIMIT * len(waves)
        require_budget(spent, dict(spent_seconds=0, reserved_seconds=0), reserved, approval['cpu_hour_limit'])
        pilot.grant(reserved, 0, scheduler)
        queue = Queue(approval['cpu_hour_limit'], spent, commit, plan['measurement']['commit'])
        gate = wait_for_capacity(queue, 'entry', None, lambda count: entry_gate(queue, count))
        atomic_json(GRID / 'entry.json', dict(gate=gate))
        for index, wave in enumerate(waves, 1):
            arrays = assignments(wave, configs)
            receipt = wait_for_capacity(
                queue, f'wave-{index:02}', gate,
                lambda count: admit(queue, index, arrays, gate, index == len(waves), count),
            )
            atomic_json(GRID / f'wave-{index:02}.json', receipt)
            print(index, receipt, flush=True)
            gate = receipt['gate']
    except BaseException as error:
        stop_phase(ROOT / 'STOP.json', dict(error=str(error), operation='submit grid'))
        raise


def worker(path, sha256):
    pilot.guard()
    try:
        if path.parent != GRID / 'assignments':
            raise ValueError('assignment is outside the registered grid')
        manifest = load_plan(path, sha256)
        pilot.pin(manifest['operations'])
        plan, _, waves, schedule, configs, preset = registered_grid()
        if (manifest['stage'] != 'grid' or manifest['final_plan_sha256'] != digest(FINAL)
                or manifest['approval_sha256'] != digest(AUTHORIZATION)
                or manifest['measurement'] != plan['measurement']['commit']):
            raise ValueError('grid allocation does not match approval or measured binary')
        wave = waves[manifest['wave'] - 1]
        gate = manifest['index'] in ('gate', 'entry')
        if gate:
            legal_entry = manifest['index'] == 'entry' and (wave == waves[0] or is_restart_entry(manifest['wave']))
            legal_exit = manifest['index'] == 'gate' and wave != waves[-1]
            if not (legal_entry or legal_exit):
                raise ValueError('invalid gate position')
            registered = dict(limit=GATE_LIMIT, slots=1, runs=[])
        else:
            registered = assignments(wave, configs)[manifest['index']]
        if {key: manifest[key] for key in registered} != registered:
            raise ValueError('grid array differs from the registered wave')
        memory = registration()[0]['pilot']['memory_mib']
        index, allocation, remaining = pilot.verify_allocation(
            manifest, len(manifest['runs']), memory, Slurm(GRID / 'slurm-commands'),
        )
        if gate:
            return
        run = manifest['runs'][index]
        attempt = GRID / 'attempts' / run_key(run)
        attempt.mkdir(exist_ok=False)
        out = attempt / 'rows.jsonl'
        config = configs[run['task']]
        command = pilot.command(run, config, out, SCHEDULE)
        atomic_json(attempt / 'run.json', dict(run=run, command=command, allocation=allocation,
                                              manifest=manifest))
        atomic_json(attempt / 'process-resources.json', pilot.process(command, attempt, remaining, cwd=attempt))
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        validate_run(rows, run, config, preset, manifest['measurement'], schedule)
        if any(row['cpu_model'] != EXPECTED_CPU for row in rows):
            raise ValueError('grid node CPU differs')
        prefixes = verify_restart_prefixes(run, rows)
        if prefixes:
            atomic_json(attempt / 'prefix-identity.json', prefixes)
        atomic_json(attempt / 'completion.json', dict(rows_sha256=digest(out), checkpoints=run['targets']))
    except BaseException as error:
        stop_phase(ROOT / 'STOP.json', dict(error=str(error), assignment=str(path)))
        raise


def status(commit):
    pilot.pin(commit)
    plan, approval, waves, _, _, _ = registered_grid()
    if not GRID.is_dir():
        raise ValueError('grid has not been submitted')
    try:
        state = pilot.account(GRID / 'submissions', Slurm(GRID / 'slurm-commands'))
        prior_grid_seconds = archived_grid_seconds()
        require_budget(plan['pilot']['charged_cpu_seconds'] + prior_grid_seconds, state, 0, approval['cpu_hour_limit'])
        cumulative = plan['pilot']['charged_cpu_seconds'] + prior_grid_seconds + state['spent_seconds']
        latest = dict(state, captured_unix=time.time(), prior_grid_spent_seconds=prior_grid_seconds,
                      cumulative_cpu_seconds=cumulative)
        atomic_json(GRID / 'accounting.json', latest)
        if state['failed']:
            raise ValueError(f"grid allocation failed: {state['failed'][0]}")
        stopped = (ROOT / 'STOP.json').is_file()
        completed = len(list((GRID / 'attempts').glob('*/completion.json')))
        result = dict(state='stopped' if stopped else 'running', completed=completed,
                      pending=len(state['pending']), spent_seconds=state['spent_seconds'],
                      reserved_seconds=state['reserved_seconds'], prior_grid_spent_seconds=prior_grid_seconds,
                      cumulative_cpu_seconds=cumulative)
        if not stopped and not state['pending']:
            wave_receipts = [GRID / f'wave-{wave["wave"]:02}.json' for wave in waves]
            if completed != plan['forecast']['remaining_runs'] or not all(path.is_file() for path in wave_receipts):
                raise ValueError(f'no pending allocations, but grid is incomplete: {completed} completed runs')
            result['state'] = 'complete'
        print(json.dumps(result), flush=True)
        return result
    except Exception as error:
        stop_phase(ROOT / 'STOP.json', dict(error=str(error), operation='check grid accounting'))
        raise


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('submit').add_argument('commit')
    actions.add_parser('status').add_argument('commit')
    compute = actions.add_parser('worker')
    compute.add_argument('assignment', type=Path)
    compute.add_argument('sha256')
    args = parser.parse_args()
    if args.action == 'submit':
        submit(args.commit)
    elif args.action == 'status':
        status(args.commit)
    else:
        worker(args.assignment, args.sha256)


if __name__ == '__main__':
    main()
