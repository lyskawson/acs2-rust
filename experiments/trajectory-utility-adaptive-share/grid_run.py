import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess

from pilot import (BINARY, EXPECTED_CPU, JOB, PARTITION, ROOT, USER, batches, call, command,
                   grant, pin, process, terminal_array_rows, verify_allocation)
from study import (ADAPTIVE, HERE, REPO, SCHEDULED, STUDY, digest, pilot_runs, read, registration,
                   run_key, training_record, validate_row)
from grid_protocol import TERMINAL, allocation_rows, atomic_json, load_plan, require_budget, stop_phase
from waves import admit_parallel_wave

GRID = ROOT / 'stage2-grid'
AUTH = HERE / 'grid-authorization.json'
FINAL = HERE / 'final-plan.json'
WAVES = HERE / 'grid-waves.json'
SCHEDULE = HERE / 'schedule.json'
DRIVER = Path(__file__).resolve()
GATE_LIMIT = 60
GATE_MEMORY = 128


def key(run):
    return run['task'], run['arm'], run['seed']


def settings():
    draft, configs, preset = registration()
    final = read(FINAL)
    auth = read(AUTH)
    plan_hashes = (digest(FINAL), digest(WAVES), digest(SCHEDULE), digest(HERE / 'plan.json'))
    if (plan_hashes != (auth['final_plan_sha256'], auth['waves_sha256'],
                        final['schedule_sha256'], final['draft_sha256'])
            or auth['waves_sha256'] != final['tables']['waves.json']
            or auth['study'] != STUDY or final['stage'] != 'grid_pending_approval'
            or auth['approved_total_cpu_hours'] != 1100 or auth['approved_date'] != '2026-12-02'
            or auth['earlier_cpu_seconds'] != final['pilot']['charged_cpu_seconds']):
        raise ValueError('grid authorization differs from the final registration')
    expected = {(task, arm, seed) for task in configs for arm in (ADAPTIVE, SCHEDULED) for seed in draft['seeds']}
    for phase in ('adaptive', 'scheduled'):
        expected -= {key(run) for run in pilot_runs(phase, draft, configs) if 'lambda_constant' not in run}
    waves = read(WAVES)
    if len(waves) != 4 or [wave['tasks'] for wave in waves] != final['forecast']['waves']:
        raise ValueError('wrong wave manifest dimensions')
    seen = set()
    assignments = []
    all_reserved = 0
    for number, wave in enumerate(waves, 1):
        runs = []
        reserved = 0
        for cell in wave['runs']:
            item = key(cell)
            limit = cell['limit_seconds']
            if item not in expected or item in seen or type(limit) is not int or limit < 180 or limit % 60:
                raise ValueError(f'invalid registered grid run {item}')
            seen.add(item)
            resolved = dict(task=cell['task'], arm=cell['arm'], seed=cell['seed'],
                            targets=configs[cell['task']]['targets'], limit=limit)
            reserved += limit
            runs.append(resolved)
        if (wave['wave'], wave['tasks'], wave['reserved_cpu_seconds']) != (number, len(runs), reserved):
            raise ValueError(f'invalid totals for wave {number}')
        group = [dict(name=f'w{number}-{limit}', wave=number, limit=limit, slots=slots, runs=runs)
                 for limit, slots, runs in batches(runs, draft['pilot']['max_running_jobs'])]
        if number < len(waves):
            group.append(dict(name=f'w{number}-gate', wave=number, limit=GATE_LIMIT, slots=1, runs=[]))
        assignments.append(group)
        all_reserved += reserved + (GATE_LIMIT if number < len(waves) else 0)
    if seen != expected or len(seen) != final['forecast']['remaining_runs'] or all_reserved != final['forecast']['reservation_seconds']:
        raise ValueError('wave manifests do not cover the registered cells and reservation')
    require_budget(auth['earlier_cpu_seconds'], dict(spent_seconds=0, reserved_seconds=0),
                   all_reserved, auth['approved_total_cpu_hours'])
    return draft, final, auth, configs, preset, assignments


def pinned_pilot(final, auth):
    historical = {path.parent.name: path for path in (ROOT / 'prior-attempts').glob('*/accounting.json')}
    if historical.keys() != auth['prior_accounting_sha256'].keys():
        raise ValueError('historical pilot attempts differ from the authorization')
    earlier = 0
    for name, path in historical.items():
        record = load_plan(path, auth['prior_accounting_sha256'][name])
        if record['pending'] or record['reserved_seconds']:
            raise ValueError('a historical pilot still has reserved CPU')
        earlier += record['spent_seconds']
    accounting = load_plan(ROOT / 'accounting.json', auth['pilot_accounting_sha256'])
    if (accounting['pending'] or accounting['failed'] or accounting['reserved_seconds']
            or accounting['earlier_cpu_seconds'] != earlier
            or accounting['spent_seconds'] + earlier != auth['earlier_cpu_seconds']
            or len(accounting['records']) != 182):
        raise ValueError('active pilot accounting differs from the authorization')
    pinned_binary(final)
    if digest(ROOT / 'scheduled-calibration.json') != final['schedule_sha256']:
        raise ValueError('registered schedule differs from the pilot calibration')


def pinned_binary(final):
    if read(ROOT / 'build/binary.json') != final['measurement'] or digest(BINARY) != final['measurement']['sha256']:
        raise ValueError('retained pilot binary differs from the registration')


def ledger():
    entries = [read(path) for path in sorted((GRID / 'submissions').glob('*.json'))]
    if any(type(entry['job']) is not int for entry in entries) or len({entry['job'] for entry in entries}) != len(entries):
        raise ValueError('an allocation has duplicate or unresolved submission evidence')
    return {entry['manifest']['name']: entry for entry in entries}


def accounting(entries):
    ids = ','.join(str(entry['job']) for entry in entries.values())
    raw = call(['sacct', '-X', '-P', '-j', ids, '-o',
                'JobID,JobIDRaw,State,ExitCode,CPUTimeRAW,ElapsedRaw,Start,End,NodeList,AllocCPUS']) if ids else ''
    rows = terminal_array_rows(raw) | {row['JobID']: row for row in allocation_rows(raw)}
    spent = reserved = 0
    pending, failed, records = [], [], []
    for allocation in entries.values():
        manifest = allocation['manifest']
        limit = manifest['limit']
        for index in range(len(manifest['runs']) or 1):
            selector = f"{allocation['job']}_{index}"
            row = rows.get(selector)
            if row is None:
                pending.append(selector)
                reserved += limit
                continue
            records.append(dict(row, selector=selector))
            charge = int(row['CPUTimeRAW'] or 0)
            spent += charge
            state = row['State'].split()[0].split('+')[0]
            if state not in TERMINAL:
                pending.append(selector)
                reserved += max(0, limit-charge)
            elif state != 'COMPLETED' or row['ExitCode'] != '0:0' or row['AllocCPUS'] != '1' or not 0 <= charge <= limit:
                failed.append(dict(row, selector=selector))
    return dict(spent_seconds=spent, reserved_seconds=reserved, pending=pending, failed=failed, records=records, raw=raw)


def identity(operations):
    return dict(operations=operations, authorization_sha256=digest(AUTH),
                driver_sha256=digest(DRIVER), launcher_sha256=digest(JOB))


class SlurmQueue:
    def __init__(self, plan, operations):
        self.draft, _, self.auth, _, _, self.waves = plan
        self.identity = identity(operations)
        self.specs = {spec['name']: spec for wave in self.waves for spec in wave}
        self.entries = ledger()
        for name, entry in self.entries.items():
            if name not in self.specs or entry['manifest'] != dict(self.specs[name], **self.identity):
                raise ValueError('submission ledger differs from registered assignments')
        self.wave = None

    def account_jobs(self):
        return len(call(['squeue', '--array', '-u', USER, '-h', '-o', '%i']).splitlines())

    def held(self, job):
        detail = call(['scontrol', 'show', 'job', '-o', f'{job}_0'])
        fields = dict(field.split('=', 1) for field in detail.split() if '=' in field)
        return fields.get('Priority') == '0' and fields.get('JobState') == 'PENDING'

    def release(self, job):
        call(['scontrol', 'release', str(job)])

    def launch_gate(self, dependencies):
        return self.launch(self.specs[f'w{self.wave}-gate'], dependencies, hold=True)

    def launch(self, spec, dependencies, hold):
        if (GRID / 'STOP.json').exists():
            raise ValueError('the grid has stopped')
        name = spec['name']
        manifest = dict(spec, **self.identity)
        path = GRID / 'assignments' / f'{name}.json'
        receipt = GRID / 'submissions' / path.name
        if path.exists() or receipt.exists() or spec != self.specs[name]:
            raise ValueError(f'previous or unregistered submission {name}')
        count = len(spec['runs']) or 1
        memory = self.draft['pilot']['memory_mib'] if spec['runs'] else GATE_MEMORY
        unsubmitted = sum(s['limit'] * (len(s['runs']) or 1) for n, s in self.specs.items() if n not in self.entries)
        state = accounting(self.entries)
        if state['failed']:
            raise ValueError('a previous grid allocation failed')
        bound = require_budget(self.auth['earlier_cpu_seconds'], state, unsubmitted, self.auth['approved_total_cpu_hours'])
        grant_check = grant(unsubmitted, count)
        atomic_json(path, manifest)
        args = ['sbatch', '--parsable', '--partition='+PARTITION, '--cpus-per-task=1', f'--mem={memory}M',
                f"--time={spec['limit']//60}", '--no-requeue', '--job-name=tu-share-grid-'+name,
                '--chdir='+str(REPO), '--output='+str(GRID/'logs/%A_%a.out'),
                '--error='+str(GRID/'logs/%A_%a.err'), f"--array=0-{count-1}%{spec['slots']}"]
        if dependencies:
            args.extend(['--dependency=afterok:'+':'.join(map(str, dependencies)), '--kill-on-invalid-dep=yes'])
        if hold:
            args.append('--hold')
        args.extend([str(JOB), str(DRIVER), str(path), digest(path)])
        tested = call(args[:1] + ['--test-only'] + args[1:])
        evidence = dict(manifest=manifest, job=None, command=args, tested=tested, afterok=dependencies,
                        hold=hold, committed_cpu_seconds=bound, grant=grant_check)
        atomic_json(receipt, evidence)
        response = call(args).strip()
        job = int(response.split(';')[0])
        evidence.update(job=job, response=response)
        atomic_json(receipt, evidence)
        self.entries[name] = evidence
        print(name, job, count, spec['slots'], flush=True)
        return job


def submit(operations):
    pin(operations)
    plan = settings()
    _, final, auth, _, _, waves = plan
    pinned_pilot(final, auth)
    if not GRID.exists():
        GRID.mkdir(exist_ok=False)
        for directory in ('assignments', 'submissions', 'attempts', 'logs', 'waves'):
            (GRID / directory).mkdir()
        atomic_json(GRID/'execution.json', identity(operations))
    if read(GRID/'execution.json') != identity(operations) or (GRID/'STOP.json').exists():
        raise ValueError('grid execution identity differs or has stopped')
    queue = SlurmQueue(plan, operations)
    previous = None
    for wave, specs in enumerate(waves, 1):
        path = GRID/'waves'/f'{wave}.json'
        batch_specs = [spec for spec in specs if spec['runs']]
        queue.wave = wave
        if path.exists():
            saved = read(path)
            expected = dict(arrays=[queue.entries[spec['name']]['job'] for spec in batch_specs],
                            gate=queue.entries[f'w{wave}-gate']['job'] if wave < len(waves) else None,
                            predecessor=previous)
            if saved != expected:
                raise ValueError(f'wave {wave} no longer agrees with its ledger')
            previous = saved['gate']
            continue
        if any(spec['name'] in queue.entries for spec in specs):
            raise ValueError(f'partial wave {wave} requires reconciliation')
        try:
            admitted = admit_parallel_wave(queue, batch_specs, previous, wave == len(waves))
            if admitted is None:
                print(f'Wave {wave} waiting for account slots', flush=True)
                return
            atomic_json(path, admitted)
            previous = admitted['gate']
        except BaseException as error:
            stop_phase(GRID/'STOP.json', dict(error=str(error), operation=f'submit wave {wave}'))
            raise


def worker(path, checksum):
    stop = GRID/'STOP.json'
    if stop.exists():
        raise SystemExit('grid stopped before launch')
    try:
        if path.parent != GRID/'assignments':
            raise ValueError('assignment is outside the grid')
        manifest = load_plan(path, checksum)
        pin(manifest['operations'])
        draft, final, _, configs, preset, waves = settings()
        spec, = [spec for wave in waves for spec in wave if spec['name'] == manifest['name']]
        if manifest != dict(spec, **identity(manifest['operations'])) or read(GRID/'execution.json') != identity(manifest['operations']):
            raise ValueError('node assignment differs from the plan')
        if not spec['runs']:
            verify_allocation(manifest, 1, GATE_MEMORY)
            return
        index, allocation, remaining = verify_allocation(manifest, len(spec['runs']), draft['pilot']['memory_mib'])
        pinned_binary(final)
        run = spec['runs'][index]
        attempt = GRID/'attempts'/run_key(run)
        attempt.mkdir(exist_ok=False)
        rows_path = attempt/'rows.jsonl'
        cfg = configs[run['task']]
        args = command(run, cfg, rows_path, schedule_path=SCHEDULE)
        atomic_json(attempt/'run.json', dict(run=run, allocation=allocation, command=args,
                                            job=os.environ['SLURM_JOB_ID'], manifest=manifest))
        atomic_json(attempt/'process-resources.json', process(args, attempt, remaining, stop))
        rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        if len(rows) != len(run['targets']):
            raise ValueError('measurement is missing checkpoint rows')
        schedule = read(SCHEDULE) if run['arm'] == SCHEDULED else None
        for row, point in zip(rows, run['targets']):
            validate_row(row, run, cfg, preset, final['measurement']['commit'], point, schedule)
            if row['cpu_model'] != EXPECTED_CPU:
                raise ValueError('grid node CPU differs')
        atomic_json(attempt/'training.json', [training_record(row) for row in rows])
        atomic_json(attempt/'completion.json', dict(rows_sha256=digest(rows_path), checkpoints=run['targets']))
    except BaseException as error:
        stop_phase(stop, dict(assignment=str(path), error=str(error), job=os.environ.get('SLURM_JOB_ID')))
        raise


def status():
    entries = ledger()
    state = accounting(entries)
    if state['failed'] and not (GRID/'STOP.json').exists():
        stop_phase(GRID/'STOP.json', dict(error='SLURM reported a failed allocation', first=state['failed'][0]))
    atomic_json(GRID/'accounting.json', dict(state, captured=datetime.now().astimezone().isoformat()))
    print(dict(arrays=len(entries), tasks=sum(len(entry['manifest']['runs']) for entry in entries.values()),
               pending=len(state['pending']), failed=len(state['failed']), spent_seconds=state['spent_seconds'],
               reserved_seconds=state['reserved_seconds'],
               completed=sum(row['State'] == 'COMPLETED' for row in state['records'])))


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='action', required=True)
    submit_action = actions.add_parser('submit')
    submit_action.add_argument('operations')
    actions.add_parser('status')
    worker_action = actions.add_parser('worker')
    worker_action.add_argument('assignment', type=Path)
    worker_action.add_argument('sha256')
    args = parser.parse_args()
    if args.action == 'submit':
        submit(args.operations)
    elif args.action == 'worker':
        worker(args.assignment, args.sha256)
    else:
        status()


if __name__ == '__main__':
    main()
