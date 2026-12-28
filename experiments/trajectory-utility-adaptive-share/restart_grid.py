"""Reproduce the stopped-grid evidence and drive the authorized Slurm restart."""
import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
from datetime import datetime
from functools import partial
import json
import os
from pathlib import Path
import tempfile

import grid_run as grid
import pilot
from grid_identity import field_bits
from grid_protocol import atomic_json, require_budget, stop_phase
from study import STUDY, digest, read, run_key

BASE_SETTINGS = grid.settings
BASE_ACCOUNTING = grid.accounting
BASE_PILOT = grid.pinned_pilot
CPU_HOURS = 1500
WAVE_COUNTS = (93, 238, 238, 238)


def cell(row):
    return row['task'], row['arm'], row['seed']


def allocation_charges(*snapshots):
    """Count each charged allocation once. Compressed zero-charge slots add nothing."""
    charges = {}
    for rows in snapshots:
        for row in rows:
            job = str(row['JobIDRaw'])
            seconds = int(row['CPUTimeRAW'] or 0)
            if seconds < 0:
                raise ValueError(f'negative CPU charge for JobIDRaw {job}')
            if seconds and charges.setdefault(job, seconds) != seconds:
                raise ValueError(f'conflicting CPU charges for JobIDRaw {job}')
    return charges


def pilot_records(runs):
    snapshots = sorted((runs / 'prior-attempts').glob('*/accounting.json'))
    return [row for path in [*snapshots, runs / 'accounting.json'] for row in read(path)['records']]


def check_charges(runs, approval, restart=()):
    pilot_rows = pilot_records(runs)
    accepted = allocation_charges(pilot_rows)
    stopped = allocation_charges(approval['prior'].values())
    if (sum(accepted.values()) != approval['pilot_cpu_seconds']
            or sum(stopped.values()) != approval['first_grid_cpu_seconds']):
        raise ValueError('authorization contains conflicting historical charges')
    return allocation_charges(pilot_rows, approval['prior'].values(), restart)


def projection(row):
    volatile = {'host', 'cpu_model', 'wall_seconds_train', 'wall_seconds_eval', 'wall_seconds_total'}
    row = {key: value for key, value in row.items() if key not in volatile}
    utility = row['trajectory_utility']
    cost = {key: value for key, value in utility['cost'].items() if not key.endswith('cpu_seconds')}
    row['trajectory_utility'] = dict(utility, cost=cost)
    caps = row['test_caps']
    extended = {key: value for key, value in caps['extended'].items() if key != 'cumulative_cpu_seconds'}
    row['test_caps'] = dict(caps, extended=extended)
    return {key: json.dumps(field_bits(value), sort_keys=True, separators=(',', ':'))
            for key, value in row.items()}


def prefix_evidence(run, old, new):
    source = old / 'rows.jsonl'
    payload = source.read_bytes() if source.is_file() else b''
    prefix = []
    partial = 0
    for line in payload.splitlines(keepends=True):
        try:
            prefix.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if line.endswith(b'\n'):
                raise
            partial = len(line)
    with (new / 'rows.jsonl').open() as stream:
        for index, row in enumerate(prefix):
            point = row['nominal_step']
            if index >= len(run['targets']) or point != run['targets'][index]:
                raise ValueError(f'prefix checkpoint differs for {run_key(run)}')
            line = next(stream, None)
            if line is None:
                raise ValueError(f'missing pre-STOP row for {run_key(run)} at {point}')
            left, right = projection(row), projection(json.loads(line))
            if left != right:
                fields = sorted(key for key in left.keys() | right.keys() if left.get(key) != right.get(key))
                raise ValueError(f'pre-STOP row differs for {run_key(run)} at {point}: {fields}')
    return dict(rows=len(prefix), fragment_bytes=partial, old_sha256=digest(source) if source.is_file() else None)


def verify_restarts(runs, approval):
    failed = {cell(row) for row in approval['prior'].values() if row['State'] == 'FAILED' and row['task']}
    restart = runs / 'stage2-restart'
    stopped = runs / 'stage2-grid'
    checks = {}
    for receipt in sorted((restart / 'submissions').glob('*.json')):
        for run in read(receipt)['manifest']['runs']:
            key = cell(run)
            if key not in failed:
                continue
            if key in checks:
                raise ValueError(f'duplicate restarted prefix for {run_key(run)}')
            name = run_key(run)
            target = restart / 'attempts' / name
            result = prefix_evidence(run, stopped / 'attempts' / name, target)
            if result != read(target / 'prefix-verification.json') or result['fragment_bytes']:
                raise ValueError(f'prefix receipt or completeness differs for {name}')
            checks[key] = result
    if checks.keys() != failed:
        raise ValueError('pre-STOP identity coverage is incomplete')
    return checks


def restart_waves(original, approval, concurrency):
    keep = {cell(row) for row in approval['retained']}
    first = {cell(run) for spec in original[0] for run in spec['runs']}
    old_runs = {cell(row): row['State'] for row in approval['prior'].values() if row['task'] is not None}
    retained_count = len(first) - WAVE_COUNTS[0]
    if len(keep) != retained_count or keep != {key for key, state in old_runs.items() if state == 'COMPLETED'} or not keep <= first:
        raise ValueError('unexpected retained wave-1 measurements')
    if Counter(old_runs.values()) != dict(COMPLETED=retained_count, FAILED=WAVE_COUNTS[0], CANCELLED=WAVE_COUNTS[1]):
        raise ValueError('unexpected terminal state counts for the stopped waves')
    waves = []
    for number, group in enumerate(original, 1):
        runs = [run for spec in group for run in spec['runs'] if cell(run) not in keep]
        wave = [dict(name=f'w{number}-{limit}', wave=number, limit=limit, slots=slots, runs=batch)
                for limit, slots, batch in pilot.batches(runs, concurrency)]
        if number < len(original):
            wave.append(next(spec for spec in group if not spec['runs']))
        waves.append(wave)
    if tuple(sum(len(spec['runs']) for spec in wave) for wave in waves) != WAVE_COUNTS:
        raise ValueError('restart cells do not cover the authorized remainder')
    return waves


def verify_stopped_accounting(state, approval):
    observed = {row['selector']: row for row in state['records']}
    prior = approval['prior']
    if (state['pending'] or state['reserved_seconds'] or observed.keys() != prior.keys()
            or sum(allocation_charges(observed.values()).values()) != approval['first_grid_cpu_seconds']):
        raise ValueError('sacct differs from the settled STOP accounting')
    for selector, old in prior.items():
        row = observed[selector]
        if any(row[key] != old[key] for key in ('State', 'ExitCode', 'CPUTimeRAW')):
            raise ValueError(f'changed terminal accounting for {selector}')
        if int(row['CPUTimeRAW']) and row['JobIDRaw'] != old['JobIDRaw']:
            raise ValueError(f'changed charged allocation ID for {selector}')


def verify_retained(root, retained):
    if not (root / 'STOP.json').is_file():
        raise ValueError('the previous STOP marker is absent')
    for row in retained:
        attempt = root / row['attempt']
        if (read(attempt / 'completion.json')['rows_sha256'] != row['rows_sha256']
                or digest(attempt / 'rows.jsonl') != row['rows_sha256']):
            raise ValueError(f'frozen retained measurements changed: {attempt.name}')


class RestartQueue(grid.SlurmQueue):
    def __init__(self, driver, plan, commit):
        self.driver = driver
        super().__init__(plan, commit)

    def launch(self, spec, dependencies, hold):
        snapshot = self.driver.output / 'waves' / f"{spec['wave']}-disk.json"
        if not snapshot.exists():
            atomic_json(snapshot, dict(captured=datetime.now().astimezone().isoformat(),
                home_quota=grid.call(['quota', '-s']), home_df=grid.call(['df', '-h', str(Path.home())]),
                project_quota=grid.call(['lfs', 'quota', '-p', self.driver.project_id, str(self.driver.quota_mount)])))
        return super().launch(spec, dependencies, hold)

    def release(self, job):
        successor = [spec for spec in self.waves[self.wave - 1] if spec['runs']]
        if not all(self.entries.get(spec['name'], {}).get('afterok') == [job]
                   and self.entries[spec['name']].get('job') is not None for spec in successor):
            raise ValueError('cannot release a gate before all successor arrays have their afterok link')
        super().release(job)


@contextmanager
def overrides(objects):
    with ExitStack() as stack:
        for obj, values in objects:
            for name, value in values.items():
                stack.callback(setattr, obj, name, getattr(obj, name))
                setattr(obj, name, value)
        yield


class Restart:
    def __init__(self, args):
        self.runs = args.runs.absolute()
        self.output = args.output.absolute()
        self.work_dir = args.work_dir.resolve()
        self.clone = args.clone.resolve()
        self.authorization = args.authorization.absolute()
        self.storage_root = args.storage_root.resolve()
        self.project_id = args.project_id
        self.quota_mount = args.quota_mount
        self.user = args.user
        self.qos = args.qos
        self.approval = read(self.authorization)

    def settings(self):
        draft, final, auth, configs, preset, original = BASE_SETTINGS()
        approved = self.approval
        if (approved['study'] != STUDY or approved['final_plan_sha256'] != digest(grid.FINAL)
                or approved['schedule_sha256'] != digest(grid.SCHEDULE) or approved['maximum_cpu_hours'] != CPU_HOURS
                or approved['pilot_cpu_seconds'] != auth['earlier_cpu_seconds']):
            raise ValueError('restart authorization differs from the frozen registration')
        waves = restart_waves(original, approved, draft['pilot']['max_running_jobs'])
        self.historical = check_charges(self.runs, approved)
        spent = sum(self.historical.values())
        reserved = sum(spec['limit'] * (len(spec['runs']) or 1) for wave in waves for spec in wave)
        require_budget(spent, dict(spent_seconds=0, reserved_seconds=0), reserved, CPU_HOURS)
        return draft, final, dict(auth, approved_total_cpu_hours=CPU_HOURS, earlier_cpu_seconds=spent), configs, preset, waves

    def accounting(self, entries):
        state = BASE_ACCOUNTING(entries)
        combined = allocation_charges(
            ({'JobIDRaw': job, 'CPUTimeRAW': seconds} for job, seconds in self.historical.items()),
            state['records'])
        return dict(state, spent_seconds=sum(combined.values()) - sum(self.historical.values()))

    def verify_old(self, final, _):
        BASE_PILOT(final, BASE_SETTINGS()[2])
        root = self.runs / 'stage2-grid'
        entries = {path.stem: read(path) for path in (root / 'submissions').glob('*.json')}
        verify_stopped_accounting(BASE_ACCOUNTING(entries), self.approval)
        verify_retained(root, self.approval['retained'])

    def identity(self, commit):
        return dict(operations=commit, authorization_sha256=digest(self.authorization),
                    driver_sha256=digest(Path(__file__)), launcher_sha256=digest(grid.JOB))

    @contextmanager
    def configured(self):
        if self.runs.resolve().parent != self.storage_root or not self.runs.is_dir():
            raise ValueError('TU storage is not the authorized storage root')
        if self.work_dir.parent != self.runs.resolve() or self.output.resolve().parent != self.runs.resolve():
            raise ValueError('restart work and output directories must be inside the study')
        with overrides([
            (grid, dict(GRID=self.output, DRIVER=Path(__file__).resolve(), identity=self.identity, REPO=self.work_dir,
                        ROOT=self.runs, BINARY=self.runs / 'build/acs2-measure', USER=self.user, settings=self.settings,
                        accounting=self.accounting, pinned_pilot=self.verify_old,
                        SlurmQueue=partial(RestartQueue, self))),
            (pilot, dict(BINARY=self.runs / 'build/acs2-measure', USER=self.user, QOS=self.qos, CLONE=self.clone)),
        ]):
            yield

    def worker(self, assignment, checksum):
        stop = self.output / 'STOP.json'
        try:
            if stop.exists():
                raise SystemExit('restart stopped before launch')
            root = self.output / 'environment'
            root.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root, prefix=os.environ['SLURM_JOB_ID'] + '-') as tmp:
                os.environ.update(TMPDIR=tmp, XDG_CACHE_HOME=tmp, GIT_OPTIONAL_LOCKS='0')
                grid.worker(assignment, checksum)
                spec = read(assignment)
                if spec['runs']:
                    run = spec['runs'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
                    failed = {cell(row) for row in self.approval['prior'].values()
                              if row['State'] == 'FAILED' and row['task']}
                    if cell(run) in failed:
                        target = self.output / 'attempts' / run_key(run)
                        old = self.runs / 'stage2-grid' / 'attempts' / run_key(run)
                        atomic_json(target / 'prefix-verification.json', prefix_evidence(run, old, target))
        except Exception as error:
            if not stop.exists():
                stop_phase(stop, dict(error=str(error), assignment=str(assignment), job=os.environ.get('SLURM_JOB_ID')))
            raise


LIVE_OPTIONS = dict(output=Path, work_dir=Path, storage_root=Path, clone=Path,
                    project_id=str, quota_mount=Path, user=str, qos=str)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = dict(runs=Path, authorization=Path, **LIVE_OPTIONS)
    for name, kind in options.items():
        parser.add_argument('--' + name.replace('_', '-'), type=kind, default=os.environ.get('TU_RESTART_' + name.upper()))
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('verify', 'submit', 'status'):
        actions.add_parser(action)
    worker = actions.add_parser('worker')
    worker.add_argument('assignment', type=Path)
    worker.add_argument('checksum')
    args = parser.parse_args()
    if args.runs is None:
        parser.error('--runs is required')
    if args.authorization is None:
        args.authorization = args.runs / 'restart-operations/restart-authorization.json'
    if args.action == 'verify':
        approval = read(args.authorization)
        checks = verify_restarts(args.runs, approval)
        rows = read(args.runs / 'stage2-restart/accounting.json')['records']
        print(json.dumps(dict(prefixes=len(checks), rows=sum(r['rows'] for r in checks.values()),
                              cpu_seconds=sum(check_charges(args.runs, approval, rows).values()))))
        return
    for name in LIVE_OPTIONS:
        if getattr(args, name) is None:
            parser.error('--' + name.replace('_', '-') + ' is required for Slurm actions')
    for name in options:
        value = getattr(args, name)
        os.environ['TU_RESTART_' + name.upper()] = str(value.absolute() if isinstance(value, Path) else value)
    os.environ['SQUEUE_ALL'] = '1'
    driver = Restart(args)
    with driver.configured():
        if args.action == 'submit':
            grid.submit(driver.approval['gate_commit'])
        elif args.action == 'status':
            driver.settings()
            grid.status()
        else:
            driver.worker(args.assignment, args.checksum)


if __name__ == '__main__':
    main()
