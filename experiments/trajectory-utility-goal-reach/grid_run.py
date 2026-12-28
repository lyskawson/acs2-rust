import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

from reach_registration import AMENDMENT, HERE, configuration, digest, read, registered
import collect
from grid_launch import allocation_fields
from grid_protocol import TERMINAL, allocation_rows, atomic_json, load_plan, require_budget, seconds, stop_phase
from grid_scope import SACCT_FIELDS
import pair_schema
from schema import per_pair_enabled
from submit import execute, shared_reservation
from validate_reach import cumulative, validate_row

PLAN_SHA = '66f54ae96a40fb7282416421d75be3671496cf51c935772b173cb7457b6c7ebf'
MEASUREMENT = '7ca347d11a3d0a4cb7ce07c0d998eb8a16f15977'
BINARY_SHA = '6dec0a04e205564bcd15c45bf1065c05e5281b4397cdee76c35d641e7b74d1c7'
GRID_DRIVER = Path(__file__).resolve()
LAUNCHER = HERE / 'grid_measure.sh'
PARTITION = 'lem-cpu-normal'
MEMORY = 2048
CPU = 'AMD EPYC 9554 64-Core Processor'
FIRST_WAVE_ARRAYS = 13
STOP_ACCOUNTING_SHA = '5b935e9bd5131ea964742e97d7b2c57a64a4487568e15a1d55f7fd6af491bfc2'


def schedule():
    plan = load_plan(HERE / 'amended-final-plan.json', PLAN_SHA)
    registration, _, configs = registered()
    if (plan['amendment_sha256'] != digest(AMENDMENT)
            or plan['draft_sha256'] != digest(HERE / 'plan.json')
            or plan['measurement']['commit'] != MEASUREMENT
            or plan['measurement']['binary_sha256'] != BINARY_SHA):
        raise ValueError('wrong registration or measurement identity')
    settings = plan['scheduler']
    if (settings['partition'], settings['cpus_per_run'], settings['memory_mib'], settings['cpu_model'],
            settings['max_running_jobs'], settings['arrays'], settings['cumulative_limit_cpu_seconds']) != (
            PARTITION, 1, MEMORY, CPU, 40, 25, 540_000):
        raise ValueError('wrong approved scheduler limits')
    arms = {arm['label']: arm for arm in registration['arms']}
    seeds = plan['forecast']['remaining_seeds']
    if seeds != list(range(43, 62)):
        raise ValueError('unregistered seeds')
    seen, grouped = set(), defaultdict(list)
    for entry in plan['forecast']['time_limits']:
        task, arm, limit = (entry[key] for key in ('task', 'arm', 'time_limit_seconds'))
        if ((task, arm) in seen or task not in configs or arm not in arms
                or type(limit) is not int or limit < 180 or limit % 60
                or entry['remaining_runs'] != len(seeds)
                or entry['reservation_seconds'] != len(seeds) * limit):
            raise ValueError('invalid registered cell or time limit')
        seen.add((task, arm))
        grouped[limit].extend(dict(task=task, arm=arms[arm], seed=seed, limit_seconds=limit) for seed in seeds)
    if seen != {(task, arm) for task in configs for arm in arms}:
        raise ValueError('registered maze/arm product differs')
    batches = []
    for limit, runs in sorted(grouped.items(), reverse=True):
        ordered = sorted(runs, key=lambda run: (run['task'], run['arm']['label'], run['seed']))
        batches.extend(ordered[index:index+40] for index in range(0, len(ordered), 40))
    reserved = sum(run['limit_seconds'] for batch in batches for run in batch)
    if (len(batches), sum(map(len, batches)), reserved) != (
            settings['arrays'], 855, settings['remaining_cpu_seconds_reserved']):
        raise ValueError('registered grid budget or dimensions differ')
    return plan, batches


def pinned(study, measurement_repo):
    git = ['/usr/bin/git', '-C', str(measurement_repo)]
    if measurement_repo != (Path.home() / 'acs2-tu').resolve():
        raise ValueError('a dedicated TU measurement clone is required')
    if execute(git + ['rev-parse', 'HEAD']).strip() != MEASUREMENT or execute(git + ['status', '--porcelain']).strip():
        raise ValueError('the TU clone must be clean and pinned to the measurement commit')
    binary = study / 'dose-control/binary/acs2-measure'
    if digest(binary) != BINARY_SHA or not os.access(binary, os.X_OK):
        raise ValueError('retained pilot binary differs')


def pilot_records(study, plan):
    sources = read(AMENDMENT)['pilot']['historical_accounting_sha256'] | {
        'dose-control/accounting.psv': plan['evidence_sha256']['dose-control/accounting.psv']}
    records = []
    for relative, checksum in sources.items():
        path = study / relative
        if digest(path) != checksum:
            raise ValueError(f'pilot accounting changed: {relative}')
        records.extend(allocation_rows(path.read_text()))
    if settled_charge(records) != plan['scheduler']['already_spent_cpu_seconds']:
        raise ValueError('prior CPU charge differs from the final plan')
    return records


def stopped_records(study):
    path = study / 'grid/accounting.psv'
    if digest(path) != STOP_ACCOUNTING_SHA or not (path.parent / 'STOP.json').is_file():
        raise ValueError('earlier grid accounting or STOP evidence differs')
    records = allocation_rows(path.read_text())
    keys = {row['JobID'] for row in records}
    if len(records) != 460 or len(keys) != 460 or {row['State'] for row in records} != {'FAILED', 'CANCELLED'}:
        raise ValueError('earlier grid lacks final accounting or has a successful run')
    if settled_charge(records) != 338:
        raise ValueError('the stopped grid charge differs')
    return records


def settled_charge(*snapshots):
    allocations = {}
    for records in snapshots:
        for row in records:
            state = row['State'].split()[0].split('+')[0]
            charge = int(row['CPUTimeRAW'])
            job = row['JobIDRaw']
            if state not in TERMINAL or charge < 0 or not job:
                raise ValueError('accounting contains an invalid settled allocation')
            if charge == 0:
                continue
            entry = (row['JobID'], state, row['ExitCode'], charge)
            if allocations.setdefault(job, entry) != entry:
                raise ValueError(f'conflicting settled allocation {job}')
    return sum(entry[-1] for entry in allocations.values())


def record_accounting(ids):
    if not ids:
        return None, []
    raw = execute(['sacct', '-X', '--array', '-P', '-j', ','.join(map(str, ids)), '--format=' + SACCT_FIELDS])
    return raw, allocation_rows(raw)


def wave_one_finished(root, batches):
    submissions = [read(root / 'submissions' / f'{number:02}.json') for number in range(1, FIRST_WAVE_ARRAYS + 1)]
    ids = [row['array_id'] for row in submissions]
    if len(set(ids)) != len(ids) or not all(type(job) is int for job in ids):
        raise ValueError('first admission wave is incomplete')
    raw, records = record_accounting(ids)
    expected = {f'{job}_{slot}': run['limit_seconds']
                for job, batch in zip(ids, batches[:FIRST_WAVE_ARRAYS]) for slot, run in enumerate(batch)}
    if len(records) != len(expected) or {row['JobID'] for row in records} != expected.keys():
        raise ValueError('first-wave accounting is incomplete')
    for row in records:
        if ((row['State'], row['ExitCode'], row['AllocCPUS']) != ('COMPLETED', '0:0', '1')
                or not 0 < int(row['CPUTimeRAW']) <= expected[row['JobID']]):
            raise ValueError('first wave has not completed within its authorized limits')
    (root / 'wave-one-accounting.psv').write_text(raw)
    return ids[-1], records


def grant(reserve, new_jobs):
    used = int(execute(['sshare', '-U', '-u', 'alelys2099', '-o', 'RawUsage', '-n']).strip())
    qos = execute(['sacctmgr', '-nP', 'show', 'qos', 'hpc-alelys2099-1784823245',
                   'format=Name,GrpTRESMins']).strip()
    cap = int(qos.split('|')[1].split('cpu=')[1].split(',')[0]) * 60
    queue = execute(['squeue', '--array', '-u', 'alelys2099', '-h', '-o', '%i|%j|%t|%L|%C'])
    queued = shared_reservation(queue)
    association = execute(['sacctmgr', '-nP', 'show', 'assoc', 'user=alelys2099',
                           'format=Cluster,Account,User,MaxSubmitJobs'])
    quota, = [int(line.split('|')[3]) for line in association.splitlines()
              if line.split('|')[:3] == ['bem2', 'hpc-alelys2099-1784823245', 'alelys2099']]
    jobs_queued = len(queue.splitlines())
    if jobs_queued + new_jobs > quota:
        raise ValueError(f'submission quota: {jobs_queued} queued plus {new_jobs} new exceeds {quota}')
    if used + queued + reserve > cap:
        raise ValueError('grant cannot cover the existing queue and all unsubmitted allocations')
    return dict(used_cpu_seconds=used, queue=queue, queue_reserved_cpu_seconds=queued,
                unsubmitted_cpu_seconds=reserve, grant_limit_cpu_seconds=cap,
                submitted_jobs_limit=quota, queued_jobs=jobs_queued, new_jobs=new_jobs)


def operations_identity():
    return {name: digest(HERE / name) for name in ('grid_run.py', 'job.sh', 'grid_measure.sh', 'amended-final-plan.json')}


def submit(study, measurement_repo, wave_number):
    root = study / 'grid-restart'
    plan, batches = schedule()
    pinned(study, measurement_repo)
    pilots, stopped = pilot_records(study, plan), stopped_records(study)
    pilot, earlier_stop = settled_charge(pilots), settled_charge(stopped)
    spent = settled_charge(pilots, stopped)
    limit = plan['scheduler']['cumulative_limit_cpu_seconds']
    operations = operations_identity()
    first_count = sum(len(batch) for batch in batches[:FIRST_WAVE_ARRAYS])
    second_count = sum(len(batch) for batch in batches[FIRST_WAVE_ARRAYS:])
    if (first_count, second_count) != (420, 435):
        raise ValueError('submission batching differs')
    if wave_number == '1':
        first, last, previous, settled = 1, FIRST_WAVE_ARRAYS, None, []
    elif wave_number == '2':
        if (root / 'STOP.json').exists():
            raise ValueError('retry stopped')
        existing = list((root / 'submissions').glob('*.json'))
        authority = read(root / 'authorization.json')
        if (len(existing) != FIRST_WAVE_ARRAYS or authority['operations_sha256'] != operations
                or authority['earlier_spent_cpu_seconds'] != spent):
            raise ValueError('existing first wave or authorization differs')
        previous, settled = wave_one_finished(root, batches)
        first, last = FIRST_WAVE_ARRAYS + 1, len(batches)
    else:
        raise ValueError('unknown admission wave')
    remaining = sum(run['limit_seconds'] for batch in batches[first-1:] for run in batch)
    bound = require_budget(settled_charge(pilots, stopped, settled), dict(spent_seconds=0, reserved_seconds=0),
                           remaining, limit / 3600)
    first_grant = grant(remaining, sum(len(batch) for batch in batches[first-1:last]))
    if wave_number == '1':
        if bound != plan['scheduler']['minimum_combined_cpu_seconds'] + earlier_stop:
            raise ValueError('approved commitment differs')
        root.mkdir(exist_ok=False)
        for name in ('assignments', 'submissions', 'attempts', 'logs'):
            (root / name).mkdir()
        atomic_json(root / 'authorization.json', dict(plan_sha256=PLAN_SHA, measurement_commit=MEASUREMENT,
            binary_sha256=BINARY_SHA, approval='User approved a repeat in two submission waves',
            wave_sizes=[first_count, second_count], pilot_cpu_seconds=pilot,
            stopped_grid_cpu_seconds=earlier_stop, stopped_accounting_sha256=STOP_ACCOUNTING_SHA,
            earlier_spent_cpu_seconds=spent, max_cumulative_cpu_seconds=limit,
            initial_commitment_cpu_seconds=bound, operations_sha256=operations, grant=first_grant))
    try:
        for number in range(first, last+1):
            runs = batches[number-1]
            _, current_batches = schedule()
            if current_batches[number - 1] != runs or operations_identity() != operations:
                raise ValueError('schedule or operations changed during submission')
            if (root / 'STOP.json').exists():
                raise RuntimeError('array chain stopped during submission')
            path = root / 'assignments' / f'{number:02}.json'
            wall = runs[0]['limit_seconds']
            atomic_json(path, dict(batch=number, plan_sha256=PLAN_SHA, operations_sha256=operations, runs=runs))
            command = array_command(study, measurement_repo, path, number, runs, previous)
            evidence = dict(command=command, plan_sha256=PLAN_SHA, limit_seconds=wall, runs=len(runs),
                            dependency=previous, array_id=None, wave=int(wave_number),
                            grant=grant(remaining, len(runs)), commitment_cpu_seconds=bound)
            record = root / 'submissions' / path.name
            atomic_json(record, evidence)
            try:
                evidence['test_only'] = execute(command[:1] + ['--test-only'] + command[1:])
                atomic_json(record, evidence)
                response = execute(command).strip()
            except subprocess.CalledProcessError as error:
                atomic_json(record, dict(evidence, error_output=error.output, return_code=error.returncode))
                raise
            previous = int(response.split(';')[0])
            atomic_json(record, dict(evidence, array_id=previous, response=response))
            print(number, previous, len(runs), wall, flush=True)
            remaining -= wall * len(runs)
    except BaseException as error:
        stop_phase(root / 'STOP.json', dict(kind='submission', error=str(error), output=getattr(error, 'output', None)))
        raise


def allocation(array, index, job):
    for attempt in range(3):
        try:
            details = execute(['scontrol', 'show', 'job', '-o', f'{array}_{index}'])
            return details, allocation_fields(details, job, array, index)
        except subprocess.CalledProcessError as error:
            if 'Socket timed out' not in error.output or attempt == 2:
                raise
            time.sleep(2 ** attempt)


def worker(study, measurement_repo, path, sha):
    root = study / 'grid-restart'
    stop = root / 'STOP.json'
    if stop.exists():
        raise RuntimeError('grid stopped')
    try:
        if path.parent != root / 'assignments':
            raise ValueError('assignment is outside the grid scope')
        pinned(study, measurement_repo)
        _, batches = schedule()
        assignment = load_plan(path, sha)
        number = assignment['batch']
        if (not 1 <= number <= len(batches) or path.name != f'{number:02}.json'
                or assignment['runs'] != batches[number-1] or assignment['plan_sha256'] != PLAN_SHA
                or assignment['operations_sha256'] != operations_identity()):
            raise ValueError('unregistered array assignment')
        array, index, job = (os.environ[key] for key in ('SLURM_ARRAY_JOB_ID', 'SLURM_ARRAY_TASK_ID', 'SLURM_JOB_ID'))
        run = assignment['runs'][int(index)]
        details, fields = allocation(array, index, job)
        limit = run['limit_seconds']
        timeout = int(limit - seconds(fields['RunTime']) - 30)
        if (fields['Partition'] != PARTITION or fields['NumCPUs'] != '1'
                or seconds(fields['TimeLimit']) != limit or timeout < 60
                or os.environ['SLURM_JOB_PARTITION'] != PARTITION
                or os.environ.get('SLURM_MEM_PER_NODE') != str(MEMORY)):
            raise ValueError('node allocation differs from the registered limits')
        task, arm, seed = (run[key] for key in ('task', 'arm', 'seed'))
        directory = root / 'attempts' / f"{task}_{arm['label']}_s{seed}"
        directory.mkdir(exist_ok=False)
        atomic_json(directory / 'allocation-start.json', dict(fields=fields, response=details))
        cfg = configuration(run)
        manifest = directory / 'manifest.json'
        atomic_json(manifest, dict(configuration=cfg, agent=arm['agent'], seed=seed, measurement_commit=MEASUREMENT,
                    actual_binary=str(study / 'dose-control/binary/acs2-measure'), actual_binary_sha256=BINARY_SHA,
                    expected_binary_sha256=digest(LAUNCHER),
                    expected_cpu_model=CPU, expected_preset=registered()[1], allocation_limit_seconds=limit,
                    process_timeout_seconds=timeout, first_row_timeout_seconds=60, stop_path=str(stop)))
        subprocess.run([sys.executable, '-B', str(GRID_DRIVER), '--runs', str(study),
                        'collect', str(manifest), str(directory)], check=True)
        rows, incomplete = collect.complete_rows(directory / f"{cfg['id']}_{arm['agent']}_s{seed}" / 'rows.jsonl')
        if incomplete or [row['nominal_step'] for row in rows] != cfg['targets']:
            raise ValueError('missing or duplicate registered checkpoints')
        cumulative(rows)
    except BaseException as error:
        stop_phase(stop, dict(kind='allocation', assignment=str(path), error=str(error), job=os.environ.get('SLURM_JOB_ID')))
        raise


def collect_run(manifest, attempt):
    data = read(manifest)
    cfg = data['configuration']['trajectory_utility']
    os.environ['ACS2_GOAL_REACH_BINARY'] = data['actual_binary']
    os.environ.pop('ACS2_TU_DOSE_FALLBACK', None)
    if 'dose_fallback_probability' in cfg:
        os.environ['ACS2_TU_DOSE_FALLBACK'] = repr(cfg['dose_fallback_probability'])
    pair_schema.enabled = per_pair_enabled
    collect.validate_row = validate_row
    collect.run(argparse.Namespace(manifest=manifest, binary=str(LAUNCHER), commit=MEASUREMENT,
                                   output=attempt, index=0, sample_interval=0.2))


def status(study):
    root = study / 'grid-restart'
    plan, batches = schedule()
    submissions = [read(path) for path in sorted((root / 'submissions').glob('*.json'))]
    ids = [entry['array_id'] for entry in submissions if entry['array_id'] is not None]
    accounting, found = record_accounting(ids)
    expected = {f"{entry['array_id']}_{index}": run['limit_seconds']
                for entry, batch in zip(submissions, batches) if entry['array_id'] is not None
                for index, run in enumerate(batch)}
    if len({row['JobID'] for row in found}) != len(found) or any(row['JobID'] not in expected for row in found):
        raise ValueError('scheduler returned duplicated or unregistered job records')
    states = defaultdict(int)
    settled = []
    reserved = plan['scheduler']['remaining_cpu_seconds_reserved']
    for row in found:
        key = row['JobID']
        state = row['State'].split()[0].split('+')[0]
        charge = int(row['CPUTimeRAW'])
        states[state] += 1
        if state in TERMINAL:
            settled.append(row)
            reserved -= expected[key]
            if state != 'COMPLETED' or row['ExitCode'] != '0:0' or charge > expected[key]:
                stop_phase(root / 'STOP.json', dict(kind='accounting', job=key, row=row, limit_seconds=expected[key]))
    pilots, stopped = pilot_records(study, plan), stopped_records(study)
    if settled_charge(pilots, stopped) != read(root / 'authorization.json')['earlier_spent_cpu_seconds']:
        raise ValueError('prior accounting differs from the submission ledger')
    settled_spent = settled_charge(settled)
    commitment = settled_charge(pilots, stopped, settled) + reserved
    print(dict(arrays_submitted=sum(entry['array_id'] is not None for entry in submissions),
               states=dict(states), settled_spent_seconds=settled_spent, reserved_seconds=reserved,
               wave_one_ready_for_admission=len(ids) == FIRST_WAVE_ARRAYS and states.get('COMPLETED') == 420,
               cumulative_commitment_seconds=commitment, stop=(root / 'STOP.json').exists()), flush=True)
    if commitment > plan['scheduler']['cumulative_limit_cpu_seconds']:
        stop_phase(root / 'STOP.json', dict(kind='budget', commitment_cpu_seconds=commitment))
    if ((len(expected) == 855 and states.get('COMPLETED') == 855) or (root / 'STOP.json').exists()) and accounting:
        (root / 'accounting.psv').write_text(accounting)
    if (root / 'STOP.json').exists():
        print((root / 'STOP.json').read_text(), flush=True)


def array_command(study, measurement_repo, assignment, number, runs, previous):
    root = study / 'grid-restart'
    minutes = runs[0]['limit_seconds'] // 60
    command = ['sbatch', '--parsable', f'--partition={PARTITION}', '--cpus-per-task=1',
               f'--mem={MEMORY}M', f'--time={minutes}', '--no-requeue', '--kill-on-invalid-dep=yes',
               f'--array=0-{len(runs)-1}%{len(runs)}', f'--job-name=tu-reach-restart-{number:02}',
               '--output=' + str(root / 'logs/%A_%a.out'), '--error=' + str(root / 'logs/%A_%a.err')]
    if previous is not None:
        command.append(f'--dependency=afterok:{previous}')
    return command + [str(HERE / 'job.sh'), str(GRID_DRIVER), '--runs', str(study),
                      '--measurement-repo', str(measurement_repo), 'worker', str(assignment), digest(assignment)]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--measurement-repo', type=Path, default=Path.home() / 'acs2-tu')
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('check')
    actions.add_parser('status')
    actions.add_parser('submit').add_argument('wave', choices=('1', '2'))
    worker_args = actions.add_parser('worker')
    worker_args.add_argument('assignment', type=Path)
    worker_args.add_argument('sha256')
    collect_args = actions.add_parser('collect')
    collect_args.add_argument('manifest', type=Path)
    collect_args.add_argument('attempt', type=Path)
    args = parser.parse_args(argv)
    study = args.runs.resolve()
    repo = args.measurement_repo.resolve()
    if args.action == 'check':
        plan, batches = schedule()
        print(dict(arrays=len(batches), runs=sum(map(len, batches)),
                   previous_spent=settled_charge(pilot_records(study, plan), stopped_records(study)),
                   binary_sha256=digest(study / 'dose-control/binary/acs2-measure'),
                   reservation=plan['scheduler']['remaining_cpu_seconds_reserved']))
    elif args.action == 'submit':
        submit(study, repo, args.wave)
    elif args.action == 'worker':
        worker(study, repo, args.assignment, args.sha256)
    elif args.action == 'collect':
        collect_run(args.manifest, args.attempt)
    else:
        status(study)


if __name__ == '__main__':
    main()
