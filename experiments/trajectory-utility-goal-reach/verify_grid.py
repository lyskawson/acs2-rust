import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from grid_run import (BINARY_SHA, MEASUREMENT, PARTITION, PLAN_SHA, allocation_rows, atomic_json,
                      configuration, digest, pilot_records, read, registered, schedule, settled_charge,
                      stopped_records)
from reach_registration import REPO
from agent_names import canonical_row
from grid_identity import OMIT, field_bits
from receive_grid import artifact_digest, open_artifact

PAIR_PLAN_PATH = REPO / 'experiments/trajectory-utility-pair-decisions/plan.json'
E1 = 'acs2er_episodic_per_goal_reward'
S1 = 'acs2her_shortened_per_goal_reward'
RANDOM = 'acs2tuher_random_goal_p3of4'

def archives(archive_root):
    registration, _, configs = registered()
    if digest(PAIR_PLAN_PATH) != registration['sources_sha256']['trajectory-utility-pair-decisions/plan.json']:
        raise ValueError('pinned pair decision registration changed')
    references = {}
    for task, arm, seed, folder, path, checksum, kind in read(PAIR_PLAN_PATH)['inputs']:
        if task not in configs or arm not in (E1, S1, RANDOM) or arm == E1 and seed > 46:
            continue
        key = task, arm, seed
        if key in references:
            raise ValueError('duplicate archive identity')
        references[key] = dict(path=archive_root / folder / path, sha256=checksum)
    expected = {(task, arm, seed) for task in configs for arm in (E1, S1, RANDOM)
                for seed in (range(42, 47) if arm == E1 else registration['seeds'])}
    if references.keys() != expected:
        raise ValueError('archive scope differs')
    return references


def rows(path, checksum):
    with open_artifact(path) as stream:
        data = stream.read()
    if sha256(data).hexdigest() != checksum or not data.endswith(b'\n'):
        raise ValueError(f'invalid row artifact: {path}')
    return [json.loads(line) for line in data.splitlines()]


def project(current, archived):
    filtered = {key: value for key, value in current.items() if key not in OMIT | {'goal_reach'}}
    blocks = {}
    for name, block in filtered['evaluation_blocks'].items():
        blocks[name] = dict(block, starts=None) if archived['evaluation_blocks'][name]['starts'] is None else block
    filtered['evaluation_blocks'] = blocks
    utility = filtered.get('trajectory_utility')
    if utility is not None:
        filtered['trajectory_utility'] = dict(utility, cost={
            key: value for key, value in utility['cost'].items() if not key.endswith('cpu_seconds')})
    if 'test_caps' in archived:
        caps = filtered['test_caps']
        extended = {key: value for key, value in caps['extended'].items() if key != 'cumulative_cpu_seconds'}
        if archived['test_caps']['extended']['starts'] is None:
            extended['starts'] = None
        filtered['test_caps'] = dict(caps, extended=extended)
    else:
        filtered.pop('test_caps', None)
    return field_bits(canonical_row(filtered))


def check_bits(current, archived, name):
    if len(current) != len(archived):
        raise ValueError(f'row count differs: {name}')
    pairs = 0
    for new, old in zip(current, archived):
        point = old['nominal_step']
        block_pairs = [(key, new['evaluation_blocks'].get(key), block)
                       for key, block in old['evaluation_blocks'].items()]
        if 'test_caps' in old:
            block_pairs.append(('extended', new.get('test_caps', {}).get('extended'), old['test_caps']['extended']))
        for key, current_block, old_block in block_pairs:
            expected = old_block['starts']
            if expected is not None and len((current_block or {}).get('starts') or ()) < len(expected):
                raise ValueError(f'archive identity differs at {name} checkpoint {point}: missing per-pair record in {key}')
        left, right = project(new, old), project(old, old)
        binary = lambda data: json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)
        different = [key for key in sorted(left.keys() | right.keys())
                     if key not in left or key not in right or binary(left[key]) != binary(right[key])]
        if different:
            raise ValueError(f'archive identity differs at {name} checkpoint {old["nominal_step"]}: {different}')
        pairs += sum(len(block['starts'] or ()) for block in old['evaluation_blocks'].values())
        if 'test_caps' in old:
            pairs += len(old['test_caps']['extended']['starts'] or ())
    return pairs


def actual_allocations(root, plan, batches, stopped, recorded_operations):
    authority = read(root / 'authorization.json')
    initial_bound = plan['scheduler']['minimum_combined_cpu_seconds'] + stopped
    first_wave_only = sum(run['limit_seconds'] for batch in batches[:13] for run in batch)
    wave_one = root / 'wave-one-accounting.psv'
    wave_one_rows = allocation_rows(wave_one.read_text())
    expected_wave_two_bound = initial_bound - first_wave_only + settled_charge(wave_one_rows)
    release_path = root / 'wave-two-release.json'
    release = read(release_path)
    fields = ('JobIDRaw', 'State', 'ExitCode', 'End')
    predecessor_path = root / release['predecessor_file']
    with predecessor_path.open() as stream:
        predecessor_rows = list(csv.DictReader(stream, delimiter='|'))
    expected_rows = [{field: row[field] for field in fields} for row in wave_one_rows]
    if ((release['completed_tasks'], release['state'], release['exit_code'], release['timeouts'],
         release['first_wave_two_batch'], release['scheduler_dependency_for_first_batch'],
         release['cumulative_commitment_cpu_seconds'], release['predecessor_fields']) !=
            (420, 'COMPLETED', '0:0', 0, 14, None, expected_wave_two_bound, list(fields))
            or release['accounting_sha256'] != digest(wave_one)
            or release['predecessor_sha256'] != digest(predecessor_path)
            or predecessor_rows != expected_rows):
        raise ValueError('the approved wave-two release evidence differs')
    operations = {name: digest(recorded_operations / name) for name in
                  ('grid_run.py', 'job.sh', 'measure.sh', 'amended-final-plan.json')}
    if (authority['initial_commitment_cpu_seconds'] != initial_bound
            or authority['plan_sha256'] != PLAN_SHA or authority['operations_sha256'] != operations
            or authority['binary_sha256'] != BINARY_SHA or authority['measurement_commit'] != MEASUREMENT):
        raise ValueError('submission provenance changed')
    with open_artifact(root / 'accounting.psv') as stream:
        accounting = allocation_rows(stream.read().decode())
    expected = {}
    previous = None
    for number, batch in enumerate(batches, 1):
        name = f'{number:02}.json'
        assignment = read(root / 'assignments' / name)
        launch = read(root / 'submissions' / name)
        array = launch['array_id']
        expected_dependency = previous
        if number == 14:
            if ((previous, launch.get('verified_predecessor'), launch.get('predecessor_release_sha256')) !=
                    (release['previous_array_id'], release['previous_array_id'], digest(release_path))
                    or any(argument.startswith('--dependency=') for argument in launch['command'])):
                raise ValueError('first wave-two array does not match the release')
            expected_dependency = None
        elif number > 1 and f'--dependency=afterok:{previous}' not in launch['command']:
            raise ValueError('afterok job dependency differs from the submission ledger')
        if (assignment['runs'] != batch or assignment['plan_sha256'] != PLAN_SHA
                or launch['dependency'] != expected_dependency or launch['runs'] != len(batch)
                or launch['limit_seconds'] != batch[0]['limit_seconds']
                or launch['wave'] != (1 if number <= 13 else 2)
                or launch['commitment_cpu_seconds'] != (initial_bound if number <= 13 else expected_wave_two_bound)):
            raise ValueError(f'unregistered assignment or submission {number}')
        for index, run in enumerate(batch):
            expected[f'{array}_{index}'] = run
        previous = array
    by_id = {row['JobID']: row for row in accounting}
    if len(accounting) != 855 or by_id.keys() != expected.keys():
        raise ValueError('allocation coverage differs from the registered 855 runs')
    costs = {}
    for job, run in expected.items():
        row = by_id[job]
        charge = int(row['CPUTimeRAW'])
        if (row['State'], row['ExitCode'], row['AllocCPUS'], row['Partition']) != (
                'COMPLETED', '0:0', '1', PARTITION) or not 0 < charge <= run['limit_seconds']:
            raise ValueError(f'invalid allocation charge or status: {job}')
        key = run['task'], run['arm']['label'], run['seed']
        costs[key] = job, charge
    return costs, accounting, wave_one_rows


def verified_run(study, run, directory, job, charge):
    cfg = configuration(run)
    agent, seed = run['arm']['agent'], run['seed']
    manifest = read(directory / 'manifest.json')
    allocation = read(directory / 'allocation-start.json')['fields']
    path = directory / f"{cfg['id']}_{agent}_s{seed}" / 'rows.jsonl'
    completion = read(path.with_name('completion.json'))
    if (manifest['configuration'] != cfg or manifest['agent'] != agent or manifest['seed'] != seed
            or manifest['measurement_commit'] != MEASUREMENT or manifest['actual_binary_sha256'] != BINARY_SHA
            or job != allocation['ArrayJobId'] + '_' + allocation['ArrayTaskId']
            or completion['exit_code'] or completion['failure'] or completion['incomplete_final_line']
            or completion['rows_seen'] != len(cfg['targets'])):
        raise ValueError(f'invalid measurement evidence: {directory}')
    for name, checksum in completion['sha256'].items():
        if artifact_digest(path.with_name(name)) != checksum:
            raise ValueError(f'measurement artifact changes: {directory}/{name}')
    checksum = completion['sha256']['rows.jsonl']
    measured = rows(path, checksum)
    if len(measured) != len(cfg['targets']):
        raise ValueError(f'invalid row sequence: {directory}')
    for row, point in zip(measured, cfg['targets']):
        if (row['task'], row['arm'], row['seed'], row['nominal_step'], row['commit'], row['source_state']) != (
                run['task'], run['arm']['label'], seed, point, MEASUREMENT, 'clean'):
            raise ValueError(f'invalid row identity: {directory}')
        if any(block['starts'] is None for block in row['evaluation_blocks'].values()) or row['test_caps']['extended']['starts'] is None:
            raise ValueError(f'pair records missing: {directory}')
    process = completion['user_cpu_seconds'] + completion['system_cpu_seconds']
    if not 0 < process <= charge:
        raise ValueError(f'invalid process CPU: {directory}')
    return measured, dict(task=run['task'], arm=run['arm']['label'], seed=seed,
        path=str(path.relative_to(study)), sha256=checksum, allocation=job, allocation_cpu_seconds=charge,
        process_cpu_seconds=process, peak_rss_kib=completion['peak_rss_kib'],
        utility_cpu_seconds=measured[-1].get('trajectory_utility', {}).get('cost', {}).get('cpu_seconds', 0),
        extended_test_cpu_seconds=measured[-1]['test_caps']['extended']['cumulative_cpu_seconds'])


def verify(study, archive_root, recorded_operations, output):
    root = study / 'grid-restart'
    if (root / 'STOP.json').exists():
        raise ValueError('the grid stopped')
    plan, batches = schedule()
    pilot_rows, stopped = pilot_records(study, plan), stopped_records(study)
    pilot_seconds, earlier_stop = settled_charge(pilot_rows), settled_charge(stopped)
    allocation, grid_rows, wave_one_rows = actual_allocations(root, plan, batches, earlier_stop, recorded_operations)
    measured_seconds = settled_charge(grid_rows, wave_one_rows)
    cumulative = settled_charge(pilot_rows, stopped, wave_one_rows, grid_rows)
    if cumulative > plan['scheduler']['cumulative_limit_cpu_seconds']:
        raise ValueError('cumulative grid exceeds the authorized 150 CPU-h')
    references = archives(archive_root)
    registration, _, configs = registered()
    verified, identity = [], []
    pilot_cost_path = study / 'dose-control-costs/pilot-costs.csv'
    if digest(pilot_cost_path) != plan['evidence_sha256']['dose-control-costs/pilot-costs.csv']:
        raise ValueError('pilot cost ledger changed')
    with pilot_cost_path.open() as stream:
        pilot = {(row['task'], row['arm']): row for row in csv.DictReader(stream)}
    for task, cfg in configs.items():
        for arm in registration['arms']:
            for seed in registration['seeds']:
                run = dict(task=task, arm=arm, seed=seed)
                key = task, arm['label'], seed
                parent = (study / 'dose-control' if seed == 42 else root) / 'attempts'
                directory = parent / f"{task}_{arm['label']}_s{seed}"
                if seed == 42:
                    known = pilot[task, arm['label']]
                    job, charge = known['allocation'], int(known['allocation_cpu_seconds'])
                else:
                    job, charge = allocation[key]
                current, evidence = verified_run(study, run, directory, job, charge)
                if seed == 42 and evidence['sha256'] != known['rows_sha256']:
                    raise ValueError('the old or changed seed-42 pilot entered the grid')
                verified.append(evidence)
                if arm['archive_identity'] is not None:
                    reference = references[task, arm['archive_identity'], seed]
                    old = rows(reference['path'], reference['sha256'])
                    pair_records = check_bits(current, old, key)
                    identity.append(dict(task=task, arm=arm['label'], seed=seed, rows=len(old),
                        archive_pair_records=pair_records, archive_sha256=reference['sha256'],
                        archive_path=str(reference['path'].relative_to(archive_root)), differences=0))
    if len(verified) != 900 or len(identity) != 360:
        raise ValueError('identity or run coverage is incomplete')
    output.mkdir(exist_ok=False)
    atomic_json(output / 'run-index.json', verified)
    atomic_json(output / 'identities.json', identity)
    atomic_json(output / 'summary.json', dict(pilot_seconds=pilot_seconds, initial_stop_seconds=earlier_stop, grid_seconds=measured_seconds,
        cumulative_seconds=cumulative, references=len(identity),
        compared_rows=sum(item['rows'] for item in identity),
        compared_pair_records=sum(item['archive_pair_records'] for item in identity)))
    print((output / 'summary.json').read_text())


def main(argv=None):
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='action', required=True)
    check = actions.add_parser('check-archives')
    check.add_argument('--archives', required=True, type=Path)
    verify_args = actions.add_parser('verify')
    for arg in ('runs', 'archives', 'recorded-operations', 'output'):
        verify_args.add_argument('--' + arg, required=True, type=Path)
    args = parser.parse_args(argv)
    if args.action == 'check-archives':
        references = archives(args.archives)
        for record in references.values():
            if digest(record['path']) != record['sha256']:
                raise ValueError(f"archive changed: {record['path']}")
        print('Verified original reference files', len(references))
    else:
        if args.output.exists():
            parser.error('choose a new evidence directory')
        try:
            verify(args.runs, args.archives, args.recorded_operations, args.output)
        except Exception as error:
            with args.output.with_name(args.output.name + '-STOP.json').open('x') as stream:
                json.dump(dict(error=str(error)), stream)
            raise


if __name__ == '__main__':
    main()
