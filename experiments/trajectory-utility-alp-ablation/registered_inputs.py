from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile

from grid import LIMIT_HOURS, grid_outputs, recovered_outputs, remaining_waves, settings
from pilot import accounting
from study import ARCHIVE, FULL, FULL_COST, FULL_INDEX, NEW, S1, digest, read, rows, run_key, validate_row

BASE_INDEX = 'per-goal-reward-ablation/final-evidence/local-full-index.json'
BASE_INDEX_SHA = '9693019dfdf93a3c42d8198f29c8a3e216ae216834359ea4a8145b46542ecc2d'


def require_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f'checksum differs: {path}')
    return path


def file_lines(data):
    return [json.loads(line) for line in data.splitlines()]


def key(row):
    return row['task'], row['arm'] if 'arm' in row else row['agent'], int(row['seed'])


def archived_indices(archives, draft, configs, seeds):
    result = {}
    for arm, relative, checksum in (
        (FULL, FULL_INDEX, draft['archive_metadata_sha256'][FULL_INDEX]),
        (S1, BASE_INDEX, BASE_INDEX_SHA),
    ):
        for index in read(require_digest(archives / relative, checksum)):
            if index['agent'] != arm:
                continue
            cell = key(index)
            if cell in result:
                raise ValueError(f'duplicate archived cell {cell}')
            result[cell] = index
    if set(result) != {(task, arm, seed) for task in configs for arm in (FULL, S1) for seed in seeds}:
        raise ValueError('archived cells differ from the registration')
    return result


def archive_location(archives, path):
    parts = Path(path).parts
    origin = next(i for i, part in enumerate(parts)
                  if part in (ARCHIVE, 'per-goal-reward-ablation', 'per-goal-reward'))
    study, collection, *parts = parts[origin:]
    relative = Path(study, collection, *parts)
    if study == 'per-goal-reward' and collection == 'study':
        container = archives / study / collection / (parts[0] + '.tar.zst')
        member = '/'.join(parts)
    else:
        container = archives / study / (collection + '.tar.zst')
        member = '/'.join([collection, *parts])
    return archives / relative, container, member


def archived_measurements(archives, references):
    compressed = defaultdict(dict)
    for cell, entry in sorted(references.items()):
        path, container, member = archive_location(archives, entry['source'])
        if path.is_file():
            data = require_digest(path, entry['sha256']).read_bytes()
            yield cell, file_lines(data)
        else:
            if member in compressed[container]:
                raise ValueError(f'duplicate archive member {member}')
            compressed[container][member] = cell
    for container, members in sorted(compressed.items()):
        with subprocess.Popen(['zstd', '-dc', str(container)], stdout=subprocess.PIPE) as unzip:
            with tarfile.open(fileobj=unzip.stdout, mode='r|') as archive:
                for member in archive:
                    cell = members.pop(member.name.removeprefix('./'), None)
                    if cell is not None:
                        with archive.extractfile(member) as stream:
                            data = stream.read()
                        if sha256(data).hexdigest() != references[cell]['sha256']:
                            raise ValueError(f'archive member checksum differs: {member.name}')
                        yield cell, file_lines(data)
            unzip.stdout.read()
            if unzip.wait() or members:
                raise ValueError(f'missing or unreadable archive members in {container}')


def verified_new_cells(runs):
    draft, final, configs, preset, registered = settings(runs / 'accounting.json')
    grid = runs / 'grid'
    if (grid / 'STOP.json').exists():
        raise ValueError('grid stopped')
    binary = runs / 'build' / 'acs2-measure'
    require_digest(binary, final['binary_sha256'])
    if read(binary.with_suffix('.json')) != dict(commit=final['measurement_commit'], sha256=final['binary_sha256']):
        raise ValueError('local pilot binary metadata differs from the final plan')
    recovered, prior_seconds = recovered_outputs(runs, registered)
    waves = remaining_waves(registered, recovered)
    recovery = grid / 'recovery.json'
    if read(recovery) != dict(retained=sorted(recovered)):
        raise ValueError('analysis and admission disagree on recovered cells')
    recovery_sha256 = digest(recovery)
    state = read(grid / 'accounting.json')
    if (state['pending'] or state['failed'] or state['reserved_seconds'] or state['unresolved']
            or state['complete_runs'] != final['remaining_runs'] or state['submitted_waves'] != len(waves)
            or state['recovered_runs'] != len(recovered)
            or state['prior_grid_spent_seconds'] != prior_seconds
            or state['total_spent_seconds'] != (state['spent_seconds'] + final['pilot_spent_cpu_seconds']
                                                + state['prior_grid_spent_seconds'])
            or state['total_spent_seconds'] > LIMIT_HOURS * 3600):
        raise ValueError('grid accounting differs from the completed registration')
    receipts = {path.stem: read(path) for path in (grid / 'submissions').glob('*.json')}
    expected_jobs = {spec['name']: spec for wave in waves for spec in wave}
    if set(receipts) != set(expected_jobs):
        raise ValueError('grid submission coverage differs')
    accounted = accounting([receipts[name] for name in sorted(receipts)], state['raw'])
    if any(accounted[column] != state[column] for column in accounted):
        raise ValueError('saved accounting differs from raw Slurm allocations')
    grid_allocations = {row['JobIDRaw']: row for row in state['records']
                        if row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0'}
    if len(grid_allocations) != sum(len(spec['runs']) or 1 for spec in expected_jobs.values()):
        raise ValueError('grid allocation coverage differs')
    final_checksum = digest(Path(__file__).with_name('final-plan.json'))
    previous = None
    for wave in waves:
        number = wave[0]['wave']
        wave_record = read(grid / 'waves' / f'{number}.json')
        arrays = [receipts[spec['name']]['job'] for spec in wave if spec['runs']]
        gates = [receipts[spec['name']]['job'] for spec in wave if not spec['runs']]
        if wave_record != dict(arrays=arrays, gate=gates[0] if gates else None, predecessor=previous):
            raise ValueError('grid wave receipt differs')
        for spec in wave:
            receipt = receipts[spec['name']]
            manifest = receipt['manifest']
            if (any(manifest[field] != value for field, value in spec.items())
                    or manifest['final_plan_sha256'] != final_checksum
                    or manifest['recovery_sha256'] != recovery_sha256
                    or receipt['hold'] != (not spec['runs'])
                    or receipt['afterok'] != (([previous] if previous is not None else [])
                                              if spec['runs'] else arrays)):
                raise ValueError('grid receipt or held-gate chain differs')
            if not spec['runs']:
                gate = grid_allocations[str(receipt['job'])]
                if gate['JobID'] != str(receipt['job']) or not 0 <= int(gate['CPUTimeRAW']) <= spec['limit']:
                    raise ValueError('gate accounting differs')
        previous = wave_record['gate']
    pilot = read(runs / 'accounting.json')
    pilot_allocations = {row['JobIDRaw']: row for row in pilot['records']
                         if row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0'}
    pilot_seeds = draft['pilot']['new_arm_seeds']
    full_seeds = draft['pilot']['full_arm_seeds']
    current, _ = grid_outputs(grid, receipts, state['records'], registered)
    all_grid = {
        run_key(run) for wave in registered for spec in wave for run in spec['runs']
    }
    if current.keys() & recovered.keys() or (current.keys() | recovered.keys()) != all_grid:
        raise ValueError('completed grid cells are missing or duplicated')
    current.update(recovered)
    paths = {}
    for task in sorted(configs):
        for arm in (FULL, *NEW):
            for seed in full_seeds if arm == FULL else draft['protocol']['seeds']:
                cell = task, arm, seed
                name = run_key(dict(task=task, arm=arm, seed=seed))
                if arm in NEW and seed not in pilot_seeds:
                    paths[cell] = current[name]
                    continue
                path = runs / 'attempts' / name
                receipt = read(path / 'run.json')
                run = receipt['run']
                allocation = pilot_allocations[receipt['job']]
                if key(run) != cell or run['targets'] != configs[task]['targets']:
                    raise ValueError(f'run receipt differs: {cell}')
                if not 0 <= int(allocation['CPUTimeRAW']) <= run['limit']:
                    raise ValueError(f'over-limit allocation: {cell}')
                paths[cell] = (path, int(allocation['CPUTimeRAW']), 'pilot')
    return draft, final, configs, preset, paths, state


def current_measurements(paths, final, configs, preset):
    for cell, (path, charge, source) in sorted(paths.items()):
        task, arm, seed = cell
        completion = read(path / 'completion.json')
        points = configs[task]['targets']
        if completion['checkpoints'] != points:
            raise ValueError(f'different checkpoint receipt: {cell}')
        measured = rows(require_digest(path / 'rows.jsonl', completion['rows_sha256']))
        if len(measured) != len(points):
            raise ValueError(f'incomplete run: {cell}')
        for point, row in zip(points, measured):
            validate_row(row, dict(task=task, arm=arm, seed=seed), configs[task], preset,
                         final['measurement_commit'], point)
        process = read(path / 'process-resources.json')
        yield cell, measured, dict(process_cpu_seconds=process['cpu_seconds'],
                                   elapsed_seconds=process['elapsed_seconds'], peak_rss_kib=process['peak_rss_kib'],
                                   allocation_cpu_seconds=charge, source=source)


def reference_costs(archives, draft):
    path = require_digest(archives / FULL_COST, draft['archive_metadata_sha256'][FULL_COST])
    with path.open(newline='') as stream:
        return {key(row): dict(process_cpu_seconds=float(row['process_cpu_seconds']),
                              peak_rss_kib=int(row['peak_rss_kib']),
                              allocation_cpu_seconds=float(row['measurement_step_or_allocation_cpu_seconds']),
                              elapsed_seconds=None, source='archive', utility_cpu_seconds=None,
                              extended_evaluation_cpu_seconds=None)
                for row in csv.DictReader(stream) if row['arm'] in (FULL, S1)}
