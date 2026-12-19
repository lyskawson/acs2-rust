import argparse
import json
from pathlib import Path

from study import ADAPTIVE, HERE, SCHEDULED, archive_identity_rows, compare_identity, digest, pilot_runs, read, run_key
from finalize import verify_copy
from grid_driver import assignments
from grid_protocol import require_budget

NEW = (ADAPTIVE, SCHEDULED)


def cell(run):
    return run['task'], run['arm'], run['seed']


def grid_manifest(grid):
    verification = verify_copy(grid)
    manifest = grid / 'cluster-manifest.sha256'
    expected = {line.split('  ', 1)[1].removeprefix('./') for line in manifest.read_text().splitlines()}
    found = {str(path.relative_to(grid)) for path in grid.rglob('*') if path.is_file() and path != manifest}
    if expected != found:
        raise ValueError(f'grid manifest has a different file inventory: {sorted(expected ^ found)[:10]}')
    return verification


def slurm_charges(accounts):
    allocations = {}
    for account in accounts:
        charged = 0
        for row in account['records']:
            charge = int(row['CPUTimeRAW'] or 0)
            if '[' in row['JobID']:
                if charge:
                    raise ValueError('cancelled unallocated array record has a CPU charge')
                continue
            raw_id = row['JobIDRaw']
            if raw_id in allocations:
                raise ValueError(f'allocation {raw_id} has multiple accounting records')
            allocations[raw_id] = charge
            charged += charge
        if charged != account['spent_seconds']:
            raise ValueError('recorded allocations disagree with charged CPU seconds')
    return sum(allocations.values())


def registered_chain(grid, waves, configs):
    predecessor = read(grid / 'entry.json')['gate']
    entries = {1: predecessor}
    expected_gates, expected_receipts = set(), set()
    for wave in waves:
        number = wave['wave']
        receipt = read(grid / f'wave-{number:02}.json')
        restarted = grid / f'restart-gate-{number:02}.json'
        if restarted.is_file():
            gate = read(restarted)
            stop_hash = gate['stop_sha256']
            archive = grid / 'restarts' / stop_hash
            marker = read(grid / f'restart-entry-{number:02}.json')
            if (marker['stop_sha256'] != stop_hash or digest(archive / 'STOP.json') != stop_hash
                    or read(archive / 'approval.json')['first_wave'] != number):
                raise ValueError(f'wave {number} has an unverified restart gate')
            predecessor = gate['gate']
            entries[number] = predecessor
        arrays = assignments(wave, configs)
        if receipt['predecessor'] != predecessor or len(receipt['arrays']) != len(arrays):
            raise ValueError(f'wave {number} differs from its predecessor or registered arrays')
        for index, (job, array) in enumerate(zip(receipt['arrays'], arrays, strict=True)):
            filename = f'w{number:02}-{index}.json'
            accepted = read(grid / 'submissions' / filename)
            if (accepted['job'] != job or f'--dependency=afterok:{predecessor}' not in accepted['command']
                    or any(accepted['manifest'][key] != value for key, value in array.items())):
                raise ValueError(f'wave {number} array {index} differs from its dependency or registered cells')
            expected_receipts.add(filename)
        predecessor = receipt['gate']
        if number == len(waves):
            if predecessor is not None:
                raise ValueError('final wave has an extra gate')
        else:
            filename = f'w{number:02}-gate.json'
            accepted = read(grid / 'submissions' / filename)
            dependencies = '--dependency=afterok:' + ':'.join(map(str, receipt['arrays']))
            if accepted['job'] != predecessor or dependencies not in accepted['command'] or '--hold' not in accepted['command']:
                raise ValueError(f'wave {number} has an invalid held output gate')
            expected_gates.add(predecessor)
            expected_receipts.add(filename)
    for number, job in entries.items():
        filename = f'w{number:02}-entry.json'
        accepted = read(grid / 'submissions' / filename)
        if (accepted['job'] != job or '--hold' not in accepted['command']
                or any(argument.startswith('--dependency=') for argument in accepted['command'])):
            raise ValueError(f'wave {number} has an invalid held entry gate')
        expected_gates.add(job)
        expected_receipts.add(filename)
    return expected_gates, expected_receipts


def measured_runs(runs, configs, plan, approval, final, waves):
    grid = runs / 'grid'
    if (runs / 'STOP.json').is_file():
        raise ValueError('study STOP prevents registered analysis')
    verification = grid_manifest(grid)
    pilot_state = read(runs / 'accounting.json')
    state = read(grid / 'accounting.json')
    prior_pilot = [read(path) for path in sorted((runs / 'prior-attempts').glob('*/accounting.json'))]
    archived = sorted((grid / 'restarts').glob('*/accounting.json'))
    prior_grid = [read(path) for path in archived]
    if state['failed'] or any(account['pending'] or account['reserved_seconds'] for account in [state, *prior_grid]):
        raise ValueError('grid accounting has failures or unresolved allocations')
    pilot_charges = slurm_charges([pilot_state, *prior_pilot])
    if pilot_charges != final['pilot']['charged_cpu_seconds']:
        raise ValueError('pilot charged CPU differs from the final plan')
    prior_grid_seconds = slurm_charges(prior_grid)
    charges = slurm_charges([pilot_state, *prior_pilot, state, *prior_grid])
    if (state.get('prior_grid_spent_seconds', 0) != prior_grid_seconds
            or state.get('cumulative_cpu_seconds', charges) != charges):
        raise ValueError('grid cumulative accounting differs from the terminal records')
    require_budget(pilot_charges + prior_grid_seconds, state, 0, approval['cpu_hour_limit'])
    grid_allocations = {row['JobID']: row for row in state['records']}
    pilot_allocations = {row['JobIDRaw']: row for row in pilot_state['records']}
    paths = {}
    for phase in ('adaptive', 'scheduled'):
        for run in pilot_runs(phase, plan, configs):
            if run['arm'] not in NEW:
                continue
            attempt = runs / 'attempts' / run_key(run)
            launch = read(attempt / 'run.json')
            paths[cell(run)] = (run, attempt, pilot_allocations[launch['job']], 'pilot')
    rows = {cell(row): (wave['wave'], row['limit_seconds']) for wave in waves for row in wave['runs']}
    job_ids, selectors = set(), set()
    expected_gates, expected_receipts = registered_chain(grid, waves, configs)
    gate_ids, seen_receipts = set(), set()
    bounds = [read(receipt)['committed_cpu_seconds'] for path in archived
              for receipt in sorted((path.parent / 'submissions').glob('*.json'))]
    hashes = digest(HERE / 'final-plan.json'), digest(HERE / 'grid-authorization.json')
    for path in sorted((grid / 'submissions').glob('*.json')):
        receipt = read(path)
        manifest = receipt['manifest']
        job = receipt['job']
        if type(job) is not int or job in job_ids or (
                manifest['final_plan_sha256'], manifest['approval_sha256'], manifest['measurement']) != (
                *hashes, final['measurement']['commit']):
            raise ValueError(f'grid submission identity changed: {path.name}')
        job_ids.add(job)
        seen_receipts.add(path.name)
        bounds.append(receipt['committed_cpu_seconds'])
        if not manifest['runs']:
            gate_ids.add(job)
            selectors.add(str(job))
        for index, run in enumerate(manifest['runs']):
            key = cell(run)
            selector = f'{job}_{index}'
            if key in paths or rows.get(key) != (manifest['wave'], run['limit']) or run['targets'] != configs[run['task']]['targets']:
                raise ValueError(f'unregistered or duplicate grid run {key}')
            selectors.add(selector)
            attempt = grid / 'attempts' / run_key(run)
            launch = read(attempt / 'run.json')
            if launch['manifest'] != manifest or launch['run'] != run:
                raise ValueError(f'worker receipt differs for {key}')
            paths[key] = (run, attempt, grid_allocations[selector], 'grid')
    expected = {(task, arm, seed) for task in configs for arm in NEW for seed in plan['seeds']}
    if (expected != paths.keys() or selectors != grid_allocations.keys()
            or gate_ids != expected_gates or seen_receipts != expected_receipts
            or any(row['State'] != 'COMPLETED' or row['ExitCode'] != '0:0' for row in grid_allocations.values())
            or max(bounds) > approval['cpu_hour_limit'] * 3600):
        raise ValueError('grid allocations or run coverage differ from the approved design')
    summary = dict(pilot_seconds=pilot_charges, grid_seconds=state['spent_seconds'] + prior_grid_seconds,
                   archived_grid_seconds=prior_grid_seconds, final_grid_ledger_seconds=state['spent_seconds'],
                   total_seconds=charges, peak_committed_seconds=max(bounds), grid_jobs=len(selectors),
                   grid_runs=len(rows), grid_copy=verification)
    return paths, summary


def pilot_identity(runs, archives, plan, configs):
    identities = []
    for run in pilot_runs('adaptive', plan, configs):
        if 'lambda_constant' not in run:
            continue
        attempt = runs / 'attempts' / run_key(run)
        rows_path = attempt / 'rows.jsonl'
        if digest(rows_path) != read(attempt / 'completion.json')['rows_sha256']:
            raise ValueError(f'pilot identity records changed: {attempt}')
        rows = [json.loads(line) for line in rows_path.read_bytes().splitlines()]
        reference = plan['pilot']['identity'][run['task']]
        result = compare_identity(rows, archive_identity_rows(archives, reference, run['targets']), run)
        if result != read(attempt / 'identity.json'):
            raise ValueError(f'pilot identity no longer matches: {attempt}')
        identities.append(dict(task=run['task'], archive=reference['rows'], **result))
    return identities


def inventory(grid):
    pending, preserved = [], []
    for receipt_path in sorted((grid / 'submissions').glob('*.json')):
        receipt = read(receipt_path)
        for run in receipt['manifest']['runs']:
            attempt = grid / 'attempts' / run_key(run)
            file = attempt / 'rows.jsonl'
            if (attempt / 'completion.json').is_file():
                proof = read(attempt / 'completion.json')
                if digest(file) != proof['rows_sha256'] or proof['checkpoints'] != run['targets']:
                    raise ValueError(f'changed completed run {attempt}')
                preserved.append(dict(run=run, sha256=proof['rows_sha256']))
            else:
                pending.append(dict(run=run, prefix_sha256=digest(file) if file.is_file() else None))
    return dict(preserved=preserved, pending=pending)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('grid', type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(args.grid), indent=2))


if __name__ == '__main__':
    main()
