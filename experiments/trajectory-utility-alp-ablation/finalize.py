import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import mean, median

from study import (FULL, FULL_COST, HERE, NEW, S1, allocation_limit, archived_costs,
                   atomic_json, digest, pilot_runs, prepare_references, read, registration,
                   rows, run_key, validate_row, verify_identity)


def csv_file(path, records):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def forecast(costs, past):
    pilot_costs = {(r['task'], r['arm'], r['seed']): r for r in costs}
    future = []
    for task in sorted({r['task'] for r in costs}):
        full = [pilot_costs[task, FULL, seed]['allocation_cpu_seconds'] for seed in range(42, 47)]
        historical = [float(past[task, seed]['measurement_step_or_allocation_cpu_seconds'])
                      for seed in range(42, 62)]
        for arm in NEW:
            new = pilot_costs[task, arm, 42]['allocation_cpu_seconds']
            relative = new / pilot_costs[task, FULL, 42]['allocation_cpu_seconds']
            predicted = [relative * value for value in historical[1:]]
            limit = allocation_limit(max(new, *full, *predicted))
            future.append(dict(task=task, arm=arm, runs=19,
                               forecast_cpu_seconds=mean(predicted) * 19,
                               limit_seconds=limit, reservation_cpu_seconds=limit * 19))
    return future


def wave_cells(future, seeds, count):
    ordered = sorted(future, key=lambda row: (-row['limit_seconds'], row['task'], row['arm']))
    cells = []
    for row in ordered:
        if row['runs'] != len(seeds):
            raise ValueError('forecast and registered seed counts differ')
        for seed in seeds:
            cells.append(dict(wave=len(cells) % count + 1, task=row['task'], arm=row['arm'],
                              seed=seed, limit_seconds=row['limit_seconds']))
    return sorted(cells, key=lambda cell: cell['wave'])


def diagnostic_records(run, row):
    counts = row['tu_alp']
    ident = {field: run[field] for field in ('task', 'arm', 'seed')}
    ident['nominal_step'] = row['nominal_step']
    result = dict(ident, **counts['learning_steps'], **counts['population'])
    route_rows = []
    for route, request_count in counts['routes']['requested'].items():
        route_stats = counts['routes']
        route_rows.append(dict(ident, route=route, requested_draws=request_count,
                               requested_share=route_stats['requested_share'][route],
                               realized_draws=route_stats['realized'][route],
                               realized_share=route_stats['realized_share'][route],
                               fallbacks=route_stats['fallbacks'][route],
                               **counts['alp_by_route'][route]))
    reach = row['goal_reach']
    return result, route_rows, dict(ident, goal_reach=reach)


def s1_process_costs(archives, plan):
    path = archives / FULL_COST
    if digest(path) != plan['archive_metadata_sha256'][FULL_COST]:
        raise ValueError('baseline cost index differs')
    with path.open() as stream:
        return {(r['task'], int(r['seed'])): float(r['process_cpu_seconds'])
                for r in csv.DictReader(stream) if r['arm'] == S1}


def finalize(runs, archives, original, output):
    plan, configs, preset = registration()
    if not original.exists():
        prepare_references(archives, original)
    index = read(original / 'index.json')
    binary = read(runs / 'build/acs2-measure.json')
    if binary['sha256'] != digest(runs / 'build/acs2-measure'):
        raise ValueError('delivered binary changed')
    accounting = read(runs / 'accounting.json')
    if (accounting['pending'] or accounting['failed'] or accounting['reserved_seconds']
            or (runs / 'STOP.json').exists()):
        raise ValueError('pilot is incomplete or stopped')
    successes = {row['JobIDRaw']: row for row in accounting['records']
                 if row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0'}
    expected = len(pilot_runs(plan, configs)) + int((runs / 'submissions/build.json').is_file())
    if len(successes) != expected:
        raise ValueError('missing allocated pilot runs or build')
    costs, identity, diagnostics, route_rows, reach_rows = [], [], [], [], []
    s1 = s1_process_costs(archives, plan)
    for run in pilot_runs(plan, configs):
        key = run_key(run)
        attempt = runs / 'attempts' / key
        measure_path = attempt / 'rows.jsonl'
        receipt = read(attempt / 'run.json')
        completion = read(attempt / 'completion.json')
        if (receipt['run'] != run or receipt['manifest']['commit'] != binary['commit']
                or completion['rows_sha256'] != digest(measure_path)
                or completion['checkpoints'] != run['targets']):
            raise ValueError(f'changed delivery for {key}')
        measured = rows(measure_path)
        if len(measured) != len(run['targets']):
            raise ValueError(f'incomplete delivery for {key}')
        for report, target in zip(measured, run['targets']):
            validate_row(report, run, configs[run['task']], preset, binary['commit'], target)
            fields, by_route, reach = diagnostic_records(run, report)
            diagnostics.append(fields)
            route_rows.extend(by_route)
            reach_rows.append(reach)
        ident = {field: run[field] for field in ('task', 'arm', 'seed')}
        process = read(attempt / 'process-resources.json')
        costs.append(dict(ident, **process, job_id_raw=receipt['job'],
                          allocation_cpu_seconds=int(successes[receipt['job']]['CPUTimeRAW']),
                          utility_cpu_seconds=measured[-1]['trajectory_utility']['cost']['cpu_seconds'],
                          extended_evaluation_cpu_seconds=measured[-1]['test_caps']['extended']['cumulative_cpu_seconds'],
                          process_cpu_ratio_to_s1=process['cpu_seconds'] / s1[run['task'], run['seed']]))
        if run['arm'] == FULL:
            ref = original / f'{key}.jsonl'
            if digest(ref) != index[key]['sha256']:
                raise ValueError(f'original 6a input changed for {key}')
            proof = verify_identity(measured, rows(ref), run)
            if proof != read(attempt / 'identity.json'):
                raise ValueError(f'local and cluster identity results differ for {key}')
            identity.append(dict(ident, archive_sha256=index[key]['sha256'], **proof))
    future = forecast(costs, archived_costs(archives, plan))
    seeds = [seed for seed in plan['protocol']['seeds'] if seed not in plan['pilot']['new_arm_seeds']]
    wave_count, gate_limit = 5, 180
    cells = wave_cells(future, seeds, wave_count)
    allocations = []
    for index in range(1, wave_count + 1):
        wave = [cell for cell in cells if cell['wave'] == index]
        gate = gate_limit if index < wave_count else 0
        allocations.append(dict(wave=index, runs=len(wave), gate_limit_seconds=gate,
                                reservation_cpu_seconds=sum(cell['limit_seconds'] for cell in wave) + gate))
    output.mkdir(parents=True, exist_ok=False)
    csv_file(output / 'costs.csv', costs)
    csv_file(output / 'learning-steps-and-population.csv', diagnostics)
    csv_file(output / 'routes-and-alp.csv', route_rows)
    atomic_json(output / 'goal-reach-and-write-distances.json', reach_rows)
    atomic_json(output / 'identity.json', identity)
    csv_file(output / 'forecast.csv', future)
    csv_file(output / 'wave-cells.csv', cells)
    registered = dict(
        study=HERE.name, stage='registered_after_pilot_before_grid',
        draft_sha256=digest(HERE / 'plan.json'), measurement_commit=binary['commit'],
        binary_sha256=binary['sha256'], pilot_accounting_sha256=digest(runs / 'accounting.json'),
        pilot_spent_cpu_seconds=accounting['total_spent_seconds'], remaining_runs=len(cells),
        forecast_cpu_seconds=sum(r['forecast_cpu_seconds'] for r in future),
        reservation_cpu_seconds=sum(wave['reservation_cpu_seconds'] for wave in allocations),
        limits=[{key: r[key] for key in ('task', 'arm', 'limit_seconds')} for r in future],
        forecast_rule='Scale each archived full-step allocation by its maze and arm pilot seed-42 allocation ratio. '
                      'Take the maximum of the projected remaining seeds, the new arm pilot allocation on '
                      'seed 42, and all five full-step pilot allocations on seeds 42–46 for that maze. '
                      'Multiply by 1.80, add 120 seconds, and round up to a whole minute.',
        wave_plan=dict(
            waves=allocations, cells_sha256=digest(output / 'wave-cells.csv'),
            assignment='Sort maze-arm cells by decreasing limit seconds, then task and arm. Expand seeds '
                       'in ascending order and assign successive runs round-robin to waves 1 through 5.',
            limit_account_including_mpx=500, limit_running=40,
            admission='Before each wave, read the output filesystem and project quota on Lustre. Count all '
                      'submitted account tasks including MPX and gates, and admit only if the total with '
                      'the new wave and its gate is at most 500. Check grant, approved CPU budget and '
                      'sbatch --test-only before each submission.',
            dependency='Submit a held gate with afterok on every array of its wave. Attach every array of '
                       'the following wave to the held gate before releasing it. Set '
                       '--kill-on-invalid-dep=yes on gates and dependent arrays.',
        ),
        approval='Pending explicit Stage 2 approval and CPU-hour limit.',
    )
    atomic_json(output / 'final-plan.json', registered)
    atomic_json(output / 'summary.json', dict(
        runs=len(costs), by_arm=dict(Counter(r['arm'] for r in costs)),
        compared_rows=sum(r['rows'] for r in identity),
        pair_records={b: sum(r['pair_records'][b] for r in identity) for b in ('training', 'validation', 'test')},
        process_cpu_seconds={arm: sum(r['cpu_seconds'] for r in costs if r['arm'] == arm)
                             for arm in (FULL, *NEW)},
        median_process_cpu_ratio_to_s1={arm: median(r['process_cpu_ratio_to_s1'] for r in costs if r['arm'] == arm)
                                       for arm in (FULL, *NEW)},
        peak_rss_kib={arm: max(r['peak_rss_kib'] for r in costs if r['arm'] == arm) for arm in (FULL, *NEW)},
        pilot_cpu_seconds=accounting['total_spent_seconds'],
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', type=Path)
    parser.add_argument('archives', type=Path)
    parser.add_argument('original', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    finalize(args.runs, args.archives, args.original, args.output)
