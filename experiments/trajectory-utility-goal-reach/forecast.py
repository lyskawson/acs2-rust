import argparse
import csv
import math
from pathlib import Path

from reach_registration import (
    AMENDMENT, BLOCKS, HERE, MATCHED, RANDOM, S1,
    configuration, digest, label, pilot_runs, read, registered, verify_dose_sources,
)
from grid_protocol import allocation_rows, atomic_json
from grid_identity import OMIT
from validate_reach import compare_archive, cumulative, validate_row
import collect


def account(root, runs):
    records = allocation_rows((root / 'accounting.psv').read_text())
    build = read(root / 'submissions/build.json')
    if build['assignment']['amendment_sha256'] != digest(AMENDMENT):
        raise ValueError('build does not match the amendment')
    expected = {str(build['array_id']): build['assignment']['limit_seconds']}
    allocations = {}
    for assignment in sorted((root / 'assignments').glob('*.json')):
        resolved = read(assignment)
        submission = read(root / 'submissions' / assignment.name)
        limit = resolved['limit_seconds']
        if resolved['runs'] != [run for run in runs if run['limit_seconds'] == limit]:
            raise ValueError('allocation assignment differs from the registration')
        for index, run in enumerate(resolved['runs']):
            job = f"{submission['array_id']}_{index}"
            expected[job] = limit
            allocations[run['task'], run['arm']['label']] = job
    indexed = {record['JobID']: record for record in records if record['JobID'] in expected}
    if (set(indexed) != set(expected) or len(allocations) != len(runs)
            or sum(record['JobID'] in expected for record in records) != len(expected)):
        raise ValueError('allocation accounting is incomplete or duplicated')
    for job, record in indexed.items():
        if ((record['State'], record['ExitCode'], record['AllocCPUS'], record['Partition'])
                != ('COMPLETED', '0:0', '1', 'lem-cpu-normal')
                or not 0 < int(record['CPUTimeRAW']) <= expected[job]):
            raise ValueError(f'pilot allocation failed or exceeded its limit: {job}')
    spent = sum(int(record['CPUTimeRAW']) for record in indexed.values())
    if spent > sum(expected.values()) or sum(expected.values()) > 36000:
        raise ValueError('pilot reservation or charge exceeds its limit')
    return indexed, allocations, build, spent, sum(expected.values())


def measure(root, archives, runs, plan, indexed, allocations, build, previous):
    refs = {(ref['task'], ref['arm']): ref for ref in plan['archive_identity_seed42']}
    costs = {}
    identities = []
    reproductions = []
    realized = {}
    for run in runs:
        task, arm, seed = run['task'], run['arm'], run['seed']
        key = task, arm['label']
        attempt = root / 'attempts' / f"{task}_{arm['label']}_s{seed}"
        manifest = read(attempt / 'manifest.json')
        config = configuration(run)
        path = attempt / f"{config['id']}_{arm['agent']}_s{seed}" / 'rows.jsonl'
        completion = read(path.with_name('completion.json'))
        job = allocations[key]
        allocation = read(attempt / 'allocation-start.json')['fields']
        if (manifest['configuration'] != config or manifest['measurement_commit'] != build['assignment']['commit']
                or manifest['actual_binary_sha256'] not in (root / 'build/stdout.txt').read_text()
                or job != allocation['ArrayJobId'] + '_' + allocation['ArrayTaskId']
                or completion['exit_code'] or completion['failure'] or completion['incomplete_final_line']
                or completion['rows_seen'] != len(config['targets'])):
            raise ValueError(f'pilot artifact does not match its allocation: {key}')
        for filename, checksum in completion['sha256'].items():
            if digest(path.with_name(filename)) != checksum:
                raise ValueError(f'pilot artifact checksum differs: {key} {filename}')
        rows, incomplete = collect.complete_rows(path)
        if incomplete or [row['nominal_step'] for row in rows] != config['targets']:
            raise ValueError(f'invalid pilot checkpoint sequence: {key}')
        for row, target in zip(rows, config['targets']):
            validate_row(row, config, arm['agent'], seed, manifest['measurement_commit'], target)
        cumulative(rows)
        realized[key] = {row['nominal_step']: row['goal_reach']['realized_tu_share'] for row in rows}
        if arm['agent'] != MATCHED:
            earlier = root.parent / 'retry/attempts' / attempt.name / path.parent.name / path.name
            checksum = digest(earlier)
            if checksum != previous[key]:
                raise ValueError(f'earlier pilot row checksum differs: {key}')
            archived, tail = collect.complete_rows(earlier)
            if tail or [row['nominal_step'] for row in archived] != config['targets']:
                raise ValueError('earlier pilot has incomplete checkpoint sequence')
            comparison = compare_archive(rows, archived, seed, config['targets'], BLOCKS, previous_pilot=True)
            reproductions.append(dict(comparison, task=task, arm=arm['label'],
                                      source_sha256=checksum, path=str(earlier)))
        source_arm = arm['archive_identity']
        if source_arm:
            ref = refs[task, source_arm]
            source = archives / ref['archive'] / ref['path']
            if digest(source) != ref['sha256']:
                raise ValueError(f'original archive checksum differs: {key}')
            original, incomplete = collect.complete_rows(source)
            if incomplete:
                raise ValueError('invalid original archive tail')
            comparison = compare_archive(rows, original, seed, config['targets'], BLOCKS)
            identities.append(dict(comparison, task=task, arm=arm['label'],
                                   source_sha256=ref['sha256'], path=str(source),
                                   second_test_cap_in_source='test_caps' in original[0]))
        final = rows[-1]
        cost = final.get('trajectory_utility', {}).get('cost', {})
        cpu = completion['user_cpu_seconds'] + completion['system_cpu_seconds']
        allocation_cpu = int(indexed[job]['CPUTimeRAW'])
        if not 0 < cpu <= allocation_cpu:
            raise ValueError(f'process CPU exceeds allocation CPU: {key}')
        costs[key] = dict(task=task, arm=arm['label'], seed=seed, allocation=job, process_cpu_seconds=cpu,
                          allocation_cpu_seconds=allocation_cpu, peak_rss_kib=completion['peak_rss_kib'],
                          utility_cpu_seconds=cost.get('cpu_seconds', 0),
                          extended_test_cpu_seconds=final['test_caps']['extended']['cumulative_cpu_seconds'],
                          rows=len(rows), rows_sha256=completion['sha256']['rows.jsonl'])
    if len(reproductions) != 36 or len(identities) != 18:
        raise ValueError('identity scope is incomplete')
    return costs, identities, reproductions, realized


def dose_match(realized, plan):
    output = []
    matched = label(MATCHED, '3/4')
    reached = label(RANDOM + '_reached', '3/4')
    for task, maze in plan['mazes'].items():
        q = plan['dose_control']['mazes'][task]['q_m']
        for point in maze['checkpoints']:
            m, r = realized[task, matched][point], realized[task, reached][point]
            difference = m - r
            output.append(dict(task=task, checkpoint=point, q_m=q, matched_share=m, reached_share=r,
                               difference=difference, acceptance_checked=point >= 10_000,
                               within_tolerance=abs(difference) <= 0.03))
    return output


def forecast(archive_costs, costs, plan, pilot_spent):
    source_rows = {}
    references = (RANDOM + '_p3of4', S1)
    for row in archive_costs:
        key = row['task'], row['arm'], int(row['seed'])
        if row['task'] not in plan['mazes'] or row['arm'] not in references:
            continue
        if key in source_rows:
            raise ValueError('duplicate archived cost')
        process = float(row['process_cpu_seconds'])
        allocation = float(row['slurm_cpu_seconds'])
        if not 0 < process <= allocation or not math.isfinite(allocation):
            raise ValueError('invalid archived process or allocation CPU')
        source_rows[key] = process, allocation
    if len(source_rows) != 9 * 2 * 20:
        raise ValueError('archive cost scope differs')
    estimates = []
    limits = []
    for task, arm in costs:
        source = S1 if arm.endswith('_p0of1') else references[0]
        seed_42_process = source_rows[task, source, 42][0]
        pilot = costs[task, arm]
        process_ratio = pilot['process_cpu_seconds'] / seed_42_process
        peak_allocation_ratio = max(1, *(source_rows[task, source, seed][1] / seed_42_process
                                         for seed in plan['seeds']))
        wall_basis = max(pilot['allocation_cpu_seconds'], pilot['process_cpu_seconds'] * peak_allocation_ratio)
        limit = math.ceil((wall_basis * plan['forecast']['attempt_spread']
                           + plan['forecast']['overhead_seconds']) / 60) * 60
        total_reserved = limit * (len(plan['seeds']) - 1)
        limits.append(dict(task=task, arm=arm, historical_arm=source, process_ratio=process_ratio,
                           peak_allocation_to_seed42_process_ratio=peak_allocation_ratio, wall_basis_seconds=wall_basis,
                           time_limit_seconds=limit, remaining_runs=len(plan['seeds']) - 1,
                           reservation_seconds=total_reserved))
        for seed in plan['seeds']:
            archive_process, archive_allocation = source_rows[task, source, seed]
            estimates.append(dict(task=task, arm=arm, seed=seed, process_cpu_seconds=archive_process * process_ratio,
                                  allocation_cpu_seconds=(pilot['allocation_cpu_seconds'] if seed == 42 else
                                                          archive_allocation * process_ratio),
                                  allocation_state='measured' if seed == 42 else 'forecast',
                                  time_limit_seconds=limit))
    reserve = sum(limit['reservation_seconds'] for limit in limits)
    if len(estimates) != plan['runs'] or len(limits) != plan['pilot']['cells']:
        raise ValueError('forecast does not cover the amended grid')
    summary = dict(runs=len(estimates), pilot_runs=len(limits), remaining_runs=len(estimates) - len(limits),
                   attempt_spread=plan['forecast']['attempt_spread'],
                   expected_process_cpu_seconds=sum(row['process_cpu_seconds'] for row in estimates),
                   expected_allocation_cpu_seconds=sum(row['allocation_cpu_seconds'] for row in estimates),
                   actual_pilot_charge_including_build_seconds=pilot_spent,
                   projected_remaining_allocation_cpu_seconds=sum(row['allocation_cpu_seconds']
                                                                  for row in estimates if row['seed'] != 42),
                   proposed_remaining_reservation_seconds=reserve,
                   minimum_authorization_bound_seconds=pilot_spent + reserve)
    return estimates, limits, summary


def write_csv(path, rows):
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(root, archives, output):
    root, archives = root.resolve(), archives.resolve()
    root = root / 'dose-control'
    if (root / 'STOP.json').exists():
        raise ValueError('pilot stopped; reconcile every attempt before forecasting')
    plan, _, _ = registered()
    verify_dose_sources(root.parent, plan)
    earlier_charge = read(root / 'earlier-usage.json')['allocation_cpu_seconds']
    if earlier_charge != plan['pilot']['historical_spent_seconds']:
        raise ValueError('pilot ledger omits previously spent CPU')
    runs = pilot_runs()
    indexed, allocations, build, spent, reservations = account(root, runs)
    if earlier_charge + reservations > plan['pilot']['cpu_hour_limit_including_reservations'] * 3600:
        raise ValueError('cumulative pilot reservation exceeds its limit')
    previous_path = root.parent / 'costs/pilot-costs.csv'
    if digest(previous_path) != read(HERE / 'final-plan.json')['evidence_sha256']['costs/pilot-costs.csv']:
        raise ValueError('earlier pilot evidence changed')
    with previous_path.open(newline='') as source:
        previous = {(row['task'], row['arm']): row['rows_sha256'] for row in csv.DictReader(source)}
    costs, identities, reproductions, shares = measure(root, archives, runs, plan, indexed, allocations, build, previous)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'pilot-costs.csv', list(costs.values()))
    atomic_json(output / 'archive-identity.json', identities)
    atomic_json(output / 'earlier-pilot-identity.json', reproductions)
    matching = dose_match(shares, plan)
    write_csv(output / 'dose-match.csv', matching)
    failing = [row for row in matching if row['acceptance_checked'] and not row['within_tolerance']]
    if failing:
        raise ValueError(f'dose match missed the registered tolerance in {len(failing)} cells')
    archive_cost_path = archives / 'trajectory-utility-proportions/registered-analysis/run-costs.csv'
    if digest(archive_cost_path) != plan['pilot']['archive_cost_sha256']:
        raise ValueError('archive cost evidence checksum differs')
    with archive_cost_path.open(newline='') as source:
        estimates, limits, summary = forecast(csv.DictReader(source), costs, plan, spent + earlier_charge)
    summary.update(pilot_reserved_cpu_seconds=reservations, measurement_commit=build['assignment']['commit'],
                   build_charge_seconds=int(indexed[str(build['array_id'])]['CPUTimeRAW']),
                   earlier_pilot_charge_seconds=earlier_charge,
                   amended_pilot_charge_seconds=spent,
                   peak_cumulative_pilot_commitment_seconds=earlier_charge + reservations,
                   amended_pilot_measurement_cpu_seconds=spent - int(indexed[str(build['array_id'])]['CPUTimeRAW']),
                   amendment_sha256=digest(AMENDMENT),
                   excluded_archive_fields=sorted(OMIT) + ['goal_reach', 'utility CPU', 'extended evaluation CPU',
                                                             'extended cap when absent from the original'])
    write_csv(output / 'forecast-runs.csv', estimates)
    write_csv(output / 'time-limits.csv', limits)
    atomic_json(output / 'forecast.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('archives', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.root, args.archives, args.output)
