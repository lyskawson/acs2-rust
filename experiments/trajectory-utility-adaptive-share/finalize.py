import argparse
import csv
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean

from pilot import training_records
from study import (ADAPTIVE, HERE, RANDOM, SCHEDULED, STUDY, archive_identity_rows, calibrate,
                   compare_identity, digest, pilot_runs, read, registration, run_key)
from grid_protocol import atomic_json
from waves import plan_waves


SCHEDULE = HERE / 'schedule.json'
FINAL = HERE / 'final-plan.json'


def register_schedule(runs):
    plan, configs, _ = registration()
    source = runs / 'adaptive-training.json'
    mazes = calibrate(read(source), {task: cfg['targets'] for task, cfg in configs.items()},
                      plan['pilot']['adaptive_seeds'])
    result = dict(study=STUDY, pilot_training_sha256=digest(source), mazes=mazes)
    if read(runs / 'scheduled-calibration.json') != result:
        raise ValueError('the WCSS schedule differs from the training records')
    if SCHEDULE.exists() and read(SCHEDULE) != result:
        raise ValueError('schedule already registered with different values')
    atomic_json(SCHEDULE, result)
    return result


def verify_copy(root):
    manifest = root / 'cluster-manifest.sha256'
    paths = set()
    for line in manifest.read_text().splitlines():
        expected, file = line.split('  ', 1)
        path = (root / file).resolve()
        if not path.is_relative_to(root.resolve()) or path in paths or digest(path) != expected:
            raise ValueError(f'cluster copy identity differs for {file}')
        paths.add(path)
    if len(paths) < 180 or manifest.resolve() in paths:
        raise ValueError('incomplete cluster copy manifest')
    return dict(files=len(paths), manifest_sha256=digest(manifest))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def costs_from_archive(root, plan, configs):
    records = {}
    for relative, expected in plan['archived_cost_sources_sha256'].items():
        path = root / relative
        if digest(path) != expected:
            raise ValueError(f'archive cost source changed: {relative}')
        half = relative.startswith('trajectory-utility-measures/')
        source_arm = RANDOM if half else RANDOM + '_p1of4'
        elapsed = 'measurement_step_or_allocation_cpu_seconds' if half else 'slurm_cpu_seconds'
        group = 'no_aliasing' if half else 'aliasing'
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                task = row['task']
                if row['arm'] == source_arm and configs[task]['group'] == group:
                    key = task, int(row['seed'])
                    cost = float(row['process_cpu_seconds']), float(row[elapsed])
                    if key in records or not all(isfinite(x) and x > 0 for x in cost):
                        raise ValueError(f'invalid archive cost: {key}')
                    records[key] = cost
    if set(records) != {(task, seed) for task in configs for seed in plan['seeds']}:
        raise ValueError('incomplete archive cost index')
    return records


def process_time(path):
    usage = read(path)
    if usage['peak_rss_unit'] != 'kib' or usage['peak_rss'] <= 0:
        raise ValueError('invalid peak RSS accounting')
    cpu = usage['user_cpu_seconds'] + usage['system_cpu_seconds']
    if not isfinite(cpu) or cpu <= 0:
        raise ValueError('invalid process CPU accounting')
    return cpu, usage['peak_rss']


def collect_costs(runs, archives, plan, configs):
    accounting = read(runs / 'accounting.json')
    if accounting['pending'] or accounting['failed'] or accounting['reserved_seconds'] or (runs / 'STOP.json').exists():
        raise ValueError('pilot accounting is incomplete or failed')
    if len(accounting['records']) != 182 or len({row['JobIDRaw'] for row in accounting['records']}) != 182:
        raise ValueError('pilot accounting must cover the build, calibration and every allocated run once')
    allocation = {row['JobIDRaw']: row for row in accounting['records']}
    costs = []
    identities = []
    for phase in ('adaptive', 'scheduled'):
        for run in pilot_runs(phase, plan, configs):
            attempt = runs / 'attempts' / run_key(run)
            launch = read(attempt / 'run.json')
            completion = read(attempt / 'completion.json')
            rows_path = attempt / 'rows.jsonl'
            if launch['run'] != run or completion['checkpoints'] != run['targets'] or digest(rows_path) != completion['rows_sha256']:
                raise ValueError(f'pilot artifacts differ for {run_key(run)}')
            job = allocation[launch['job']]
            cpu, memory = process_time(attempt / 'process-resources.json')
            rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
            final = rows[-1]
            costs.append(dict(task=run['task'], arm=run['arm'], seed=run['seed'],
                              allocation_id=job['JobID'], allocation_id_raw=job['JobIDRaw'],
                              process_cpu_seconds=cpu, charged_cpu_seconds=int(job['CPUTimeRAW']),
                              elapsed_seconds=int(job['ElapsedRaw']), limit_seconds=run['limit'],
                              peak_rss_kib=memory, utility_cpu_seconds=final['trajectory_utility']['cost']['cpu_seconds'],
                              test_100_cpu_seconds=final['test_caps']['extended']['cumulative_cpu_seconds']))
            if 'lambda_constant' in run:
                reference = plan['pilot']['identity'][run['task']]
                original = archive_identity_rows(archives, reference, run['targets'])
                result = compare_identity(rows, original, run)
                identities.append(dict(task=run['task'], study=reference['study'], share=reference['share'],
                                       archive_rows=reference['rows'], sha256=reference['sha256'], **result))
    return accounting, costs, identities


def forecast(plan, configs, archived, costs):
    pilot = {(row['task'], row['arm'], row['seed']): row for row in costs if row['arm'] in (ADAPTIVE, SCHEDULED)}
    estimates = []
    margin = plan['forecast']['attempt_spread']
    for task in configs:
        adaptive = [pilot[task, ADAPTIVE, seed] for seed in plan['pilot']['adaptive_seeds']]
        scheduled = pilot[task, SCHEDULED, 42]
        maximum_archive = max(archived[task, seed][1] for seed in plan['seeds'])
        ratios = [row['process_cpu_seconds'] / archived[task, row['seed']][0] for row in adaptive]
        ratio_scheduled = scheduled['process_cpu_seconds'] / archived[task, 42][0]
        seed_42_adaptive = pilot[task, ADAPTIVE, 42]
        relative_wall = max(1.0, scheduled['elapsed_seconds'] / seed_42_adaptive['elapsed_seconds'])
        max_adaptive_elapsed = max(row['elapsed_seconds'] for row in adaptive)
        for arm, expected_ratio, envelope in (
                (ADAPTIVE, mean(ratios), max(max_adaptive_elapsed, maximum_archive * max(1.0, *ratios))),
                (SCHEDULED, ratio_scheduled,
                 max(scheduled['elapsed_seconds'], max_adaptive_elapsed * relative_wall,
                     maximum_archive * max(1.0, ratio_scheduled)))):
            limit = ceil((margin * envelope + 120) / 60) * 60
            for seed in plan['seeds']:
                if (task, arm, seed) not in pilot:
                    estimates.append(dict(task=task, arm=arm, seed=seed, expected_cpu_seconds=archived[task, seed][0] * expected_ratio,
                                          envelope_seconds=envelope, limit_seconds=limit))
    if len(estimates) != plan['remaining_runs']:
        raise ValueError('incorrect number of remaining runs')
    return estimates


def share_ranges(maze, config, schedule, records):
    nominal = schedule['mazes'][maze]['lambda']
    actual = [[record['share']['since_previous_checkpoint']['mean_lambda']
               for record in records if record['task'] == maze and record['nominal_step'] == point]
              for point in config['targets']]
    actual_mean = list(map(mean, actual))
    per_seed_bins = [record['share']['nominal_interval']['mean_lambda'] for record in records if record['task'] == maze]
    return dict(task=maze, group=config['group'], nominal_min=min(nominal), nominal_max=max(nominal),
                nominal_span=max(nominal)-min(nominal), actual_min=min(actual_mean), actual_max=max(actual_mean),
                seed_interval_min=min(per_seed_bins), seed_interval_max=max(per_seed_bins))


def finish(runs, archives, other_jobs):
    plan, configs, _ = registration()
    copies = verify_copy(runs)
    schedule = read(SCHEDULE)
    adaptive = read(runs / 'adaptive-training.json')
    if training_records('adaptive', runs, plan, configs) != adaptive:
        raise ValueError('training inputs differ from verified pilot artifacts')
    if register_schedule(runs) != schedule:
        raise ValueError('schedule forecast must use the previously registered schedule')
    accounting, costs, identities = collect_costs(runs, archives, plan, configs)
    archived = costs_from_archive(archives, plan, configs)
    forecasts = forecast(plan, configs, archived, costs)
    waves = plan_waves(forecasts, other_jobs)
    wave_records = [dict(wave=index+1, tasks=len(wave),
                         reserved_cpu_seconds=sum(row['limit_seconds'] for row in wave),
                         runs=[{key: row[key] for key in ('task', 'arm', 'seed', 'limit_seconds')} for row in wave])
                    for index, wave in enumerate(waves)]
    ranges = [share_ranges(maze, cfg, schedule, adaptive) for maze, cfg in configs.items()]
    results = runs / 'pilot-summary'
    results.mkdir(exist_ok=True)
    write_csv(results / 'costs.csv', costs)
    write_csv(results / 'forecast.csv', forecasts)
    write_csv(results / 'adaptive-share-ranges.csv', ranges)
    atomic_json(results / 'identity.json', identities)
    atomic_json(results / 'copy-verification.json', copies)
    atomic_json(results / 'waves.json', wave_records)
    ledgers = [read(path) for path in (runs / 'submissions').glob('*.json')]
    report = dict(study=STUDY, stage='grid_pending_approval', draft_sha256=digest(HERE / 'plan.json'),
                  schedule_sha256=digest(SCHEDULE), measurement=read(runs / 'build/binary.json'),
                  tables={path.name: digest(path) for path in sorted(results.iterdir())},
                  pilot=dict(completed_runs=len(costs), charged_cpu_seconds=accounting['spent_seconds'] + accounting['earlier_cpu_seconds'],
                             earlier_cpu_seconds=accounting['earlier_cpu_seconds'],
                             maximum_committed_cpu_seconds=max(row['committed_cpu_seconds'] for row in ledgers),
                             identity_rows=sum(row['rows'] for row in identities)),
                  forecast=dict(remaining_runs=len(forecasts), attempt_spread=plan['forecast']['attempt_spread'],
                                method='Forecast each archive seed CPU cost using the observed adaptive mean or scheduled seed-42 same-seed CPU ratio. For limits use the largest measured elapsed time and scaled archive envelope, multiply by 1.80, add 120 s, and round up to minutes.',
                                expected_cpu_seconds=sum(row['expected_cpu_seconds'] for row in forecasts),
                                reservation_seconds=sum(row['limit_seconds'] for row in forecasts)+60*(len(waves)-1),
                                waves=[len(wave) for wave in waves], other_account_jobs=other_jobs,
                                dependency='Each nonfinal wave ends in a held one-task afterok array. Admit its successor while that array is known and only then release the hold. Count all account jobs before admitting each wave.'))
    atomic_json(FINAL, report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['schedule', 'finish'])
    parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--archives', type=Path)
    parser.add_argument('--other-jobs', type=int)
    args = parser.parse_args()
    if args.action == 'schedule':
        print('schedule registered for', len(register_schedule(args.runs)['mazes']), 'mazes')
    else:
        if args.archives is None or args.other_jobs is None:
            parser.error('finish requires archives and the current job count external to this study')
        report = finish(args.runs, args.archives, args.other_jobs)
        print({key: report[key] for key in ('pilot', 'forecast')})


if __name__ == '__main__':
    main()
