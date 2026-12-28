import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import csv
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, median, stdev

from registered_inputs import (ADAPTIVE, CONFIGS, FIXED, GRIDS, GROUPS, HALF, PHASE_8,
                               PLAN, QUARTER, S1, SCHEDULED, SEEDS, measurements, pm, table_meta)
from study import HERE, atomic_json, digest, read
from grid_protocol import T19

CAPS = ('registered', 'extended')
METRICS = ('primary', 'final')
PROBE_COLUMNS = ('probe_s', 'probe_lambda', 'training_block_success', 'probe_interaction_share', 'probe_cpu_share')
THRESHOLD_TOLERANCE = 1e-12


def at_least(value, threshold):
    return value >= threshold or isclose(value, threshold, rel_tol=0, abs_tol=THRESHOLD_TOLERANCE)


def interval(values):
    count = len(values)
    if count not in (5, 20):
        raise ValueError('registered intervals require 5 or 20 paired seeds')
    finite = [value for value in values if value is not None and isfinite(value)]
    if len(finite) != count:
        return dict(n=len(finite), mean=None, se=None, ci_low=None, ci_high=None)
    center = mean(finite)
    se = stdev(finite) / sqrt(count)
    critical = 2.7764451051977987 if count == 5 else T19
    return dict(n=count, mean=center, se=se, ci_low=center - critical * se, ci_high=center + critical * se)


def differences(left, right):
    return [a - b if a is not None and b is not None else None for a, b in zip(left, right, strict=True)]


def arms_for(task, cap):
    fixed = FIXED[CONFIGS[task]['group']]
    if cap == 'registered':
        return ADAPTIVE, SCHEDULED, fixed, PHASE_8, S1
    return (ADAPTIVE, SCHEDULED, QUARTER, PHASE_8) if fixed == QUARTER else (ADAPTIVE, SCHEDULED, PHASE_8)


def contrasts(group, cap):
    fixed = FIXED[group]
    options = ((1, ADAPTIVE, fixed), (2, ADAPTIVE, SCHEDULED), (3, SCHEDULED, fixed),
               (4, ADAPTIVE, PHASE_8), (5, ADAPTIVE, S1))
    if cap == 'registered':
        return options
    return tuple(entry for entry in options if entry[0] in (2, 4) or (fixed == QUARTER and entry[0] in (1, 3)))


def speed_points(points, means, benchmark):
    first = next((point for point, value in zip(points, means, strict=True) if at_least(value, .95)), None)
    held = next((point for index, point in enumerate(points) if at_least(min(means[index:]), .95)), None)
    match = next((point for point, value in zip(points, means, strict=True)
                  if benchmark is not None and value >= benchmark), None)
    return dict(first_095=first, sustained_095=held, reaches_s1_final=match)


def verdict(positive, negative, count):
    if count < 2 or (positive and negative):
        return None
    if positive >= (count + 1) // 2:
        return 'improves'
    if negative >= (count + 1) // 2:
        return 'worsens'
    return 'not shown'


def aggregate_comparisons(rows):
    grouped = defaultdict(list)
    for result in rows:
        key = tuple(result[field] for field in ('group', 'grid', 'test_cap', 'contrast', 'measure'))
        grouped[key].append(result)
    for (group, grid, cap, contrast, measure), entries in grouped.items():
        eligible = [row for row in entries if row['counted']]
        plus = sum(row['ci_low'] > 0 for row in eligible)
        minus = sum(row['ci_high'] < 0 for row in eligible)
        count = len(eligible)
        yield dict(group=group, grid=grid, test_cap=cap, contrast=contrast, measure=measure,
                   n=count, A_plus=plus, A_minus=minus, verdict=verdict(plus, minus, count))


def success_tables(scores, refs):
    results = defaultdict(list)
    for task, cfg in CONFIGS.items():
        points, ref = cfg['targets'], refs[task]
        registered_floor = {}
        for grid in GRIDS:
            for cap in CAPS:
                meta = dict(table_meta(task), grid=grid, test_cap=cap,
                            cap_steps=cfg['cap'] if cap == 'registered' else 100)
                finals, curves, metrics = {}, {}, {}
                for arm in arms_for(task, cap):
                    matrix = [[scores[grid, task, arm, seed, point] for point in points] for seed in SEEDS]
                    metrics[arm] = dict(primary=[mean(row[cap] for row in fold) for fold in matrix],
                                        final=[fold[-1][cap] for fold in matrix])
                    for measure, values in metrics[arm].items():
                        stats = interval(values)
                        results['arm-success'].append(dict(meta, arm=arm, measure=measure, **stats))
                        if measure == 'final':
                            finals[arm] = stats
                    curves[arm] = []
                    for point, fold in zip(points, zip(*matrix, strict=True), strict=True):
                        success = mean(row[cap] for row in fold)
                        steps = mean(row[cap + '_steps'] for row in fold)
                        curves[arm].append(success)
                        results['curves'].append(dict(meta, arm=arm, nominal_step=point, success=success,
                                                      mean_steps=steps, mean_shortest_path=ref['shortest'],
                                                      mean_steps_over_shortest=steps / ref['shortest']))
                benchmark = finals[S1]['mean'] if S1 in finals else None
                for arm, curve in curves.items():
                    results['speed'].append(dict(meta, arm=arm, s1_final=benchmark, **speed_points(points, curve, benchmark)))
                floor = max(Fraction(x['ci_low']) for x in finals.values()) <= ref[cap]
                if grid == 'total':
                    registered_floor[cap] = floor
                if grid == 'training' and cap == 'extended':
                    continue
                for number, left, right in contrasts(cfg['group'], cap):
                    at_floor = registered_floor[cap] if number == 3 else floor
                    ceiling = at_least(min(finals[left]['mean'], finals[right]['mean']), .99)
                    tags = dict(meta, contrast=number, treatment=left, reference=right, ceiling=ceiling,
                                floor=at_floor, too_easy=ref['easy'], random_floor_exact=str(ref[cap]))
                    for measure in METRICS:
                        counted = not (at_floor or (ref['easy'] if measure == 'primary' else ceiling))
                        values = differences(metrics[left][measure], metrics[right][measure])
                        results['comparisons'].append(dict(tags, measure=measure, counted=counted, **interval(values)))
                        results['paired-differences'].extend(dict(tags, measure=measure, seed=seed, difference=value)
                                                             for seed, value in zip(SEEDS, values, strict=True))
    results['grouped'] = list(aggregate_comparisons(results['comparisons']))
    return results


def checkpoints_by_group():
    for group in GROUPS:
        mazes = {task: cfg['targets'] for task, cfg in CONFIGS.items() if cfg['group'] == group}
        for target in sorted({step for points in mazes.values() for step in points}):
            yield group, target, [task for task in mazes if target in mazes[task]]


def time_view(scores):
    for group, point, mazes in checkpoints_by_group():
        for grid in GRIDS:
            for contrast, left, right in contrasts(group, 'registered'):
                paired = [mean(scores[grid, task, left, seed, point]['registered']
                               - scores[grid, task, right, seed, point]['registered'] for task in mazes)
                          for seed in SEEDS]
                yield dict(group=group, grid=grid, nominal_step=point, contrast=contrast,
                           treatment=left, reference=right, mazes=len(mazes), **interval(paired))


def distance_view(distances):
    for group, point, mazes in checkpoints_by_group():
        for contrast, left, right in contrasts(group, 'registered'):
            seeds = SEEDS if contrast in (2, 4) else SEEDS[:5]
            common = [task for task in mazes
                      if all((task, arm, seed, point) in distances for arm in (left, right) for seed in seeds)]
            if contrast in (2, 4) and common != mazes:
                raise ValueError('20-seed distance contrast lacks registered pair records')
            for label, _, _ in pm.BINS:
                per_arm = {}
                for arm in (left, right):
                    values = []
                    for seed in seeds:
                        parts = [sums for task in common for distance, sums in distances[task, arm, seed, point].items()
                                 if pm.distance_bin(distance) == label]
                        values.append(pm.measures(pm.combine(parts)) if parts else {})
                    per_arm[arm] = values
                for metric in ('F', 'value_error', 'success'):
                    a = [value.get(metric) for value in per_arm[left]]
                    b = [value.get(metric) for value in per_arm[right]]
                    yield dict(group=group, grid='total', nominal_step=point, contrast=contrast, treatment=left,
                               reference=right, distance_bin=label, measure=metric, mazes=len(common),
                               registered_seed_count=len(seeds), **interval(differences(a, b)))


def predictions_t(scores, counters):
    shares = {(row['task'], row['seed'], row['nominal_step']): row['share.nominal_interval.mean_lambda']
              for row in counters if row['arm'] == ADAPTIVE and row['grid'] == 'training'}
    for task, cfg in CONFIGS.items():
        group = cfg['group']
        fixed_lambda = PLAN['references'][group]['share']
        for name, points in [('T1', (1000, 3000)), ('T2', (30000, 100000, 300000))]:
            if name == 'T2' and group != 'no_aliasing':
                continue
            for point in points:
                requested = mean(shares[task, seed, point] for seed in SEEDS)
                delta = requested - fixed_lambda
                base = dict(table_meta(task), grid='training', prediction=name, nominal_step=point,
                            mean_lambda=requested, fixed_lambda=fixed_lambda, delta_lambda=delta)
                if not at_least(abs(delta), .1):
                    yield dict(base, entered=False, expected_sign=None, verdict=None, **interval([None] * 20))
                    continue
                sign = (1 if delta > 0 else -1) * (-1 if name == 'T1' else 1)
                a = [scores['training', task, ADAPTIVE, seed, point]['registered'] for seed in SEEDS]
                b = [scores['training', task, FIXED[group], seed, point]['registered'] for seed in SEEDS]
                stats = interval(differences(a, b))
                yield dict(base, entered=True, expected_sign=sign, verdict=pm.judge(stats, sign), **stats)


def prediction_counts(rows):
    groups = defaultdict(Counter)
    for row in rows:
        groups[row['group'], row['prediction']][row['verdict'] or 'excluded'] += 1
    keys = (*pm.VERDICTS, 'excluded')
    return [dict(group=group, prediction=prediction, **{key: counts[key] for key in keys})
            for (group, prediction), counts in groups.items()]


def readings(grouped):
    registered = {(row['group'], row['grid'], row['measure'], row['contrast']): row for row in grouped
                  if row['test_cap'] == 'registered'}
    effects = {'improves', 'worsens'}
    for group in GROUPS:
        for measure in METRICS:
            for contrast in range(1, 6):
                total = registered[group, 'total', measure, contrast]
                training = registered[group, 'training', measure, contrast]
                whole, learning = total['verdict'], training['verdict']
                yield dict(group=group, measure=measure, contrast=contrast,
                           total_A_plus=total['A_plus'], total_A_minus=total['A_minus'], total_n=total['n'],
                           training_A_plus=training['A_plus'], training_A_minus=training['A_minus'],
                           training_n=training['n'], total_verdict=whole, training_verdict=learning,
                           steering_versus_fixed=whole if contrast == 1 and whole in effects else None,
                           responding_matters=contrast == 2 and learning in effects,
                           probe_pays=contrast == 2 and whole == 'improves',
                           path_matters=contrast == 3 and whole in effects,
                           greedy_signal_beats_training_signal=contrast == 4 and whole == 'improves',
                           probe_cost_removes_effect=learning in effects and whole not in effects)


def aggregate_probe(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['task'], row['grid'], row['nominal_step']].append(row)
    for (task, grid, point), seeds in groups.items():
        if sorted(row['seed'] for row in seeds) != SEEDS or len({row['checkpoint_time_basis'] for row in seeds}) != 1:
            raise ValueError('probe summary requires the same 20 seeds and accounting basis')
        yield dict(table_meta(task), grid=grid, nominal_step=point, n=len(seeds),
                   checkpoint_time_basis=seeds[0]['checkpoint_time_basis'],
                   **{field: mean(row[field] for row in seeds) for field in PROBE_COLUMNS})


def cost_tables(costs):
    individual, by_maze = [], defaultdict(list)
    for (task, arm, seed), fields in sorted(costs.items()):
        s1 = costs[task, S1, seed]['process_cpu_seconds']
        cpu, probe = fields['process_cpu_seconds'], fields['probe_cpu_seconds']
        if not 0 <= probe <= cpu or cpu <= 0 or s1 <= 0:
            raise ValueError('invalid whole-process CPU cost')
        row = dict(table_meta(task), arm=arm, seed=seed, **fields, process_to_s1=cpu / s1,
                   process_less_probe_to_s1=(cpu - probe) / s1, probe_cpu_share=probe / cpu)
        individual.append(row)
        by_maze[task, arm].append(row)
    return individual, [dict(table_meta(task), arm=arm,
                             median_process_to_s1=median(row['process_to_s1'] for row in rows),
                             median_process_less_probe_to_s1=median(row['process_less_probe_to_s1'] for row in rows),
                             median_probe_cpu_share=median(row['probe_cpu_share'] for row in rows),
                             peak_rss_kib=max(row['peak_rss_kib'] for row in rows))
                        for (task, arm), rows in by_maze.items()]


def carried(scores):
    result, validation_rows = {}, []
    for group in GROUPS:
        baseline = HALF if group == 'no_aliasing' else PHASE_8
        order = (baseline, SCHEDULED, ADAPTIVE)
        mazes = [task for task, cfg in CONFIGS.items() if cfg['group'] == group]
        values = {}
        for arm in order:
            maze_means = []
            for task in mazes:
                seed_means = [mean(scores['total', task, arm, seed, point]['validation']
                                   for point in CONFIGS[task]['targets']) for seed in SEEDS]
                maze_means.append(mean(seed_means))
                validation_rows.extend(dict(table_meta(task), grid='total', arm=arm, seed=seed,
                                            validation_primary=value)
                                       for seed, value in zip(SEEDS, seed_means, strict=True))
            values[arm] = mean(maze_means)
        chosen = next(arm for arm in order if max(values.values()) - values[arm] <= THRESHOLD_TOLERANCE)
        result[group] = dict(means=values, carried=chosen)
    return result, validation_rows


def write_csv(path, rows):
    rows = list(rows)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def analyze(runs, archives, output):
    final, approval, schedule, waves = (read(HERE / name) for name in (
        'final-plan.json', 'grid-authorization.json', 'schedule.json', 'grid-waves.json'))
    if (approval['cpu_hour_limit'] != 1200 or approval['final_plan_sha256'] != digest(HERE / 'final-plan.json')
            or any(final[name + '_sha256'] != digest(HERE / filename) for name, filename in
                   (('draft', 'plan.json'), ('schedule', 'schedule.json'), ('grid_waves', 'grid-waves.json')))):
        raise ValueError('registered analysis has different plan inputs')
    scores, distances, counters, write_distances, probes, costs, refs, accounting, identities = measurements(
        runs, archives, final, approval, schedule, waves)
    tables = success_tables(scores, refs)
    predictions = list(predictions_t(scores, counters))
    rollup, per_seed = carried(scores)
    cost_runs, costs_by_maze = cost_tables(costs)
    tables.update({'time-view': time_view(scores), 'distance-view': distance_view(distances),
                   'counters': counters, 'write-distances': write_distances, 'predictions': predictions,
                   'prediction-counts': prediction_counts(predictions), 'probe-checkpoints': probes,
                   'probe-view': aggregate_probe(probes), 'readings': readings(tables['grouped']),
                   'validation-carry-seeds': per_seed, 'run-costs': cost_runs, 'costs': costs_by_maze})
    output.mkdir(exist_ok=False, parents=True)
    for name, rows in sorted(tables.items()):
        write_csv(output / f'{name}.csv', rows)
    atomic_json(output / 'carry.json', rollup)
    atomic_json(output / 'accounting-summary.json', accounting)
    atomic_json(output / 'pilot-archive-identity.json', identities)
    entries = {path.name: digest(path) for path in sorted(output.iterdir())}
    atomic_json(output / 'table-checksums.json', entries)


def main():
    parser = argparse.ArgumentParser()
    for name in ('runs', 'archives', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    analyze(args.runs, args.archives, args.output)


if __name__ == '__main__':
    main()
