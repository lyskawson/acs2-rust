import argparse
import csv
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median, stdev
import sys

from dose import check_dose, realized_tu_share
from finalize import csv_file, diagnostic_records
from registered_inputs import (archived_indices, archived_measurements, current_measurements,
                               reference_costs, require_digest, verified_new_cells)
from study import (ARMS, EPISODE, EXPERIMENTS, FULL, NEW, S1, VALUES, atomic_json,
                   read, rows, verify_identity)

ABLATION = EXPERIMENTS / 'per-goal-reward-ablation'
PAIR_STUDY = EXPERIMENTS / 'trajectory-utility-pair-decisions'
sys.path[:0] = [str(PAIR_STUDY), str(ABLATION)]

from grid_protocol import T19
import pair_measures as pairs
from pair_sources import pair_universe
from register_protocol import exact_floor

SEEDS = tuple(range(42, 62))
PILOT_SEEDS = SEEDS[:5]
T4 = 2.7764451051977987
CONTRASTS = ((1, FULL, VALUES), (2, FULL, EPISODE), (3, EPISODE, VALUES), (4, VALUES, S1))
SUCCESS_MEASURES = ('primary', 'final')
CAPS = ('registered', 'extended')
GROUPS = ('no_aliasing', 'aliasing')
GEOMETRY_SHA = '780f97d77ec58ab563cd61c424188d016cf85c5138f0a440db3426773e42ff70'
LABELS_SHA = '141deaf403b0ef3012d2e130217e3de4ab64390c5d1a2ac3d2ac1646edca47ce'


def interval(values):
    critical = {5: T4, 20: T19}[len(values)]
    valid = [value for value in values if value is not None]
    if len(valid) != len(values):
        return dict(n=len(valid), mean=None, se=None, ci_low=None, ci_high=None)
    if not all(map(isfinite, valid)):
        raise ValueError('registered interval requires finite observations')
    center = mean(valid)
    se = stdev(valid) / sqrt(len(valid))
    return dict(n=len(valid), mean=center, se=se, ci_low=center-critical*se, ci_high=center+critical*se)


def subtract(left, right):
    if left is None or right is None:
        return None
    return left - right


def verify_decomposition(metrics, tolerance=1e-12):
    errors = []
    for task, measure, seed in sorted(metrics):
        full, values, episode = (metrics[task, measure, seed][arm] for arm in (FULL, VALUES, EPISODE))
        error = abs((full-values) - ((full-episode) + (episode-values)))
        if not isfinite(error) or error > tolerance:
            raise ValueError(f'contrast decomposition failed for {(task, measure, seed)}')
        errors.append(error)
    return dict(cells=len(errors), absolute_tolerance=tolerance, maximum_absolute_difference=max(errors))


def ease_label(archives):
    path = archives / 'per-goal-reward-ablation/registered-analysis/labels.csv'
    with require_digest(path, LABELS_SHA).open(newline='') as stream:
        return {row['task']: row['too_easy'] == 'True' for row in csv.DictReader(stream)}


def description_geometry(configs):
    source = {row['task']: row for row in read(require_digest(ABLATION / 'geometry.json', GEOMETRY_SHA))}
    results = {}
    for task, cfg in configs.items():
        maze = source[task]
        block = cfg['registration']['blocks']['test']
        pool = {tuple(row['goal']): [tuple(start) for start in row['starts']] for row in block['goal_starts']}
        cell_index = {tuple(cell): index for index, cell in enumerate(maze['walkable_cells'])}
        count = sum(map(len, pool.values()))
        shortest = [maze['distances'][cell_index[start]][cell_index[goal]]
                    for goal, starts in pool.items() for start in starts]
        floor = Fraction(block['random_floor_exact'])
        if (count != block['evaluation_pairs'] or len(shortest) != count
                or exact_floor(maze, pool, cfg['cap']) != floor):
            raise ValueError(f'per-pair registration differs for {task}')
        results[task] = dict(registered=floor, extended=exact_floor(maze, pool, 100),
                             pairs=count, shortest=mean(shortest))
    return results


def per_pair_totals(test, cfg, task, truths, pair_plan):
    if not test['starts']:
        raise ValueError(f'missing registered test-pair records for {task}')
    universe = pair_universe(test, cfg)
    if sha256(json.dumps(universe).encode()).hexdigest() != pair_plan['test_pair_universe_sha256'][task]:
        raise ValueError(f'test pair universe differs for {task}')
    return pairs.distance_sums(pairs.attach(test['starts'], truths[task]))


def record_scores(cell, rows, cfg, geom, is_archive, truths, pair_plan, scores, distance, shares):
    task, arm, seed = cell
    if [row['nominal_step'] for row in rows] != cfg['targets']:
        raise ValueError(f'checkpoint mismatch for {cell}')
    for row in rows:
        point = row['nominal_step']
        test = row['evaluation_blocks']['test']
        if (row['task'], row['agent'], row['seed'], row['cap'], test['evaluation_pairs']) != (
                task, arm, seed, cfg['cap'], geom['pairs']):
            raise ValueError(f'row identity differs for {cell}')
        entry = scores.setdefault(cell + (point,), {})
        if is_archive or arm in NEW:
            success = test['success']
            entry.update(registered=success, knowledge=row['knowledge'],
                         registered_steps=success * (test['mean_success_steps'] or 0) + (1-success) * cfg['cap'])
            if arm != S1:
                shares[cell + (point,)] = realized_tu_share(row)
            if arm in NEW or seed in PILOT_SEEDS:
                distance[cell + (point,)] = per_pair_totals(test, cfg, task, truths, pair_plan)
        if not is_archive:
            extended = row['test_caps']['extended']
            entry.update(extended=extended['success'], extended_steps=extended['mean_steps'])


def metadata(task, configs, names):
    return dict(task=task, maze=names[task], group=configs[task]['group'])


def condition_tags(task, arms, confounded):
    tags = {arm: confounded[task, arm] for arm in arms if (task, arm) in confounded}
    return dict(confounded_by_dose=bool(tags), dose_differences=json.dumps(tags, sort_keys=True))


def speed(points, values, baseline):
    return dict(
        first_095=next((point for point, value in zip(points, values) if value >= .95), None),
        sustained_095=next((point for i, point in enumerate(points) if min(values[i:]) >= .95), None),
        reaches_s1_final=next((point for point, value in zip(points, values) if value >= baseline), None),
    )


def group_summary(comparisons):
    groups = defaultdict(list)
    for row in comparisons:
        groups[row['group'], row['test_cap'], row['contrast'], row['measure']].append(row)
    for (group, cap, contrast, measure), rows in groups.items():
        counted = [row for row in rows if row['counted']]
        plus = sum(row['ci_low'] > 0 for row in counted)
        minus = sum(row['ci_high'] < 0 for row in counted)
        count = len(counted)
        direction = 'counts'
        if count >= 2 and not (plus and minus):
            if plus >= (count + 1) // 2:
                direction = 'improves'
            elif minus >= (count + 1) // 2:
                direction = 'worsens'
            else:
                direction = 'not shown'
        yield dict(group=group, test_cap=cap, contrast=contrast, measure=measure,
                   n=count, A_plus=plus, A_minus=minus, reading=direction,
                   confounded_by_dose=sum(row['confounded_by_dose'] for row in rows))


def success_tables(scores, configs, names, geoms, ease, confounded):
    tables = defaultdict(list)
    decomposition = defaultdict(dict)
    for task, cfg in sorted(configs.items()):
        points = cfg['targets']
        for cap in CAPS:
            meta = dict(metadata(task, configs, names), test_cap=cap,
                        cap_steps=cfg['cap'] if cap == 'registered' else 100)
            arms = ARMS if cap == 'registered' else (FULL, *NEW)
            geom = geoms[task]
            metrics = {}
            final = {}
            curves = {}
            for arm in arms:
                seeds = PILOT_SEEDS if cap == 'extended' and arm == FULL else SEEDS
                matrix = [[scores[task, arm, seed, point] for point in points] for seed in seeds]
                metrics[arm] = dict(primary=[mean(row[cap] for row in seed) for seed in matrix],
                                    final=[seed[-1][cap] for seed in matrix])
                for measure, values in metrics[arm].items():
                    stats = interval(values)
                    tables['arm-success'].append(dict(meta, arm=arm, measure=measure, **stats))
                    if measure == 'final':
                        final[arm] = stats
                    if cap == 'registered':
                        for seed, value in zip(seeds, values):
                            decomposition[task, measure, seed][arm] = value
                curves[arm] = []
                for point, fold in zip(points, zip(*matrix)):
                    success = interval([row[cap] for row in fold])
                    steps = mean(row[cap+'_steps'] for row in fold)
                    curves[arm].append(success['mean'])
                    tables[f'curves-{cap}'].append(dict(meta, arm=arm, nominal_step=point,
                        **success, mean_steps=steps, mean_shortest_path=geom['shortest'],
                        mean_steps_over_shortest=steps/geom['shortest']))
                    if cap == 'registered':
                        tables['knowledge'].append(dict(meta, arm=arm, nominal_step=point,
                                                      **interval([row['knowledge'] for row in fold])))
            if cap == 'registered':
                baseline = final[S1]['mean']
                for arm, curve in curves.items():
                    tables['speed'].append(dict(meta, arm=arm, s1_final=baseline, **speed(points, curve, baseline)))
            comparison_arms = ARMS if cap == 'registered' else NEW
            at_floor = max(Fraction(final[arm]['ci_low']) for arm in comparison_arms) <= geom[cap]
            tables['labels'].append(dict(meta, floor=at_floor, too_easy=ease[task], random_floor_exact=str(geom[cap])))
            for contrast, left, right in CONTRASTS if cap == 'registered' else CONTRASTS[2:3]:
                ceiling = min(final[left]['mean'], final[right]['mean']) >= .99
                tags = dict(meta, contrast=contrast, treatment=left, reference=right, ceiling=ceiling,
                            floor=at_floor, too_easy=ease[task], **condition_tags(task, (left, right), confounded))
                for measure in SUCCESS_MEASURES:
                    counted = not (at_floor or (ease[task] if measure == 'primary' else ceiling))
                    a, b = metrics[left][measure], metrics[right][measure]
                    differences = [subtract(x, y) for x, y in zip(a, b, strict=True)]
                    tables['comparisons'].append(dict(tags, measure=measure, counted=counted, **interval(differences)))
                    tables['paired-differences'].extend(dict(tags, measure=measure, seed=seed, difference=delta)
                       for seed, delta in zip(SEEDS, differences, strict=True))
    tables['grouped'] = list(group_summary(tables['comparisons']))
    return tables, verify_decomposition(decomposition)


def view_groups(configs):
    for group in GROUPS:
        mazes = {task: cfg['targets'] for task, cfg in sorted(configs.items()) if cfg['group'] == group}
        for point in sorted({step for points in mazes.values() for step in points}):
            yield group, point, [task for task in mazes if point in mazes[task]]


def time_view(scores, configs, confounded):
    for group, point, mazes in view_groups(configs):
        for contrast, left, right in CONTRASTS:
            flagged = sum((task, left) in confounded or (task, right) in confounded for task in mazes)
            for measure, field in (('success', 'registered'), ('knowledge', 'knowledge')):
                differences = [mean(scores[task, left, seed, point][field] - scores[task, right, seed, point][field]
                                    for task in mazes) for seed in SEEDS]
                yield dict(group=group, nominal_step=point, contrast=contrast, treatment=left, reference=right,
                           mazes=len(mazes), dose_confounded_mazes=flagged, measure=measure, **interval(differences))


def distance_view(distance, configs, confounded):
    for group, point, mazes in view_groups(configs):
        for contrast, left, right in CONTRASTS:
            seeds = SEEDS if contrast == 3 else PILOT_SEEDS
            flagged = sum((task, left) in confounded or (task, right) in confounded for task in mazes)
            for label, _, _ in pairs.BINS:
                per_arm = {}
                for arm in (left, right):
                    folds = []
                    for seed in seeds:
                        parts = [sums for task in mazes for step, sums in distance[task, arm, seed, point].items()
                                 if pairs.distance_bin(step) == label]
                        folds.append(pairs.measures(pairs.combine(parts)) if parts else {})
                    per_arm[arm] = folds
                for measure in ('F', 'value_error', 'success'):
                    a = [fold.get(measure) for fold in per_arm[left]]
                    b = [fold.get(measure) for fold in per_arm[right]]
                    yield dict(group=group, nominal_step=point, contrast=contrast, treatment=left, reference=right,
                               distance_bin=label, measure=measure, registered_seed_count=len(seeds),
                               dose_confounded_mazes=flagged,
                               **interval([subtract(x, y) for x, y in zip(a, b, strict=True)]))


def cost_tables(costs, archives, configs, names):
    grouped = defaultdict(list)
    per_run = []
    for (task, arm, seed, source), value in sorted(costs.items()):
        baseline = archives[task, S1, seed]['process_cpu_seconds']
        row = dict(metadata(task, configs, names), arm=arm, seed=seed, **value,
                   process_to_s1=value['process_cpu_seconds']/baseline)
        per_run.append(row)
        grouped[task, arm, 'measured' if arm in NEW else source].append(row)
    summary = [dict(metadata(task, configs, names), arm=arm, source=source, n=len(rows),
                    median_process_to_s1=median(row['process_to_s1'] for row in rows),
                    peak_rss_kib=max(row['peak_rss_kib'] for row in rows))
               for (task, arm, source), rows in grouped.items()]
    return per_run, summary


def analyze(runs, archives, output):
    draft, final, configs, preset, paths, account = verified_new_cells(runs)
    names = read(ABLATION / 'maze-names.json')
    geoms = description_geometry(configs)
    pair_plan = read(PAIR_STUDY / 'plan.json')
    truths = {
        task: pairs.ANALYSIS.truth_index(read(require_digest(
            archives / PAIR_STUDY.name / 'analysis' / 'truth' / f'{task}.json',
            pair_plan['truth_models'][task]['sha256'])))
        for task in configs
    }
    sources = archived_indices(archives, draft, configs, SEEDS)
    archived_costs = reference_costs(archives, draft)
    if archived_costs.keys() != sources.keys():
        raise ValueError('archived cost coverage differs from archived rows')
    costs = {cell + ('archive',): val for cell, val in archived_costs.items()}
    scores, distances, shares = {}, {}, {}
    diagnostic_steps, diagnostic_routes, diagnostic_reach = [], [], []
    identity = []
    for cell, measured in archived_measurements(archives, sources):
        task, arm, _ = cell
        record_scores(cell, measured, configs[task], geoms[task], True, truths, pair_plan, scores, distances, shares)
        value = measured[-1]['trajectory_utility']['cost']['cpu_seconds'] if arm == FULL else 0
        costs[cell + ('archive',)]['utility_cpu_seconds'] = value
        if arm == FULL and cell[2] in PILOT_SEEDS:
            path = paths[cell][0]
            current = rows(require_digest(path / 'rows.jsonl', read(path / 'completion.json')['rows_sha256']))
            proof = verify_identity(current, measured, read(path / 'run.json')['run'])
            if proof != read(path / 'identity.json'):
                raise ValueError(f'pilot identity proof differs for {cell}')
            identity.append(dict(task=task, arm=arm, seed=cell[2], **proof))
    for cell, measured, process in current_measurements(paths, final, configs, preset):
        task, arm, seed = cell
        record_scores(cell, measured, configs[task], geoms[task], False, truths, pair_plan, scores, distances, shares)
        last = measured[-1]
        costs[cell + (process['source'],)] = dict(
            process, utility_cpu_seconds=last['trajectory_utility']['cost']['cpu_seconds'],
            extended_evaluation_cpu_seconds=last['test_caps']['extended']['cumulative_cpu_seconds'])
        for row in measured:
            step, route, reach = diagnostic_records(dict(task=task, arm=arm, seed=seed), row)
            diagnostic_steps.append(step)
            diagnostic_routes.extend(route)
            diagnostic_reach.append(reach)
    dose, confounded = check_dose(shares, configs, SEEDS)
    tables, decomposition = success_tables(scores, configs, names, geoms, ease_label(archives), confounded)
    run_costs, cost_summary = cost_tables(costs, archived_costs, configs, names)
    tables.update(dose=dose, time_view=list(time_view(scores, configs, confounded)),
                  distance_view=list(distance_view(distances, configs, confounded)),
                  **{'run-costs':run_costs, 'costs-by-maze':cost_summary,
                     'learning-steps-and-population':diagnostic_steps, 'routes-and-alp':diagnostic_routes})
    output.mkdir(parents=True, exist_ok=False)
    for name, records in tables.items():
        csv_file(output / f'{name}.csv', records)
    atomic_json(output / 'goal-reach-and-write-distances.json', diagnostic_reach)
    atomic_json(output / 'pilot-identity.json', sorted(identity, key=lambda row: (row['task'], row['seed'])))
    atomic_json(output / 'verification.json', dict(
        decomposition=decomposition, grid_runs=account['complete_runs'], pilot_identity_cells=len(identity),
        recovered_grid_runs=account['recovered_runs'],
        grid_spent_seconds=account['spent_seconds'], total_spent_seconds=account['total_spent_seconds'],
        pilot_spent_seconds=final['pilot_spent_cpu_seconds'], prior_grid_spent_seconds=account['prior_grid_spent_seconds'],
        max_absolute_dose_difference=max(abs(row['difference_from_full']) for row in dose if row['assessed']),
        dose_confounded_maze_arms=[dict(task=task, arm=arm, checkpoints=points)
                                  for (task, arm), points in sorted(confounded.items())],
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', type=Path)
    parser.add_argument('archives', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    analyze(args.runs, args.archives, args.output)
