import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

from reach_registration import HERE, REPO, digest, read, registered
from verify_grid import E1, PAIR_PLAN_PATH, archives, rows
from grid_protocol import atomic_json, summarize
from grid_results import ABLATION, EASY_LABELS, EASY_SOURCE, test_references, verdict

PAIR_STUDY = REPO / 'experiments/trajectory-utility-pair-decisions'
sys.path.insert(0, str(PAIR_STUDY))
from pair_sources import pair_universe
from pair_measures import (ANALYSIS, BINS, VERDICTS, attach, distance_bin, distance_sums, judge,
                           measures, paired as paired_five, pooled)

MEASURES = ('F', 'value_error', 'success')
ROUTES = ('original', 'hindsight', 'trajectory_utility')
BINS_REACH = ('1', '2', '3-4', '5-8', '9+', 'unreached')
ARCHIVE_SEEDS = list(range(42, 47))
SHORT = 'registered'
LONG = 'extended'


def paired_twenty(left, right):
    values = [None if a is None or b is None else a - b for a, b in zip(left, right)]
    if len(values) != 20:
        raise ValueError('a contrast requires 20 paired seeds')
    if None in values:
        return dict(n=sum(value is not None for value in values), mean=None, se=None, ci_low=None,
                    ci_high=None, seed_differences=values)
    return dict(summarize(values), seed_differences=values)


def ranks(values):
    result = {}
    start = 1
    for _, group in groupby(sorted(values, key=values.get), key=values.get):
        keys = list(group)
        average = start + (len(keys) - 1) / 2
        result.update(dict.fromkeys(keys, average))
        start += len(keys)
    return result


def spearman(a, b):
    if a.keys() != b.keys() or len(a) < 2:
        raise ValueError('shortest-distance and value-write goal universes differ')
    x, y = ranks(a), ranks(b)
    center = (len(a) + 1) / 2
    xx = math.fsum((v - center)**2 for v in x.values())
    yy = math.fsum((v - center)**2 for v in y.values())
    return math.fsum((x[key] - center) * (y[key] - center) for key in x) / math.sqrt(xx * yy) if xx and yy else None


def load_truth(archive_root, pair_plan, configs):
    folder = archive_root / 'trajectory-utility-pair-decisions/analysis/truth'
    truth, mean_distance = {}, {}
    for task, config in configs.items():
        path = folder / f'{task}.json'
        if digest(path) != pair_plan['truth_models'][task]['sha256']:
            raise ValueError(f'ground-truth checksum differs for {task}')
        data = read(path)
        if (data['task'], data['cap']) != (task, config['cap']):
            raise ValueError(f'wrong ground truth for {task}')
        truth[task] = ANALYSIS.truth_index(data)
        distances = defaultdict(list)
        for (start, _), pair in truth[task].items():
            distance = pair['shortest_distance']
            if type(distance) is not int or distance <= 0:
                raise ValueError('G4 requires a finite shortest distance between every cell pair')
            distances[start].append(distance)
        cells = config['registration']['walkable_cells']
        if len(distances) != cells or any(len(items) != cells - 1 for items in distances.values()):
            raise ValueError('G4 requires the full maze goal universe')
        mean_distance[task] = {goal: Fraction(sum(items), len(items)) for goal, items in distances.items()}
    return truth, mean_distance


def records_from_test(test, config, truth, registered_universe):
    observed = pair_universe(test, config)
    if observed != registered_universe:
        raise ValueError('an observed test pair universe differs from the seed-42 reference')
    return distance_sums(attach(test['starts'], truth))


def registered_universes(study, run_index, configs, pair_plan):
    output = {}
    for entry in run_index:
        task = entry['task']
        if entry['seed'] != 42 or task in output:
            continue
        row = rows(study / entry['path'], entry['sha256'])[0]
        universe = pair_universe(row['evaluation_blocks']['test'], configs[task])
        from hashlib import sha256
        payload = json.dumps(universe)
        if sha256(payload.encode()).hexdigest() != pair_plan['test_pair_universe_sha256'][task]:
            raise ValueError(f'old pair-decision test pair universe differs for {task}')
        output[task] = universe
    return output


def table(output, name, records):
    if not records:
        raise ValueError(f'{name} is empty')
    with (output / f'{name}.csv').open('w', newline='') as stream:
        columns = list(dict.fromkeys(key for row in records for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value, separators=(',', ':')) if isinstance(value, (list, dict))
                             else value for key, value in row.items()})


def read_measurements(study, output, index, configs, truth, means, universes, correlation_arms):
    checkpoints, pair_stats, correlations = {}, {}, {}
    with (output / 'goal-value-updates.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('task', 'arm', 'seed', 'checkpoint', 'goal', 'mean_goal_distance', *ROUTES))
        for entry in index:
            task, arm, seed = (entry[field] for field in ('task', 'arm', 'seed'))
            key = task, arm, seed
            data = rows(study / entry['path'], entry['sha256'])
            for row in data:
                point = row['nominal_step']
                identity = key + (point,)
                counters = row['goal_reach']
                test = row['test_caps']
                stats = dict(task=task, arm=arm, seed=seed, checkpoint=point,
                    requested_tu_share=counters['requested_tu_share'], realized_tu_share=counters['realized_tu_share'],
                    tu_fallbacks=counters['tu_fallbacks'], forced_tu_fallbacks=counters['forced_tu_fallbacks'])
                for route in ROUTES:
                    stats[f'draws_{route}'] = counters['realized_draws'][route]
                    stats[f'reward_carrying_updates_{route}'] = counters['reward_carrying_updates'][route]
                    stats[f'value_updates_{route}'] = sum(x['updates'][route] for x in counters['value_updates_per_goal'])
                for route in ROUTES[1:]:
                    for count in BINS_REACH:
                        stats[f'lookahead_{route}_{count}'] = counters['copy_first_reach'][route][count]
                for cap in (SHORT, LONG):
                    for field in ('success', 'mean_steps', 'mean_shortest_path', 'mean_steps_over_shortest'):
                        stats[f'{cap}_{field}'] = test[cap][field]
                checkpoints[identity] = stats
                pair_stats[identity] = records_from_test(row['evaluation_blocks']['test'],
                    configs[task], truth[task], universes[task])
                totals = {}
                for goal in counters['value_updates_per_goal']:
                    position = ANALYSIS.goal_cell(goal['goal'])
                    updates = [goal['updates'][route] for route in ROUTES]
                    if position in totals:
                        raise ValueError(f'duplicate goal in {identity}')
                    totals[position] = sum(updates)
                    writer.writerow((*identity, goal['goal'], float(means[task][position]), *updates))
                if totals.keys() != means[task].keys():
                    raise ValueError('full value-write vector differs from free cells')
                if arm in correlation_arms and point == 100000:
                    correlations[key] = spearman(totals, means[task])
    return checkpoints, pair_stats, correlations


def reference_pairs(archive_root, configs, truth, universes, pair_stats):
    for (task, arm, seed), entry in archives(archive_root).items():
        if arm != E1:
            continue
        config = configs[task]
        data = rows(entry['path'], entry['sha256'])
        if [row['nominal_step'] for row in data] != config['targets']:
            raise ValueError('archive E+1 checkpoints differ')
        for row in data:
            if (row['task'], row['agent'], row['seed']) != (task, arm, seed):
                raise ValueError('archive E+1 row identity differs')
            pair_stats[task, arm, seed, row['nominal_step']] = records_from_test(
                row['evaluation_blocks']['test'], config, truth[task], universes[task])


def curves_and_primary(archive_root, output, checkpoints, configs, arms, seeds, contrasts):
    names = read(ABLATION / 'maze-names.json')
    floors = test_references(configs)
    easy_path = archive_root / 'per-goal-reward-ablation/registered-analysis/labels.csv'
    if digest(easy_path) != EASY_LABELS:
        raise ValueError('reference labels changed')
    with easy_path.open() as stream:
        easy = {row['task']: row['too_easy'] == 'True' for row in csv.DictReader(stream)}
    collapsed, seedscores, speeds, comparisons, flags = [], [], [], [], []
    for task, config in configs.items():
        points = config['targets']
        for cap in (SHORT, LONG):
            scores, final = {}, {}
            for arm in arms:
                for seed in seeds:
                    trajectory = [checkpoints[task, arm, seed, point][f'{cap}_success'] for point in points]
                    scores[arm, seed] = dict(primary=mean(trajectory), final=trajectory[-1])
                    seedscores.append(dict(task=task, maze=names[task], cap=cap, arm=arm, seed=seed, **scores[arm, seed]))
                final[arm] = summarize([scores[arm, seed]['final'] for seed in seeds])
                success = []
                for point in points:
                    at_point = [checkpoints[task, arm, seed, point] for seed in seeds]
                    base = {name: mean(row[name] for row in at_point)
                            for name in at_point[0] if name not in ('task', 'arm', 'seed', 'checkpoint')
                            and (name.startswith(cap + '_') or not name.startswith((SHORT + '_', LONG + '_')))}
                    value = base[f'{cap}_success']
                    success.append(value)
                    collapsed.append(dict(task=task, maze=names[task], cap=cap, arm=arm, checkpoint=point, **base))
                speeds.append(dict(task=task, maze=names[task], cap=cap, arm=arm,
                    first_095=next((point for point, rate in zip(points, success) if rate >= 0.95), None),
                    sustained_095=next((point for offset, point in enumerate(points)
                                        if all(rate >= 0.95 for rate in success[offset:])), None)))
            if cap == SHORT:
                compared = set(arm for pair in contrasts for arm in pair)
                floor = floors[task]['registered_floor']
                is_floor = max(Fraction(final[arm]['ci_low']) for arm in compared) <= floor
                flags.append(dict(task=task, maze=names[task], floor=is_floor, too_easy=easy[task],
                                  too_easy_source=EASY_SOURCE, random_floor_exact=str(floor)))
                for number, (left, right) in enumerate(contrasts, 1):
                    ceiling = min(final[left]['mean'], final[right]['mean']) >= 0.99
                    for measure in ('primary', 'final'):
                        result = paired_twenty([scores[left, seed][measure] for seed in seeds],
                                               [scores[right, seed][measure] for seed in seeds])
                        counted = not (is_floor or (measure == 'primary' and easy[task]) or
                                       (measure == 'final' and ceiling))
                        comparisons.append(dict(task=task, maze=names[task], contrast=number, left=left, right=right,
                            measure=measure, floor=is_floor, too_easy=easy[task], ceiling=ceiling,
                            counted=counted, **result))
    summary = []
    for number, (left, right) in enumerate(contrasts, 1):
        for measure in ('primary', 'final'):
            kept = [row for row in comparisons if row['contrast'] == number and row['measure'] == measure and row['counted']]
            plus, minus = sum(row['ci_low'] > 0 for row in kept), sum(row['ci_high'] < 0 for row in kept)
            summary.append(dict(contrast=number, measure=measure, left=left, right=right, n=len(kept),
                                A_plus=plus, A_minus=minus, verdict=verdict(plus, minus, len(kept))))
    for name, data in (('checkpoint-means', collapsed), ('seed-scores', seedscores), ('speed', speeds),
                       ('primary-contrasts', comparisons), ('labels', flags), ('primary-verdicts', summary)):
        table(output, name, data)
    return summary


def distance_view(output, pair_stats, checkpoints, configs, seeds, arms, contrasts, archived_contrasts):
    values, results, dose = {}, [], {}
    for point in sorted(set(point for cfg in configs.values() for point in cfg['targets'])):
        tasks = [task for task, cfg in configs.items() if point in cfg['targets']]
        for bin_name, _, _ in BINS:
            distances = {d for task in tasks for d in pair_stats[task, arms[0], 42, point]
                         if distance_bin(d) == bin_name}
            if not distances:
                continue
            sizes = {task: sum(part['pairs'] for d, part in pair_stats[task, arms[0], 42, point].items()
                               if d in distances) for task in tasks}
            pairs = sum(sizes.values())
            for arm in (*arms, E1):
                for seed in (ARCHIVE_SEEDS if arm == E1 else seeds):
                    local = {task: pair_stats[task, arm, seed, point] for task in tasks}
                    counts = pooled(local, tasks, sorted(distances))
                    if counts['pairs'] != pairs:
                        raise ValueError('paired contrasts cover different pair totals')
                    values[point, bin_name, arm, seed] = measures(counts)
                if arm != E1:
                    dose[point, bin_name, arm] = sum(sizes[task] * mean(
                        checkpoints[task, arm, seed, point]['realized_tu_share'] for seed in seeds)
                        for task in tasks) / pairs
            for index, (left, right) in enumerate((*contrasts, *archived_contrasts), 1):
                for measure in MEASURES:
                    if right == E1:
                        a = {seed: values[point, bin_name, left, seed][measure] for seed in ARCHIVE_SEEDS}
                        b = {seed: values[point, bin_name, right, seed][measure] for seed in ARCHIVE_SEEDS}
                        result = paired_five(a, b)
                    else:
                        a = [values[point, bin_name, left, seed][measure] for seed in seeds]
                        b = [values[point, bin_name, right, seed][measure] for seed in seeds]
                        result = paired_twenty(a, b)
                    results.append(dict(contrast=index, left=left, right=right, checkpoint=point,
                        bin=bin_name, measure=measure, pairs=pairs, mazes=sum(bool(v) for v in sizes.values()),
                        left_realized_share=dose[point, bin_name, left] if right != E1 else None,
                        right_realized_share=dose.get((point, bin_name, right)), **result))
    table(output, 'distance-contrasts', results)
    return values, dose


def predictions(output, specs, values, dose, correlations, configs, seeds):
    cells, per_seed, counts = [], [], {}
    for name in ('G1', 'G5', 'G2', 'G3', 'G6', 'G4'):
        spec = specs[name]
        left, right = spec['contrast']
        verdicts = Counter(dict.fromkeys(VERDICTS, 0))
        if name == 'G4':
            for task in configs:
                a = [correlations[task, left, seed] for seed in seeds]
                b = [correlations[task, right, seed] for seed in seeds]
                result = paired_twenty(a, b)
                current = judge(result, -1)
                verdicts[current] += 1
                cells.append(dict(prediction=name, task=task, checkpoint=100000, measure='Spearman',
                                  left=left, right=right, verdict=current, **result))
                for seed, l, r in zip(seeds, a, b):
                    per_seed.append(dict(task=task, seed=seed, checkpoint=100000, s_plus_one=l,
                                         unreached=r, difference=None if l is None or r is None else l-r))
            overall = ('supported' if verdicts['supported'] >= 5 else
                       'contradicted' if verdicts['contradicted'] >= 5 else 'inconclusive')
        else:
            for point in spec['checkpoints']:
                for bin_name in spec['bins']:
                    measure = spec['measure']
                    a = [values[point, bin_name, left, seed][measure] for seed in seeds]
                    b = [values[point, bin_name, right, seed][measure] for seed in seeds]
                    result = paired_twenty(a, b)
                    current = judge(result, 1)
                    verdicts[current] += 1
                    cells.append(dict(prediction=name, checkpoint=point, bin=bin_name, measure=measure,
                        left=left, right=right, verdict=current,
                        left_realized_share=dose[point, bin_name, left],
                        right_realized_share=dose[point, bin_name, right], **result))
            overall = None
        counts[name] = {**verdicts, 'overall': overall}
    table(output, 'prediction-cells', cells)
    table(output, 'g4-per-seed-rank-correlations', per_seed)
    atomic_json(output / 'prediction-cells.json', cells)
    atomic_json(output / 'prediction-counts.json', counts)
    return counts


def dose_and_cost(output, index, checkpoints, configs, seeds, matched, reached):
    comparisons, means = [], []
    for task, cfg in configs.items():
        for point in cfg['targets']:
            a = [checkpoints[task, matched, seed, point]['realized_tu_share'] for seed in seeds]
            b = [checkpoints[task, reached, seed, point]['realized_tu_share'] for seed in seeds]
            mean_difference = mean(x-y for x,y in zip(a,b))
            means.append(dict(task=task, checkpoint=point, matched_share=mean(a),
                              reached_share=mean(b), difference=mean_difference))
            comparisons.extend(dict(task=task, seed=seed, checkpoint=point, matched_share=x,
                reached_share=y, difference=x-y) for seed,x,y in zip(seeds,a,b))
    table(output, 'dose-match', comparisons)
    table(output, 'dose-match-means', means)
    table(output, 'run-costs', index)
    groups = defaultdict(list)
    for row in index:
        groups[row['task'], row['arm']].append(row)
    table(output, 'cost-by-maze-arm', [
        dict(task=task, arm=arm, n=len(records), median_process_cpu_seconds=median(r['process_cpu_seconds'] for r in records),
             median_utility_cpu_seconds=median(r['utility_cpu_seconds'] for r in records),
             median_extended_test_cpu_seconds=median(r['extended_test_cpu_seconds'] for r in records),
             process_cpu_seconds=sum(r['process_cpu_seconds'] for r in records),
             utility_cpu_seconds=sum(r['utility_cpu_seconds'] for r in records),
             extended_test_cpu_seconds=sum(r['extended_test_cpu_seconds'] for r in records),
             allocation_cpu_seconds=sum(r['allocation_cpu_seconds'] for r in records),
             peak_rss_kib=max(r['peak_rss_kib'] for r in records)) for (task, arm), records in sorted(groups.items())])


def analyze(study, archive_root, evidence_dir, output):
    evidence = read(evidence_dir / 'summary.json')
    if (evidence['references'] != 360 or evidence_dir.with_name(evidence_dir.name + '-STOP.json').exists()
            or (study / 'stage2-identity-STOP.json').exists()):
        raise ValueError('all archive identities must pass before analysis')
    index = read(evidence_dir / 'run-index.json')
    if len(index) != 900:
        raise ValueError('analysis requires the 900 verified runs')
    registration, _, configs = registered()
    seed_list = registration['seeds']
    arms = [arm['label'] for arm in registration['arms']]
    analysis = read(HERE / 'plan.json')['analysis']
    amended = read(HERE / 'dose-control-amendment.json')['analysis']
    contrasts = analysis['contrasts'] + amended['contrasts']
    external = analysis['distance']['archived_comparisons'] + [amended['distance']['archived_comparison']]
    specs = analysis['predictions'] | amended['predictions']
    pair_plan = read(PAIR_PLAN_PATH)
    truth, means = load_truth(archive_root, pair_plan, configs)
    universes = registered_universes(study, index, configs, pair_plan)
    output.mkdir(exist_ok=False)
    checkpoints, pair_stats, corr = read_measurements(study, output, index, configs, truth, means, universes, specs['G4']['contrast'])
    if len(checkpoints) != 7300 or len(corr) != 360:
        raise ValueError('checkpoint or G4 coverage is incomplete')
    reference_pairs(archive_root, configs, truth, universes, pair_stats)
    table(output, 'checkpoint-counters-and-success', list(checkpoints.values()))
    verdicts = curves_and_primary(archive_root, output, checkpoints, configs, arms, seed_list, contrasts)
    values, dose = distance_view(output, pair_stats, checkpoints, configs, seed_list, arms, contrasts, external)
    counts = predictions(output, specs, values, dose, corr, configs, seed_list)
    dose_and_cost(output, index, checkpoints, configs, seed_list, arms[4], arms[1])
    atomic_json(output / 'summary.json', dict(primary=verdicts, predictions=counts, accounting=evidence))
    print((output / 'summary.json').read_text())


def main(argv=None):
    parser = argparse.ArgumentParser()
    for arg in ('runs', 'archives', 'evidence', 'output'):
        parser.add_argument('--' + arg, required=True, type=Path)
    args = parser.parse_args(argv)
    analyze(args.runs, args.archives, args.evidence, args.output)


if __name__ == '__main__':
    main()
