"""Registered stage-two summaries, run only after the restart identity check."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
for name in ('per-goal-reward-ablation', 'grid', 'trajectory-utility-pair-decisions'):
    sys.path.insert(0, str(EXPERIMENTS / name))

from agent_names import canonical_run_name
from grid_protocol import T19
from pair_sources import pair_universe
import pair_measures as pm
from register_protocol import exact_floor
from restart_grid import check_charges, verify_restarts
from study import ADAPTIVE, RANDOM, S1, SCHEDULED, digest, read, registration, run_key, validate_row

NEW = (ADAPTIVE, SCHEDULED)
GROUPS = ('no_aliasing', 'aliasing')
HALF, QUARTER = RANDOM + '_p1of2', RANDOM + '_p1of4'
FIXED = {'no_aliasing': HALF, 'aliasing': QUARTER}
CAPS = ('registered', 'extended')
PROPORTIONS = Path('trajectory-utility-proportions/registered-analysis')
REFERENCE_STUDIES = {'trajectory-utility-proportions', 'trajectory-utility-measures',
                     'per-goal-reward-ablation', 'per-goal-reward'}
ABLATION = EXPERIMENTS / 'per-goal-reward-ablation'
PAIR_STUDY = 'trajectory-utility-pair-decisions'
PLAN, CONFIGS, PRESET = registration()
SEEDS = PLAN['seeds']
FINAL = read(HERE / 'final-plan.json')
SCHEDULE = read(HERE / 'schedule.json')
PAIR_PLAN = read(EXPERIMENTS / PAIR_STUDY / 'plan.json')
NAMES = read(ABLATION / 'maze-names.json')


def key(run):
    return run['task'], run['arm'], int(run['seed'])


def csv_rows(path, expected=None):
    if expected is not None and digest(path) != expected:
        raise ValueError(f'checksum differs: {path}')
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def load_bytes(path, expected):
    value = path.read_bytes()
    if sha256(value).hexdigest() != expected:
        raise ValueError(f'checksum differs: {path}')
    return value


def new_data_paths(runs, approval):
    prefix = runs / 'stage2-restart'
    retained = runs / 'stage2-grid'
    if (prefix / 'STOP.json').exists():
        raise ValueError('STOP exists in the restart')
    accounting = read(prefix / 'accounting.json')
    if accounting['pending'] or accounting['failed'] or accounting['reserved_seconds']:
        raise ValueError('restart is incomplete or failed')
    records = {row['selector']: row for row in accounting['records']}
    if len(records) != 810 or len({row['JobIDRaw'] for row in records.values()}) != 810:
        raise ValueError('duplicate or missing Slurm allocations')
    manifests = [read(path) for path in (prefix / 'submissions').glob('*.json')]
    for wave, count in enumerate((93, 238, 238, 238), 1):
        specs = [entry for entry in manifests if entry['manifest']['wave'] == wave]
        if sum(len(entry['manifest']['runs']) for entry in specs) != count:
            raise ValueError(f'wave {wave} is incomplete')
    checks = verify_restarts(runs, approval)
    paths = {}
    for entry in manifests:
        for index, run in enumerate(entry['manifest']['runs']):
            cell = key(run)
            source = prefix / 'attempts' / run_key(run)
            selector = f"{entry['job']}_{index}"
            if cell in paths or records[selector]['State'] != 'COMPLETED':
                raise ValueError(f'invalid restart allocation {selector}')
            paths[cell] = (source, records[selector]['CPUTimeRAW'], 'restart')
    if len(paths) != 807 or len(checks) != 93:
        raise ValueError('pre-STOP identity coverage is incomplete')
    if sum(check['rows'] for check in checks.values()) != 203:
        raise ValueError('prefix count differs from the pre-submission inventory')
    for row in approval['retained']:
        cell = key(row)
        path = retained / row['attempt']
        if cell in paths or read(path / 'completion.json')['rows_sha256'] != row['rows_sha256']:
            raise ValueError(f'changed retained result in {path}')
        paths[cell] = (path, approval['prior'][row['selector']]['CPUTimeRAW'], 'retained')
    pilot = {r['JobIDRaw']:r['CPUTimeRAW'] for r in read(runs/'accounting.json')['records']}
    for task in CONFIGS:
        for arm, seeds in zip(NEW, (range(42, 47), (42,))):
            for seed in seeds:
                cell = task, arm, seed
                path = runs / 'attempts' / run_key(dict(task=task, arm=arm, seed=seed))
                run = read(path / 'run.json')
                if cell in paths:
                    raise ValueError('overlap between pilot and grid')
                paths[cell] = (path, pilot[str(run['job'])], 'pilot')
    if paths.keys() != {(task, arm, seed) for task in CONFIGS for arm in NEW for seed in SEEDS}:
        raise ValueError('new measurements do not cover the registered cells')
    return paths, accounting, checks


def archived_paths(archives):
    name = 'trajectory-utility-proportions/registered-analysis/run-costs.csv'
    rows = csv_rows(archives / name, PLAN['archived_cost_sources_sha256'][name])
    result = {}
    for row in rows:
        task, arm, seed = key(row)
        if arm not in (FIXED[CONFIGS[task]['group']], S1):
            continue
        if (task, arm, seed) in result:
            raise ValueError('duplicate reference')
        result[task, arm, seed] = row
    if len(result) != len(CONFIGS) * len(SEEDS) * 2:
        raise ValueError('missing registered reference')
    return result


def archive_member(path, archives):
    study_name, folder, *tail = path.relative_to(archives).parts
    if study_name == 'per-goal-reward' and folder == 'study':
        return archives / study_name / folder / (tail[0] + '.tar.zst'), '/'.join(tail)
    return archives / study_name / (folder + '.tar.zst'), '/'.join((folder, *tail))


def reference_path(recorded, archives):
    parts = Path(recorded).parts
    index = next(i for i, part in enumerate(parts) if part in REFERENCE_STUDIES)
    return archives.joinpath(*parts[index:])


def archived_payloads(sources, archives):
    packed = defaultdict(dict)
    for cell, row in sources.items():
        path = reference_path(row['path'], archives)
        if path.is_file():
            yield cell, load_bytes(path, row['sha256'])
        else:
            container, member = archive_member(path, archives)
            if member in packed[container]:
                raise ValueError(f'reused archive member {member}')
            packed[container][member] = cell
    for container, members in packed.items():
        with subprocess.Popen(['zstd', '-dc', str(container)], stdout=subprocess.PIPE) as unzip:
            with tarfile.open(fileobj=unzip.stdout, mode='r|') as archive:
                for info in archive:
                    cell = members.pop(info.name.removeprefix('./'), None)
                    if cell is not None:
                        with archive.extractfile(info) as stream:
                            content = stream.read()
                        if sha256(content).hexdigest() != sources[cell]['sha256']:
                            raise ValueError(f'archive member changed: {info.name}')
                        yield cell, content
            unzip.stdout.read()
            if unzip.wait() or members:
                raise ValueError(f'missing or unreadable archive members in {container}')


def geometry():
    geometry_rows = {row['task']: row for row in read(ABLATION/'geometry.json')}
    refs = {}
    for task, cfg in CONFIGS.items():
        maze = geometry_rows[task]
        spec = cfg['registration']['blocks']['test']
        pairs = {tuple(row['goal']): [tuple(start) for start in row['starts']] for row in spec['goal_starts']}
        cell_index = {tuple(cell): index for index, cell in enumerate(maze['walkable_cells'])}
        count = sum(map(len, pairs.values()))
        short = exact_floor(maze, pairs, cfg['cap'])
        if (count != spec['evaluation_pairs'] or Fraction(spec['pair_weight']) != Fraction(1, count)
                or short != Fraction(spec['random_floor_exact'])):
            raise ValueError(f'changed registered test geometry for {task}')
        steps = sum(maze['distances'][cell_index[start]][cell_index[goal]]
                    for goal, starts in pairs.items() for start in starts)
        refs[task] = dict(registered=short, extended=exact_floor(maze, pairs, 100),
                          shortest=steps / count, pairs=count)
    return refs


def interval(values):
    if len(values) == 5:
        return pm.summarize(values)
    if len(values) != 20:
        raise ValueError('expected 20 paired seeds')
    if any(value is None for value in values):
        return dict(n=sum(value is not None for value in values), mean=None, se=None, ci_low=None, ci_high=None)
    center = mean(values)
    se = stdev(values) / math.sqrt(20)
    return dict(n=20, mean=center, se=se, ci_low=center - T19 * se, ci_high=center + T19 * se)


def compare(left, right):
    return interval([a - b if a is not None and b is not None else None for a, b in zip(left, right, strict=True)])


def table_meta(task):
    return dict(task=task, maze=NAMES[task], group=CONFIGS[task]['group'])


def read_measurements(paths, sources, refs, archives):
    scores, distances, counters, distance_bins, costs = {}, {}, [], [], {}
    truths = {task: pm.ANALYSIS.truth_index(json.loads(load_bytes(
        archives / PAIR_STUDY / f'analysis/truth/{task}.json', PAIR_PLAN['truth_models'][task]['sha256'])))
              for task in CONFIGS}
    for cell, content in all_payloads(paths, sources, costs, archives):
        task, arm, seed = cell
        cfg, ref = CONFIGS[task], refs[task]
        rows = [json.loads(line) for line in content.splitlines()]
        points = cfg['targets']
        if [row['nominal_step'] for row in rows] != points:
            raise ValueError(f'checkpoint mismatch for {cell}')
        for point, row in zip(points, rows):
            if arm in NEW:
                validate_row(row, dict(task=task, arm=arm, seed=seed), cfg, PRESET,
                             FINAL['measurement']['commit'], point, SCHEDULE)
            expected_arm = RANDOM if arm in (HALF, QUARTER) else arm
            test = row['evaluation_blocks']['test']
            if ((row['task'], canonical_run_name(row['agent']), row['seed'], row['cap'], test['evaluation_pairs'])
                    != (task, expected_arm, seed, cfg['cap'], ref['pairs'])):
                raise ValueError(f'row identity differs for {cell}')
            success = test['success']
            solved_steps = test['mean_success_steps']
            capped_steps = success * (solved_steps or 0) + (1 - success) * cfg['cap']
            blocks = row['evaluation_blocks']
            value = dict(registered=success, registered_steps=capped_steps,
                         validation=blocks['validation']['success'])
            if arm not in (S1, HALF):
                extended = row['test_caps']['extended']
                if extended['cap'] != 100:
                    raise ValueError(f'wrong secondary cap for {cell}')
                value.update(extended=extended['success'], extended_steps=extended['mean_steps'])
            scores[cell + (point,)] = value
            if arm in NEW or seed <= 46:
                universe = pair_universe(test, cfg)
                token = json.dumps(universe).encode()
                if sha256(token).hexdigest() != PAIR_PLAN['test_pair_universe_sha256'][task]:
                    raise ValueError(f'test pair universe differs for {cell}')
                distances[cell + (point,)] = pm.distance_sums(pm.attach(test['starts'], truths[task]))
            if arm in NEW:
                common = dict(table_meta(task), arm=arm, seed=seed, nominal_step=point,
                              actual_steps=row['actual_steps'])
                utility, reach = row['trajectory_utility'], row['goal_reach']
                share = utility['share']
                training_rate = share['successful_training_episodes'] / share['training_episodes']
                diagnostics = dict(share=share, routes=utility['diagnostics'],
                                   goal_reach={k: v for k, v in reach.items() if k != 'write_distances'})
                counters.append(dict(common, training_success=training_rate, **dict(flatten(diagnostics))))
                distance_bins.extend(dict(common, **entry) for entry in reach['write_distances'])
        last = rows[-1]
        costs[cell].update(
            utility_cpu_seconds=last.get('trajectory_utility', {}).get('cost', {}).get('cpu_seconds', 0),
            extended_test_cpu_seconds=last.get('test_caps', {}).get('extended', {}).get('cumulative_cpu_seconds'),
        )
    return scores, distances, counters, distance_bins, costs


def all_payloads(paths, sources, costs, archives):
    for (task, arm, seed), (path, charged, source) in sorted(paths.items()):
        cell = task, arm, seed
        res = read(path / 'process-resources.json')
        if res['peak_rss_unit'] != 'kib':
            raise ValueError(f'unknown memory unit in {path}')
        completed = read(path / 'completion.json')
        checksum = completed['rows_sha256']
        costs[cell] = dict(source=source, process_cpu_seconds=res['user_cpu_seconds'] + res['system_cpu_seconds'],
                           peak_rss_kib=res['peak_rss'], slurm_cpu_seconds=charged, path=str(path/'rows.jsonl'), sha256=checksum)
        yield cell, load_bytes(path/'rows.jsonl', checksum)
    for cell, content in archived_payloads(sources, archives):
        row = sources[cell]
        costs[cell] = {field: row[field] for field in ('slurm_cpu_seconds', 'path', 'sha256')}
        costs[cell].update(source='reference', reference_source=row['source'],
                           process_cpu_seconds=float(row['process_cpu_seconds']), peak_rss_kib=int(row['peak_rss_kib']))
        yield cell, content


def flatten(node, prefix=''):
    for name, value in node.items():
        label = prefix + name
        if isinstance(value, dict):
            yield from flatten(value, label + '.')
        else:
            yield label, value


def arms_for(task, cap):
    fixed = FIXED[CONFIGS[task]['group']]
    return (*NEW, fixed, S1) if cap == 'registered' else (*NEW, QUARTER) if fixed == QUARTER else NEW


def comparisons(task, cap):
    fixed = FIXED[CONFIGS[task]['group']]
    all_pairs = ((1, ADAPTIVE, fixed), (2, ADAPTIVE, SCHEDULED),
                 (3, SCHEDULED, fixed), (4, ADAPTIVE, S1))
    return [pair for pair in all_pairs if cap == 'registered' or pair[0] == 2 or (pair[0] == 1 and fixed == QUARTER)]


def speed_points(points, values, benchmark):
    first = next((point for point, value in zip(points, values) if value >= .95), None)
    sustained = next((point for offset, point in enumerate(points)
                      if all(value >= .95 for value in values[offset:])), None)
    matched = next((point for point, value in zip(points, values) if value >= benchmark), None)
    return dict(first_095=first, sustained_095=sustained, reaches_s1_final=matched)


def verdict(positive, negative, count):
    if not count:
        return 'not assessed'
    if positive and negative:
        return 'mixed'
    if positive >= (count + 1) // 2:
        return 'improves'
    if negative >= (count + 1) // 2:
        return 'worsens'
    return 'no clear effect'


def registered_ease(archives):
    ease = archives / 'per-goal-reward-ablation/registered-analysis/labels.csv'
    return {row['task']: row['too_easy'] == 'True' for row in csv_rows(ease,
            '141deaf403b0ef3012d2e130217e3de4ab64390c5d1a2ac3d2ac1646edca47ce')}


def success_tables(scores, refs, easy):
    results = defaultdict(list)
    for task, cfg in CONFIGS.items():
        points = cfg['targets']
        for cap in CAPS:
            meta = dict(table_meta(task), test_cap=cap, cap_steps=cfg['cap'] if cap == 'registered' else 100)
            curves, metrics, final = {}, {}, {}
            for arm in arms_for(task, cap):
                matrix = [[scores[task, arm, seed, point] for point in points] for seed in SEEDS]
                rows_by_point = list(zip(*matrix))
                curves[arm] = [mean(value[cap] for value in fold) for fold in rows_by_point]
                metrics[arm] = dict(primary=[mean(row[cap] for row in fold) for fold in matrix],
                                    final=[fold[-1][cap] for fold in matrix])
                for measure, values in metrics[arm].items():
                    stats = interval(values)
                    results['arm-success'].append(dict(meta, arm=arm, measure=measure, **stats))
                    if measure == 'final':
                        final[arm] = stats
                for point, curve, fold in zip(points, curves[arm], rows_by_point):
                    steps = mean(row[cap + '_steps'] for row in fold)
                    results[f'curves-{cap}'].append(dict(meta, arm=arm, nominal_step=point, success=curve,
                        mean_steps=steps, mean_shortest_path=refs[task]['shortest'],
                        mean_steps_over_shortest=steps / refs[task]['shortest']))
            if cap == 'registered':
                benchmark = final[S1]['mean']
                for arm, curve in curves.items():
                    results['speed'].append(dict(meta, arm=arm, s1_final=benchmark, **speed_points(points, curve, benchmark)))
            floor = refs[task][cap]
            at_floor = max(Fraction(x['ci_low']) for x in final.values()) <= floor
            results['labels'].append(dict(meta, floor=at_floor, too_easy=easy[task], random_floor_exact=str(floor)))
            for contrast, left, right in comparisons(task, cap):
                ceiling = min(final[left]['mean'], final[right]['mean']) >= .99
                tags = dict(meta, contrast=contrast, treatment=left, reference=right, ceiling=ceiling,
                            floor=at_floor, too_easy=easy[task])
                for measure in ('primary', 'final'):
                    counted = not (at_floor or (easy[task] if measure == 'primary' else ceiling))
                    a, b = metrics[left][measure], metrics[right][measure]
                    results['comparisons'].append(dict(tags, measure=measure, counted=counted, **compare(a, b)))
                    results['paired-differences'].extend(dict(tags, measure=measure, seed=seed, difference=x-y)
                                                         for seed, x, y in zip(SEEDS, a, b))
    by_group = defaultdict(list)
    for row in results['comparisons']:
        by_group[row['group'], row['test_cap'], row['contrast'], row['measure']].append(row)
    for (group, cap, contrast, measure), rows in by_group.items():
        counted = [row for row in rows if row['counted']]
        plus = sum(row['ci_low'] > 0 for row in counted)
        minus = sum(row['ci_high'] < 0 for row in counted)
        results['grouped'].append(dict(group=group, test_cap=cap, contrast=contrast, measure=measure,
                                      n=len(counted), A_plus=plus, A_minus=minus,
                                      verdict=verdict(plus, minus, len(counted))))
    return results


def group_views():
    for group in GROUPS:
        mazes = {task: cfg['targets'] for task, cfg in CONFIGS.items() if cfg['group'] == group}
        for point in sorted({step for points in mazes.values() for step in points}):
            yield group, point, [task for task in mazes if point in mazes[task]]


def time_view(scores):
    for group, point, mazes in group_views():
        for contrast, left, right in comparisons(mazes[0], 'registered'):
            values = [mean(scores[task, left, seed, point]['registered'] - scores[task, right, seed, point]['registered']
                           for task in mazes) for seed in SEEDS]
            yield dict(group=group, nominal_step=point, contrast=contrast, treatment=left, reference=right,
                       mazes=len(mazes), **interval(values))


def distance_view(distances):
    for group, point, mazes in group_views():
        for contrast, left, right in comparisons(mazes[0], 'registered'):
            if contrast == 3:
                continue
            seeds = SEEDS if contrast == 2 else SEEDS[:5]
            for label, _, _ in pm.BINS:
                per_arm = {}
                for arm in (left, right):
                    values = []
                    for seed in seeds:
                        parts = [sums for task in mazes
                                 for distance, sums in distances[task, arm, seed, point].items()
                                 if pm.distance_bin(distance) == label]
                        values.append(pm.measures(pm.combine(parts)) if parts else {})
                    per_arm[arm] = values
                for metric in ('F', 'value_error', 'success'):
                    a = [value.get(metric) for value in per_arm[left]]
                    b = [value.get(metric) for value in per_arm[right]]
                    yield dict(group=group, nominal_step=point, contrast=contrast, treatment=left,
                               reference=right, distance_bin=label, measure=metric,
                               registered_seed_count=len(seeds), **compare(a, b))


def predictions_t(scores, counters):
    shares = {(row['task'], row['seed'], row['nominal_step']): row['share.nominal_interval.mean_lambda']
              for row in counters if row['arm'] == ADAPTIVE}
    for task, cfg in CONFIGS.items():
        group = cfg['group']
        fixed_lambda = PLAN['references'][group]['share']
        for name, points in [('T1', (1000, 3000)), ('T2', (30000, 100000, 300000))]:
            if name == 'T2' and group != 'no_aliasing':
                continue
            for point in points:
                realized = mean(shares[task, seed, point] for seed in SEEDS)
                delta = realized - fixed_lambda
                base = dict(table_meta(task), prediction=name, nominal_step=point, mean_lambda=realized,
                            fixed_lambda=fixed_lambda, delta_lambda=delta)
                if abs(delta) < .1:
                    yield dict(base, entered=False, expected_sign=None, verdict=None, **interval([None]*20))
                    continue
                sign = (1 if delta > 0 else -1) * (-1 if name == 'T1' else 1)
                a = [scores[task, ADAPTIVE, seed, point]['registered'] for seed in SEEDS]
                b = [scores[task, FIXED[group], seed, point]['registered'] for seed in SEEDS]
                stats = compare(a, b)
                yield dict(base, entered=True, expected_sign=sign, verdict=pm.judge(stats, sign), **stats)


def prediction_d(distance_bins):
    labels = ('tu_unreached', 'tu_reached', 'hindsight')
    by_cell = defaultdict(list)
    for row in distance_bins:
        if row['arm'] != ADAPTIVE or row['group'] != 'no_aliasing' or row['nominal_step'] != 100000:
            continue
        if row['route'] == 'trajectory_utility':
            label = 'tu_reached' if row['reached'] else 'tu_unreached'
        elif row['route'] == 'hindsight':
            label = 'hindsight'
        else:
            continue
        by_cell[row['task'], row['seed'], label].append(row)
    diagnostics, outcomes = [], []
    for task, cfg in CONFIGS.items():
        if cfg['group'] != 'no_aliasing':
            continue
        for weight in ('draws', 'writes'):
            by_arm = {}
            for label in labels:
                values = []
                for seed in SEEDS:
                    rows = by_cell[task, seed, label]
                    finite = [r for r in rows if r['distance'] is not None]
                    denom = sum(r[weight] for r in finite)
                    distance = sum(r[weight] * r['distance'] for r in finite) / denom if denom else None
                    values.append(distance)
                    diagnostics.append(dict(table_meta(task), seed=seed, nominal_step=100000, class_of_goal=label,
                        weight=weight, mean_distance=distance, numeric_weight=denom,
                        unreachable_weight=sum(r[weight] for r in rows if r['distance'] is None)))
                by_arm[label] = values
            comparisons_d = {label: compare(by_arm['tu_unreached'], by_arm[label]) for label in labels[1:]}
            assessments = [pm.judge(stats, 1) for stats in comparisons_d.values()]
            judge = 'supported' if all(a == 'supported' for a in assessments) else (
                'contradicted' if 'contradicted' in assessments else 'inconclusive')
            if weight == 'writes':
                judge = None
            for reference, stats in comparisons_d.items():
                outcomes.append(dict(table_meta(task), prediction='D', nominal_step=100000,
                                     weight=weight, reference=reference, maze_verdict=judge, **stats))
    return diagnostics, outcomes


def cost_tables(costs):
    individual, by_maze = [], defaultdict(list)
    for (task, arm, seed), fields in sorted(costs.items()):
        s1 = costs[task, S1, seed]['process_cpu_seconds']
        row = dict(table_meta(task), arm=arm, seed=seed, **fields, process_to_s1=fields['process_cpu_seconds']/s1,
                   utility_to_s1=fields['utility_cpu_seconds']/s1)
        individual.append(row)
        by_maze[task, arm].append(row)
    return individual, [dict(table_meta(task), arm=arm,
                             median_process_to_s1=median(row['process_to_s1'] for row in rows),
                             median_utility_to_s1=median(row['utility_to_s1'] for row in rows),
                             peak_rss_kib=max(row['peak_rss_kib'] for row in rows))
                        for (task, arm), rows in by_maze.items()]


def carried(scores):
    result = {}
    validation_scores = []
    for group in GROUPS:
        mazes = [task for task, cfg in CONFIGS.items() if cfg['group'] == group]
        order = (FIXED[group], SCHEDULED, ADAPTIVE)
        values = {}
        for arm in order:
            maze_means = []
            for task in mazes:
                seed_means = [mean(scores[task, arm, seed, point]['validation'] for point in CONFIGS[task]['targets'])
                              for seed in SEEDS]
                maze_means.append(mean(seed_means))
                validation_scores.extend(dict(table_meta(task), arm=arm, seed=seed, validation_primary=value)
                                         for seed, value in zip(SEEDS, seed_means))
            values[arm] = mean(maze_means)
        result[group] = dict(means=values, carried=next(arm for arm in order if max(values.values()) - values[arm] <= 1e-12))
    return result, validation_scores


def write_csv(path, rows):
    rows = list(rows)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def distance_prediction_supported(counts):
    return counts.get('supported', 0) >= 5


def analyze(runs, archives, output):
    runs, archives = runs.absolute(), archives.absolute()
    approval = read(runs / 'restart-operations/restart-authorization.json')
    paths, accounting, checks = new_data_paths(runs, approval)
    total_cpu_seconds = sum(check_charges(runs, approval, accounting['records']).values())
    refs = geometry()
    scores, distances, counters, bins, costs = read_measurements(paths, archived_paths(archives), refs, archives)
    tables = success_tables(scores, refs, registered_ease(archives))
    tables['time-view'] = list(time_view(scores))
    tables['distance-view'] = list(distance_view(distances))
    tables['predictions-t'] = list(predictions_t(scores, counters))
    tables['prediction-d-seeds'], tables['prediction-d'] = prediction_d(bins)
    tables['run-costs'], tables['maze-costs'] = cost_tables(costs)
    tables['counters'], tables['write-distances'] = counters, bins
    prediction_counts = {name: dict(Counter(row['verdict'] or 'excluded' for row in tables['predictions-t']
                                               if row['prediction'] == name)) for name in ('T1', 'T2')}
    prediction_counts['D'] = dict(Counter(dict((row['task'], row['maze_verdict']) for row in tables['prediction-d']
                                                     if row['weight'] == 'draws').values()))
    carry, tables['validation-scores'] = carried(scores)
    summary = dict(runs_by_source=Counter(item[2] for item in paths.values()), reference_runs=len(costs)-len(paths),
                   carried_from_validation=carry, predictions=prediction_counts,
                   prediction_d_supported_five_of_nine=distance_prediction_supported(prediction_counts['D']),
                   prefixes_checked=len(checks), complete_rows_checked=sum(x['rows'] for x in checks.values()),
                   fragments=sum(x['fragment_bytes'] > 0 for x in checks.values()),
                   fragment_bytes=sum(x['fragment_bytes'] for x in checks.values()),
                   new_cpu_seconds=accounting['spent_seconds'],
                   total_cpu_seconds=total_cpu_seconds)
    output.mkdir(exist_ok=False)
    for name, rows in tables.items():
        write_csv(output / (name + '.csv'), rows)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n')
    print(json.dumps(summary, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runs', 'archives', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    analyze(args.runs, args.archives, args.output)


if __name__ == '__main__':
    main()
