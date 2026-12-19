from collections import defaultdict
import csv
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from study import ADAPTIVE, EXPERIMENTS, PHASE_8, RANDOM, S1, SCHEDULED, digest, read, registration, validate_run
from grid_audit import measured_runs, pilot_identity
from grid_driver import verify_restart_prefixes

ABLATION = EXPERIMENTS / 'per-goal-reward-ablation'
PAIR_STUDY = 'trajectory-utility-pair-decisions'
sys.path[:0] = [str(ABLATION), str(EXPERIMENTS / PAIR_STUDY)]

from agent_names import canonical_run_name
from pair_sources import pair_universe
import pair_measures as pm
from register_protocol import exact_floor

PLAN, CONFIGS, PRESET = registration()
SEEDS = PLAN['seeds']
GROUPS = ('no_aliasing', 'aliasing')
GRIDS = ('total', 'training')
NEW = (ADAPTIVE, SCHEDULED)
HALF, QUARTER = RANDOM + '_p1of2', RANDOM + '_p1of4'
FIXED = {'no_aliasing': HALF, 'aliasing': QUARTER}
PAIR_PLAN = read(EXPERIMENTS / PAIR_STUDY / 'plan.json')
NAMES = read(ABLATION / 'maze-names.json')
REFERENCE_INDEX = Path('trajectory-utility-adaptive-share/registered-analysis/run-costs.csv')
REFERENCE_INDEX_SHA = 'b6d60502c01c360e0501186206c8b11df5d4eeac4f9e484d979d48bc71bdcdc2'
REFERENCE_ARCHIVES = {'trajectory-utility-measures', 'trajectory-utility-proportions',
                      'trajectory-utility-adaptive-share', 'per-goal-reward', 'per-goal-reward-ablation'}


def table_meta(task):
    return dict(task=task, maze=NAMES[task], group=CONFIGS[task]['group'])


def load_bytes(path, expected):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f'changed file: {path}')
    return content


def csv_rows(path, expected=None):
    if expected is not None and digest(path) != expected:
        raise ValueError(f'changed index: {path}')
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def references(archives):
    result = {}
    for row in csv_rows(archives / REFERENCE_INDEX, REFERENCE_INDEX_SHA):
        task, arm, seed = row['task'], row['arm'], int(row['seed'])
        if arm not in (FIXED[CONFIGS[task]['group']], PHASE_8, S1):
            continue
        key = task, arm, seed
        if key in result:
            raise ValueError(f'duplicate reference: {key}')
        parts = Path(row['path']).parts
        start = next(index for index, part in enumerate(parts) if part in REFERENCE_ARCHIVES)
        result[key] = dict(row, path=str(Path(*parts[start:])))
    expected = {(task, arm, seed) for task, cfg in CONFIGS.items()
                for arm in (FIXED[cfg['group']], PHASE_8, S1) for seed in SEEDS}
    if result.keys() != expected:
        raise ValueError('reference index differs from the registered cells')
    return result


def archive_member(relative):
    study_name, folder, *tail = Path(relative).parts
    if study_name == 'per-goal-reward' and folder == 'study':
        return Path(study_name, folder, tail[0] + '.tar.zst'), '/'.join(tail)
    return Path(study_name, folder + '.tar.zst'), '/'.join((folder, *tail))


def archived_payloads(sources, archives):
    packed = defaultdict(dict)
    for key, row in sorted(sources.items()):
        path = archives / row['path']
        if path.is_file():
            yield key, load_bytes(path, row['sha256'])
        else:
            container, member = archive_member(row['path'])
            if member in packed[container]:
                raise ValueError(f'reused archive member: {member}')
            packed[container][member] = key
    for container, members in sorted(packed.items()):
        with subprocess.Popen(['zstd', '-dc', str(archives / container)], stdout=subprocess.PIPE) as unzip:
            with tarfile.open(fileobj=unzip.stdout, mode='r|') as archive:
                for info in archive:
                    key = members.pop(info.name.removeprefix('./'), None)
                    if key is not None:
                        with archive.extractfile(info) as stream:
                            content = stream.read()
                        if sha256(content).hexdigest() != sources[key]['sha256']:
                            raise ValueError(f'changed archive member: {info.name}')
                        yield key, content
            unzip.stdout.read()
            if unzip.wait() or members:
                raise ValueError(f'missing archive members: {container}')


def geometry(archives):
    geometries = {row['task']: row for row in read(ABLATION / 'geometry.json')}
    refs = {}
    ease = archives / 'per-goal-reward-ablation/registered-analysis/labels.csv'
    easy = {row['task']: row['too_easy'] == 'True' for row in csv_rows(
        ease, '141deaf403b0ef3012d2e130217e3de4ab64390c5d1a2ac3d2ac1646edca47ce')}
    for task, cfg in CONFIGS.items():
        maze = geometries[task]
        spec = cfg['registration']['blocks']['test']
        pairs = {tuple(row['goal']): [tuple(start) for start in row['starts']] for row in spec['goal_starts']}
        cell_index = {tuple(cell): index for index, cell in enumerate(maze['walkable_cells'])}
        count = sum(map(len, pairs.values()))
        short = exact_floor(maze, pairs, cfg['cap'])
        if (count != spec['evaluation_pairs'] or Fraction(spec['pair_weight']) != Fraction(1, count)
                or short != Fraction(spec['random_floor_exact'])):
            raise ValueError(f'changed test geometry for {task}')
        steps = sum(maze['distances'][cell_index[start]][cell_index[goal]]
                    for goal, starts in pairs.items() for start in starts)
        truth_path = archives / PAIR_STUDY / f'analysis/truth/{task}.json'
        truth = load_bytes(truth_path, PAIR_PLAN['truth_models'][task]['sha256'])
        refs[task] = dict(registered=short, extended=exact_floor(maze, pairs, 100),
                          shortest=steps / count, pairs=count, easy=easy[task],
                          truth=pm.ANALYSIS.truth_index(json.loads(truth)))
    return refs


def flatten(node, prefix=''):
    for name, value in node.items():
        key = prefix + name
        if isinstance(value, dict):
            yield from flatten(value, key + '.')
        else:
            yield key, json.dumps(value, separators=(',', ':'), sort_keys=True) if isinstance(value, list) else value


def probe_checkpoint(row):
    probe = row['greedy_probe']
    time_basis = 'process_cpu_seconds' if 'process_cpu_seconds' in row else 'wall_seconds_total'
    elapsed = row[time_basis]
    if not elapsed > 0 or not 0 <= probe['cpu_seconds'] <= elapsed:
        raise ValueError('invalid probe checkpoint cost')
    return dict(probe_s=probe['s'], probe_lambda=probe['lambda'],
                training_block_success=row['evaluation_blocks']['training']['success'],
                probe_interactions=probe['interactions'], probe_episodes=probe['episodes'],
                probe_successes=probe['successes'], probe_cpu_seconds=probe['cpu_seconds'],
                probe_interaction_share=probe['interactions'] / row['actual_steps'],
                checkpoint_process_time_seconds=elapsed, checkpoint_time_basis=time_basis,
                probe_cpu_share=probe['cpu_seconds'] / elapsed)


def realized_route_shares(reach):
    counts = reach['realized_draws']
    total = sum(counts.values())
    return {route: count / total if total else 0 for route, count in counts.items()}


def archived_charge(value):
    seconds = Decimal(value)
    if not seconds.is_finite() or seconds < 0 or seconds != seconds.to_integral_value():
        raise ValueError(f'invalid archived Slurm CPU seconds: {value}')
    return int(seconds)


def measurement_payloads(paths, sources, costs, roots):
    runs, archives = roots
    for key, (run, path, charge, source) in sorted(paths.items()):
        resources = read(path / 'process-resources.json')
        if resources['peak_rss_unit'] != 'kib':
            raise ValueError(f'unknown memory unit: {key}')
        complete = read(path / 'completion.json')
        checkpoint_path = path / 'rows.jsonl'
        if complete['checkpoints'] != CONFIGS[key[0]]['targets']:
            raise ValueError(f'completed checkpoints differ: {key}')
        costs[key] = dict(source=source, process_cpu_seconds=resources['user_cpu_seconds'] + resources['system_cpu_seconds'],
                          peak_rss_kib=resources['peak_rss'], slurm_cpu_seconds=int(charge['CPUTimeRAW']),
                          path=str(checkpoint_path.relative_to(runs)), sha256=complete['rows_sha256'])
        yield key, run, load_bytes(checkpoint_path, complete['rows_sha256'])
    for key, data in archived_payloads(sources, archives):
        row = sources[key]
        costs[key] = dict(source=row['source'], process_cpu_seconds=float(row['process_cpu_seconds']),
                          peak_rss_kib=int(row['peak_rss_kib']), slurm_cpu_seconds=archived_charge(row['slurm_cpu_seconds']),
                          path=row['path'], sha256=row['sha256'])
        yield key, None, data


def measurements(runs, archives, final, approval, schedule, waves):
    paths, accounting = measured_runs(runs, CONFIGS, PLAN, approval, final, waves)
    identities = pilot_identity(runs, archives, PLAN, CONFIGS)
    refs = geometry(archives)
    scores, distances, counters, write_distances, probes, costs = {}, {}, [], [], [], {}
    restart_proofs = []
    for (task, arm, seed), run, content in measurement_payloads(paths, references(archives), costs, (runs, archives)):
        key = task, arm, seed
        cfg, ref = CONFIGS[task], refs[task]
        rows = [json.loads(line) for line in content.splitlines()]
        if run is not None:
            training = validate_run(rows, run, cfg, PRESET, final['measurement']['commit'], schedule)
            if costs[key]['source'] == 'grid':
                proofs = verify_restart_prefixes(run, rows, runs / 'grid')
                saved = paths[key][1] / 'prefix-identity.json'
                if saved.is_file() != bool(proofs) or (proofs and read(saved) != proofs):
                    raise ValueError(f'worker restart prefix proof differs: {key}')
                restart_proofs.extend(dict(task=task, arm=arm, seed=seed, **proof) for proof in proofs)
        else:
            training = rows
            if [row['nominal_step'] for row in rows] != cfg['targets']:
                raise ValueError(f'archived checkpoints differ: {key}')
        for row in rows:
            point = row['nominal_step']
            blocks = row['evaluation_blocks']
            test = blocks['test']
            expected_name = RANDOM if arm in (HALF, QUARTER) else arm
            if ((row['task'], canonical_run_name(row['agent']), row['seed'], row['cap'], test['evaluation_pairs'])
                    != (task, expected_name, seed, cfg['cap'], ref['pairs'])):
                raise ValueError(f'row identity differs: {key} {point}')
            success = test['success']
            values = dict(registered=success, registered_steps=success * (test['mean_success_steps'] or 0)
                          + (1 - success) * cfg['cap'], validation=blocks['validation']['success'])
            if arm not in (S1, HALF):
                extended = row['test_caps']['extended']
                if extended['cap'] != 100:
                    raise ValueError(f'wrong secondary cap: {key}')
                values.update(extended=extended['success'], extended_steps=extended['mean_steps'])
            grid = row['evaluation_grid'] if arm == ADAPTIVE else 'training'
            score_grids = (grid,) if arm == ADAPTIVE else GRIDS
            for clock in score_grids:
                scores[(clock, *key, point)] = values
            pair_required = arm in (*NEW, PHASE_8)
            if 'total' in score_grids and (pair_required or seed <= 46) and (pair_required or test.get('starts')):
                universe = pair_universe(test, cfg)
                if sha256(json.dumps(universe).encode()).hexdigest() != PAIR_PLAN['test_pair_universe_sha256'][task]:
                    raise ValueError(f'test pair universe changed: {key}')
                distances[(*key, point)] = pm.distance_sums(pm.attach(test['starts'], ref['truth']))
            if arm in NEW:
                common = dict(table_meta(task), grid=grid, arm=arm, seed=seed, nominal_step=point,
                              actual_steps=row['actual_steps'], total_interactions=row['total_interactions'])
                probe = probe_checkpoint(row)
                share = row['trajectory_utility']['share']
                reach = row['goal_reach']
                fields = dict(share=share, routes=row['trajectory_utility']['diagnostics'],
                              realized_route_shares=realized_route_shares(reach),
                              goal_reach={field: value for field, value in reach.items() if field != 'write_distances'})
                counters.append(dict(common, **probe, **dict(flatten(fields))))
                if arm == ADAPTIVE:
                    probes.append(dict(common, **probe))
                write_distances.extend(dict(common, **entry) for entry in reach['write_distances'])
        last = training[-1]
        costs[key].update(probe_cpu_seconds=last.get('greedy_probe', {}).get('cpu_seconds', 0),
                          utility_cpu_seconds=last.get('trajectory_utility', {}).get('cost', {}).get('cpu_seconds', 0))
    accounting['restart_prefixes'] = restart_proofs
    return scores, distances, counters, write_distances, probes, costs, refs, accounting, identities
