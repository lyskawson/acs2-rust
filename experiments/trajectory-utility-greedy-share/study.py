from hashlib import sha256
import gzip
import json
from math import isclose, isfinite
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
REPO = EXPERIMENTS.parent
STUDY = HERE.name
sys.path.insert(0, str(EXPERIMENTS / 'grid'))
from grid_identity import compare
from grid_protocol import atomic_json

RANDOM = 'acs2tuher_random_goal'
PHASE_8 = RANDOM + '_adaptive'
ADAPTIVE = RANDOM + '_greedy_adaptive'
SCHEDULED = RANDOM + '_greedy_scheduled'
S1 = 'acs2her_shortened_per_goal_reward'
REFERENCE_ARMS = (RANDOM, RANDOM + '_p1of4', PHASE_8, S1)
ROUTES = ('original', 'hindsight', 'trajectory_utility')
BLOCKS = ('training', 'validation', 'test')


def digest(path):
    with path.open('rb') as stream:
        checksum = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def registration():
    plan = read(HERE / 'plan.json')
    for path, checksum in plan['sources_sha256'].items():
        if digest(EXPERIMENTS / path) != checksum:
            raise ValueError(f'changed registration source {path}')
    base = read(EXPERIMENTS / 'per-goal-reward-ablation/plan.json')
    configs = {row['task']: row for row in base['configurations']}
    no_aliasing = {task for task, row in configs.items() if row['group'] == 'no_aliasing'}
    pilot = plan['pilot']
    controls = pilot['identity']
    limits = pilot['full_budget_limit_seconds']
    identity_limits = pilot['identity_limit_seconds']
    if (plan['study'] != STUDY or plan['stage'] != 'draft_before_pilot' or len(configs) != 28
            or len(no_aliasing) != 9 or len(controls) != 12 or not no_aliasing <= controls.keys()
            or any(control['share'] != (0.5 if task in no_aliasing else 0.25)
                   for task, control in controls.items())
            or plan['arms'] != [ADAPTIVE, SCHEDULED] or plan['runs'] != 1120
            or plan['remaining_runs'] != 952 or plan['seeds'] != list(range(42, 62))
            or plan['per_pair_test_seeds'] != plan['seeds']
            or pilot['adaptive_seeds'] != list(range(42, 47)) or pilot['scheduled_seeds'] != [42]
            or pilot['cpu_hour_limit_including_reservations'] != 250
            or pilot['max_running_jobs'] != 40 or pilot['max_submitted_jobs_including_mpx'] != 500
            or pilot['partition'] != 'lem-cpu-normal' or pilot['identity_horizon'] != 300_000
            or limits.keys() != configs.keys() or identity_limits.keys() != controls.keys()
            or any(type(seconds) is not int or seconds < 60 or seconds % 60
                   for seconds in (*limits.values(), *identity_limits.values(), pilot['build_limit_seconds'],
                                   pilot['calibration_limit_seconds']))
            or 6 * sum(limits.values()) + sum(identity_limits.values())
                 + pilot['build_limit_seconds'] + pilot['calibration_limit_seconds'] > 250 * 3600):
        raise ValueError('invalid greedy-share study registration')
    return plan, configs, base['preset']


def pilot_runs(phase, plan, configs):
    pilot = plan['pilot']
    full_budget = pilot['full_budget_limit_seconds']
    agent = {'adaptive': ADAPTIVE, 'scheduled': SCHEDULED}[phase]
    result = [dict(task=task, arm=agent, seed=seed, targets=row['targets'], limit=full_budget[task])
              for task, row in configs.items() for seed in pilot[phase + '_seeds']]
    if phase == 'adaptive':
        for task, control in pilot['identity'].items():
            targets = [step for step in configs[task]['targets'] if step <= pilot['identity_horizon']]
            if targets[-1] != pilot['identity_horizon']:
                raise ValueError(f'missing registered identity horizon in {task}')
            result.append(dict(task=task, arm=RANDOM, seed=42, targets=targets,
                               lambda_constant=control['share'], limit=pilot['identity_limit_seconds'][task]))
    return result


def run_key(run):
    return f"{run['task']}_{run['arm']}_s{run['seed']}"


def checked_arm(arm, config):
    fixed = RANDOM if config['group'] == 'no_aliasing' else RANDOM + '_p1of4'
    if arm not in (ADAPTIVE, SCHEDULED, fixed, PHASE_8, S1):
        raise ValueError(f'unregistered study arm: {arm}')
    return arm


def validate_row(row, run, config, preset, commit, target, schedule, grid="training"):
    arm = checked_arm(run['arm'] if 'lambda_constant' not in run else (
        RANDOM if run['lambda_constant'] == 0.5 else RANDOM + '_p1of4'), config)
    row_arm = RANDOM if 'lambda_constant' in run else arm
    if ((row['task'], row['agent'], row['seed'], row['commit'], row['source_state'],
         row['nominal_step'], row['cap'], row['goal_encoding'], row['evaluated_policy']) !=
        (run['task'], row_arm, run['seed'], commit, 'clean', target, config['cap'],
         'coordinates', 'greedy_change_anticipating_population')
            or row['schema'] != config['row_schema'] or row['preset'] != preset
            or (grid == "training" and not target <= row['actual_steps'] < target + row['cap'])
            or row['knowledge_transition_goal_pairs'] != config['knowledge_transition_goal_pairs']
            or not isfinite(row['knowledge']) or not 0 <= row['knowledge'] <= 1
            or row['goal_protocol'] != dict(id=config['protocol'], configuration=config['registration'])):
        raise ValueError(f'invalid registered metadata at {target}')
    if set(row['evaluation_blocks']) != set(BLOCKS):
        raise ValueError('invalid evaluation blocks')
    for block, values in row['evaluation_blocks'].items():
        size = config['registration']['blocks'][block]['evaluation_pairs']
        if values['evaluation_pairs'] != size or len(values.get('starts') or []) != size:
            raise ValueError(f'missing {block} pair records')
    extended = row['test_caps']['extended']
    if extended['cap'] != 100 or len(extended['starts']) != row['evaluation_blocks']['test']['evaluation_pairs']:
        raise ValueError('extended test cap or pair coverage differs')
    probe = row['greedy_probe']
    interactions = probe['interactions']
    actual = row['actual_steps']
    if (row['evaluation_grid'] != grid or probe['grid'] != grid
            or row['total_interactions'] != actual + interactions
            or probe['total_interactions'] != row['total_interactions']
            or not 0 <= probe['successes'] <= probe['episodes'] <= interactions <= probe['episodes'] * row['cap']
            or not isfinite(probe['cpu_seconds']) or probe['cpu_seconds'] < 0
            or not 0 <= probe['s'] <= 1):
        raise ValueError('invalid probe measurements')
    if arm == SCHEDULED:
        if grid != 'training' or any(probe[field] for field in ('s', 'episodes', 'interactions', 'successes', 'cpu_seconds')):
            raise ValueError('scheduled runs cannot play probes or use a second grid')
    elif not 0 <= 50 * interactions - actual < 50 * row['cap']:
        raise ValueError('probe interactions differ from the 2% budget')
    if grid == 'total' and not probe['previous_boundary_total_interactions'] < target <= row['total_interactions']:
        raise ValueError('incorrect equal-total boundary')
    share = row['trajectory_utility']['share']
    state = share['smoothed_success']
    if not (share['training_episodes'] == row['episodes']
            and 0 <= share['successful_training_episodes'] <= row['episodes'] and 0 <= state <= 1):
        raise ValueError('invalid training-only signal')
    if 'lambda_constant' in run:
        if share['lambda'] != run['lambda_constant'] or probe['lambda'] != run['lambda_constant']:
            raise ValueError('wrong identity share')
        return
    if (arm == ADAPTIVE and (probe['lambda'] != min(0.9, max(0.1, probe['s']))
                             or not 0.1 <= share['lambda'] <= 0.9)) or (arm == SCHEDULED
            and not share['lambda'] == probe['lambda'] == scheduled_lambda(schedule, run['task'], actual)):
        raise ValueError('share policy does not match the registration')
    reach = row['goal_reach']
    utility = row['trajectory_utility']['diagnostics']
    requests = utility['draw_requests']
    draws = reach['realized_draws']
    writes = utility['reward_updates']
    total = sum(draws.values())
    if (sum(requests.values()) != total or total != share['cumulative']['draws']
            or total != row['replay_updates'] or reach['tu_fallbacks'] != utility['tu_fallbacks']
            or reach['forced_tu_fallbacks'] != 0
            or requests['hindsight'] - utility['hindsight_fallbacks'] != draws['hindsight']
            or requests['trajectory_utility'] - utility['tu_fallbacks'] != draws['trajectory_utility']
            or not isclose(reach['realized_tu_share'], draws['trajectory_utility'] / total)
            or not isclose(reach['requested_tu_share'], (2/3) * share['cumulative']['mean_lambda'])):
        raise ValueError('requested routes, realized routes, fallbacks and replay counts disagree')
    observed = {}
    for bin in reach['write_distances']:
        route, reached, distance, n, w = (bin[key] for key in ('route', 'reached', 'distance', 'draws', 'writes'))
        key = route, reached, distance
        if (route not in ROUTES or type(reached) != bool or key in observed or type(n) != int or n <= 0
                or type(w) != int or w < 0 or (distance is not None and (type(distance) != int or distance < 0))
                or (reached and distance is None)):
            raise ValueError('invalid write-distance bin')
        observed[key] = (n, w)
    for route in ROUTES:
        counts = [value for key, value in observed.items() if key[0] == route]
        if (sum(n for n, _ in counts), sum(w for _, w in counts)) != (draws[route], writes[route]):
            raise ValueError('write-distance bins do not reconcile with the realized route counts')
    if arm == SCHEDULED:
        registered = schedule['mazes'][run['task']]
        expected = registered['lambda'][registered['checkpoints'].index(target)]
        if not isclose(share['nominal_interval']['mean_lambda'], expected, rel_tol=0, abs_tol=1e-12):
            raise ValueError('scheduled nominal mean differs from its calibrated share')



def validate_run(rows, run, config, preset, commit, schedule):
    grids = ('training',) if run['arm'] == SCHEDULED else ('training', 'total')
    if {row['evaluation_grid'] for row in rows} != set(grids):
        raise ValueError('measurement emitted unexpected grids')
    training = []
    for grid in grids:
        points = [row for row in rows if row['evaluation_grid'] == grid]
        if [row['nominal_step'] for row in points] != run['targets']:
            raise ValueError(f'measurement missed {grid} checkpoints')
        for row, point in zip(points, run['targets'], strict=True):
            validate_row(row, run, config, preset, commit, point, schedule, grid)
        if grid == 'training':
            training = points
    return training

def scheduled_lambda(schedule, maze, steps):
    registered = schedule['mazes'][maze]
    return next((share for end, share in zip(registered['checkpoints'], registered['lambda']) if steps <= end),
                registered['lambda'][-1])


TRAINING_FIELDS = ('task', 'agent', 'seed', 'nominal_step', 'actual_steps')


def training_record(row):
    if row['evaluation_grid'] != 'training':
        raise ValueError('schedule calibration requires registered training rows')
    return dict({key: row[key] for key in TRAINING_FIELDS}, share=row['trajectory_utility']['share'],
                routes=row['trajectory_utility']['diagnostics']['draw_requests'],
                realized_routes=row['goal_reach']['realized_draws'])


def calibrate(records, checkpoints, seeds):
    indexed = {}
    for row in records:
        maze, seed, point = row['task'], row['seed'], row['nominal_step']
        key = maze, seed, point
        if (set(row) != set(TRAINING_FIELDS) | {'share', 'routes', 'realized_routes'}
                or row['agent'] != ADAPTIVE or maze not in checkpoints or seed not in seeds
                or point not in checkpoints[maze] or key in indexed):
            raise ValueError(f'invalid training-only calibration key {key}')
        interval = row['share']['nominal_interval']
        if type(interval['draws']) != int or interval['draws'] <= 0:
            raise ValueError(f'no adaptive draws in calibration bin {key}')
        mean = interval['lambda_sum'] / interval['draws']
        if not isclose(mean, interval['mean_lambda'], rel_tol=0, abs_tol=1e-12) or not 0.1-1e-15 <= mean <= 0.9+1e-15:
            raise ValueError(f'invalid requested share in calibration bin {key}')
        indexed[key] = mean
    if len(indexed) != sum(map(len, checkpoints.values())) * len(seeds):
        raise ValueError('incomplete adaptive calibration')
    return {maze: {'checkpoints': points, 'lambda': [
        min(0.9, max(0.1, statistics.mean(indexed[maze, seed, point] for seed in seeds)))
        for point in points]} for maze, points in checkpoints.items()}


def identity_projection(row, caps):
    row = json.loads(json.dumps(row))
    for field in ('goal_reach', 'evaluation_grid', 'total_interactions', 'greedy_probe'):
        row.pop(field, None)
    if not caps:
        row.pop('test_caps', None)
    else:
        row['test_caps']['extended'].pop('cumulative_cpu_seconds', None)
    if 'trajectory_utility' in row:
        stats = row['trajectory_utility']
        stats.pop('share', None)
        stats['cost'] = {key: value for key, value in stats['cost'].items() if not key.endswith('cpu_seconds')}
    return row


def compare_identity(current, original, run):
    current = [row for row in current if row.get('evaluation_grid') == 'training']
    caps = 'test_caps' in original[0]
    return compare(map(lambda row: identity_projection(row, caps), current),
                   map(lambda row: identity_projection(row, caps), original),
                   [run['seed']], run['targets'], BLOCKS)


def archive_bytes(root, relative):
    path = root / relative
    if path.is_file():
        return path.read_bytes()
    compressed = path.with_suffix(path.suffix + '.gz')
    if compressed.is_file():
        return gzip.decompress(compressed.read_bytes())
    study, directory, tail = relative.split('/', 2)
    archive = root / study / (directory + '.tar.zst')
    return subprocess.check_output(['tar', '--zstd', '-xOf', str(archive), directory + '/' + tail])


def archive_identity_rows(root, reference, targets, *, cluster=False):
    content = (root / reference['wcss_rows']).read_bytes() if cluster else archive_bytes(root, reference['rows'])
    if sha256(content).hexdigest() != reference['sha256']:
        raise ValueError(f"archive checksum differs: {reference['rows']}")
    rows = [json.loads(line) for line in content.splitlines()]
    actual = [row['nominal_step'] for row in rows if row['nominal_step'] in targets]
    if actual != targets or any(not row['evaluation_blocks']['test']['starts'] for row in rows
                                if row['nominal_step'] in targets):
        raise ValueError(f"archive identity horizon or per-pair records missing: {reference['rows']}")
    return rows
