import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
from math import ceil, isfinite
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS / 'grid'))

from grid_identity import compare
from grid_protocol import atomic_json

FULL = 'acs2tuher_random_goal'
VALUES = FULL + '_values_only'
EPISODE = FULL + '_episode_goal_alp'
S1 = 'acs2her_shortened_per_goal_reward'
NEW = (VALUES, EPISODE)
ARMS = (FULL, *NEW, S1)
BLOCKS = ('training', 'validation', 'test')
ROUTES = ('original', 'hindsight', 'trajectory_utility')
ARCHIVE = 'trajectory-utility-measures'
FULL_INDEX = f'{ARCHIVE}/registered-analysis/full-index.json'
FULL_COST = f'{ARCHIVE}/registered-analysis/run-costs.csv'


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    with path.open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def checked_arm(arm):
    if arm not in ARMS:
        raise ValueError(f'unregistered study arm {arm}')
    return arm


def registration():
    plan = read(HERE / 'plan.json')
    for path, checksum in plan['sources_sha256'].items():
        if digest(EXPERIMENTS / path) != checksum:
            raise ValueError(f'changed registration source {path}')
    inherited = read(EXPERIMENTS / 'per-goal-reward-ablation/plan.json')
    configs = {row['task']: row for row in inherited['configurations']}
    limits = plan['pilot']['full_budget_limit_seconds']
    if (plan['study'] != HERE.name or plan['stage'] != 'draft_before_pilot'
            or tuple(plan['arms']) != NEW or set(plan['references']) != {FULL, S1}
            or plan['protocol']['per_pair_test_seeds'] != list(range(42, 62))
            or plan['protocol']['seeds'] != list(range(42, 62))
            or plan['pilot']['full_arm_seeds'] != list(range(42, 47))
            or plan['pilot']['new_arm_seeds'] != [42] or plan['pilot']['runs'] != 196
            or len(configs) != 28 or sum(c['group'] == 'no_aliasing' for c in configs.values()) != 9
            or limits.keys() != configs.keys()
            or any(type(limit) is not int or limit < 180 or limit % 60 for limit in limits.values())):
        raise ValueError('invalid ALP ablation registration')
    return plan, configs, inherited['preset']


def run_key(run):
    return f"{run['task']}_{run['arm']}_s{run['seed']}"


def pilot_runs(plan, configs):
    pilot = plan['pilot']
    return [
        dict(task=task, arm=arm, seed=seed, targets=configs[task]['targets'],
             limit=pilot['full_budget_limit_seconds'][task])
        for task in sorted(configs)
        for arm in (FULL, *NEW)
        for seed in pilot['full_arm_seeds' if arm == FULL else 'new_arm_seeds']
    ]


def reference_cells(plan, configs):
    refs = read(HERE / 'reference-cells.json')
    full = {run_key(run) for run in pilot_runs(plan, configs) if run['arm'] == FULL}
    if refs.keys() != full:
        raise ValueError('6a identity cells do not cover the control runs')
    for cell in refs.values():
        for name in ('archive', 'wcss'):
            path = Path(cell[name])
            if path.is_absolute() or '..' in path.parts or path.name != 'rows.jsonl':
                raise ValueError('invalid original archive path')
    return refs


def compare_original(current_path, original_path, run, sha):
    if digest(original_path) != sha:
        raise ValueError('original 6a archive member checksum differs')
    return verify_identity(rows(current_path), rows(original_path), run)


def command(binary, run, cfg, out):
    options = [
        str(binary), '--task', run['task'], '--agents', run['arm'], '--seeds', str(run['seed']),
        '--encoding', cfg['encoding'], '--cap', str(cfg['cap']), '--pool', cfg['pool'],
        '--protocol', cfg['protocol'], '--targets', ','.join(map(str, run['targets'])),
        '--per-start', '--second-test-cap', '100', '--tu-alp-diagnostics', '--out', str(out),
    ]
    if run['arm'] == FULL:
        options += ['--tu-copy-update', 'full']
    return options


def validate_row(row, run, config, preset, commit, target):
    arm = checked_arm(run['arm'])
    if ((row['task'], row['agent'], row['seed'], row['nominal_step'], row['commit'],
         row['source_state'], row['cap'], row['goal_encoding'], row['evaluated_policy']) !=
        (run['task'], arm, run['seed'], target, commit, 'clean', config['cap'],
         config['encoding'], 'greedy_change_anticipating_population')
            or row['schema'] != config['row_schema'] or row['preset'] != preset
            or not target <= row['actual_steps'] < target + row['cap']
            or row['knowledge_transition_goal_pairs'] != config['knowledge_transition_goal_pairs']
            or not isfinite(row['knowledge']) or not 0 <= row['knowledge'] <= 1
            or row['goal_protocol'] != dict(id=config['protocol'], configuration=config['registration'])):
        raise ValueError(f'invalid registered metadata at {target}')
    params = row['agent_parameters']['trajectory_utility']
    mode = {FULL: 'full', VALUES: 'values_only', EPISODE: 'episode_goal_alp'}[arm]
    if (params.get('copy_update', 'full') != mode or params['measure'] != FULL
            or params['candidates'] != 8 or params['refresh_steps'] != 2000
            or params['route_probabilities'] != dict.fromkeys(ROUTES, 1 / 3)
            or row['agent_parameters']['replay_updates_per_step'] != 3):
        raise ValueError('invalid learning parameters')
    blocks = row['evaluation_blocks']
    if set(blocks) != set(BLOCKS):
        raise ValueError('missing evaluation block')
    for name in BLOCKS:
        count = config['registration']['blocks'][name]['evaluation_pairs']
        if blocks[name]['evaluation_pairs'] != count or len(blocks[name]['starts']) != count:
            raise ValueError(f'invalid pair coverage for {name}')
    caps = row['test_caps']
    if (caps['registered']['cap'] != config['cap'] or caps['extended']['cap'] != 100
            or len(caps['extended']['starts']) != blocks['test']['evaluation_pairs']):
        raise ValueError('invalid test caps or extended records')
    validate_diagnostics(row, arm)


def validate_diagnostics(row, arm):
    metrics = row['tu_alp']
    steps, alp, routes = (metrics[name] for name in ('learning_steps', 'alp_by_route', 'routes'))
    reach = row['goal_reach']
    utility = row['trajectory_utility']['diagnostics']
    requests, draws, fallback = (routes[name] for name in ('requested', 'realized', 'fallbacks'))
    total = sum(draws.values())
    tu = draws['trajectory_utility']
    if (sum(requests.values()) != total or total != row['replay_updates']
            or requests != utility['draw_requests'] or draws != reach['realized_draws']
            or reach['requested_tu_share'] != 1 / 3
            or reach['realized_tu_share'] != (tu / total if total else None)
            or reach['forced_tu_fallbacks'] != 0
            or fallback != dict(original=0, hindsight=utility['hindsight_fallbacks'],
                                trajectory_utility=utility['tu_fallbacks'])
            or reach['tu_fallbacks'] != fallback['trajectory_utility']
            or requests['original'] + sum(fallback.values()) != draws['original']
            or any(requests[r] - fallback[r] != draws[r] for r in ROUTES[1:])
            or routes['requested_share'] != {r: requests[r] / total if total else None for r in ROUTES}
            or routes['realized_share'] != {r: draws[r] / total if total else None for r in ROUTES}):
        raise ValueError('route totals, shares or fallback counts differ')
    if (steps['values_only'] != (tu if arm == VALUES else 0)
            or steps['episode_goal_alp'] != (tu if arm == EPISODE else 0)
            or steps['full'] != total - (tu if arm in NEW else 0)
            or not 0 <= steps['values_only_empty_action_set'] <= steps['values_only']
            or row['learning_update_counts']['values_only'] != steps['values_only']
            or row['learning_update_counts']['full'] != steps['full'] + steps['episode_goal_alp']
            or any(alp[r]['steps'] != (0 if r == 'trajectory_utility' and arm == VALUES else draws[r])
                   for r in ROUTES)
            or any(alp[r]['numerosity_added_to_existing'] != 0 for r in ROUTES)):
        raise ValueError('invalid RL step or ALP outcome counts')
    pop = metrics['population']
    if (pop['classifiers'] != row['population_classifiers']
            or pop['numerosity'] != row['population_numerosity']
            or not 0 <= pop['goal_classifiers'] <= pop['classifiers']
            or not pop['goal_classifiers'] <= pop['goal_numerosity'] <= pop['numerosity']):
        raise ValueError('invalid goal population totals')
    seen = set()
    distance_draws = dict.fromkeys(ROUTES, 0)
    distance_writes = dict.fromkeys(ROUTES, 0)
    for record in reach['write_distances']:
        route, reached, distance = (record[key] for key in ('route', 'reached', 'distance'))
        key = route, reached, distance
        if key in seen or type(reached) is not bool or record['draws'] <= 0 or record['writes'] < 0:
            raise ValueError('invalid write distance record')
        seen.add(key)
        distance_draws[route] += record['draws']
        distance_writes[route] += record['writes']
    if distance_draws != draws or distance_writes != utility['reward_updates']:
        raise ValueError('write distances do not reconcile')


def identity_projection(row):
    projected = {k: v for k, v in row.items() if k not in ('tu_alp', 'goal_reach', 'test_caps')}
    utility = projected['trajectory_utility']
    projected['trajectory_utility'] = dict(
        utility, cost={k: v for k, v in utility['cost'].items() if not k.endswith('cpu_seconds')},
    )
    return projected


def verify_identity(current, reference, run):
    if ([row['nominal_step'] for row in current] != run['targets']
            or [row['nominal_step'] for row in reference] != run['targets']):
        raise ValueError('identity requires every registered checkpoint in order')
    pair_records = defaultdict(int)
    for original in reference:
        if original['task'] != run['task'] or original['agent'] != FULL or original['seed'] != run['seed']:
            raise ValueError('archive identity cell differs')
        for block in BLOCKS:
            records = original['evaluation_blocks'][block]['starts']
            if not records or len(records) != original['evaluation_blocks'][block]['evaluation_pairs']:
                raise ValueError('archive is missing pair records')
            pair_records[block] += len(records)
    result = compare(map(identity_projection, current), map(identity_projection, reference),
                     [run['seed']], run['targets'], BLOCKS)
    return dict(result, pair_records=dict(pair_records),
                study_specific_exclusions=['tu_alp', 'goal_reach', 'test_caps', 'utility CPU times'])


def archived_cells(archives, plan, index_name=FULL_INDEX):
    path = archives / index_name
    if digest(path) != plan['archive_metadata_sha256'][index_name]:
        raise ValueError('archive index checksum differs')
    for entry in read(path):
        if entry['agent'] == FULL:
            parts = Path(entry['source']).parts
            relative = Path(*parts[parts.index(ARCHIVE) + 1:])
            yield entry, relative


def original_payloads(archives, indexed):
    packed = defaultdict(dict)
    for entry, relative in indexed:
        path = archives / ARCHIVE / relative
        if path.is_file():
            yield entry, path.read_bytes()
        else:
            folder = relative.parts[0]
            packed[archives / ARCHIVE / f'{folder}.tar.zst'][str(relative)] = entry
    for container, members in packed.items():
        with subprocess.Popen(['zstd', '-dc', str(container)], stdout=subprocess.PIPE) as unzip:
            with tarfile.open(fileobj=unzip.stdout, mode='r|') as archive:
                for member in archive:
                    entry = members.pop(member.name.removeprefix('./'), None)
                    if entry is not None:
                        with archive.extractfile(member) as payload:
                            yield entry, payload.read()
            unzip.stdout.read()
            if unzip.wait() or members:
                raise ValueError(f'missing or unreadable archive members in {container}')


def prepare_references(archives, output):
    plan, configs, _ = registration()
    runs = {run_key(run): run for run in pilot_runs(plan, configs) if run['arm'] == FULL}
    references = {}
    output.mkdir(parents=True, exist_ok=False)
    indexed = [(entry, path) for entry, path in archived_cells(archives, plan) if entry['seed'] in range(42, 47)]
    for entry, payload in original_payloads(archives, indexed):
        key = run_key(dict(entry, arm=entry['agent']))
        if key not in runs or key in references or sha256(payload).hexdigest() != entry['sha256']:
            raise ValueError(f'archive identity checksum or cell differs: {key}')
        registered = [json.loads(line) for line in payload.splitlines()]
        proof = verify_identity(registered, registered, runs[key])
        (output / f'{key}.jsonl').write_bytes(payload)
        references[key] = dict(entry, rows=proof['rows'], pair_records=proof['pair_records'])
    if references.keys() != runs.keys():
        raise ValueError('missing one or more original 6a runs')
    atomic_json(output / 'index.json', references)


def archived_costs(archives, plan):
    path = archives / FULL_COST
    if digest(path) != plan['archive_metadata_sha256'][FULL_COST]:
        raise ValueError('archive cost checksum differs')
    with path.open() as stream:
        return {(row['task'], int(row['seed'])): row for row in csv.DictReader(stream)
                if row['arm'] == FULL}


def allocation_limit(seconds):
    return ceil((1.80 * seconds + 120) / 60) * 60


if __name__ == '__main__':
    _, archives, output = sys.argv
    prepare_references(Path(archives), Path(output))
