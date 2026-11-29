from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
REPO = EXPERIMENTS.parent
STUDY = HERE.name
sys.path.insert(0, str(EXPERIMENTS / 'trajectory-utility-proportions'))
from proportions import BLOCKS, registered as proportions_registration
from proportions import S1, RANDOM

ORIGINAL_ARMS = (
    (RANDOM + '_unreached', 'unreached', '3/4', None),
    (RANDOM + '_reached', 'reached', '3/4', None),
    (RANDOM, 'none', '3/4', RANDOM + '_p3of4'),
    (RANDOM, 'none', '0', S1),
)
MATCHED = RANDOM + '_unreached_matched'
ARMS = (*ORIGINAL_ARMS, (MATCHED, 'unreached', '3/4', None))
AMENDMENT = HERE / 'dose-control-amendment.json'
ROUTES = ('original', 'hindsight', 'trajectory_utility')
BINS = ('1', '2', '3-4', '5-8', '9+', 'unreached')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def label(agent, share):
    share = Fraction(share)
    return f'{agent}_p{share.numerator}of{share.denominator}'


def registered():
    plan = read(HERE / 'plan.json')
    expected = [dict(agent=agent, reach_filter=reach, tu_share=share,
                     label=label(agent, share), archive_identity=source, counters=True)
                for agent, reach, share, source in ARMS]
    if plan['study'] != STUDY or plan['arms'] != expected[:-1]:
        raise ValueError('original draft arms differ')
    for name, sha in plan['sources_sha256'].items():
        if digest(EXPERIMENTS / name) != sha:
            raise ValueError(f'inherited registration differs: {name}')
    seeds = list(range(42, 62))
    if plan['seeds'] != seeds or plan['per_pair_test_seeds'] != seeds or plan['runs'] != 720:
        raise ValueError('invalid seed or run scope')
    _, preset, all_configs, _ = proportions_registration()
    configs = {task: cfg for task, cfg in all_configs.items() if cfg['group'] == 'no_aliasing'}
    if len(configs) != 9 or configs.keys() != plan['mazes'].keys():
        raise ValueError('invalid no-aliasing maze scope')
    for task, cfg in configs.items():
        maze = plan['mazes'][task]
        if (maze['cap'], maze['checkpoints'], maze['test_pairs'], cfg['evaluation_blocks']) != (
                cfg['cap'], cfg['targets'], cfg['registration']['blocks']['test']['evaluation_pairs'], BLOCKS):
            raise ValueError(f'protocol differs for {task}')
    pilot = plan['pilot']
    limits = pilot['seconds_per_cell_by_maze']
    if ((pilot['seed'], pilot['cells'], pilot['full_budget'], pilot['max_running_jobs'],
         pilot['cpu_hour_limit_including_reservations']) != (42, 36, True, 40, 10)
            or limits.keys() != configs.keys()
            or any(type(s) is not int or s < 180 or s % 60 for s in limits.values())
            or pilot['reservation_seconds'] != 4 * sum(limits.values())
            or pilot['reservation_seconds'] > 10 * 3600):
        raise ValueError('invalid pilot scope or reservation')
    amendment = read(AMENDMENT)
    if (amendment['study'] != STUDY or amendment['arm'] != expected[-1]
            or amendment['draft_sha256'] != digest(HERE / 'plan.json')
            or amendment['earlier_final_plan_sha256'] != digest(HERE / 'final-plan.json')):
        raise ValueError('amendment does not match the original registration')
    dose = amendment['dose_control']
    if dose['seed'] != 42 or dose['checkpoint'] != 100000 or dose['mazes'].keys() != configs.keys():
        raise ValueError('dose control calibration differs from its registration')
    for task, entry in dose['mazes'].items():
        s, u, q = (entry[key] for key in ('reached_share', 'unreached_share', 'q_m'))
        if not 0 < s <= u <= 1 or not 0 <= q < 1 or q != 1 - s / u:
            raise ValueError(f'unregistered dose fallback probability: {task}')
    amended_pilot = amendment['pilot']
    if ((amended_pilot['seed'], amended_pilot['cells'], amended_pilot['full_budget'],
         amended_pilot['max_running_jobs'], amended_pilot['cpu_hour_limit_including_reservations'])
            != (42, 45, True, 40, 10)
            or amended_pilot['reservation_seconds'] != len(ARMS) * sum(limits.values())):
        raise ValueError('amended pilot scope or reservation differs')
    if ((amendment['forecast']['runs'], amendment['forecast']['remaining_runs'],
         amendment['forecast']['attempt_spread'], amendment['forecast']['overhead_seconds'],
         amendment['forecast']['cumulative_stage_2_cpu_hour_limit']) != (900, 855, 1.80, 120, 150)):
        raise ValueError('amended forecast scope differs')
    return dict(plan, arms=expected, pilot=dict(pilot, **amended_pilot), runs=900,
                dose_control=dose, forecast=dict(plan['forecast'], **amendment['forecast'])), preset, configs


def pilot_runs():
    plan, _, configs = registered()
    return [dict(task=task, seed=42, arm=arm,
                 limit_seconds=plan['pilot']['seconds_per_cell_by_maze'][task])
            for task in sorted(configs) for arm in plan['arms']]


def configuration(run):
    plan, _, configs = registered()
    arm = run['arm']
    if arm not in plan['arms'] or run['seed'] not in plan['seeds']:
        raise ValueError('unregistered goal-reach run')
    share = float(Fraction(arm['tu_share']))
    utility = dict(tu_share=share, candidates=8, refresh_steps=2000)
    if arm['agent'] == MATCHED:
        utility['dose_fallback_probability'] = plan['dose_control']['mazes'][run['task']]['q_m']
    return dict(configs[run['task']], second_test_cap=100, per_start_diagnostics=True,
                row_arm=arm['label'],
                trajectory_utility=utility)


def verify_dose_sources(root, plan):
    calibration = plan['dose_control']
    for task, entry in calibration['mazes'].items():
        for reach in ('reached', 'unreached'):
            meta = entry[reach]
            path = root / meta['path']
            if not path.resolve().is_relative_to(root.resolve()) or digest(path) != meta['sha256']:
                raise ValueError(f'calibration source checksum differs: {task} {reach}')
            with path.open() as stream:
                rows = [json.loads(line) for line in stream]
            points = [row for row in rows if row['nominal_step'] == calibration['checkpoint']]
            if len(points) != 1:
                raise ValueError('calibration checkpoint must occur once')
            row = points[0]
            if (row['task'], row['seed'], row['arm'], row['goal_reach']['realized_tu_share']) != (
                    task, calibration['seed'], label(RANDOM + '_' + reach, '3/4'), entry[reach + '_share']):
                raise ValueError('calibration row identity or share differs')
