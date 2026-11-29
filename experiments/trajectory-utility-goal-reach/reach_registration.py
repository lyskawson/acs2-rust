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

ARMS = (
    (RANDOM + '_unreached', 'unreached', '3/4', None),
    (RANDOM + '_reached', 'reached', '3/4', None),
    (RANDOM, 'none', '3/4', RANDOM + '_p3of4'),
    (RANDOM, 'none', '0', S1),
)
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
    if plan['study'] != STUDY or plan['arms'] != expected:
        raise ValueError('expected exactly the four goal-reach arms')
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
    return plan, preset, configs


def pilot_runs():
    plan, _, configs = registered()
    return [dict(task=task, seed=42, arm=arm,
                 limit_seconds=plan['pilot']['seconds_per_cell_by_maze'][task])
            for task in sorted(configs) for arm in plan['arms']]


def configuration(run):
    _, _, configs = registered()
    arm = run['arm']
    share = float(Fraction(arm['tu_share']))
    return dict(configs[run['task']], second_test_cap=100, per_start_diagnostics=True,
                row_arm=arm['label'],
                trajectory_utility=dict(tu_share=share, candidates=8, refresh_steps=2000))
