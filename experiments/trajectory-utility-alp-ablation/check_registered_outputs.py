import argparse
import csv
from pathlib import Path

from registered_results import CAPS, CONTRASTS, SEEDS, SUCCESS_MEASURES
from study import HERE, NEW, atomic_json, digest, read, registration


def table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def validate(output):
    draft, configs, _ = registration()
    plan = read(HERE / 'final-plan.json')
    verification = read(output / 'verification.json')
    sample = verification['decomposition']
    if (sample['cells'] != len(configs) * len(SEEDS) * len(SUCCESS_MEASURES)
            or sample['absolute_tolerance'] != 1e-12
            or not 0 <= sample['maximum_absolute_difference'] <= 1e-12
            or verification['grid_runs'] != plan['remaining_runs']
            or verification['pilot_identity_cells'] != len(configs) * len(draft['pilot']['full_arm_seeds'])):
        raise ValueError('missing registered analysis coverage')
    comparisons = table(output / 'comparisons.csv')
    actual = {(row['task'], row['test_cap'], int(row['contrast']), row['measure']) for row in comparisons}
    expected = {(task, cap, code, measure) for task in configs for cap in CAPS
                for code, _, _ in (CONTRASTS if cap == 'registered' else CONTRASTS[2:3])
                for measure in SUCCESS_MEASURES}
    if actual != expected or len(comparisons) != len(expected) or any(row['n'] != '20' for row in comparisons):
        raise ValueError('comparison table differs from the registration')
    arms = draft['arms'] + list(draft['references'])
    dose = table(output / 'dose.csv')
    keys = {(row['task'], row['arm'], int(row['nominal_step'])) for row in dose}
    if len(keys) != len(dose) or keys != {(task, arm, point) for task, cfg in configs.items() for arm in arms for point in cfg['targets']}:
        raise ValueError('dose table differs from the registration')
    for row in dose:
        assessed = int(row['nominal_step']) >= 10000 and row['arm'] in NEW
        if row['assessed'] != str(assessed):
            raise ValueError('unregistered dose checkpoint')
    artifacts = ('arm-success.csv', 'curves-registered.csv', 'curves-extended.csv', 'knowledge.csv',
                 'comparisons.csv', 'paired-differences.csv', 'grouped.csv', 'labels.csv', 'speed.csv',
                 'dose.csv', 'time_view.csv', 'distance_view.csv', 'run-costs.csv', 'costs-by-maze.csv',
                 'learning-steps-and-population.csv', 'routes-and-alp.csv',
                 'goal-reach-and-write-distances.json', 'pilot-identity.json', 'verification.json')
    figures = tuple(f'figures/{measure}-{group}.png' for measure in ('success', 'knowledge')
                    for group in ('no_aliasing', 'aliasing'))
    return {path: digest(output / path) for path in (*artifacts, *figures)}


def verify_outputs(output, other=None):
    checksums = validate(output)
    if other is not None and validate(other) != checksums:
        raise ValueError('registered outputs differ byte for byte')
    atomic_json(output / 'output-sha256.json', checksums)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    verify_outputs(args.output, args.compare)
