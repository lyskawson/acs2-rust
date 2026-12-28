from fractions import Fraction
from statistics import mean

from study import ARMS, FULL, NEW, S1

DOSE_START = 10_000
DOSE_LIMIT = Fraction(3, 100)


def realized_tu_share(row):
    diagnostics = row['trajectory_utility']['diagnostics']
    requests = diagnostics['draw_requests']
    total = sum(requests.values())
    tu = requests['trajectory_utility']
    fallbacks = diagnostics['tu_fallbacks']
    if total <= 0 or not 0 <= fallbacks <= tu <= total:
        raise ValueError('invalid route counts for realized TU share')
    return Fraction(tu - fallbacks, total)


def check_dose(shares, configs, seeds):
    if tuple(seeds) != tuple(range(42, 62)):
        raise ValueError('dose comparison requires all 20 registered seeds')
    results = []
    confounded = {}
    for task, config in configs.items():
        for point in config['targets']:
            means = {
                arm: mean(shares[task, arm, seed, point] for seed in seeds)
                for arm in (FULL, *NEW)
            }
            means[S1] = Fraction(0)
            for arm in ARMS:
                difference = means[arm] - means[FULL] if arm in NEW else None
                assessed = point >= DOSE_START and arm in NEW
                exceeds = assessed and abs(difference) > DOSE_LIMIT
                if exceeds:
                    confounded.setdefault((task, arm), []).append((point, float(difference)))
                results.append(dict(
                    task=task, group=config['group'], nominal_step=point, arm=arm,
                    n=len(seeds), requested_tu_share=0.0 if arm == S1 else 1 / 3,
                    realized_tu_share=float(means[arm]),
                    difference_from_full=None if difference is None else float(difference),
                    assessed=assessed, exceeds_threshold=exceeds,
                ))
    return results, confounded
