"""Cross-check the exported per-seed tables against the reported decisions."""
import argparse
from collections import Counter, defaultdict
from csv import DictReader
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

SEEDS = set(range(42, 62))
CRITICAL = 2.093024054408263


def read(analysis, name):
    with (analysis / f'{name}.csv').open(newline='') as stream:
        return list(DictReader(stream))


def key(row):
    return tuple(row[name] for name in ('task', 'test_cap', 'contrast', 'measure'))


def close(left, right):
    assert isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-14), (left, right)


def verdict(positive, negative, count):
    if count == 0:
        return 'not assessed'
    if positive and negative:
        return 'mixed'
    if positive * 2 >= count:
        return 'improves'
    if negative * 2 >= count:
        return 'worsens'
    return 'no clear effect'


def verify_contrasts(compares, seed_rows, groups):
    paired = defaultdict(dict)
    for row in seed_rows:
        values = paired[key(row)]
        seed = int(row['seed'])
        assert seed not in values
        values[seed] = float(row['difference'])
    outcomes = defaultdict(Counter)
    assert len(compares) == len({key(row) for row in compares}) == len(paired)
    for row in compares:
        values = paired[key(row)]
        assert set(values) == SEEDS
        center = mean(values.values())
        error = stdev(values.values()) / sqrt(len(values))
        low, high = center - CRITICAL * error, center + CRITICAL * error
        for field, expected in zip(('mean', 'se', 'ci_low', 'ci_high'), (center, error, low, high)):
            close(row[field], expected)
        expected = row['floor'] == 'False' and (
            row['too_easy'] == 'False' if row['measure'] == 'primary' else row['ceiling'] == 'False')
        assert (row['counted'] == 'True') == expected
        group = row['group'], row['test_cap'], row['contrast'], row['measure']
        outcome = outcomes[group]
        if expected:
            outcome.update(n=1, A_plus=low > 0, A_minus=high < 0)
    assert len(groups) == len(outcomes)
    for row in groups:
        result = outcomes[row['group'], row['test_cap'], row['contrast'], row['measure']]
        assert all(int(row[k]) == result[k] for k in ('n', 'A_plus', 'A_minus'))
        assert row['verdict'] == verdict(result['A_plus'], result['A_minus'], result['n'])

def run(analysis, output):
    compares = read(analysis, 'comparisons')
    groups = read(analysis, 'grouped')
    assert len(compares) == 318 and len(groups) == 22
    verify_contrasts(compares, read(analysis, 'paired-differences'), groups)
    validation = defaultdict(dict)
    for row in read(analysis, 'validation-scores'):
        by_seed = validation[row['group'], row['arm'], row['task']]
        seed = int(row['seed'])
        assert seed not in by_seed
        by_seed[seed] = float(row['validation_primary'])
    assert len(validation) == 3 * 28 and all(set(v) == SEEDS for v in validation.values())
    summary = json.loads((analysis / 'summary.json').read_bytes())
    for group, result in summary['carried_from_validation'].items():
        priority = sorted(result['means'], key=lambda a: ('adaptive' in a, 'scheduled' in a))
        for arm, expected in result['means'].items():
            close(expected, mean(mean(v.values()) for (g, a, _), v in validation.items() if (g, a) == (group, arm)))
        assert result['carried'] == next(a for a in priority
                                         if max(result['means'].values()) - result['means'][a] <= 1e-12)
    live = read(analysis, 'run-costs')
    sources = Counter(r['source'] for r in live if r['source'] in ('pilot', 'retained', 'restart'))
    assert dict(sources) == {'pilot': 168, 'retained': 145, 'restart': 807} and len(live) == 2240
    assert len({(r['task'], r['arm'], r['seed']) for r in live}) == 2240
    assert summary['complete_rows_checked'] == 203 and summary['fragments'] == 0
    assert sum(int(row['slurm_cpu_seconds']) for row in live if row['source'] == 'restart') <= summary['new_cpu_seconds']
    assert all(int(row['registered_seed_count']) == (20 if row['contrast'] == '2' else 5)
               for row in read(analysis, 'distance-view'))
    assert all(int(row['n']) == 20 for row in read(analysis, 'time-view'))
    checks = dict(contrast_intervals=len(compares), seed_differences=20*len(compares),
                  group_verdicts=len(groups), validation_cells=len(validation),
                  total_input_runs=len(live), source_counts=sources, complete_rows_checked=203)
    (output / 'verification.json').write_text(json.dumps(checks,indent=2,sort_keys=True)+'\n')
    print(json.dumps(checks,indent=2,sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.analysis, args.output)


if __name__ == '__main__':
    main()
