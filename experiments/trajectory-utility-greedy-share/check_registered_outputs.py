import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from registered_inputs import csv_rows
from registered_results import analyze, interval
from study import digest, read


def key(row):
    return tuple(row[name] for name in ('task', 'grid', 'test_cap', 'contrast', 'measure'))


def verify_comparisons(analysis):
    groups = defaultdict(list)
    for row in csv_rows(analysis / 'paired-differences.csv'):
        groups[key(row)].append((int(row['seed']), float(row['difference'])))
    observed = set()
    for row in csv_rows(analysis / 'comparisons.csv'):
        index = key(row)
        seeds = sorted(groups[index])
        if [seed for seed, _ in seeds] != list(range(42, 62)) or index in observed:
            raise ValueError(f'wrong seed coverage in {index}')
        expected = interval([value for _, value in seeds])
        if any(float(row[field]) != value for field, value in expected.items()):
            raise ValueError(f'paired statistics differ: {index}')
        observed.add(index)
        if row['contrast'] == '3' and row['test_cap'] == 'registered':
            alternate = 'training' if row['grid'] == 'total' else 'total'
            equivalent = index[0], alternate, *index[2:]
            if sorted(groups[equivalent]) != seeds:
                raise ValueError(f'contrast 3 differs between clocks: {index}')
    if observed != groups.keys():
        raise ValueError('missing contrasts')


def check(analysis, runs, archives):
    expected = read(analysis / 'table-checksums.json')
    if set(expected) != {file.name for file in analysis.iterdir() if file.name != 'table-checksums.json'}:
        raise ValueError('registered table inventory differs')
    if any(digest(analysis / name) != checksum for name, checksum in expected.items()):
        raise ValueError('registered table checksum differs')
    verify_comparisons(analysis)
    with TemporaryDirectory(prefix='greedy-reproduce-') as scratch:
        new = Path(scratch) / 'registered'
        analyze(runs, archives, new)
        if read(new / 'table-checksums.json') != expected:
            raise ValueError('registered tables did not regenerate byte for byte')
    print(f'{len(expected)} registered files reproduced byte for byte', flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ('analysis', 'runs', 'archives'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    check(args.analysis, args.runs, args.archives)


if __name__ == '__main__':
    main()
