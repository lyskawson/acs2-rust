import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from reach_registration import registered

COLORS = ('#047d76', '#b95913', '#5975a4', '#333333', '#9555a6')
STYLES = ('-', '-', '--', ':', '-.')
LABELS = ('Unreached', 'Reached', 'Random goal', 'S+1', 'Unreached matched')
MEASURES = ('success', 'F', 'value_error')
DISTANCES = ('1-2', '3-4', '5-6', '7+')


def read(analysis, name):
    with (analysis / f'{name}.csv').open() as stream:
        return list(csv.DictReader(stream))


def save(output, fig, name):
    for extension in ('pdf', 'png'):
        fig.savefig(output / f'{name}.{extension}', dpi=150)
    plt.close(fig)


def maze_curves(output, data, field, title, ylabel, arms, tasks, name, bounded=False, zero=False):
    fig, panels = plt.subplots(3, 3, figsize=(11, 8.1), sharex=True, sharey=True)
    series = defaultdict(list)
    for row in data:
        series[row['task'], row['arm']].append((int(row['checkpoint']), float(row[field])))
    for axis, task in zip(panels.flat, tasks):
        for arm, color, line, label in zip(arms, COLORS, STYLES, LABELS):
            points = sorted(series[task, arm])
            axis.plot(*zip(*points), color=color, linestyle=line, label=label, linewidth=1.6)
        axis.set_title(task)
        axis.set_xscale('log')
        axis.grid(alpha=0.22)
        if bounded:
            axis.set_ylim(-0.015, 1.015)
        if zero:
            axis.axhline(0, color='0.4', linewidth=0.6)
    fig.suptitle(title, y=0.994)
    handles, labels = panels.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.955), ncol=5, frameon=False)
    fig.supxlabel('Environment steps')
    fig.supylabel(ylabel)
    fig.tight_layout(rect=(0.035, 0.03, 1, 0.895))
    save(output, fig, name)


def distance(output, data, ids, labels, name, seeds):
    fig, axes = plt.subplots(4, 3, sharex=True, figsize=(13.8, 11))
    for i, group in enumerate(DISTANCES):
        for j, measure in enumerate(MEASURES):
            axis = axes[i][j]
            for contrast, color, label in zip(ids, COLORS, labels):
                visible = [row for row in data if row['bin'] == group and row['measure'] == measure
                           and int(row['contrast']) == contrast and row['mean']]
                visible.sort(key=lambda row: int(row['checkpoint']))
                x = [int(row['checkpoint']) for row in visible]
                y, low, high = ([float(row[key]) for row in visible] for key in ('mean', 'ci_low', 'ci_high'))
                axis.plot(x, y, label=label, color=color, linewidth=1.3)
                axis.fill_between(x, low, high, color=color, alpha=0.09)
            axis.grid(alpha=0.2)
            axis.axhline(0, color='0.4', linewidth=0.8)
            axis.set_xscale('log')
            if i == 0:
                axis.set_title(('Success', 'F among non-fallback decisions', 'Signed error vs. chosen-action Q*')[j])
            if j == 0:
                axis.set_ylabel('Distance ' + group)
    fig.suptitle(f'Paired differences by shortest-path distance · seeds {seeds}', y=0.994)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, bbox_to_anchor=(0.5, 0.965), loc='upper center', ncol=len(labels), frameon=False)
    fig.supxlabel('Environment steps · 95% marginal confidence bands · Woods14 alone at 4M')
    fig.tight_layout(rect=(0.022, 0.03, 1, 0.924))
    save(output, fig, name)


def g4(output, data):
    fig, axis = plt.subplots(figsize=(8, 4.6))
    records = [row for row in data if row['prediction'] == 'G4']
    for index, row in enumerate(records):
        if row['mean']:
            mid, lo, hi = (float(row[name]) for name in ('mean', 'ci_low', 'ci_high'))
            axis.errorbar(mid, index, xerr=[[mid-lo], [hi-mid]], fmt='o', color=COLORS[0], capsize=3)
        else:
            axis.text(0, index, 'Undefined', ha='center', va='center')
    axis.set_yticks(range(len(records)), [row['task'] for row in records])
    axis.invert_yaxis()
    axis.axvline(0, color='0.45', linewidth=0.8)
    axis.grid(axis='x', alpha=0.25)
    axis.set_xlabel('Difference in Spearman’s ρ (S+1 − unreached), with paired 95% intervals')
    axis.set_title('Value writes and goal distance at 100k')
    fig.tight_layout()
    save(output, fig, 'rank-correlation')


def render(analysis, output):
    plan, _, configs = registered()
    arm_labels = [arm['label'] for arm in plan['arms']]
    curves = read(analysis, 'checkpoint-means')
    registered_rows = [row for row in curves if row['cap'] == 'registered']
    output.mkdir(exist_ok=False)
    maze_curves(output, registered_rows, 'registered_success', 'Registered-cap success by maze',
                'Success probability', arm_labels, configs, 'success-registered', bounded=True)
    maze_curves(output, [row for row in curves if row['cap'] == 'extended'], 'extended_success',
                'Success by maze at the 100-step cap', 'Success probability',
                arm_labels, configs, 'success-100', bounded=True)
    maze_curves(output, registered_rows, 'realized_tu_share', 'Realized TU share by maze',
                'Share of all replay draws', arm_labels, configs, 'realized-dose')
    maze_curves(output, registered_rows, 'reward_carrying_updates_trajectory_utility',
                'Reward-carrying value writes on the TU route', 'Cumulative value writes',
                arm_labels, configs, 'reward-carrying-tu')
    contrasts = read(analysis, 'distance-contrasts')
    distance(output, contrasts, range(1, 6), ('Unreached − reached', 'Unreached − S+1', 'Reached − S+1',
                                      'Matched − reached', 'Unreached − matched'), 'distance-contrasts', '42–61')
    distance(output, contrasts, range(6, 9), ('Unreached − E+1', 'Reached − E+1', 'Matched − E+1'),
             'distance-e-plus-one', '42–46')
    g4(output, read(analysis, 'prediction-cells'))
    print(f'Wrote {len(list(output.glob("*.pdf")))} figures in PDF and PNG')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    render(args.analysis, args.output)


if __name__ == '__main__':
    main()
