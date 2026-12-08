import argparse
from collections import defaultdict
import csv
from math import ceil
from pathlib import Path

from study import EPISODE, FULL, S1, VALUES

STYLE = {
    S1: ('S+1', '#545968', 'dashed'),
    FULL: ('Full step (6a)', '#11698e', 'solid'),
    VALUES: ('Values only', '#c4531b', 'solid'),
    EPISODE: ('Episode-goal ALP', '#167451', 'solid'),
}
GROUPS = {'no_aliasing': 'Without aliasing', 'aliasing': 'With aliasing'}


def plot_curves(path, filename, metric, ylabel, group):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    curves = defaultdict(lambda: defaultdict(list))
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['group'] == group:
                curves[row['maze']][row['arm']].append(row)
    if not curves:
        raise ValueError(f'no registered curves for {group}')
    columns = 3
    rows = ceil(len(curves) / columns)
    fig, grid = plt.subplots(rows, columns, squeeze=False, figsize=(11, 2.26*rows+0.9),
                             sharey=True, layout='constrained')
    axes = list(grid.flat)
    handles = []
    for axis, (maze, by_arm) in zip(axes, sorted(curves.items())):
        for arm, (name, color, linestyle) in STYLE.items():
            ordered = sorted(by_arm[arm], key=lambda row: int(row['nominal_step']))
            points = [int(row['nominal_step']) for row in ordered]
            y = [float(row['mean']) for row in ordered]
            handle, = axis.plot(points, y, label=name, color=color, linestyle=linestyle, lw=1.5)
            axis.fill_between(points, [float(row['ci_low']) for row in ordered],
                              [float(row['ci_high']) for row in ordered], color=color, linewidth=0, alpha=.12)
            if axis is axes[0]:
                handles.append(handle)
        axis.set(xscale='log', ylim=(0, 1.02), title=maze)
        axis.grid(axis='y', color='#dadee3', linewidth=.5)
        axis.tick_params(labelsize=8, length=3)
    for axis in axes[len(curves):]:
        axis.set_visible(False)
    fig.suptitle(f'{metric} · {GROUPS[group]}', fontsize=13)
    fig.supylabel(ylabel, fontsize=11)
    fig.supxlabel('Training steps', fontsize=11)
    fig.legend(handles=handles, loc='outside upper center', ncols=len(STYLE), frameon=False,
               fontsize=8, bbox_to_anchor=(.5, .99), bbox_transform=fig.transFigure)
    fig.savefig(filename, dpi=160, metadata={'Software': 'ACS2 registered analysis'})
    plt.close(fig)


def figures(analysis, output):
    output.mkdir(parents=True, exist_ok=False)
    for group in GROUPS:
        for source, output_name, title, ylabel in (
            ('curves-registered.csv', 'success', 'Test success at the registered cap', 'Success probability'),
            ('knowledge.csv', 'knowledge', 'Knowledge', 'Knowledge'),
        ):
            plot_curves(analysis / source, output / f'{output_name}-{group}.png', title, ylabel, group)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('analysis', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    figures(args.analysis, args.output)
