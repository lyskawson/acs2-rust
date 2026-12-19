import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from registered_inputs import (ADAPTIVE, CONFIGS, FIXED, HALF, NAMES, PHASE_8,
                               QUARTER, S1, SCHEDULED, csv_rows)

ORDER = (S1, HALF, QUARTER, PHASE_8, SCHEDULED, ADAPTIVE)
LABELS = {S1: 'S+1', QUARTER: 'Stałe λ = ¼', HALF: 'Stałe λ = ½', PHASE_8: 'Sukces treningu',
          SCHEDULED: 'Harmonogram', ADAPTIVE: 'Reguła zachłanna'}
COLORS = {S1: '#555b65', QUARTER: '#7571b4', HALF: '#336399', PHASE_8: '#925469',
          SCHEDULED: '#bd601f', ADAPTIVE: '#067e70'}
MAZES = sorted(CONFIGS, key=lambda task: (CONFIGS[task]['group'] == 'aliasing', NAMES[task]))


def axes_grid():
    fig, axes = plt.subplots(7, 4, figsize=(12.1, 13), sharey=True)
    for task, ax in zip(MAZES, axes.flat, strict=True):
        ax.set_title(f"{NAMES[task]} · L = {CONFIGS[task]['cap']}", fontsize=9, loc='left')
        ax.set_xscale('log')
        ax.set_ylim(-.025, 1.025)
        ax.set_yticks([0, .5, 1])
        ax.grid(axis='y', color='#e5e7eb', lw=.6)
        ax.spines[['right', 'top']].set_visible(False)
        ax.tick_params(labelsize=7)
        if CONFIGS[task]['group'] == 'aliasing':
            ax.set_facecolor('#f6f7fa')
        ax.label_outer()
    return fig, axes.flat


def emit(fig, output, name, title, note, abscissa, ordinate, handles):
    fig.suptitle(title, x=.065, y=.985, ha='left', fontsize=16)
    fig.text(.065, .958, note, ha='left', fontsize=9)
    fig.legend(handles=list(handles.values()), ncol=len(handles), loc='lower center',
               bbox_to_anchor=(.5, .012), frameon=False, fontsize=9)
    fig.supxlabel(abscissa, y=.05, fontsize=10)
    fig.supylabel(ordinate, x=.01, fontsize=10)
    fig.tight_layout(rect=(0.045, .06, .995, .942))
    fig.savefig(output / f'{name}.png', dpi=200)
    fig.savefig(output / f'{name}.pdf', metadata={'CreationDate': datetime(2026, 12, 17, tzinfo=timezone.utc)})
    plt.close(fig)


def lambda_paths(analysis, output):
    values = defaultdict(list)
    for row in csv_rows(analysis / 'counters.csv'):
        if row['grid'] == 'training':
            values[row['task'], row['arm'], int(row['nominal_step'])].append(float(row['share.nominal_interval.mean_lambda']))
    fig, axes = axes_grid()
    handles = {}
    for task, ax in zip(MAZES, axes, strict=True):
        points = CONFIGS[task]['targets']
        for arm in (SCHEDULED, ADAPTIVE):
            samples = [values[task, arm, point] for point in points]
            if any(len(sample) != 20 for sample in samples):
                raise ValueError(f'lambda figure has incomplete cells: {task} {arm}')
            handles[arm], = ax.plot(points, [mean(sample) for sample in samples], lw=1.6,
                                    color=COLORS[arm], label=LABELS[arm], ls='--' if arm == SCHEDULED else '-')
            if arm == ADAPTIVE:
                ax.fill_between(points, list(map(min, samples)), list(map(max, samples)), color=COLORS[arm], alpha=.13)
        fixed = FIXED[CONFIGS[task]['group']]
        handles[fixed] = ax.axhline(.5 if fixed == HALF else .25, color=COLORS[fixed], ls=':', lw=1, label=LABELS[fixed])
    emit(fig, output, 'lambda', 'Żądany udział kopii TU w czasie',
         'Średnie z 20 ziaren, pasmo min–maks reguły. Szare pola oznaczają aliasing.',
         'Kroki treningu', 'Średnia żądana λ w przedziale', handles)


def probe_paths(analysis, output, grid):
    values = {(row['task'], int(row['nominal_step'])): row for row in csv_rows(analysis / 'probe-view.csv')
              if row['grid'] == grid}
    fig, axes = axes_grid()
    handles = {}
    for task, ax in zip(MAZES, axes, strict=True):
        points = CONFIGS[task]['targets']
        for field, label, color, style in [('probe_s', 'Sygnał sondy s', '#067e70', '-'),
                                           ('training_block_success', 'Sukces na bloku treningowym', '#336399', '--')]:
            handles[field], = ax.plot(points, [float(values[task, point][field]) for point in points],
                                      color=color, label=label, ls=style, lw=1.5)
    abscissa = 'Trening i sonda · interakcje' if grid == 'total' else 'Kroki treningu'
    emit(fig, output, f'probe-{grid}', 'Sygnał oceny zachłannej w czasie',
         'Średnie z 20 ziaren dla reguły zachłannej. Szare pola oznaczają aliasing.',
         abscissa, 'Prawdopodobieństwo sukcesu', handles)


def success_curves(analysis, output, grid):
    values = {(row['task'], row['arm'], int(row['nominal_step'])): float(row['success'])
              for row in csv_rows(analysis / 'curves.csv') if row['grid'] == grid and row['test_cap'] == 'registered'}
    fig, axes = axes_grid()
    handles = {}
    for task, ax in zip(MAZES, axes, strict=True):
        points = CONFIGS[task]['targets']
        for arm in ORDER:
            if arm in (HALF, QUARTER) and arm != FIXED[CONFIGS[task]['group']]:
                continue
            style = '-' if arm == ADAPTIVE else '--' if arm in (SCHEDULED, PHASE_8) else ':'
            handles[arm], = ax.plot(points, [values[task, arm, point] for point in points],
                                    label=LABELS[arm], color=COLORS[arm], ls=style, lw=1.45)
    abscissa = 'Interakcje liczone do budżetu' if grid == 'total' else 'Kroki treningu'
    emit(fig, output, f'success-{grid}', 'Sukces testowy przy limicie z rejestracji',
         'Średnie z 20 ziaren. Szare pola oznaczają aliasing.',
         abscissa, 'Sukces testowy', {arm: handles[arm] for arm in ORDER})


def main():
    parser = argparse.ArgumentParser()
    for name in ('analysis', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    lambda_paths(args.analysis, args.output)
    for grid in ('total', 'training'):
        probe_paths(args.analysis, args.output, grid)
        success_curves(args.analysis, args.output, grid)


if __name__ == '__main__':
    main()
