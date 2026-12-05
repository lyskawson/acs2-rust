"""Figures from the finished registered stage-two tables."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from registered_results import (ADAPTIVE, CONFIGS, HALF, NAMES, PROPORTIONS, QUARTER,
                                RANDOM, S1, SCHEDULED, csv_rows)

ORDER = (S1, QUARTER, HALF, RANDOM + '_p3of4', RANDOM + '_p1of1', SCHEDULED, ADAPTIVE)
LABELS = {S1: 'S+1', QUARTER: 'λ = 1/4', HALF: 'λ = 1/2', RANDOM + '_p3of4': 'λ = 3/4',
          RANDOM + '_p1of1': 'λ = 1', SCHEDULED: 'Harmonogram', ADAPTIVE: 'Adaptacyjny'}
COLORS = {S1: '#555b65', QUARTER: '#7571b4', HALF: '#336399', RANDOM + '_p3of4': '#9b694c',
          RANDOM + '_p1of1': '#818644', SCHEDULED: '#bd601f', ADAPTIVE: '#067e70'}
MAZES = sorted(CONFIGS, key=lambda task:(CONFIGS[task]['group'] == 'aliasing', NAMES[task]))


def axes_grid():
    fig, axes = plt.subplots(7, 4, figsize=(12.1, 13), sharey=True)
    for task, ax in zip(MAZES, axes.flat):
        group = CONFIGS[task]['group']
        cap = CONFIGS[task]['cap']
        ax.set_title(f'{NAMES[task]} · {cap} kroków', fontsize=9, loc='left')
        ax.set_xscale('log')
        ax.set_ylim(-.025, 1.025)
        ax.set_yticks([0, .5, 1])
        ax.grid(axis='y', color='#e5e7eb', lw=.6)
        ax.spines[['right','top']].set_visible(False)
        ax.tick_params(labelsize=7)
        if group == 'aliasing':
            ax.set_facecolor('#f6f7fa')
        ax.label_outer()
    return fig, axes


def emit(fig, name, title, note, handles, output):
    fig.suptitle(title, x=.065, y=.985, ha='left', fontsize=16)
    fig.text(.065, .958, note, ha='left', fontsize=9)
    fig.legend(handles=list(handles.values()), ncol=len(handles), loc='lower center',
               bbox_to_anchor=(.5, .012), frameon=False, fontsize=9)
    fig.supxlabel('Kroki środowiska', y=.05, fontsize=10)
    fig.tight_layout(rect=(0.045,.06,.995,.942))
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'{name}.{extension}', dpi=220)
    plt.close(fig)


def lambda_paths(analysis, output):
    values = defaultdict(list)
    for row in csv_rows(analysis / 'counters.csv'):
        if row['arm'] in (ADAPTIVE, SCHEDULED):
            values[row['task'], row['arm'], int(row['nominal_step'])].append(float(row['share.nominal_interval.mean_lambda']))
    fig, axes = axes_grid()
    handles = {}
    for task, ax in zip(MAZES, axes.flat):
        points = CONFIGS[task]['targets']
        for arm in (SCHEDULED, ADAPTIVE):
            samples = [values[task, arm, point] for point in points]
            handles[arm], = ax.plot(points, [mean(trials) for trials in samples], lw=1.6,
                                    color=COLORS[arm], label=LABELS[arm], ls='--' if arm == SCHEDULED else '-')
            if arm == ADAPTIVE:
                ax.fill_between(points, list(map(min, samples)), list(map(max, samples)), color=COLORS[arm], alpha=.13)
        fixed = HALF if CONFIGS[task]['group'] == 'no_aliasing' else QUARTER
        handles[fixed] = ax.axhline(.5 if fixed == HALF else .25, color=COLORS[fixed], ls=':', lw=1, label=LABELS[fixed])
    fig.supylabel('Średnia żądana λ w przedziale', x=.01, fontsize=10)
    emit(fig, 'lambda', 'Żądany udział kopii TU w czasie',
         'Średnie z 20 ziaren, pasmo min–maks dla ramienia adaptacyjnego. Szare pola oznaczają aliasing.', handles, output)


def success_curves(analysis, archives, output):
    values = {}
    for row in csv_rows(analysis / 'curves-registered.csv'):
        values[row['task'], row['arm'], int(row['nominal_step'])] = float(row['success'])
    extra = defaultdict(list)
    for row in csv_rows(archives / PROPORTIONS / 'individual-checkpoints.csv',
                        '1cf5d41fcf83b77a576e5227f69987e3cd771ddc764a108c0255b8804453f0c1'):
        cell = row['task'], row['arm'], int(row['nominal_step'])
        if row['test_cap'] == 'registered' and row['arm'] in ORDER[1:5] and cell not in values:
            extra[cell].append(float(row['success']))
    if any(len(seeds) != 20 for seeds in extra.values()):
        raise ValueError('incomplete archived reference curves')
    values.update((cell,mean(seeds)) for cell,seeds in extra.items())
    fig, axes = axes_grid()
    handles = {}
    for task, ax in zip(MAZES, axes.flat):
        points = CONFIGS[task]['targets']
        for arm in ORDER:
            success = [values[task, arm, point] for point in points]
            handles[arm], = ax.plot(points, success, label=LABELS[arm], color=COLORS[arm],
                                    ls='-' if arm in (ADAPTIVE, SCHEDULED) else ':',
                                    lw=1.55 if arm in (ADAPTIVE, SCHEDULED) else 1, alpha=1 if arm in (ADAPTIVE, SCHEDULED) else .83)
    fig.supylabel('Sukces testowy', x=.01, fontsize=10)
    emit(fig, 'success', 'Sukces testowy przy limicie z rejestracji',
         'Średnie z 20 ziaren. Stałe udziały i S+1 pochodzą z archiwów. Szare pola oznaczają aliasing.', handles, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('analysis', 'archives', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    lambda_paths(args.analysis, args.output)
    success_curves(args.analysis, args.archives, args.output)


if __name__ == '__main__':
    main()
