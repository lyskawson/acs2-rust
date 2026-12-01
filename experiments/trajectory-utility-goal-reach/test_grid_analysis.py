import csv
from fractions import Fraction
from importlib.util import find_spec
import json
from math import sqrt
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import analyze_grid as analysis
from reach_registration import HERE, digest, registered


def records(folder, name):
    with (folder / f'{name}.csv').open() as stream:
        return list(csv.DictReader(stream))


class Analysis(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(TemporaryDirectory()))
        self.seeds = range(42, 62)

    def test_primary_driver_distinguishes_floor_too_easy_and_joint_ceiling(self):
        points = [1000, 3000, 10000]
        scores = {
            'floor': ((.25, .28, .30), (.20, .23, .25)),
            'split_floor': ((.40, .45, .50), (.30, .35, .4001)),
            'easy': ((.64, .73, .85), (.51, .60, .73)),
            'ceiling': ((.40, .66, .995), (.50, .79, .994)),
            'ahead': ((.50, .62, .80), (.35, .52, .67)),
            'behind': ((.35, .50, .75), (.45, .60, .85)),
            'quiet': ((.45, .56, .991), (.45, .56, .989)),
        }
        ablation = self.output / 'per-goal-reward-ablation'
        (ablation / 'registered-analysis').mkdir(parents=True)
        (ablation / 'maze-names.json').write_text(json.dumps({task: task for task in scores}))
        labels = ablation / 'registered-analysis/labels.csv'
        labels.write_text('task,too_easy\n' + ''.join(f'{task},{task == "easy"}\n' for task in scores))
        floors = {task: {'registered_floor': Fraction(2, 5) if task in ('floor', 'split_floor') else Fraction(1, 10)}
                  for task in scores}
        configs = {task: {'targets': points} for task in scores}
        checkpoints = {}
        for task, arms in scores.items():
            for i, (arm, curve) in enumerate(zip(('left', 'right'), arms)):
                for seed in self.seeds:
                    noise = ((seed % 2) * 2 - 1) * (0.005 if task == 'quiet' else .0003) * (i + 1)
                    for point, score in zip(points, curve):
                        success = score + noise
                        checkpoints[task, arm, seed, point] = dict(registered_success=success,
                                                                   extended_success=min(1., success + .02))
        with (patch.object(analysis, 'ABLATION', ablation), patch.object(analysis, 'EASY_LABELS', digest(labels)),
              patch.object(analysis, 'test_references', return_value=floors)):
            summary = analysis.curves_and_primary(self.output, self.output, checkpoints, configs, ('left', 'right'),
                                                  self.seeds, [('left', 'right')])
        self.assertEqual([(r['measure'], r['A_plus'], r['A_minus'], r['n'], r['verdict']) for r in summary], [
            ('primary', 2, 2, 5, 'mixed'), ('final', 3, 1, 5, 'mixed')])
        rows = {(r['task'], r['measure']): r for r in records(self.output, 'primary-contrasts')}
        for task, label, expected in [('floor', 'floor', (False, False)), ('easy', 'too_easy', (False, True)),
                                      ('ceiling', 'ceiling', (True, False))]:
            for measure, counted in zip(('primary', 'final'), expected):
                row = rows[task, measure]
                self.assertEqual(row[label], 'True')
                self.assertEqual(row['counted'], str(counted))
        self.assertEqual(rows['quiet', 'final']['ceiling'], 'False')
        for measure in ('primary', 'final'):
            self.assertEqual(rows['split_floor', measure]['floor'], 'False')
            self.assertEqual(rows['split_floor', measure]['counted'], 'True')
        self.assertAlmostEqual(float(rows['ahead', 'primary']['mean']), mean([.15, .10, .13]))
        self.assertGreater(float(rows['ahead', 'primary']['se']), 0.)

    def test_prediction_output_distinguishes_all_three_verdicts_at_different_checkpoints(self):
        specs = {}
        values, dose = {}, {}
        for name in ('G1', 'G5', 'G2', 'G3', 'G6'):
            left, right = name + 'left', name + 'right'
            specs[name] = dict(contrast=(left, right), measure='F', checkpoints=[1000, 3000, 10000], bins=['1-2'])
            for point, effect in [(1000, .1), (3000, -.2), (10000, .001)]:
                dose[point, '1-2', left], dose[point, '1-2', right] = point / 50000, .15
                for seed in self.seeds:
                    values[point, '1-2', left, seed] = {'F': .5 + effect + (.02 if seed % 2 else -.02)}
                    values[point, '1-2', right, seed] = {'F': .5}
        specs['G4'] = dict(contrast=('a', 'b'))
        corr = {('maze', arm, seed): value for seed in self.seeds for arm, value in
                [('a', .25 if seed % 2 else .75), ('b', .9)]}
        counts = analysis.predictions(self.output, specs, values, dose, corr, {'maze': {}}, self.seeds)
        self.assertEqual(counts['G1'], dict(supported=1, contradicted=1, inconclusive=1, overall=None))
        g1 = [row for row in records(self.output, 'prediction-cells') if row['prediction'] == 'G1']
        self.assertEqual([r['verdict'] for r in g1], ['supported', 'contradicted', 'inconclusive'])
        self.assertEqual([float(r['left_realized_share']) for r in g1], [.02, .06, .2])
        self.assertEqual(counts['G4']['overall'], 'inconclusive')
        self.assertEqual(counts['G4']['supported'], 1)

    def test_g4_requires_five_supported_mazes(self):
        specs = {name: dict(contrast=('s1', 'unreached'), checkpoints=[], bins=[], measure='F')
                 for name in ('G1', 'G2', 'G3', 'G4', 'G5', 'G6')}
        configs = {f'maze{index}': {} for index in range(9)}
        for supported, verdict in ((4, 'inconclusive'), (5, 'supported')):
            with self.subTest(supported=supported):
                correlations = {}
                for number, task in enumerate(configs):
                    for seed in self.seeds:
                        correlations[task, 'unreached', seed] = .25
                        correlations[task, 's1', seed] = (.0 if number < supported else .25) + (
                            .125 if seed % 2 else -.125)
                counts = analysis.predictions(self.output, specs, {}, {}, correlations, configs, self.seeds)
                self.assertEqual(counts['G4'], dict(supported=supported, contradicted=0, inconclusive=9-supported,
                                                    overall=verdict))

    def test_g4_uses_final_checkpoint_average_ranks_and_total_writes_for_each_seed(self):
        goals = tuple(f'Goal {{ symbols: [Token(0), Token({offset})] }}' for offset in range(3))
        runs = [dict(task='maze', arm=arm, seed=seed, path=f'{arm}-{seed}', sha256='fixture')
                for arm in ('s1', 'unreached') for seed in self.seeds]
        configurations, truth, universes = ({'maze': {}} for _ in range(3))
        mean_distance = {'maze': {(0, offset): distance for offset, distance in enumerate((1, 2, 3))}}

        def rows(path, checksum):
            def measurement(point, totals):
                directions = dict.fromkeys(analysis.ROUTES, 0)
                histogram = dict.fromkeys(analysis.BINS_REACH, 0)
                test = dict.fromkeys(('success', 'mean_steps', 'mean_shortest_path', 'mean_steps_over_shortest'), .75)
                return dict(nominal_step=point, evaluation_blocks={'test': {}}, test_caps={
                    'registered': test, 'extended': test}, goal_reach=dict(requested_tu_share=.5, realized_tu_share=.2,
                    tu_fallbacks=0, forced_tu_fallbacks=0, realized_draws=directions, reward_carrying_updates=directions,
                    copy_first_reach={route: histogram for route in analysis.ROUTES[1:]},
                    value_updates_per_goal=[dict(goal=goal, updates=dict(original=total // 2, hindsight=1,
                        trajectory_utility=total-total//2-1)) for goal, total in zip(goals, totals)]))
            arm, seed = path.name.split('-')
            late = (5, 5, 2) if arm == 's1' and int(seed) % 2 == 0 else (3, 5, 4) if arm == 's1' else (2, 3, 7)
            return [measurement(3000, (2, 2, 2)), measurement(100000, late)]

        with patch.object(analysis, 'rows', side_effect=rows), patch.object(analysis, 'records_from_test', return_value={}):
            _, _, corr = analysis.read_measurements(self.output, self.output, runs, configurations, truth, mean_distance,
                                                    universes, ('s1', 'unreached'))
        self.assertEqual(len(corr), 40)
        self.assertAlmostEqual(corr['maze', 's1', 42], -sqrt(3) / 2)
        self.assertAlmostEqual(corr['maze', 's1', 43], .5)
        self.assertEqual(corr['maze', 'unreached', 42], 1.)
        self.assertTrue(all(int(row['checkpoint']) in (3000, 100000) for row in records(self.output, 'goal-value-updates')))

    def test_distance_view_weights_realized_share_by_pairs_in_each_bin(self):
        points = (1000, 3000)
        configs = {task: {'targets': points} for task in ('small_near', 'large_near')}
        arms = ('left', 'right')
        pair_stats, checkpoints = {}, {}
        for index, (task, sizes) in enumerate(zip(configs, ((1, 3), (3, 1)))):
            for point, shares in zip(points, ((.25, .75), (.375, .625))):
                for arm in (*arms, analysis.E1):
                    for seed in self.seeds:
                        key = task, arm, seed, point
                        pair_stats[key] = {
                            distance: dict(pairs=count, fallbacks=0, eligible=count, optimal=0, error=0.,
                                           absolute_error=0., overestimated=0,
                                           successes=int(arm == 'left' and seed % 2 == 0))
                            for distance, count in zip((1, 3), sizes)}
                        if arm != analysis.E1:
                            share = shares[index] if arm == 'left' else .125
                            checkpoints[key] = {'realized_tu_share': share + (.0625 if seed % 2 else -.0625)}
        _, dose = analysis.distance_view(self.output, pair_stats, checkpoints, configs, self.seeds, arms,
                                         [arms], [])
        expected = {(1000, '1-2'): .625, (1000, '3-4'): .375, (3000, '1-2'): .5625, (3000, '3-4'): .4375}
        self.assertEqual({key: dose[*key, 'left'] for key in expected}, expected)
        self.assertEqual({(int(row['checkpoint']), row['bin']): float(row['left_realized_share'])
                          for row in records(self.output, 'distance-contrasts') if row['measure'] == 'success'},
                         expected)

    def test_dose_tables_keep_seed_pairs_and_average_three_differences(self):
        data = {(arm, seed, point): share for arm, seed, point, share in (
            ('matched', 42, 3000, .375), ('reached', 42, 3000, .25),
            ('matched', 43, 3000, .25), ('reached', 43, 3000, .3125),
            ('matched', 44, 3000, .125), ('reached', 44, 3000, .3125),
            ('matched', 42, 10000, .25), ('reached', 42, 10000, .25),
            ('matched', 43, 10000, .28125), ('reached', 43, 10000, .25),
            ('matched', 44, 10000, .5), ('reached', 44, 10000, .25))}
        checkpoints = {('maze', *key): dict(realized_tu_share=value) for key, value in data.items()}
        costs = [dict(task='maze', arm=arm, process_cpu_seconds=2., utility_cpu_seconds=.4, extended_test_cpu_seconds=.6,
                      allocation_cpu_seconds=3, peak_rss_kib=120) for arm in ('matched', 'reached')]
        analysis.dose_and_cost(self.output, costs, checkpoints, {'maze': {'targets': [3000, 10000]}}, [42, 43, 44],
                               'matched', 'reached')
        per_seed = records(self.output, 'dose-match')
        self.assertEqual([(int(r['checkpoint']), int(r['seed']), float(r['difference'])) for r in per_seed],
                         [(3000, 42, .125), (3000, 43, -.0625), (3000, 44, -.1875),
                          (10000, 42, 0.), (10000, 43, .03125), (10000, 44, .25)])
        self.assertEqual([float(r['difference']) for r in records(self.output, 'dose-match-means')], [-.125 / 3, .09375])

    def test_analysis_driver_refuses_incomplete_identity(self):
        evidence = self.output / 'evidence'
        evidence.mkdir()
        (evidence / 'summary.json').write_text('{"references":359}')
        args = ['--runs', str(self.output), '--archives', str(self.output), '--evidence', str(evidence),
                '--output', str(self.output / 'analysis')]
        with self.assertRaisesRegex(ValueError, 'all archive identities must pass'):
            analysis.main(args)
        self.assertFalse((self.output / 'analysis').exists())

    @unittest.skipUnless(find_spec('matplotlib'), 'Matplotlib is required for figure generation')
    def test_figure_driver_reads_each_cited_data_table(self):
        import figures
        registered_arm = registered()[0]['arms'][0]['label']
        tables = self.output / 'analysis'
        tables.mkdir()
        (tables / 'checkpoint-means.csv').write_text(f'cap,arm,checkpoint\nregistered,{registered_arm},3000\nextended,{registered_arm},10000\n')
        (tables / 'distance-contrasts.csv').write_text('contrast,checkpoint\n1,3000\n6,10000\n')
        (tables / 'prediction-cells.csv').write_text('prediction,mean\nG4,-0.5\n')
        out = self.output / 'figures'
        with (patch.object(figures, 'maze_curves') as curves, patch.object(figures, 'distance') as distance,
              patch.object(figures, 'g4') as g4):
            figures.main(['--analysis', str(tables), '--output', str(out)])
        self.assertEqual([call.args[1][0]['checkpoint'] for call in curves.call_args_list], ['3000', '10000', '3000', '3000'])
        self.assertEqual([list(call.args[2]) for call in distance.call_args_list], [[1, 2, 3, 4, 5], [6, 7, 8]])
        self.assertEqual(distance.call_args.args[1][1]['checkpoint'], '10000')
        self.assertEqual(g4.call_args.args[1], [{'prediction': 'G4', 'mean': '-0.5'}])


if __name__ == '__main__':
    unittest.main()
