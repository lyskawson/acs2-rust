from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from finalize import csv_file
from registered_inputs import current_measurements
from registered_results import (EPISODE, FULL, PILOT_SEEDS, S1, SEEDS, VALUES,
                                cost_tables, distance_view, group_summary, interval, success_tables,
                                time_view, verify_decomposition)
from study import atomic_json, digest


class RegisteredAnalysis(unittest.TestCase):
    def test_costs_use_process_cpu_and_pool_both_sources_for_a_new_arm(self):
        configs = {'maze4': dict(group='no_aliasing', targets=[1000])}
        with TemporaryDirectory() as work:
            data = Path(work)
            paths = {}
            references = {}
            for seed, source, cpu in ((42, 'pilot', 12), (43, 'grid', 36)):
                path = data / str(seed)
                path.mkdir()
                output = path / 'rows.jsonl'
                output.write_text('{}\n')
                atomic_json(path / 'completion.json', dict(checkpoints=[1000], rows_sha256=digest(output)))
                atomic_json(path / 'process-resources.json', dict(cpu_seconds=cpu, elapsed_seconds=40,
                                                                 peak_rss_kib=100+seed))
                paths['maze4', VALUES, seed] = (path, 60, source)
                references['maze4', S1, seed] = dict(process_cpu_seconds=12, elapsed_seconds=None,
                                                      peak_rss_kib=10, allocation_cpu_seconds=28,
                                                      source='archive', utility_cpu_seconds=0,
                                                      extended_evaluation_cpu_seconds=None)
            with patch('registered_inputs.validate_row'):
                costs = {cell + (value['source'],): dict(value, utility_cpu_seconds=4,
                                                        extended_evaluation_cpu_seconds=1)
                         for cell, _, value in current_measurements(paths, {'measurement_commit': 'commit'},
                                                                    configs, {})}
            costs.update({cell + ('archive',): value for cell, value in references.items()})
            per_run, summary = cost_tables(costs, references, configs, {'maze4': 'Maze4'})
            csv_file(data / 'costs.csv', per_run)
            new_runs = [row for row in per_run if row['arm'] == VALUES]
            self.assertEqual([(r['source'], r['process_to_s1']) for r in new_runs], [('pilot', 1), ('grid', 3)])
            new_summary, = [row for row in summary if row['arm'] == VALUES]
            self.assertEqual((new_summary['n'], new_summary['median_process_to_s1'], new_summary['peak_rss_kib']),
                             (2, 2, 143))

    def test_primary_uses_equal_checkpoint_weights_and_final_uses_last_point(self):
        points = [1000, 10000, 30000]
        cfg = {'maze4': dict(group='no_aliasing', targets=points, cap=5)}
        scores = {}
        for arm, rate in ((FULL, 0.04), (VALUES, 0.02), (EPISODE, 0.03), (S1, 0.01)):
            for seed in SEEDS:
                for offset, point in enumerate(points, 1):
                    seed_effect = (seed - 42) * rate / 100
                    row = dict(registered=rate*offset + seed_effect, knowledge=0.1*offset,
                               registered_steps=4.0)
                    if arm in (VALUES, EPISODE) or (arm == FULL and seed in PILOT_SEEDS):
                        row.update(extended=rate * offset * 2 + seed_effect, extended_steps=20.0)
                    scores['maze4', arm, seed, point] = row
        labels = {'maze4': False}
        geom = {'maze4': dict(registered=0, extended=0, shortest=2.0)}
        tables, proof = success_tables(scores, cfg, {'maze4': 'Maze4'}, geom, labels,
                                       {('maze4', VALUES): [(10000, .031)]})
        self.assertEqual(proof['cells'], 40)
        self.assertLessEqual(proof['maximum_absolute_difference'], 1e-12)
        made = {(row['test_cap'], row['contrast'], row['measure']): row for row in tables['comparisons']}
        base, final = made['registered', 1, 'primary'], made['registered', 1, 'final']
        self.assertAlmostEqual(base['mean'], 0.0419)
        self.assertAlmostEqual(final['mean'], 0.0619)
        self.assertGreater(final['se'], 0)
        self.assertTrue(base['confounded_by_dose'])
        self.assertFalse(made['registered', 2, 'primary']['confounded_by_dose'])
        self.assertEqual({key[1] for key in made if key[0] == 'extended'}, {3})
        self.assertEqual(len([row for row in tables['curves-extended'] if row['arm'] == FULL and row['n'] == 5]), 3)
        self.assertAlmostEqual(tables['curves-registered'][0]['mean_steps_over_shortest'], 2.0)

    def test_decomposition_reports_float_residual_and_enforces_tolerance(self):
        cells = {('maze4', 'primary', 42): {FULL: .80, VALUES: .10, EPISODE: .30},
                 ('maze4', 'final', 42): {FULL: .85, VALUES: .40, EPISODE: .65}}
        proof = verify_decomposition(cells)
        expected = max(abs((v[FULL]-v[VALUES])-((v[FULL]-v[EPISODE])+(v[EPISODE]-v[VALUES])))
                       for v in cells.values())
        self.assertEqual(proof['maximum_absolute_difference'], expected)
        self.assertGreater(expected, 0)
        with self.assertRaisesRegex(ValueError, 'decomposition failed'):
            verify_decomposition(cells, tolerance=0)

    def test_t_intervals_and_grouping_with_unequal_maze_coverage(self):
        point = 10000
        configs = {'a': dict(group='aliasing', targets=[1000, point]),
                   'b': dict(group='aliasing', targets=[point])}
        data = {}
        for task, cfg in configs.items():
            for seed in SEEDS:
                for step in cfg['targets']:
                    for arm, value in ((FULL, 0.6), (VALUES, 0.25), (EPISODE, 0.55), (S1, 0.15)):
                        success = value + ((seed - 42)/100 if task == 'b' and arm == FULL else 0)
                        knowledge = value / (2 if task == 'a' else 4)
                        data[task, arm, seed, step] = dict(registered=success, knowledge=knowledge)
        view = {(r['nominal_step'], r['contrast'], r['measure']): r for r in time_view(data, configs, {})}
        self.assertAlmostEqual(view[1000, 1, 'success']['mean'], .35)
        self.assertAlmostEqual(view[point, 1, 'success']['mean'], .3975)
        self.assertAlmostEqual(view[point, 1, 'knowledge']['mean'], .13125)
        self.assertEqual(view[point, 1, 'success']['mazes'], 2)
        stats = interval([0, 1, 2, 3, 4])
        self.assertAlmostEqual(stats['ci_high'], 2 + 2.7764451051977987 / sqrt(2))
        tags = dict(group='aliasing', test_cap='registered', contrast=1, measure='primary',
                    counted=True, confounded_by_dose=False)
        mixed = list(group_summary([dict(tags, ci_low=.1, ci_high=.2), dict(tags, ci_low=-.3, ci_high=-.1)]))
        self.assertEqual((mixed[0]['reading'], mixed[0]['A_plus'], mixed[0]['A_minus']), ('counts', 1, 1))
        single = list(group_summary([dict(tags, ci_low=.1, ci_high=.2)]))
        self.assertEqual(single[0]['reading'], 'counts')

    def test_distance_view_weights_pairs_within_seed_and_checks_seed_counts(self):
        configs = {task: dict(group='aliasing', targets=[10000]) for task in ('a', 'b')}
        def counts(n, successes, optimal, error):
            return dict(pairs=n, fallbacks=0, eligible=n, optimal=optimal, error=error,
                        absolute_error=abs(error), overestimated=0, successes=successes)
        distance = {}
        for task, cfg in configs.items():
            for arm in (FULL, VALUES, EPISODE, S1):
                for seed in SEEDS if arm in (VALUES, EPISODE) else PILOT_SEEDS:
                    n = 1 if task == 'a' else 3
                    wins = n if arm == EPISODE and task == 'b' else 0
                    distance[task, arm, seed, 10000] = {2: counts(n, wins, wins, float(wins)),
                                                        7: counts(1, 0, 0, 0.0)}
        result = {(row['contrast'], row['distance_bin'], row['measure']): row
                  for row in distance_view(distance, configs, {})}
        self.assertEqual(result[3, '1-2', 'F']['mean'], .75)
        self.assertEqual(result[3, '1-2', 'value_error']['mean'], .75)
        self.assertEqual(result[3, '1-2', 'success']['n'], 20)
        self.assertEqual(result[1, '1-2', 'success']['n'], 5)
        self.assertEqual(result[4, '7+', 'success']['mean'], 0)
        self.assertIsNone(result[3, '3-4', 'success']['mean'])
