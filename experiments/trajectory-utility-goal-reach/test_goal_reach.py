from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forecast import account, dose_match, forecast
from reach_registration import (
    AMENDMENT, BINS, MATCHED, RANDOM, ROUTES, S1, configuration, digest, label, pilot_runs, read, registered,
)
from validate_reach import arm_for, check_cumulative, validate_row


class GoalReachRegistration(unittest.TestCase):
    def test_registration_rejects_one_ulp_away_from_the_calibrated_probability(self):
        amendment = read(AMENDMENT)
        maze = amendment['dose_control']['mazes']['maze4']
        exact = 1 - maze['reached_share'] / maze['unreached_share']
        self.assertEqual(maze['q_m'], exact)
        self.assertEqual(registered()[0]['dose_control']['mazes']['maze4']['q_m'], exact)
        for direction in (0, 1):
            with self.subTest(direction=direction):
                maze['q_m'] = math.nextafter(exact, direction)
                self.assertNotEqual(maze['q_m'], exact)
                self.assertTrue(0 < maze['q_m'] < 1)
                with patch('reach_registration.read',
                           side_effect=lambda path: amendment if path == AMENDMENT else read(path)):
                    with self.assertRaisesRegex(ValueError, 'unregistered dose fallback probability: maze4'):
                        registered()

    def test_pilot_registers_every_arm_for_every_maze_and_only_seed_42(self):
        plan, _, configs = registered()
        runs = pilot_runs()
        cells = {(run['task'], run['arm']['label']) for run in runs}
        self.assertEqual(cells, {(task, arm['label']) for task in configs for arm in plan['arms']})
        self.assertEqual({run['seed'] for run in runs}, {42})
        self.assertEqual(sum(run['limit_seconds'] for run in runs), plan['pilot']['reservation_seconds'])
        for run in runs:
            cfg = configuration(run)
            self.assertEqual(cfg['targets'], configs[run['task']]['targets'])
            self.assertEqual(cfg['second_test_cap'], 100)
            self.assertTrue(cfg['per_start_diagnostics'])
            self.assertEqual(arm_for(cfg['row_arm'])[0], run['arm']['agent'])
            if run['arm']['agent'] == MATCHED:
                q = plan['dose_control']['mazes'][run['task']]['q_m']
                self.assertEqual(cfg['trajectory_utility']['dose_fallback_probability'], q)
                for invalid in (-0.1, 1.0, float('nan'), q / 2):
                    utility = dict(cfg['trajectory_utility'], dose_fallback_probability=invalid)
                    with self.assertRaisesRegex(ValueError, 'invalid goal-reach run parameters'):
                        validate_row({'task': run['task']}, dict(cfg, trajectory_utility=utility),
                                     MATCHED, 42, 'commit', 100000)
        for invalid in (RANDOM, RANDOM + '_p1of2', S1, RANDOM + '_reached_p0of1'):
            with self.assertRaises(ValueError):
                arm_for(invalid)

    def test_forecast_retains_seed_variation_and_reserves_only_unrun_seeds(self):
        plan, _, configs = registered()
        runs = pilot_runs()
        reference = RANDOM + '_p3of4'
        archive = [
            dict(task=task, arm=arm, seed=seed, process_cpu_seconds=base + 2 * (seed - 42),
                 slurm_cpu_seconds=base + 10 + 2 * (seed - 42))
            for task in configs for arm, base in ((reference, 100), (S1, 80)) for seed in plan['seeds']
        ]
        measured = {
            (run['task'], run['arm']['label']): dict(process_cpu_seconds=120, allocation_cpu_seconds=150)
            for run in runs
        }
        estimates, limits, summary = forecast(archive, measured, plan, pilot_spent=5610)
        task = next(iter(configs))
        control = next(arm['label'] for arm in plan['arms'] if arm['archive_identity'] == S1)
        zero = [row for row in estimates if row['task'] == task and row['arm'] == control]
        self.assertEqual(len(estimates), 900)
        self.assertEqual(zero[0]['allocation_cpu_seconds'], 150)
        self.assertEqual(zero[0]['allocation_state'], 'measured')
        self.assertEqual(zero[-1]['process_cpu_seconds'], 177)
        self.assertEqual(zero[-1]['allocation_cpu_seconds'], 192)
        limit = next(row for row in limits if row['task'] == task and row['arm'] == control)
        self.assertEqual(limit['time_limit_seconds'], 480)
        self.assertEqual(limit['reservation_seconds'], 19 * 480)
        self.assertEqual(summary['minimum_authorization_bound_seconds'],
                         5610 + sum(row['reservation_seconds'] for row in limits))
        matched = label(MATCHED, '3/4')
        baseline = next(row for row in estimates if row['task'] == task and row['arm'] == matched and row['seed'] == 61)
        measured[task, matched]['process_cpu_seconds'] = 180
        amended, _, _ = forecast(archive, measured, plan, pilot_spent=5610)
        changed = next(row for row in amended if row['task'] == task and row['arm'] == matched and row['seed'] == 61)
        self.assertGreater(changed['process_cpu_seconds'], baseline['process_cpu_seconds'])
        self.assertEqual([row for row in estimates if row['arm'] != matched],
                         [row for row in amended if row['arm'] != matched])

    def test_matched_uses_archived_random_goal_and_rounds_the_limit_up(self):
        plan, _, configs = registered()
        reference = label(RANDOM, '3/4')
        other = label(RANDOM + '_unreached', '3/4')
        archive = [
            dict(task=task, arm=arm, seed=seed, process_cpu_seconds=base + 2 * (seed - 42),
                 slurm_cpu_seconds=base + 10 + 2 * (seed - 42))
            for task in configs for arm, base in ((reference, 100), (S1, 80), (other, 60))
            for seed in plan['seeds']
        ]
        measured = {(run['task'], run['arm']['label']):
                    dict(process_cpu_seconds=100, allocation_cpu_seconds=149) for run in pilot_runs()}
        estimates, limits, _ = forecast(archive, measured, plan, pilot_spent=4642)
        matched = label(MATCHED, '3/4')
        limit = next(row for row in limits if row['task'] == 'maze4' and row['arm'] == matched)
        self.assertEqual(limit['historical_arm'], reference)
        self.assertEqual(limit['wall_basis_seconds'], 149)
        minutes = (149 * 1.80 + 120) / 60
        self.assertEqual(round(minutes), 6)
        self.assertEqual(limit['time_limit_seconds'], 420)
        last = next(row for row in estimates if (row['task'], row['arm'], row['seed']) ==
                    ('maze4', matched, 61))
        self.assertEqual(last['process_cpu_seconds'], 138)
        self.assertEqual(last['allocation_cpu_seconds'], 148)

    def test_accounting_rejects_an_allocation_one_second_past_its_limit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for child in ('submissions', 'assignments'):
                (root / child).mkdir()
            run = pilot_runs()[0]
            limit = run['limit_seconds']
            (root / 'submissions/build.json').write_text(json.dumps(dict(
                array_id=100, assignment=dict(amendment_sha256=digest(AMENDMENT), limit_seconds=60))))
            (root / 'submissions/array.json').write_text(json.dumps(dict(array_id=101)))
            (root / 'assignments/array.json').write_text(json.dumps(dict(limit_seconds=limit, runs=[run])))
            ledger = root / 'accounting.psv'
            header = 'JobID|JobIDRaw|CPUTimeRAW|State|ExitCode|AllocCPUS|Partition\n'
            build = '100|100|55|COMPLETED|0:0|1|lem-cpu-normal\n'
            allocation = '101_0|101|{}|COMPLETED|0:0|1|lem-cpu-normal\n'
            ledger.write_text(header + build + allocation.format(limit))
            self.assertEqual(account(root, [run])[3], 55 + limit)
            ledger.write_text(header + build + allocation.format(limit + 1))
            with self.assertRaisesRegex(ValueError, 'pilot allocation failed or exceeded its limit: 101_0'):
                account(root, [run])

    def test_dose_match_checks_every_checkpoint_from_10k(self):
        plan, _, _ = registered()
        matched = label(MATCHED, '3/4')
        reached = label(RANDOM + '_reached', '3/4')
        shares = {}
        for task, maze in plan['mazes'].items():
            shares[task, matched] = {point: 0.24 for point in maze['checkpoints']}
            shares[task, reached] = {point: 0.24 for point in maze['checkpoints']}
        shares['woods14', matched][1000] += 0.08
        shares['woods14', matched][10000] -= 0.04
        differences = dose_match(shares, plan)
        misses = [(row['task'], row['checkpoint']) for row in differences
                  if row['acceptance_checked'] and not row['within_tolerance']]
        self.assertEqual(misses, [('woods14', 10000)])
        self.assertEqual(len(differences), 73)

    def test_cumulative_check_keeps_goal_identity_and_route_counts(self):
        old = [{'goal': 'one', 'updates': {'hindsight': 2, 'original': 1}}]
        check_cumulative([{'goal': 'one', 'updates': {'hindsight': 3, 'original': 1}}], old)
        with self.assertRaises(ValueError):
            check_cumulative([{'goal': 'one', 'updates': {'hindsight': 1, 'original': 5}}], old)
        with self.assertRaises(ValueError):
            check_cumulative([{'goal': 'two', 'updates': {'hindsight': 5, 'original': 5}}], old)


class GoalReachRowValidation(unittest.TestCase):
    def row_and_run(self, reach, matched=False):
        agent = MATCHED if matched else RANDOM + '_' + reach
        run = next(run for run in pilot_runs() if run['task'] == 'maze4'
                   and run['arm']['agent'] == agent)
        config = configuration(run)
        q = config['trajectory_utility'].get('dose_fallback_probability')
        draws = dict(zip(ROUTES, (9, 3, 6)))
        writes = dict(zip(ROUTES, (21, 8, 13)))
        histogram = dict.fromkeys(BINS, 0)
        goals = config['registration']['walkable_cells']
        counters = dict(
            reach_filter=reach, tu_share=0.75, requested_tu_share=0.5, realized_tu_share=1 / 3,
            tu_fallbacks=4, forced_tu_fallbacks=3 if matched else 0,
            realized_draws=draws, reward_carrying_updates=dict.fromkeys(ROUTES, 0),
            value_updates_per_goal=[dict(goal=str(i), updates=deepcopy(
                writes if i == 0 else dict.fromkeys(ROUTES, 0))) for i in range(goals)],
            copy_first_reach=dict(hindsight=dict(histogram, **{'3-4': 3}),
                                  trajectory_utility=dict(histogram, **{'2' if reach == 'reached'
                                                                        else 'unreached': 6})))
        parameters = dict(reach_filter=reach, tu_share=0.75,
                          route_probabilities=dict(zip(ROUTES, (1 / 3, 1 / 6, 0.5))))
        if matched:
            parameters.update(dose_fallback_probability=q, dose_fallback_stream=14)
        row = dict(task='maze4', agent=agent, replay_updates=18, goal_reach=counters, test_caps={},
                   replay_diagnostics=dict(original=9, strategies=dict(future=3, trajectory_utility=6),
                                           per_goal_rewards=dict(reward_updates=dict(original=21, relabeled=21))),
                   evaluation_blocks={'test': {'starts': [{'goal': '0'}]}},
                   agent_parameters=dict(trajectory_utility=parameters),
                   trajectory_utility=dict(diagnostics=dict(tu_fallbacks=4, reward_updates=writes,
                       assignments=5, assignments_reached_in_trajectory=5 if reach == 'reached' else 0)))
        return row, config, agent

    def test_rejects_manipulated_lookahead_reward_and_fallback_counters(self):
        def replace_tu_bin(counters, source, target):
            tu = counters['copy_first_reach']['trajectory_utility']
            tu[source] -= 1
            tu[target] += 1

        cases = (
            ('reward in unreached', 'unreached', False, 'copy reach or reward',
             lambda c: c['reward_carrying_updates'].update(trajectory_utility=1)),
            ('reward in matched', 'unreached', True, 'copy reach or reward',
             lambda c: c['reward_carrying_updates'].update(trajectory_utility=1)),
            ('reached copy in unreached', 'unreached', False, 'copy reach or reward',
             lambda c: replace_tu_bin(c, 'unreached', '2')),
            ('unreached copy in reached', 'reached', False, 'copy reach or reward',
             lambda c: replace_tu_bin(c, '2', 'unreached')),
            ('histogram total', 'unreached', False, 'copy lookahead does not reconcile',
             lambda c: c['copy_first_reach']['trajectory_utility'].update(unreached=7)),
            ('forced outside matched', 'unreached', False, 'realized replay routes',
             lambda c: c.update(forced_tu_fallbacks=1)),
            ('forced exceeds fallbacks', 'unreached', True, 'realized replay routes',
             lambda c: c.update(forced_tu_fallbacks=5)),
        )
        for name, reach, matched, error, mutate in cases:
            with self.subTest(name=name), patch('validate_reach.validate_test_caps'), \
                    patch('validate_reach.validate_measures'):
                row, config, agent = self.row_and_run(reach, matched)
                validate_row(row, config, agent, 42, 'commit', 1000)
                mutate(row['goal_reach'])
                with self.assertRaisesRegex(ValueError, error):
                    validate_row(row, config, agent, 42, 'commit', 1000)


if __name__ == '__main__':
    unittest.main()
