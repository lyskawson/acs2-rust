import unittest

from forecast import dose_match, forecast
from reach_registration import MATCHED, RANDOM, S1, configuration, label, pilot_runs, registered
from validate_reach import arm_for, check_cumulative, validate_row


class GoalReachRegistration(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
