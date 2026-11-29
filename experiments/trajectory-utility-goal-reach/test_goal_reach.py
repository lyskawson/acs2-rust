import unittest

from forecast import forecast
from reach_registration import RANDOM, S1, configuration, pilot_runs, registered
from validate_reach import arm_for, check_cumulative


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
        self.assertEqual(len(estimates), 720)
        self.assertEqual(zero[0]['allocation_cpu_seconds'], 150)
        self.assertEqual(zero[0]['allocation_state'], 'measured')
        self.assertEqual(zero[-1]['process_cpu_seconds'], 177)
        self.assertEqual(zero[-1]['allocation_cpu_seconds'], 192)
        limit = next(row for row in limits if row['task'] == task and row['arm'] == control)
        self.assertEqual(limit['time_limit_seconds'], 480)
        self.assertEqual(limit['reservation_seconds'], 19 * 480)
        self.assertEqual(summary['minimum_authorization_bound_seconds'],
                         5610 + sum(row['reservation_seconds'] for row in limits))

    def test_cumulative_check_keeps_goal_identity_and_route_counts(self):
        old = [{'goal': 'one', 'updates': {'hindsight': 2, 'original': 1}}]
        check_cumulative([{'goal': 'one', 'updates': {'hindsight': 3, 'original': 1}}], old)
        with self.assertRaises(ValueError):
            check_cumulative([{'goal': 'one', 'updates': {'hindsight': 1, 'original': 5}}], old)
        with self.assertRaises(ValueError):
            check_cumulative([{'goal': 'two', 'updates': {'hindsight': 5, 'original': 5}}], old)


if __name__ == '__main__':
    unittest.main()
